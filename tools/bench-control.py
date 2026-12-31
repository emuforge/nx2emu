#!/usr/bin/env python3
"""Automated --control benchmark, telemetry, and alternating A/B runner for nx2emu.

Drives a standalone nx2emu binary over its Unix --control socket without window focus or X11 tools,
samples zero-overhead per-thread CPU utilization from /proc/<pid>/task/*/stat during the settled
measurement window, slices NX2EMU_TIMES and per-second [NX2_PROF] engine counters to that exact
window, optionally records perf (strictly without -s srcline), verifies screenshots and live
gpu_accuracy toggling, and cleans up temporary /tmp artifacts automatically.
"""
import argparse
import json
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time
from collections import defaultdict

DEFAULT_BIN = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "target", "release", "nx2emu")
)


def control_call(sock_path, msg, timeout=15.0):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(sock_path)
    s.sendall((json.dumps(msg) + "\n").encode())
    buf = b""
    while b"\n" not in buf:
        chunk = s.recv(4096)
        if not chunk:
            break
        buf += chunk
    s.close()
    lines = [l for l in buf.decode(errors="replace").splitlines() if l.strip()]
    for line in lines:
        obj = json.loads(line)
        if obj.get("id") == msg.get("id"):
            return obj
    return json.loads(lines[-1]) if lines else {}


def sample_proc_threads(pid):
    """Reads per-thread (utime + stime) ticks and comm name from /proc/<pid>/task/*/stat."""
    out = {}
    task_dir = f"/proc/{pid}/task"
    try:
        tids = os.listdir(task_dir)
    except OSError:
        return out
    for tid in tids:
        try:
            raw = open(f"{task_dir}/{tid}/stat", "r", encoding="utf-8", errors="replace").read()
            lp = raw.find("(")
            rp = raw.rfind(")")
            if lp == -1 or rp == -1:
                continue
            comm = raw[lp + 1 : rp]
            fields = raw[rp + 2 :].split()
            utime = int(fields[11])
            stime = int(fields[12])
            out[int(tid)] = (comm, utime + stime)
        except (OSError, ValueError, IndexError):
            continue
    return out


def compute_thread_cpu_pct(before, after, elapsed_s):
    if elapsed_s <= 0.0:
        return {}
    hz = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    by_comm = defaultdict(float)
    for tid, (comm, ticks_after) in after.items():
        ticks_before = before.get(tid, (comm, ticks_after))[1]
        dt_ticks = max(0, ticks_after - ticks_before)
        by_comm[comm] += (dt_ticks / float(hz)) / elapsed_s * 100.0
    return dict(sorted(by_comm.items(), key=lambda kv: kv[1], reverse=True))


def query_host_state():
    load1, load5, load15 = os.getloadavg()
    cpus = os.cpu_count() or 1
    gpu = None
    if shutil.which("nvidia-smi"):
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,clocks.gr,temperature.gpu,power.draw,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 5:
                gpu = {
                    "util_pct": parts[0],
                    "clock_mhz": parts[1],
                    "temp_c": parts[2],
                    "power_w": parts[3],
                    "vram_mib": parts[4],
                }
    return {
        "loadavg": [round(load1, 2), round(load5, 2), round(load15, 2)],
        "cpus": cpus,
        "quiet": load1 < 1.5,
        "gpu": gpu,
    }


def summarize_window(shown_s, start_s, end_s):
    pts = [t for t in shown_s if start_s <= t <= end_s]
    if len(pts) < 2:
        return None
    dts_ms = [(pts[i] - pts[i - 1]) * 1000.0 for i in range(1, len(pts))]
    dts_sorted = sorted(dts_ms)
    n = len(dts_sorted)
    avg_ms = sum(dts_ms) / n
    med_ms = statistics.median(dts_ms)
    p95_ms = dts_sorted[min(n - 1, int(n * 0.95))]
    p99_ms = dts_sorted[min(n - 1, int(n * 0.99))]
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    return {
        "frames": len(pts),
        "fps": round(fps, 2),
        "avg_ms": round(avg_ms, 2),
        "med_ms": round(med_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "p99_ms": round(p99_ms, 2),
    }


def parse_nx2_prof(log_lines, t0_epoch, win_start_s, win_end_s):
    """Sums [NX2_PROF epoch_ms=...] counters strictly inside [win_start_s, win_end_s]."""
    totals = defaultdict(lambda: defaultdict(int))
    windows_seen = defaultdict(int)
    hdr_re = re.compile(r"^\[NX2_PROF epoch_ms=(\d+) up_ms=(\d+)\] (\w+) (.*)$")
    for line in log_lines:
        m = hdr_re.match(line.strip())
        if not m:
            continue
        epoch_s = int(m.group(1)) / 1000.0
        rel_s = epoch_s - t0_epoch
        if rel_s < win_start_s or rel_s > win_end_s:
            continue
        section = m.group(3)
        windows_seen[section] += 1
        for tok in m.group(4).split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    totals[section][k] += int(v)
                except ValueError:
                    pass
    return {k: dict(v) for k, v in totals.items()}, dict(windows_seen)


def demangle_perf_lines(lines):
    """Demangles Rust symbols using rustfilt or c++filt if available, otherwise extracts tokens."""
    for tool in ("rustfilt", "c++filt"):
        if shutil.which(tool):
            r = subprocess.run(
                [tool],
                input="\n".join(lines),
                capture_output=True,
                text=True,
                check=False,
            )
            if r.returncode == 0:
                return [re.sub(r"\s+-\s+-\s*$", "", l.rstrip()) for l in r.stdout.splitlines()]
    # Lightweight fallback for Rust v0 mangled names (_R...)
    sym_re = re.compile(r"_R[A-Za-z0-9_$.]+")
    id_re = re.compile(r"(\d+)([A-Za-z_][A-Za-z0-9_]*)")
    out = []
    for line in lines:
        m = sym_re.search(line)
        if not m:
            out.append(line.rstrip())
            continue
        raw = m.group(0).split(".llvm.")[0]
        parts = []
        pos = 2
        while pos < len(raw):
            im = id_re.match(raw, pos)
            if im:
                n = int(im.group(1))
                word = raw[im.start(2) : im.start(2) + n]
                if len(word) == n and not word.startswith("Cs"):
                    parts.append(word)
                pos = im.start(2) + n
            else:
                pos += 1
        pretty = "::".join(parts[-4:]) if parts else raw
        out.append((line[: m.start()] + pretty).rstrip())
    return out


def run_perf_reports(perf_data):
    reports = {}
    queries = [
        ("comm", ["--sort=comm", "--percent-limit=0.5"], 20),
        ("draws", ["-c", "draws", "--sort=symbol", "--percent-limit=0.15"], 22),
        ("GPURender", ["-c", "GPURender", "--sort=symbol", "--percent-limit=0.15"], 22),
        ("graphics", ["-c", "graphics", "--sort=symbol", "--percent-limit=0.15"], 22),
        ("core0", ["-c", "core 0", "--sort=symbol", "--percent-limit=0.05"], 28),
        ("core1", ["-c", "core 1", "--sort=symbol", "--percent-limit=0.05"], 20),
    ]
    for name, extra, limit in queries:
        r = subprocess.run(
            [
                "perf",
                "report",
                "-i",
                perf_data,
                "--stdio",
                "-g",
                "none",
                "--no-children",
                "--no-source",
            ]
            + extra,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        raw_lines = [l for l in r.stdout.splitlines() if l.strip() and not l.startswith("#")][
            :limit
        ]
        reports[name] = demangle_perf_lines(raw_lines) if name != "comm" else [
            l.strip() for l in raw_lines
        ]
    return reports


def compare_screenshots(path_a, path_b):
    """Returns pixel diff stats if Pillow is available, otherwise file size comparison."""
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return {"note": "PIL not installed; inspect PNG manually"}
    im_a = Image.open(path_a).convert("RGB")
    im_b = Image.open(path_b).convert("RGB")
    if im_a.size != im_b.size:
        return {"size_mismatch": [im_a.size, im_b.size]}
    diff = ImageChops.difference(im_a, im_b)
    data = diff.tobytes()
    total = len(data)
    mean_abs = sum(data) / float(total) if total else 0.0
    max_diff = max(data) if data else 0
    changed_ch = sum(1 for b in data if b > 4)
    return {
        "size": list(im_a.size),
        "mean_abs_diff": round(mean_abs, 3),
        "max_diff": max_diff,
        "pct_channels_gt4": round(changed_ch * 100.0 / float(total), 3) if total else 0.0,
    }


def pct(num, den):
    return f"{(num * 100.0 / den):.1f}%" if den else "0.0%"


def print_prof_summary(prof, windows):
    if not prof:
        print("[prof] No [NX2_PROF] samples captured in settled window.")
        return
    print(f"[prof] Settled window engine telemetry (1s buckets: {windows}):")
    if "render_img" in prof:
        r = prof["render_img"]
        d = r.get("draws", 0)
        h = r.get("hit", 0)
        m = r.get("miss", 0)
        inelig = (
            r.get("inelig_img", 0)
            + r.get("inelig_sep", 0)
            + r.get("inelig_ztex", 0)
            + r.get("inelig_tmm", 0)
            + r.get("inelig_32e", 0)
            + r.get("inelig_32h", 0)
            + r.get("inelig_oth", 0)
        )
        print(
            f"  RenderImageCache: draws={d} hit={h} ({pct(h, d)}) miss={m} ({pct(m, d)}) "
            f"inelig={inelig} ({pct(inelig, d)})"
        )
        if inelig:
            print(
                f"    inelig: has_images={r.get('inelig_img',0)} sep_set={r.get('inelig_sep',0)} "
                f"zero_tex={r.get('inelig_ztex',0)} tex_mm={r.get('inelig_tmm',0)} "
                f"over32_e={r.get('inelig_32e',0)} over32_h={r.get('inelig_32h',0)} "
                f"oth={r.get('inelig_oth',0)}"
            )
        if m:
            reasons = [
                ("nocache", r.get("m_nocache", 0)),
                ("empty", r.get("m_empty", 0)),
                ("hashlen", r.get("m_hashlen", 0)),
                ("rem_ser", r.get("m_rem", 0)),
                ("scale", r.get("m_scale", 0)),
                ("img_tbl", r.get("m_imgtbl", 0)),
                ("img_chg", r.get("m_imgchg", 0)),
                ("smp_tbl", r.get("m_smptbl", 0)),
                ("smp_chg", r.get("m_smpchg", 0)),
                ("gpu_mem", r.get("m_gpumem", 0)),
                ("handles_ne", r.get("m_hne", 0)),
                ("img_match", r.get("m_imgmatch", 0)),
                ("smp_match", r.get("m_smpmatch", 0)),
                ("samp_ser", r.get("m_sampser", 0)),
            ]
            nz = ", ".join(f"{k}={v}({pct(v, m)})" for k, v in reasons if v)
            print(f"    misses: {nz}")
    if "render_misc" in prof:
        r = prof["render_misc"]
        dh = r.get("def_h", 0)
        dc = r.get("dyn_calls", 0)
        rt = r.get("rt_cfg", 0)
        pp = r.get("prep_page", 0)
        print(
            f"  GPURender misc: def_handles={dh} (inline={pct(r.get('def_h_inline',0), dh)}, "
            f"same_prev={pct(r.get('def_h_same_prev',0), dh)}, "
            f"cache_hit={pct(r.get('def_h_hit',0), dh)}) | "
            f"prep_page={pp} (rebuilds={r.get('prep_rebuilds',0)}) | "
            f"ubo_res={r.get('ubo_res_draws',0)} draws/{r.get('ubo_res_entries',0)} entries"
        )
        print(
            f"  DynamicState: calls={dc} fast_skip={r.get('dyn_skip',0)} ({pct(r.get('dyn_skip',0), dc)}) "
            f"| blocks: mesh={r.get('dyn_mesh',0)} dirty={r.get('dyn_dirty',0)} "
            f"rt_dirty={r.get('dyn_rt_dirty',0)} topo={r.get('dyn_topo',0)} "
            f"far={r.get('dyn_far',0)} stencil={r.get('dyn_stencil',0)} blend={r.get('dyn_blend',0)}"
        )
        print(
            f"  RenderTargets: cfg={rt} dirty={r.get('rt_dirty',0)} ({pct(r.get('rt_dirty',0), rt)})"
        )
    if "draws" in prof:
        d = prof["draws"]
        cb = d.get("cb_multi", 0)
        gw = d.get("gpu_wr_chk", 0)
        ub = d.get("ubo_begin", 0)
        ub_tot = (
            d.get("ubo_keep", 0)
            + d.get("ubo_memo", 0)
            + d.get("ubo_zcopy", 0)
            + d.get("ubo_inline", 0)
            + d.get("ubo_full", 0)
        )
        pk = d.get("pack", 0)
        print(
            f"  Draws CB: multi={cb} ({d.get('cb_bytes',0)//1024} KiB, fast={pct(d.get('cb_fast',0), cb)}, "
            f"fb={d.get('cb_fb',0)}) | may_be_gpu_written={gw} (true={d.get('gpu_wr_hit',0)}, "
            f"{pct(d.get('gpu_wr_hit',0), gw)})"
        )
        print(
            f"  Draws UBO: begin={ub} (resets: no_keeps={d.get('ub_nk',0)} sync={d.get('ub_sync',0)} "
            f"host={d.get('ub_host',0)} oth={d.get('ub_oth',0)} extcpu={d.get('ub_extcpu',0)} "
            f"frame={d.get('ub_frame',0)})"
        )
        print(
            f"    binds={ub_tot}: keep={d.get('ubo_keep',0)}({pct(d.get('ubo_keep',0), ub_tot)}) "
            f"memo={d.get('ubo_memo',0)}({pct(d.get('ubo_memo',0), ub_tot)}) "
            f"zcopy={d.get('ubo_zcopy',0)}({pct(d.get('ubo_zcopy',0), ub_tot)}) "
            f"inline={d.get('ubo_inline',0)}({pct(d.get('ubo_inline',0), ub_tot)}) "
            f"full={d.get('ubo_full',0)}({pct(d.get('ubo_full',0), ub_tot)})"
        )
        print(
            f"  Draws misc: geom_binds={d.get('geom_binds',0)} sync_buf={d.get('sync_buf',0)} "
            f"state_calls={d.get('state_calls',0)} (regs={d.get('state_regs',0)}) | "
            f"pack={pk} (w0={d.get('p0',0)} w1={d.get('p1',0)} w2={d.get('p2',0)} "
            f"w3_4={d.get('p3_4',0)} w5p={d.get('p5p',0)})"
        )
    if "front" in prof:
        f = prof["front"]
        tf_tot = (
            f.get("threed_fast", 0)
            + f.get("threed_loop_skip", 0)
            + f.get("threed_cb_fast", 0)
            + f.get("threed_slow", 0)
        )
        print(
            f"  Front poll: enter={f.get('poll_enter',0)} fast_poll={f.get('fast_poll',0)} "
            f"spin_iters={f.get('spin_iters',0)} | wakes: job={f.get('woke_job',0)} "
            f"word={f.get('woke_word',0)} tick={f.get('woke_tick',0)} timeout={f.get('poll_timeout',0)}"
        )
        print(
            f"  Front 3D: fast={f.get('threed_fast',0)}({pct(f.get('threed_fast',0), tf_tot)}) "
            f"loop_skip={f.get('threed_loop_skip',0)} cb_fast={f.get('threed_cb_fast',0)} "
            f"slow={f.get('threed_slow',0)}({pct(f.get('threed_slow',0), tf_tot)}) "
            f"macros={f.get('macro_calls',0)}"
        )
    if "waits" in prof:
        w = prof["waits"]
        secs = max(1, windows.get("waits", 1))
        ms = lambda k: w.get(k, 0) / 1000.0 / secs
        f_tot = ms("f_list_us") + ms("f_vdraw_us") + ms("f_vgame_us") + ms("f_sync_us") + ms("f_pic_us") + ms("f_work_us")
        b_tot = ms("b_both_w_us") + ms("b_both_us") + ms("b_front_w_us") + ms("b_front_us")
        print(
            f"  Waits (ms/s): front={f_tot:.1f} (list={ms('f_list_us'):.1f} vdraw={ms('f_vdraw_us'):.1f} "
            f"vgame={ms('f_vgame_us'):.1f} sync={ms('f_sync_us'):.1f} pic={ms('f_pic_us'):.1f} work={ms('f_work_us'):.1f})"
        )
        print(
            f"                back={b_tot:.1f} (front_works={ms('b_front_us'):.1f} front_w={ms('b_front_w_us'):.1f} "
            f"both={ms('b_both_us'):.1f} both_w={ms('b_both_w_us'):.1f}) | "
            f"follower: draws_blocked={ms('fol_eng_us'):.1f}({w.get('fol_eng_cnt',0)//secs}/s) "
            f"render_idle={ms('fol_ren_us'):.1f}({w.get('fol_ren_cnt',0)//secs}/s)"
        )
        print(
            f"                sync: read_back={w.get('rb_cnt',0)//secs}/s "
            f"(pre={w.get('rb_pre',0)//secs} inf={w.get('rb_inf',0)//secs} "
            f"new={w.get('rb_new',0)//secs} unsub={w.get('rb_unsub',0)//secs} "
            f"miss[owes={w.get('rbm_owes',0)//secs} tex={w.get('rbm_tex',0)//secs} "
            f"cpuw={w.get('rbm_cpuw',0)//secs} infl={w.get('rbm_infl',0)//secs} "
            f"unsub={w.get('rbm_unsub',0)//secs}] "
            f"lock={ms('rb_lock_us'):.1f} gpu={ms('rb_gpu_us'):.1f} "
            f"[c0={ms('rb_g0_us'):.1f}({w.get('rb_g0_cnt',0)//secs}/s) "
            f"oth={ms('rb_go_us'):.1f}({w.get('rb_go_cnt',0)//secs}/s) "
            f"unlent={ms('rb_gu_us'):.1f}]) | "
            f"qflush={w.get('qf_cnt',0)//secs}/s ({ms('qf_wait_us'):.1f}) | "
            f"pres_wait={w.get('pw_cnt',0)//secs}/s ({ms('pw_us'):.1f})"
        )
    if "kernel" in prof:
        k = prof["kernel"]
        secs = max(1, windows.get("kernel", 1))
        kms = lambda key: k.get(key, 0) / 1000.0 / secs
        print(
            f"  Kernel core 0 (ms/s): idle={kms('c0_idle_us'):.1f}({k.get('c0_idle_cnt',0)//secs}/s, "
            f"empty={k.get('c0_woke_empty',0)//secs}/s: obj={kms('c0_idle_obj_us'):.1f} "
            f"addr={kms('c0_idle_addr_us'):.1f} time={kms('c0_idle_time_us'):.1f} oth={kms('c0_idle_oth_us'):.1f}) "
            f"lock={kms('c0_lock_us'):.1f} svc={k.get('c0_svc',0)//secs}/s preempt={k.get('c0_preempt',0)//secs}/s"
        )
        print(
            f"    thread waits (ms/s): obj={kms('w_obj_us'):.1f}({k.get('w_obj_cnt',0)//secs}/s) "
            f"key={kms('w_key_us'):.1f}({k.get('w_key_cnt',0)//secs}/s) "
            f"time={kms('w_time_us'):.1f}({k.get('w_time_cnt',0)//secs}/s) "
            f"lock={kms('w_lock_us'):.1f}({k.get('w_lock_cnt',0)//secs}/s) "
            f"addr={kms('w_addr_us'):.1f}({k.get('w_addr_cnt',0)//secs}/s) "
            f"ans={kms('w_ans_us'):.1f}({k.get('w_ans_cnt',0)//secs}/s)"
        )
    if "dyn_top" in prof:
        top = sorted(prof["dyn_top"].items(), key=lambda kv: kv[1], reverse=True)[:6]
        print("  DynamicState top dirty bits:", ", ".join(f"{k}={v}" for k, v in top))
    if "front_slow_top" in prof:
        top = sorted(prof["front_slow_top"].items(), key=lambda kv: kv[1], reverse=True)[:6]
        print("  Front slow top methods:     ", ", ".join(f"{k}={v}" for k, v in top))
    if "pack_top" in prof:
        top = sorted(prof["pack_top"].items(), key=lambda kv: kv[1], reverse=True)[:8]
        print("  Draws pack_into top regs:   ", ", ".join(f"{k}={v}" for k, v in top))
    if "svc_top" in prof:
        top = sorted(prof["svc_top"].items(), key=lambda kv: kv[1], reverse=True)[:6]
        print("  Kernel core 0 top SVCs:     ", ", ".join(f"{k}={v}" for k, v in top))


def run_single(args, bin_path, tag):
    out = f"/tmp/nx2-profile-{tag}"
    sock = f"/tmp/nx2-ctrl-{tag}.sock"
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(sock):
        os.unlink(sock)

    host_before = query_host_state()
    if not host_before["quiet"]:
        print(
            f"[bench] WARNING: host is not quiet (loadavg={host_before['loadavg']} "
            f"on {host_before['cpus']} CPUs); FPS numbers will reflect contention, "
            f"though [NX2_PROF] counts/ratios remain valid."
        )

    times_path = f"{out}/times.txt"
    log_path = f"{out}/run.log"
    perf_path = f"{out}/perf.data"
    shot_path = args.screenshot_out or f"{out}/ingame.png"

    if os.path.basename(bin_path) != "nx2emu":
        print(
            f"[bench] WARNING: binary basename is '{os.path.basename(bin_path)}' (expected 'nx2emu'); "
            f"driver shader disk caches key on executable basename, so store baseline copies as "
            f"/path/to/<tag>/nx2emu to avoid cold shader recompiles."
        )

    env = os.environ.copy()
    env["NX2EMU_TIMES"] = times_path
    if not args.no_gpu_profile:
        env["NX2EMU_GPU_PROFILE"] = "1"
    if args.jit_perfmap:
        env["NX2EMU_JIT_PERFMAP"] = "1"
    if args.jit_dump_pc:
        env["NX2EMU_JIT_DUMP_PC"] = args.jit_dump_pc

    win_start = args.boot_wait + args.press_count * args.press_interval + args.settle
    win_end = win_start + args.measure

    with open(log_path, "wb") as logf:
        t0_epoch = time.time()
        t0_mono = time.clock_gettime(time.CLOCK_MONOTONIC)
        proc = subprocess.Popen(
            [bin_path, f"--control={sock}", args.rom],
            env=env,
            stdout=logf,
            stderr=subprocess.STDOUT,
        )
        while not os.path.exists(sock) and time.clock_gettime(time.CLOCK_MONOTONIC) - t0_mono < 60.0:
            if proc.poll() is not None:
                raise RuntimeError(f"nx2emu exited early with {proc.returncode}")
            time.sleep(0.2)
        if not os.path.exists(sock):
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise RuntimeError("control socket did not appear within 60s")

        sets_resp = None
        for _ in range(20):
            try:
                sets_resp = control_call(sock, {"id": 1, "call": "settings"})
                break
            except Exception:
                time.sleep(0.2)
        if not sets_resp or "ok" not in sets_resp:
            proc.terminate()
            raise RuntimeError(f"settings query failed: {sets_resp}")

        all_sets = {s["id"]: s["value"] for s in sets_resp["ok"]}
        key_sets = {
            k: all_sets.get(k)
            for k in ("docked", "gpu_accuracy", "vsync", "async_shaders")
        }
        print(f"[bench:{tag}] bin={bin_path}")
        print(f"[bench:{tag}] settings={key_sets}")

        for spec in args.expect_setting:
            k, expected = spec.split("=", 1)
            actual = str(all_sets.get(k))
            if actual.lower() != expected.lower():
                control_call(sock, {"id": 998, "call": "quit"})
                proc.wait(timeout=15)
                raise RuntimeError(f"expected setting {k}={expected}, got {actual}")

        # Boot wait
        rem = args.boot_wait - (time.clock_gettime(time.CLOCK_MONOTONIC) - t0_mono)
        if rem > 0:
            time.sleep(rem)

        # Input drive
        for i in range(args.press_count):
            resp = control_call(
                sock,
                {"id": 10 + i, "call": "press", "button": args.press, "ms": args.press_ms},
            )
            if "err" in resp:
                print(f"[bench:{tag}] press {i} err: {resp}")
            target = args.boot_wait + (i + 1) * args.press_interval
            sleep_for = target - (time.clock_gettime(time.CLOCK_MONOTONIC) - t0_mono)
            if sleep_for > 0:
                time.sleep(sleep_for)

        # Wait until start of clean measurement window
        rem = win_start - (time.clock_gettime(time.CLOCK_MONOTONIC) - t0_mono)
        if rem > 0:
            time.sleep(rem)

        # Clean settled window: sample /proc thread CPU ticks across the exact clean window
        t_meas_0 = time.clock_gettime(time.CLOCK_MONOTONIC)
        threads_before = sample_proc_threads(proc.pid)
        rem = win_end - (time.clock_gettime(time.CLOCK_MONOTONIC) - t0_mono)
        if rem > 0:
            time.sleep(rem)
        threads_after = sample_proc_threads(proc.pid)
        t_meas_1 = time.clock_gettime(time.CLOCK_MONOTONIC)
        thread_cpu = compute_thread_cpu_pct(threads_before, threads_after, t_meas_1 - t_meas_0)
        gpu_during = query_host_state()["gpu"]

        # Optional perf window (after clean measurement window!)
        perf_reports = {}
        if args.perf or args.callgraph:
            perf_cmd = [
                "perf",
                "record",
                "-F",
                "499" if args.callgraph else "999",
                "-p",
                str(proc.pid),
                "-o",
                perf_path,
            ]
            if args.callgraph:
                perf_cmd += ["-g", "--call-graph", "dwarf,8192"]
            perf_cmd += ["--", "sleep", str(args.perf_seconds)]
            pr = subprocess.run(perf_cmd, capture_output=True, text=True, check=False)
            print(f"[bench:{tag}] perf rc={pr.returncode} {pr.stderr.strip().splitlines()[-1] if pr.stderr.strip() else ''}")

        # Optional verification: screenshot + live gpu_accuracy toggle
        shot_diff = None
        if args.screenshot or args.screenshot_out or args.ref_screenshot:
            sresp = control_call(
                sock, {"id": 50, "call": "screenshot", "path": shot_path}, timeout=20.0
            )
            print(f"[bench:{tag}] screenshot={sresp}")
            if args.ref_screenshot and os.path.exists(shot_path):
                shot_diff = compare_screenshots(args.ref_screenshot, shot_path)
                print(f"[bench:{tag}] screenshot_diff={shot_diff}")

        acc_check = None
        if args.verify_accuracy:
            orig_acc = str(key_sets.get("gpu_accuracy") or "normal").lower()
            hi = control_call(sock, {"id": 60, "call": "set", "setting": "gpu_accuracy", "value": "high"})
            time.sleep(1.0)
            hi_obs = next(
                (s["value"] for s in control_call(sock, {"id": 61, "call": "settings"}).get("ok", []) if s["id"] == "gpu_accuracy"),
                None,
            )
            lo = control_call(sock, {"id": 62, "call": "set", "setting": "gpu_accuracy", "value": orig_acc})
            time.sleep(0.5)
            lo_obs = next(
                (s["value"] for s in control_call(sock, {"id": 63, "call": "settings"}).get("ok", []) if s["id"] == "gpu_accuracy"),
                None,
            )
            acc_check = {"set_high": hi, "hi_obs": hi_obs, "restore": lo, "lo_obs": lo_obs}
            print(f"[bench:{tag}] gpu_accuracy_toggle={acc_check}")

        control_call(sock, {"id": 999, "call": "quit"}, timeout=15.0)
        exit_code = proc.wait(timeout=20.0)

    # Parse times.txt
    shown_rel = []
    if os.path.exists(times_path):
        for line in open(times_path, errors="replace"):
            if line.startswith("shown "):
                shown_rel.append(int(line.split()[1]) / 1e9 - t0_mono)

    clean_stats = summarize_window(shown_rel, win_start, win_end)
    settle_stats = summarize_window(shown_rel, win_start - args.settle, win_start)
    perf_stats = (
        summarize_window(shown_rel, win_end, win_end + args.perf_seconds)
        if (args.perf or args.callgraph)
        else None
    )

    log_lines = open(log_path, errors="replace").read().splitlines() if os.path.exists(log_path) else []
    unlend_line = next((l for l in reversed(log_lines) if "GPURender unlend stats" in l), None)
    jit_lines = [
        l.strip()
        for l in log_lines
        if l.startswith("JIT counts:")
        or "were for the interpreter:" in l
        or l.startswith("[JIT_DUMP]")
    ]
    prof_totals, prof_windows = parse_nx2_prof(log_lines, t0_epoch, win_start, win_end)

    print(f"[bench:{tag}] exit_code={exit_code} frames_total={len(shown_rel)}")
    if settle_stats:
        print(
            f"[bench:{tag}] settle ({win_start - args.settle:.0f}-{win_start:.0f}s): "
            f"{settle_stats['fps']} FPS (avg {settle_stats['avg_ms']} ms, med {settle_stats['med_ms']} ms)"
        )
    if clean_stats:
        print(
            f"[bench:{tag}] CLEAN  ({win_start:.0f}-{win_end:.0f}s): "
            f"{clean_stats['fps']} FPS (avg {clean_stats['avg_ms']} ms, med {clean_stats['med_ms']} ms, "
            f"p95 {clean_stats['p95_ms']} ms, n={clean_stats['frames']})"
        )
    if shown_rel:
        buckets = defaultdict(int)
        for t in shown_rel:
            if t >= 20.0:
                buckets[int(t // 2) * 2] += 1
        timeline = " ".join(f"{sec}s:{cnt / 2.0:.1f}" for sec, cnt in sorted(buckets.items()))
        if timeline:
            print(f"[bench:{tag}] FPS (2s): {timeline}")
    if perf_stats:
        print(
            f"[bench:{tag}] perf   ({win_end:.0f}-{win_end + args.perf_seconds:.0f}s): "
            f"{perf_stats['fps']} FPS (avg {perf_stats['avg_ms']} ms, med {perf_stats['med_ms']} ms)"
        )
    if unlend_line:
        print(f"[bench:{tag}] {unlend_line.strip()}")
    for jl in jit_lines:
        print(f"[bench:{tag}] {jl}")
    sched_indices = [i for i, l in enumerate(log_lines) if "Scheduler per second:" in l]
    if sched_indices:
        last_sched = sched_indices[-1]
        window_lines = log_lines[last_sched : last_sched + 60]
        print(f"[bench:{tag}] {window_lines[0].strip()}")
        for pat, limit in (
            ("Vulkan tick waits", 3),
            ("Render follower drain us", 4),
            ("Submits ", 4),
            ("Render pass ends ", 4),
        ):
            shown_n = 0
            for l in window_lines[1:]:
                if "Scheduler per second:" in l:
                    break
                if pat in l:
                    print(f"[bench:{tag}] {l.strip()}")
                    shown_n += 1
                    if shown_n >= limit:
                        break
    split_idx = next((i for i, l in enumerate(log_lines) if "GPU split report:" in l), None)
    if split_idx is not None:
        print(f"[bench:{tag}] GPU split report:")
        for l in log_lines[split_idx + 1 : split_idx + 28]:
            if l.startswith("["):
                break
            if l.strip():
                print(f"  {l}")
    top_threads = ", ".join(f"{k}={v:.1f}%" for k, v in list(thread_cpu.items())[:10])
    print(f"[bench:{tag}] /proc thread CPU% (clean window): {top_threads}")
    if gpu_during:
        print(f"[bench:{tag}] host GPU: {gpu_during}")
    print_prof_summary(prof_totals, prof_windows)

    if (args.perf or args.callgraph) and os.path.exists(perf_path) and os.path.getsize(perf_path) > 0:
        perf_reports = run_perf_reports(perf_path)
    for k, lines in perf_reports.items():
        print(f"[perf:{tag}:{k}]")
        lim = 25 if k in ("core0", "core1") else 12
        for l in lines[:lim]:
            print(f"  {l}")
    perf_map_path = f"/tmp/perf-{proc.pid}.map"
    if os.path.exists(perf_map_path):
        os.unlink(perf_map_path)

    result = {
        "tag": tag,
        "bin": bin_path,
        "exit_code": exit_code,
        "host_before": host_before,
        "gpu_during": gpu_during,
        "settings": key_sets,
        "window_s": [win_start, win_end],
        "clean": clean_stats,
        "settle": settle_stats,
        "perf_window": perf_stats,
        "thread_cpu_pct": {k: round(v, 2) for k, v in thread_cpu.items()},
        "unlend_line": unlend_line,
        "nx2_prof": prof_totals,
        "nx2_prof_windows": prof_windows,
        "screenshot_diff": shot_diff,
        "accuracy_check": acc_check,
        "perf_reports": perf_reports,
    }

    if not args.keep_dir:
        shutil.rmtree(out, ignore_errors=True)
    if os.path.exists(sock):
        os.unlink(sock)
    return result


def main():
    ap = argparse.ArgumentParser(description="Automated --control benchmark and A/B runner for nx2emu")
    ap.add_argument("--rom", required=True, help="Path to read-only game file")
    ap.add_argument("--bin", default=DEFAULT_BIN, help="Path to nx2emu binary")
    ap.add_argument("--ab", nargs=2, metavar=("BIN_A", "BIN_B"), help="Run alternating A/B comparison")
    ap.add_argument("--rounds", type=int, default=2, help="Pairs of alternating rounds for --ab")
    ap.add_argument("--tag", default="run", help="Tag for temp directory and output")
    ap.add_argument("--boot-wait", type=float, default=10.0)
    ap.add_argument("--press", default="a")
    ap.add_argument("--press-count", type=int, default=15)
    ap.add_argument("--press-interval", type=float, default=1.0)
    ap.add_argument("--press-ms", type=int, default=120)
    ap.add_argument("--settle", type=float, default=12.0)
    ap.add_argument("--measure", type=float, default=15.0)
    ap.add_argument("--perf", action="store_true")
    ap.add_argument("--jit-perfmap", action="store_true", help="Write /tmp/perf-<pid>.map for JIT symbolization")
    ap.add_argument("--jit-dump-pc", default=None, help="Comma-separated guest PCs for NX2EMU_JIT_DUMP_PC")
    ap.add_argument("--callgraph", action="store_true")
    ap.add_argument("--perf-seconds", type=int, default=10)
    ap.add_argument("--no-gpu-profile", action="store_true", help="Disable NX2EMU_GPU_PROFILE=1 for pure timing")
    ap.add_argument("--screenshot", action="store_true")
    ap.add_argument("--screenshot-out", default=None)
    ap.add_argument("--ref-screenshot", default=None)
    ap.add_argument("--verify-accuracy", action="store_true")
    ap.add_argument("--expect-setting", action="append", default=[])
    ap.add_argument("--keep-dir", action="store_true")
    ap.add_argument("--json", dest="json_out", default=None)
    args = ap.parse_args()

    if args.ab:
        bin_a, bin_b = args.ab
        order = []
        for r in range(args.rounds):
            if r % 2 == 0:
                order += [("A", bin_a, f"{args.tag}-r{r}-a"), ("B", bin_b, f"{args.tag}-r{r}-b")]
            else:
                order += [("B", bin_b, f"{args.tag}-r{r}-b"), ("A", bin_a, f"{args.tag}-r{r}-a")]
        results = {"A": [], "B": []}
        for side, bpath, rtag in order:
            results[side].append(run_single(args, bpath, rtag))
        a_fps = [x["clean"]["fps"] for x in results["A"] if x["clean"]]
        b_fps = [x["clean"]["fps"] for x in results["B"] if x["clean"]]
        a_ms = [x["clean"]["avg_ms"] for x in results["A"] if x["clean"]]
        b_ms = [x["clean"]["avg_ms"] for x in results["B"] if x["clean"]]
        if a_fps and b_fps:
            med_a_fps, med_b_fps = statistics.median(a_fps), statistics.median(b_fps)
            med_a_ms, med_b_ms = statistics.median(a_ms), statistics.median(b_ms)
            dfps = med_b_fps - med_a_fps
            dms = med_b_ms - med_a_ms
            pct_fps = (dfps / med_a_fps * 100.0) if med_a_fps else 0.0
            print("\n=== Alternating A/B Summary ===")
            print(f"  A ({bin_a}): median {med_a_fps:.2f} FPS ({med_a_ms:.2f} ms) | runs={a_fps}")
            print(f"  B ({bin_b}): median {med_b_fps:.2f} FPS ({med_b_ms:.2f} ms) | runs={b_fps}")
            print(f"  Delta (B - A): {dfps:+.2f} FPS ({pct_fps:+.2f}%), {dms:+.2f} ms/frame")
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
    else:
        res = run_single(args, args.bin, args.tag)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
