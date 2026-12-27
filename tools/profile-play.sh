#!/usr/bin/env bash
# Launch nx2emu with built-in GPU/frame profiling plus live CPU (perf) and GPU (nvidia-smi) sampling.
# Usage: tools/profile-play.sh GAME [--frame-trace] [--gpu-sites] [--out DIR] [-- EXTRA_NX2EMU_ARGS...]
# Play the game normally and close the window when done; a bottleneck summary prints on exit.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${NX2EMU_BIN:-$ROOT/target/release/nx2emu}"

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  cat <<'EOF'
usage: tools/profile-play.sh GAME [options] [-- EXTRA_NX2EMU_ARGS...]

Launches nx2emu with NX2EMU_GPU_PROFILE=1 and NX2EMU_TIMES while recording live per-thread CPU
usage (top -H), perf samples, and nvidia-smi GPU metrics until you close the window. Prints a
combined bottleneck summary on exit.

By default, NX2EMU_FRAME_TRACE is OFF so GPURender unlent draws stay active (full 4-stage
pipeline speed). Pass --frame-trace to enable per-pass Vulkan hardware GPU timestamps (note that
frame-trace forces draws onto the draws thread).

Options:
  --frame-trace  Enable NX2EMU_FRAME_TRACE=1 (GPU pass timestamps; disables unlent GPURender)
  --gpu-sites    Enable NX2EMU_FRAME_TRACE=1 + NX2EMU_GPU_SITES=1 (per-command GPU timestamps)
  --out DIR      Directory for session logs and report (default: /tmp/nx2-profile-<ts>)
  --no-perf      Skip perf record
EOF
  exit 0
fi

GAME="$1"
shift

FRAME_TRACE=0
GPU_SITES=0
USE_PERF=1
OUT_DIR=""
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --frame-trace) FRAME_TRACE=1; shift ;;
    --gpu-sites) FRAME_TRACE=1; GPU_SITES=1; shift ;;
    --no-perf) USE_PERF=0; shift ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) EXTRA_ARGS+=("$1"); shift ;;
  esac
done

if [[ ! -x "$BIN" ]]; then
  echo "profile-play: binary not found or not executable: $BIN" >&2
  echo "Run: cargo build --release --bin nx2emu" >&2
  exit 1
fi

if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="/tmp/nx2-profile-$(date +%Y%m%d-%H%M%S)"
fi
mkdir -p "$OUT_DIR"

TIMES_FILE="$OUT_DIR/times.txt"
LOG_FILE="$OUT_DIR/nx2emu.log"
GPU_FILE="$OUT_DIR/nvidia-smi.csv"
THREADS_FILE="$OUT_DIR/threads.log"
PERF_DATA="$OUT_DIR/perf.data"
REPORT_FILE="$OUT_DIR/report.txt"

ENV_ARGS=(
  "NX2EMU_TIMES=$TIMES_FILE"
  "NX2EMU_GPU_PROFILE=1"
)
if [[ "$FRAME_TRACE" -eq 1 ]]; then
  ENV_ARGS+=("NX2EMU_FRAME_TRACE=1")
fi
if [[ "$GPU_SITES" -eq 1 ]]; then
  ENV_ARGS+=("NX2EMU_GPU_SITES=1")
fi

echo "profile-play: launching $BIN"
echo "profile-play: output dir $OUT_DIR"

env "${ENV_ARGS[@]}" "$BIN" "$GAME" "${EXTRA_ARGS[@]}" > "$LOG_FILE" 2>&1 &
EMU_PID=$!
echo "$EMU_PID" > "$OUT_DIR/pid"

GPU_PID=""
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,clocks.gr,memory.used,power.draw \
    --format=csv -l 1 > "$GPU_FILE" 2>/dev/null &
  GPU_PID=$!
fi

PERF_PID=""
if [[ "$USE_PERF" -eq 1 ]] && command -v perf >/dev/null 2>&1; then
  perf record -F 999 -p "$EMU_PID" -o "$PERF_DATA" >/dev/null 2>&1 &
  PERF_PID=$!
fi

# Sample instantaneous per-thread CPU utilization every 2 seconds until nx2emu exits.
(
  while kill -0 "$EMU_PID" 2>/dev/null; do
    date '+--- %H:%M:%S ---' >> "$THREADS_FILE"
    if command -v top >/dev/null 2>&1; then
      top -H -b -n 2 -d 0.4 -p "$EMU_PID" 2>/dev/null | awk '/^top -/{b++} b==2 && NF>=12 && $1~/^[0-9]+$/ {printf "%7s %6s %s\n", $1, $9, $12}' | head -n 16 >> "$THREADS_FILE" || true
    fi
    sleep 1.6
  done
) &
THREADS_PID=$!

cleanup_watchers() {
  for p in "$PERF_PID" "$GPU_PID" "$THREADS_PID"; do
    if [[ -n "${p:-}" ]] && kill -0 "$p" 2>/dev/null; then
      kill -INT "$p" 2>/dev/null || true
    fi
  done
  for p in "$PERF_PID" "$GPU_PID" "$THREADS_PID"; do
    if [[ -n "${p:-}" ]]; then
      wait "$p" 2>/dev/null || true
    fi
  done
}
trap cleanup_watchers EXIT

echo "profile-play: nx2emu running (PID $EMU_PID). Play normally and close the window when done."
set +e
wait "$EMU_PID"
EMU_STATUS=$?
set -e

cleanup_watchers
trap - EXIT

echo "profile-play: nx2emu exited with status $EMU_STATUS. Generating report..."

python3 - "$OUT_DIR" "$TIMES_FILE" "$LOG_FILE" "$GPU_FILE" "$THREADS_FILE" "$PERF_DATA" <<'PY' | tee "$REPORT_FILE"
import os
import subprocess
import sys
from collections import defaultdict

out_dir, times_file, log_file, gpu_file, threads_file, perf_data = sys.argv[1:7]

print(f"=== nx2emu Profile Report ({out_dir}) ===")

# 1. Frame times
if os.path.exists(times_file):
    lines = open(times_file, errors="replace").read().splitlines()
    shown = [int(l.split()[1]) / 1e9 for l in lines if l.startswith("shown ")]
    if len(shown) > 2:
        dts = [(shown[i] - shown[i - 1]) * 1000.0 for i in range(1, len(shown))]
        s = sorted(dts)
        n = len(s)
        mean_ms = sum(dts) / n
        print("\n[Frame Timing]")
        print(
            f"  Frames: {len(shown)} over {shown[-1]-shown[0]:.1f}s | "
            f"mean={mean_ms:.2f}ms ({1000.0/mean_ms:.1f} FPS) | "
            f"p50={s[n//2]:.2f}ms | p95={s[int(n*0.95)]:.2f}ms | "
            f"p99={s[int(n*0.99)]:.2f}ms | max={s[-1]:.2f}ms"
        )
        t0 = shown[0]
        buckets = defaultdict(int)
        for t in shown:
            buckets[int((t - t0) // 2)] += 1
        timeline = " ".join(f"{k*2}s:{c/2:.1f}" for k, c in sorted(buckets.items()))
        print(f"  FPS (2s): {timeline}")

# 2. GPU utilization (nvidia-smi)
if os.path.exists(gpu_file):
    rows = open(gpu_file, errors="replace").read().splitlines()[1:]
    gpu_u, mem_u, clk, vram, pwr = [], [], [], [], []
    for r in rows:
        parts = [p.strip() for p in r.split(",")]
        if len(parts) < 6:
            continue
        try:
            gpu_u.append(float(parts[1].split()[0]))
            mem_u.append(float(parts[2].split()[0]))
            clk.append(float(parts[3].split()[0]))
            vram.append(float(parts[4].split()[0]))
            pwr.append(float(parts[5].split()[0]))
        except ValueError:
            pass
    if gpu_u:
        print("\n[Host GPU (nvidia-smi)]")
        print(
            f"  GPU util: mean={sum(gpu_u)/len(gpu_u):.1f}% max={max(gpu_u):.0f}% | "
            f"Mem util: mean={sum(mem_u)/len(mem_u):.1f}% | "
            f"Clock: mean={sum(clk)/len(clk):.0f}MHz max={max(clk):.0f}MHz | "
            f"VRAM max={max(vram):.0f}MiB | Power mean={sum(pwr)/len(pwr):.1f}W"
        )

# 3. Per-thread CPU % (top -H samples)
if os.path.exists(threads_file):
    sums = defaultdict(list)
    for line in open(threads_file, errors="replace"):
        parts = line.split()
        if len(parts) == 3 and parts[0].isdigit():
            try:
                sums[parts[2]].append(float(parts[1]))
            except ValueError:
                pass
    if sums:
        print("\n[Live Per-Thread CPU % (top -H)]")
        ranked = sorted(
            ((sum(v) / len(v), max(v), name) for name, v in sums.items()),
            reverse=True,
        )
        for avg, mx, name in ranked[:12]:
            print(f"  {name:18s} avg={avg:5.1f}%  max={mx:5.1f}%")

# 4. Internal GPU profile + frame trace from nx2emu.log
if os.path.exists(log_file):
    log = open(log_file, errors="replace").read().splitlines()
    print("\n[GPU Profile & Trace Highlights]")
    for pat, label, limit, last_block in [
        ("Frame trace gpu_frame ", "Frame trace gpu_frame (last 10)", 10, False),
        ("Frame trace gpu_passes ", "Frame trace gpu_passes (last 6)", 6, False),
        ("Frame trace gpu_pass ", "Slowest frame trace gpu_pass lines (last 8)", 8, False),
        ("Scheduler per second:", "Scheduler per second (last 6)", 6, False),
        ("Render pass ends ", "Render pass end callers (last window)", 20, True),
        ("Submits ", "Submit callers (last window)", 16, True),
        ("Render follower drains ", "Render follower drains/s (last window)", 16, True),
        ("Render follower drain us ", "Render follower drain us/s (last window)", 16, True),
        ("Fence decisions/s:", "Fence decisions/s (last 6)", 6, False),
        ("MasterSemaphore waits", "MasterSemaphore waits (last 6)", 6, False),
        ("the front slept for:", "GPU split front waits", 4, False),
        ("the back slept:", "GPU split back waits", 4, False),
        (" ms in ", "GPU split wait breakdown", 18, False),
        ("Runtime pipelines", "Runtime pipeline summary", 4, False),
        ("Bounded pipeline wait", "Bounded pipeline waits", 4, False),
        ("GPURender unlend stats", "GPURender unlend stats", 2, False),
        ("Buffer arena:", "Buffer arena stats", 2, False),
        ("sampled by its own draw", "Self-sampled target copies", 4, False),
    ]:
        if last_block:
            # Extract the last contiguous block of matching lines so the top-ranked callers
            # (printed first in each descending window) are never truncated off the top.
            block = []
            for idx in range(len(log) - 1, -1, -1):
                if pat in log[idx]:
                    block.append(log[idx])
                elif block:
                    break
            block.reverse()
            if block:
                print(f"  -- {label} ({len(block)} entries) --")
                for m in block[:limit]:
                    print(f"    {m}")
        else:
            matches = [l for l in log if pat in l]
            if matches:
                print(f"  -- {label} ({len(matches)} total) --")
                for m in matches[-limit:]:
                    print(f"    {m}")

# 5. perf report (steady-state 35%-95% window by comm+dso and top symbols)
if os.path.exists(perf_data) and os.path.getsize(perf_data) > 0:
    def run_perf(args, limit=30):
        res = subprocess.run(
            ["perf", "report", "--stdio", "--no-children", "-i", perf_data] + args,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return [l for l in res.stdout.splitlines() if l.strip() and not l.startswith("#")][:limit]

    print("\n[Steady-State Perf (35%-95%) by Thread + DSO]")
    for l in run_perf(["--time", "35%-95%", "--percent-limit", "0.5", "--sort", "comm,dso"], 25):
        print(f"  {l}")

    print("\n[Steady-State Perf (35%-95%) Top Symbols]")
    for l in run_perf(["--time", "35%-95%", "--percent-limit", "0.3", "--sort", "comm,symbol"], 35):
        print(f"  {l}")

print(f"\nFull logs saved in: {out_dir}")
PY
