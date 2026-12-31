//! What the threads do, as text for the developer.

use std::fmt::Write;

use nx2_types::VAddr;

use crate::machine::Machine;
use crate::threads::{On, State, Thread, ThreadId, Waitable};

/// How many callers of a thread are listed in [`Machine::describe_threads`].
const CALLERS: usize = 12;
/// How many callers are listed in a break dump.
const BREAK_CALLERS: usize = 24;
/// Maximum break payload bytes dumped from guest memory.
const BREAK_PAYLOAD_BYTES: usize = 256;
/// Stack window (bytes from `sp`) scanned for code pointers on a break.
const BREAK_STACK_SCAN_BYTES: u64 = 512;
/// Maximum stack-scan code pointer hits printed on a break.
const BREAK_STACK_SCAN_HITS: usize = 16;
/// 39-bit Switch user VA mask used to strip ARMv8.3 PAC bits when symbolizing addresses.
const USER_VA_MASK: u64 = (1u64 << 39) - 1;

impl Machine {
    /// Formats `at` as `module+offset` when it falls inside a loaded module, also checking the
    /// PAC-stripped 39-bit user VA when top bits are non-zero.
    pub(crate) fn place_with_pac(&self, at: u64) -> Option<String> {
        if let Some(module) =
            self.process.modules.iter().find(|module| (module.start..module.end).contains(&at))
        {
            return Some(format!("{}+{:#x}", module.name, at - module.start));
        }
        let stripped = at & USER_VA_MASK;
        if stripped != at
            && let Some(module) = self
                .process
                .modules
                .iter()
                .find(|module| (module.start..module.end).contains(&stripped))
        {
            return Some(format!("{}+{:#x} (pac {at:#x})", module.name, stripped - module.start));
        }
        None
    }

    /// Formats a rich diagnostic report for a guest `Break` / fatal exception on thread `id`.
    pub fn describe_break(
        &self,
        core: usize,
        id: ThreadId,
        summary: &str,
        payload: Option<(u64, u64)>,
    ) -> String {
        let mut text = String::with_capacity(2048);
        let thread = self.threads.get(id);
        let ms = thread.ticks / (nx2_types::COUNTER_HZ / 1000);
        let _ = writeln!(text, "=== guest break: {summary} ===");
        let _ = writeln!(
            text,
            "thread t{} (core {core}, ideal {}, priority {}, ran {ms} ms, tls {:#x})",
            thread.number, thread.ideal, thread.priority, thread.storage.0
        );

        let space = &self.process.memory.space;
        if let Some((addr, size)) = payload
            && size == 4
            && addr != 0
            && let Ok(code) = space.read::<u32>(VAddr(addr))
        {
            let module = code & 0x1ff;
            let desc = (code >> 9) & 0x1fff;
            let _ = writeln!(text, "result: {code:#010x} (module {module}, desc {desc})");
        }

        if let Some(ctx) = &thread.context {
            let svc_pc = ctx.pc.wrapping_sub(4);
            let pc_place = self.place_with_pac(ctx.pc).unwrap_or_else(|| format!("{:#x}", ctx.pc));
            let svc_place = self.place_with_pac(svc_pc).unwrap_or_else(|| format!("{svc_pc:#x}"));
            let lr_place =
                self.place_with_pac(ctx.x[30]).unwrap_or_else(|| format!("{:#x}", ctx.x[30]));
            let _ = writeln!(text, "pc   = {pc_place} ({:#018x})  [svc at {svc_place}]", ctx.pc);
            let _ = writeln!(text, "lr   = {lr_place} ({:#018x})", ctx.x[30]);
            let _ = writeln!(
                text,
                "sp   = {:#018x}  fp = {:#018x}  tpidr = {:#018x}  tpidrro = {:#018x}",
                ctx.sp, ctx.x[29], ctx.tpidr_el0, ctx.tpidrro_el0
            );
            let _ = writeln!(
                text,
                "nzcv = {:#010x}  fpcr = {:#010x}  fpsr = {:#010x}",
                ctx.nzcv, ctx.fpcr, ctx.fpsr
            );

            // Full GPR dump (x0..x30).
            let _ = writeln!(text, "registers:");
            for (row_idx, row) in ctx.x.chunks(4).enumerate() {
                let _ = write!(text, " ");
                for (col, &val) in row.iter().enumerate() {
                    let reg = row_idx * 4 + col;
                    let _ = write!(text, " x{reg:02}={val:#018x}");
                }
                let _ = writeln!(text);
            }
            let mut reg_syms = Vec::new();
            for (i, &val) in ctx.x[..29].iter().enumerate() {
                if let Some(sym) = self.place_with_pac(val) {
                    reg_syms.push(format!("x{i}={sym}"));
                }
            }
            if !reg_syms.is_empty() {
                let _ = writeln!(text, "code pointers in regs: {}", reg_syms.join(", "));
            }

            // Code words around `svc_pc` (`[svc_pc - 16 .. svc_pc + 16)`).
            if svc_pc >= 16 && svc_pc.is_multiple_of(4) {
                let mut words = Vec::new();
                for off in (-16i64..=12).step_by(4) {
                    let at = svc_pc.wrapping_add_signed(off);
                    if let Ok(word) = space.read::<u32>(VAddr(at)) {
                        let mark = if off == 0 { ">" } else { " " };
                        words.push(format!("{mark}{at:#x}: {word:08x}"));
                    }
                }
                if !words.is_empty() {
                    let _ = writeln!(text, "code around svc: {}", words.join("  "));
                }
            }

            // Frame-pointer backtrace (up to BREAK_CALLERS frames).
            let _ = writeln!(text, "backtrace (fp chain):");
            let mut frame_places = Vec::with_capacity(BREAK_CALLERS);
            frame_places.push((svc_pc, svc_place));
            if ctx.x[30] != 0 {
                frame_places.push((ctx.x[30], lr_place));
            }
            let mut frame = ctx.x[29];
            while frame_places.len() < BREAK_CALLERS && frame != 0 && frame.is_multiple_of(8) {
                let (Ok(next), Ok(link)) = (
                    space.read::<u64>(VAddr(frame)),
                    space.read::<u64>(VAddr(frame.wrapping_add(8))),
                ) else {
                    break;
                };
                if link != 0 {
                    let sym = self.place_with_pac(link).unwrap_or_else(|| format!("{link:#x}"));
                    frame_places.push((link, sym));
                }
                if next <= frame || next - frame > 0x10_0000 {
                    break;
                }
                frame = next;
            }
            for (idx, (raw, sym)) in frame_places.iter().enumerate() {
                let _ = writeln!(text, "  #{idx:02} {sym} ({raw:#018x})");
            }

            // Stack scan fallback for code pointers (useful with -fomit-frame-pointer or PAC).
            if ctx.sp != 0 && ctx.sp.is_multiple_of(8) {
                let mut hits = Vec::new();
                let mut off = 0u64;
                while off < BREAK_STACK_SCAN_BYTES && hits.len() < BREAK_STACK_SCAN_HITS {
                    let Ok(val) = space.read::<u64>(VAddr(ctx.sp.wrapping_add(off))) else {
                        break;
                    };
                    if let Some(sym) = self.place_with_pac(val) {
                        hits.push(format!("[sp+{off:#x}] {sym}"));
                    }
                    off += 8;
                }
                if !hits.is_empty() {
                    let _ = writeln!(text, "stack code pointers (top {BREAK_STACK_SCAN_BYTES} B):");
                    for hit in hits {
                        let _ = writeln!(text, "  {hit}");
                    }
                }
            }
        }

        // Break payload dump (`x[1]`, `x[2]`).
        if let Some((addr, size)) = payload
            && addr != 0
            && size != 0
        {
            let want = (size as usize).min(BREAK_PAYLOAD_BYTES);
            let mut buf = Vec::with_capacity(want);
            for i in 0..want {
                match space.read::<u8>(VAddr(addr.wrapping_add(i as u64))) {
                    Ok(byte) => buf.push(byte),
                    Err(_) => break,
                }
            }
            let _ = writeln!(
                text,
                "break payload ({addr:#x}, {size:#x} bytes; read {} bytes):",
                buf.len()
            );
            for (chunk_idx, chunk) in buf.chunks(16).enumerate() {
                let _ = write!(text, "  +{:#04x}:", chunk_idx * 16);
                for &b in chunk {
                    let _ = write!(text, " {b:02x}");
                }
                for _ in chunk.len()..16 {
                    let _ = write!(text, "   ");
                }
                let _ = write!(text, "  |");
                for &b in chunk {
                    let ch = if b.is_ascii_graphic() || b == b' ' { b as char } else { '.' };
                    let _ = write!(text, "{ch}");
                }
                let _ = writeln!(text, "|");
            }
            if buf.len() >= 8 {
                let mut payload_syms = Vec::new();
                for (i, chunk) in buf.as_chunks::<8>().0.iter().enumerate() {
                    let val = u64::from_le_bytes(*chunk);
                    if let Some(sym) = self.place_with_pac(val) {
                        payload_syms.push(format!("+{:#x}={sym}", i * 8));
                    }
                }
                if !payload_syms.is_empty() {
                    let _ = writeln!(text, "  payload code pointers: {}", payload_syms.join(", "));
                }
            }
            let nul_end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            if nul_end >= 4
                && buf[..nul_end]
                    .iter()
                    .all(|&b| b.is_ascii_graphic() || matches!(b, b' ' | b'\t' | b'\n' | b'\r'))
            {
                let msg = String::from_utf8_lossy(&buf[..nul_end]);
                let _ = writeln!(text, "  payload text: {:?}", msg.trim_end());
            }
        }

        // Loaded modules table.
        if !self.process.modules.is_empty() {
            let _ = writeln!(text, "modules:");
            for module in &self.process.modules {
                let kib = module.end.saturating_sub(module.start) / 1024;
                let _ = writeln!(
                    text,
                    "  {:12} {:#014x}..{:#014x} ({kib} KiB)",
                    module.name, module.start, module.end
                );
            }
        }

        // Snapshot of all non-exited threads.
        let threads = self.describe_threads();
        if !threads.is_empty() {
            let _ = writeln!(text, "threads:");
            for line in threads.lines() {
                let _ = writeln!(text, "  {line}");
            }
        }
        let _ = write!(text, "=== end guest break ===");
        text
    }

    /// A line for each thread that has not ended, and one with its callers.
    pub fn describe_threads(&self) -> String {
        let mut text = String::new();
        for (_, thread) in self.threads.all.iter().filter(|(_, it)| it.state != State::Exited) {
            let does = match (thread.state, &thread.on) {
                (State::Waiting, Some(on)) => self.describe_wait(on),
                (state, _) => format!("{state:?}"),
            };
            let Thread { number, priority, core, ticks, .. } = thread;
            let ms = ticks / (nx2_types::COUNTER_HZ / 1000);
            let _ =
                writeln!(text, "t{number} priority {priority} core {core}, ran {ms} ms: {does}");
            let _ = writeln!(text, "    {}", self.callers(thread).join(" < "));
        }
        text
    }

    fn describe_wait(&self, on: &On) -> String {
        let number = |id: ThreadId| self.threads.all.get(id).map_or(0, |thread| thread.number);
        match on {
            On::Time => "waits for its time".into(),
            On::Lock { owner, address, .. } => {
                format!("waits for the lock {address:#x} of t{}", number(*owner))
            }
            On::Key { key, address, .. } => {
                format!("waits for the condition variable {key:#x} with the lock {address:#x}")
            }
            On::Address(address) => format!("waits for the address {address:#x}"),
            On::Answer(_) => "waits for a service".into(),
            On::Pause(target) => format!("waits for t{} to pause", number(*target)),
            On::Objects(all) => {
                let name = |object: &Waitable| match object {
                    Waitable::Event(event) => self.events.describe(*event),
                    Waitable::Thread(id) => format!("the end of t{}", number(*id)),
                    Waitable::Process => "the process".into(),
                };
                format!("waits for {}", all.iter().map(name).collect::<Vec<_>>().join(", "))
            }
        }
    }

    /// Where a thread is, and who called it, from the chain of its frames.
    fn callers(&self, thread: &Thread) -> Vec<String> {
        let Some(context) = &thread.context else { return Vec::new() };
        let mut places = vec![context.pc, context.x[30]];
        let mut frame = context.x[29];
        while places.len() < CALLERS && frame != 0 && frame.is_multiple_of(8) {
            let read = |at| self.process.memory.space.read::<u64>(VAddr(at));
            let (Ok(next), Ok(link)) = (read(frame), read(frame.wrapping_add(8))) else { break };
            places.push(link);
            // The stack grows down.
            if next <= frame {
                break;
            }
            frame = next;
        }
        places
            .into_iter()
            .filter(|&place| place != 0)
            .map(|at| self.place_with_pac(at).unwrap_or_else(|| self.process.place(at)))
            .collect()
    }
}
