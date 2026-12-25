//! Streaming boundary detector for capturing native Ampere shader programs from guest memory.

use super::instruction::Instruction;

/// Outcome of observing one native Ampere instruction during program capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureResult {
    /// Capture should continue with subsequent instructions.
    Continue,
    /// The end of the shader program has been reached.
    Complete,
    /// A branch, call, or exit setup targeted an out-of-range or misaligned instruction.
    InvalidTarget,
}

/// Incremental state machine that scans native Ampere instructions to find program termination.
#[derive(Debug, Clone, Default)]
pub struct ProgramCaptureState {
    exit_setup: [Instruction; 5],
    last_call_target: u32,
    last_forward_target: u32,
    main_exited: bool,
    computed_branch: bool,
    exit_seen: bool,
    predicated_exit_seen: bool,
    previous_unconditional_backward_branch: bool,
}

impl ProgramCaptureState {
    /// Maximum number of native instructions permitted in a captured shader.
    pub const MAXIMUM_INSTRUCTIONS: u32 = 65536;

    /// Creates a fresh capture state positioned before instruction 0.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Processes the instruction at `index` and reports whether capture should continue or finish.
    pub fn observe(&mut self, instruction: &Instruction, index: u32) -> CaptureResult {
        let opcode = instruction.bits(0, 12);
        let unconditional = instruction.bits(12, 4) == 7;
        let after_unconditional_backward_branch = self.previous_unconditional_backward_branch;
        self.previous_unconditional_backward_branch = false;

        let idx = index as usize;
        if idx < self.exit_setup.len() {
            self.exit_setup[idx] = *instruction;
            if idx + 1 == self.exit_setup.len()
                && self.exit_setup.iter().all(|setup| (setup.words[3] & 0xc000_01ff) == 0)
                && self.exit_setup[0].words[0] == 0x0000_734e
                && self.exit_setup[0].words[1] == 0
                && self.exit_setup[0].words[2] == 0
                && self.exit_setup[1].words[0] == 0x0003_7802
                && self.exit_setup[1].words[2] == 0xf00
                && self.exit_setup[2].words[0] == 0x0000_7210
                && self.exit_setup[2].words[1] == 3
                && self.exit_setup[2].words[2] == 0x07f1_e0ff
                && self.exit_setup[3].words[1] == 0xff
                && ((self.exit_setup[3].words[0] == 0x0101_7210
                    && self.exit_setup[3].words[2] == 0x007f_e4ff)
                    || (self.exit_setup[3].words[0] == 0xff01_7224
                        && self.exit_setup[3].words[2] == 0x000e_0401))
                && instruction.words[0] == 0x0000_7357
                && instruction.words[1] == 0
                && instruction.words[2] == 0
            {
                let target = self.exit_setup[1].words[1];
                if target < (self.exit_setup.len() as u32) * 16
                    || !target.is_multiple_of(16)
                    || target >= Self::MAXIMUM_INSTRUCTIONS * 16
                {
                    return CaptureResult::InvalidTarget;
                }
                self.last_forward_target = self.last_forward_target.max(target / 16);
            }
        }

        if opcode == 0x944 || opcode == 0x947 || opcode == 0x945 {
            // BRA keeps its .DIV/.CONV mode in the offset's two low bits.
            let low = instruction.words[1] & if opcode == 0x947 { !3u32 } else { !0u32 };
            let raw = u64::from(low) | (u64::from(instruction.words[2] & 0x3ffff) << 32);
            let relative = if opcode == 0x945 {
                i64::from(instruction.words[1] as i32)
            } else {
                ((raw << 14) as i64) >> 14
            };
            let target = i64::from(index) * 16 + 16 + relative;
            if target < 0
                || target % 16 != 0
                || target >= i64::from(Self::MAXIMUM_INSTRUCTIONS) * 16
            {
                return CaptureResult::InvalidTarget;
            }
            let diverged_only = opcode == 0x947 && instruction.bits(32, 2) == 2;
            // CALL.REL.NOINC (bit 86) pushes no return address, but its callee still returns
            // with RET.REL.NODEC through the link register set ahead of the call. A predicated one
            // is a loop-exit jump inside the program, as the lowering treats it: counted as a call,
            // its target would hold the main EXIT back and the capture would run on past the
            // shader.
            let noinc_jump = opcode == 0x944
                && (instruction.words[2] & 0x40_0000) != 0
                && instruction.bits(12, 4) != 7;
            let prior_forward_target = self.last_forward_target;
            if opcode == 0x944 && !noinc_jump {
                self.last_call_target = self.last_call_target.max((target / 16) as u32);
            } else if !diverged_only {
                self.last_forward_target = self.last_forward_target.max((target / 16) as u32);
            }
            let unreachable_after_predicated_exit = self.predicated_exit_seen
                && after_unconditional_backward_branch
                && prior_forward_target < index;
            if opcode == 0x947
                && unconditional
                && !diverged_only
                && instruction.bits(87, 4) == 7
                && target == i64::from(index) * 16
                && (self.computed_branch
                    || ((self.exit_seen || unreachable_after_predicated_exit)
                        && index >= self.last_forward_target
                        && index >= self.last_call_target))
            {
                return CaptureResult::Complete;
            }
            if opcode == 0x947
                && unconditional
                && !diverged_only
                && instruction.bits(87, 4) == 7
                && target < i64::from(index) * 16
            {
                self.previous_unconditional_backward_branch = true;
            }
        }

        let any_exit = opcode == 0x94d && instruction.bits(84, 2) == 0;
        let unconditional_exit = any_exit && unconditional && instruction.bits(87, 4) == 7;
        self.exit_seen |= unconditional_exit;
        self.predicated_exit_seen |= any_exit && !unconditional_exit;
        if opcode == 0x949 || opcode == 0x958 {
            self.computed_branch = true;
        }
        if self.computed_branch {
            return CaptureResult::Continue;
        }
        if unconditional_exit && index >= self.last_forward_target {
            if index >= self.last_call_target {
                return CaptureResult::Complete;
            }
            self.main_exited = true;
        }
        if opcode == 0x950
            && unconditional
            && self.main_exited
            && index >= self.last_call_target
            && index >= self.last_forward_target
        {
            return CaptureResult::Complete;
        }
        CaptureResult::Continue
    }

    /// Returns the highest forward branch target instruction index observed so far.
    #[inline]
    pub fn last_forward_target(&self) -> u32 {
        self.last_forward_target
    }

    /// Returns the highest call target instruction index observed so far.
    #[inline]
    pub fn last_call_target(&self) -> u32 {
        self.last_call_target
    }

    /// Returns `true` if a computed branch (`BRX`/`BRXU`) has been observed.
    #[inline]
    pub fn computed_branch(&self) -> bool {
        self.computed_branch
    }
}
