//! Matrix multiply-accumulate (`HMMA.1688` / `HMMA.16816`): compact software warp helper
//! (matching upstream `emit_spirv_tensor.cpp::DefineSoftwareMatrixFunctions`) and optional native
//! `SPV_KHR_cooperative_matrix` emission when the host advertises `[16, 8, 16]` support.

use super::{FUNCTION, Id, Writer, op};
use crate::Stage;

/// Helper function control: `DontInline` (bit 1 = 2) so multiple HMMA sites share one body.
const DONT_INLINE: u32 = 2;

/// GLSL.std.450 instruction numbers.
const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_FMA: u32 = 50;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;

/// Cooperative matrix `Use` enum values (SPV_KHR_cooperative_matrix).
const USE_MATRIX_A: u32 = 0;
const USE_MATRIX_B: u32 = 1;
const USE_MATRIX_ACC: u32 = 2;

impl Writer<'_> {
    /// Whether this shader can use native `SPV_KHR_cooperative_matrix` for FP16-accumulated HMMA.
    pub(super) fn uses_native_coop_matrix(
        &self,
        coherent_global: bool,
        coherent_image: bool,
    ) -> bool {
        if self.host.cooperative_matrix != Some([16, 8, 16]) {
            return false;
        }
        if self.stage != Stage::Compute
            || self.sizes.workgroup[0] == 0
            || !self.sizes.workgroup[0].is_multiple_of(32)
            || coherent_global
            || coherent_image
        {
            return false;
        }
        let mut has_f16_hmma = false;
        let mut has_f32_hmma = false;
        for block in &self.program.blocks {
            for &v in &block.instructions {
                if let crate::ir::Op::Hmma { f32_acc, .. } = self.program.op(v) {
                    if f32_acc {
                        has_f32_hmma = true;
                    } else {
                        has_f16_hmma = true;
                    }
                }
            }
        }
        has_f16_hmma && !has_f32_hmma
    }

    /// Evaluates one `HMMA` instruction and returns a `uvec2` (for `TO_F16`) or `uvec4` (for `TO_F32`).
    pub(super) fn hmma(&mut self, depth: u8, f32_acc: bool, x: &[Id]) -> Id {
        let int = self.int();
        let uvec4 = self.global(op::TypeVector, &[int, 4]);
        let uvec2 = self.global(op::TypeVector, &[int, 2]);
        let a = self.emit(op::CompositeConstruct, uvec4, &x[0..4]);
        let b = self.emit(op::CompositeConstruct, uvec2, &x[4..6]);
        if !f32_acc && self.native_coop_matrix {
            let c = self.emit(op::CompositeConstruct, uvec2, &x[6..8]);
            return self.emit_native_coop_hmma(depth, a, b, c);
        }
        let c = if f32_acc {
            self.emit(op::CompositeConstruct, uvec4, &x[6..10])
        } else {
            self.emit(op::CompositeConstruct, uvec2, &x[6..8])
        };
        let key = (depth, f32_acc);
        let func = match self.hmma_helpers.get(&key).copied() {
            Some(func) => func,
            None => {
                let func = self.define_software_hmma_helper(depth, f32_acc);
                self.hmma_helpers.insert(key, func);
                func
            }
        };
        let ret_ty = if f32_acc { uvec4 } else { uvec2 };
        self.emit(op::FunctionCall, ret_ty, &[func, a, b, c])
    }

    /// Native `SPV_KHR_cooperative_matrix` 16x8x16 FP16 multiply-accumulate (matches the upstream reference
    /// `EmitCooperativeHmma`).
    fn emit_native_coop_hmma(&mut self, depth: u8, a: Id, b: Id, c: Id) -> Id {
        let int = self.int();
        let f16 = self.global(op::TypeFloat, &[16]);
        let f16x2 = self.global(op::TypeVector, &[f16, 2]);
        let uvec2 = self.global(op::TypeVector, &[int, 2]);
        let scope = self.number(3); // Scope::Subgroup
        let rows = self.number(16);
        let cols = self.number(8);
        let k_dim = self.number(16);
        let use_a = self.number(USE_MATRIX_A);
        let use_b = self.number(USE_MATRIX_B);
        let use_c = self.number(USE_MATRIX_ACC);
        let mat_a_ty = self.global(op::TypeCooperativeMatrixKHR, &[f16, scope, rows, k_dim, use_a]);
        let mat_b_ty = self.global(op::TypeCooperativeMatrixKHR, &[f16, scope, k_dim, cols, use_b]);
        let mat_c_ty = self.global(op::TypeCooperativeMatrixKHR, &[f16, scope, rows, cols, use_c]);

        let insert_word =
            |writer: &mut Self, mat_ty: Id, mut mat: Id, vec: Id, word: u32, slot: u32| {
                let bits = writer.on_ints(op::CompositeExtract, &[vec, word]);
                let halves = writer.emit(op::Bitcast, f16x2, &[bits]);
                for half in 0..2 {
                    let elem = writer.emit(op::CompositeExtract, f16, &[halves, half]);
                    mat = writer.emit(op::CompositeInsert, mat_ty, &[elem, mat, slot * 2 + half]);
                }
                mat
            };
        let insert_zero = |writer: &mut Self, mat_ty: Id, mut mat: Id, slot: u32| {
            let zero_u32 = writer.number(0);
            let zero_h2 = writer.emit(op::Bitcast, f16x2, &[zero_u32]);
            for half in 0..2 {
                let elem = writer.emit(op::CompositeExtract, f16, &[zero_h2, half]);
                mat = writer.emit(op::CompositeInsert, mat_ty, &[elem, mat, slot * 2 + half]);
            }
            mat
        };

        let a_words = [0_u32, 2, 1, 3];
        let mut mat_a = self.global(op::Undef, &[mat_a_ty]);
        for (slot, &word) in a_words.iter().enumerate() {
            if depth == 8 && word >= 2 {
                mat_a = insert_zero(self, mat_a_ty, mat_a, slot as u32);
            } else {
                mat_a = insert_word(self, mat_a_ty, mat_a, a, word, slot as u32);
            }
        }
        let mut mat_b = self.global(op::Undef, &[mat_b_ty]);
        let mut mat_c = self.global(op::Undef, &[mat_c_ty]);
        for slot in 0..2_u32 {
            if depth == 8 && slot >= 1 {
                mat_b = insert_zero(self, mat_b_ty, mat_b, slot);
            } else {
                mat_b = insert_word(self, mat_b_ty, mat_b, b, slot, slot);
            }
            mat_c = insert_word(self, mat_c_ty, mat_c, c, slot, slot);
        }
        let mat_d = self.emit(op::CooperativeMatrixMulAddKHR, mat_c_ty, &[mat_a, mat_b, mat_c]);
        let mut out = [0_u32; 2];
        for word in 0..2_u32 {
            let lo = self.emit(op::CompositeExtract, f16, &[mat_d, word * 2]);
            let hi = self.emit(op::CompositeExtract, f16, &[mat_d, word * 2 + 1]);
            let pair = self.emit(op::CompositeConstruct, f16x2, &[lo, hi]);
            out[word as usize] = self.on_ints(op::Bitcast, &[pair]);
        }
        self.emit(op::CompositeConstruct, uvec2, &out)
    }

    /// Emits a reusable `DontInline` SPIR-V helper function for software `HMMA.1688` / `HMMA.16816`.
    /// Uses `GLSL.std.450` `UnpackHalf2x16`/`PackHalf2x16` and `OpGroupNonUniformShuffle`.
    fn define_software_hmma_helper(&mut self, depth: u8, f32_acc: bool) -> Id {
        let int = self.int();
        let float = self.float();
        let fvec2 = self.global(op::TypeVector, &[float, 2]);
        let uvec2 = self.global(op::TypeVector, &[int, 2]);
        let uvec4 = self.global(op::TypeVector, &[int, 4]);
        let ret_ty = if f32_acc { uvec4 } else { uvec2 };
        let c_ty = ret_ty;
        let fn_ty = self.global(op::TypeFunction, &[ret_ty, uvec4, uvec2, c_ty]);
        let func = self.id();

        // Save main's code buffer and emit the helper into `self.helpers`.
        let saved_code = std::mem::take(&mut self.code);
        let saved_label = self.label;

        self.plain(op::Function, &[ret_ty, func, DONT_INLINE, fn_ty]);
        let param_a = self.emit(op::FunctionParameter, uvec4, &[]);
        let param_b = self.emit(op::FunctionParameter, uvec2, &[]);
        let param_c = self.emit(op::FunctionParameter, c_ty, &[]);
        let entry = self.id();
        self.start(entry);

        // Local variables must come first in the entry block.
        let int_ptr = self.pointer(FUNCTION, int);
        let float_ptr = self.pointer(FUNCTION, float);
        let counter = self.emit(op::Variable, int_ptr, &[FUNCTION]);
        let acc = [(); 4].map(|()| self.emit(op::Variable, float_ptr, &[FUNCTION]));

        let a_in = [0_u32, 1, 2, 3].map(|i| self.on_ints(op::CompositeExtract, &[param_a, i]));
        let b_in = [0_u32, 1].map(|i| self.on_ints(op::CompositeExtract, &[param_b, i]));

        if f32_acc {
            for (i, &var) in acc.iter().enumerate() {
                let bits = self.on_ints(op::CompositeExtract, &[param_c, i as u32]);
                let val = self.emit(op::Bitcast, float, &[bits]);
                self.plain(op::Store, &[var, val]);
            }
        } else {
            for row in 0..2_u32 {
                let bits = self.on_ints(op::CompositeExtract, &[param_c, row]);
                let pair = self.library(fvec2, GLSL_UNPACK_HALF_2X16, &[bits]);
                for col in 0..2_u32 {
                    let val = self.emit(op::CompositeExtract, float, &[pair, col]);
                    self.plain(op::Store, &[acc[(row * 2 + col) as usize], val]);
                }
            }
        }

        let zero = self.number(0);
        let one = self.number(1);
        let two = self.number(2);
        let three = self.number(3);
        let subgroup = three;
        self.plain(op::Store, &[counter, zero]);

        let lane = self.input(41, None);
        let mask_warp = self.number(!31_u32);
        let warp_base = self.on_ints(op::BitwiseAnd, &[lane, mask_warp]);
        let mask_row = self.number(28);
        let row_base = self.on_ints(op::BitwiseAnd, &[lane, mask_row]);
        let col_idx = self.on_ints(op::BitwiseAnd, &[lane, three]);
        let col_base = self.on_ints(op::ShiftLeftLogical, &[col_idx, three]);
        let a_base = self.on_ints(op::IAdd, &[warp_base, row_base]);
        let b_base = self.on_ints(op::IAdd, &[warp_base, col_base]);

        // Emit one K=8 multiply-accumulate group (4 pairs of FP16 halves = 8 K elements).
        let emit_group = |writer: &mut Self, upper: Option<Id>| {
            let pick = |w: &mut Self, lo: Id, hi: Id| match upper {
                Some(cond) => w.on_ints(op::Select, &[cond, hi, lo]),
                None => lo,
            };
            let b_word = pick(writer, b_in[0], b_in[1]);
            for component in 0..4_u32 {
                let mut bs = [0_u32; 2];
                for col in 0..2_u32 {
                    let off = writer.number(component + col * 4);
                    let src_lane = writer.on_ints(op::IAdd, &[b_base, off]);
                    let raw =
                        writer.on_ints(op::GroupNonUniformShuffle, &[subgroup, b_word, src_lane]);
                    bs[col as usize] = writer.library(fvec2, GLSL_UNPACK_HALF_2X16, &[raw]);
                }
                let comp_off = writer.number(component);
                let a_lane = writer.on_ints(op::IAdd, &[a_base, comp_off]);
                for row in 0..2_u32 {
                    let a_word = pick(writer, a_in[row as usize], a_in[(row + 2) as usize]);
                    let raw =
                        writer.on_ints(op::GroupNonUniformShuffle, &[subgroup, a_word, a_lane]);
                    let as_pair = writer.library(fvec2, GLSL_UNPACK_HALF_2X16, &[raw]);
                    for col in 0..2_u32 {
                        let acc_var = acc[(row * 2 + col) as usize];
                        let mut val = writer.emit(op::Load, float, &[acc_var]);
                        for half in 0..2_u32 {
                            let av = writer.emit(op::CompositeExtract, float, &[as_pair, half]);
                            let bv =
                                writer.emit(op::CompositeExtract, float, &[bs[col as usize], half]);
                            let next = writer.library(float, GLSL_FMA, &[av, bv, val]);
                            writer.exact(next);
                            val = next;
                        }
                        writer.plain(op::Store, &[acc_var, val]);
                    }
                }
            }
            // HMMA.F16 rounds each accumulator to binary16 after each K=8 group.
            if !f32_acc {
                for &acc_var in &acc {
                    let val = writer.emit(op::Load, float, &[acc_var]);
                    let rounded = writer.round_f32_to_f16_as_f32(val);
                    writer.plain(op::Store, &[acc_var, rounded]);
                }
            }
        };

        if depth == 8 {
            emit_group(self, None);
        } else {
            let [header, body, next, end] = [(); 4].map(|()| self.id());
            self.branch(header);
            self.start(header);
            let group = self.emit(op::Load, int, &[counter]);
            let more = self.on_truths(op::ULessThan, &[group, two]);
            self.plain(op::LoopMerge, &[end, next, 2]); // DontUnroll
            self.plain(op::BranchConditional, &[more, body, end]);
            self.start(body);
            let upper = self.on_truths(op::IEqual, &[group, one]);
            emit_group(self, Some(upper));
            self.branch(next);
            self.start(next);
            let inc = self.on_ints(op::IAdd, &[group, one]);
            self.plain(op::Store, &[counter, inc]);
            self.branch(header);
            self.start(end);
        }

        let result = if f32_acc {
            let words = acc.map(|var| {
                let v = self.emit(op::Load, float, &[var]);
                self.on_ints(op::Bitcast, &[v])
            });
            self.emit(op::CompositeConstruct, uvec4, &words)
        } else {
            let mut packed = [0_u32; 2];
            for row in 0..2 {
                let lo = self.emit(op::Load, float, &[acc[row * 2]]);
                let hi = self.emit(op::Load, float, &[acc[row * 2 + 1]]);
                let pair = self.emit(op::CompositeConstruct, fvec2, &[lo, hi]);
                packed[row] = self.library(int, GLSL_PACK_HALF_2X16, &[pair]);
            }
            self.emit(op::CompositeConstruct, uvec2, &packed)
        };
        self.plain(op::ReturnValue, &[result]);
        self.plain(op::FunctionEnd, &[]);

        let helper_code = std::mem::replace(&mut self.code, saved_code);
        self.label = saved_label;
        self.helpers.extend_from_slice(&helper_code);
        func
    }

    /// Rounds an F32 value to IEEE binary16 (ties-to-even) represented as F32, without relying on
    /// `unpack(pack(x))` which drivers can fold away (matches upstream `emit_spirv_tensor.cpp:1066`).
    fn round_f32_to_f16_as_f32(&mut self, value: Id) -> Id {
        let float = self.float();
        let bits = self.on_ints(op::Bitcast, &[value]);
        let abs_mask = self.number(0x7fff_ffff);
        let sign_mask = self.number(0x8000_0000);
        let magnitude = self.on_ints(op::BitwiseAnd, &[bits, abs_mask]);
        let thirteen = self.number(13);
        let one = self.number(1);
        let tie = self.on_ints(op::ShiftRightLogical, &[magnitude, thirteen]);
        let tie = self.on_ints(op::BitwiseAnd, &[tie, one]);
        let round_bias = self.number(0xfff);
        let sum = self.on_ints(op::IAdd, &[magnitude, round_bias]);
        let sum = self.on_ints(op::IAdd, &[sum, tie]);
        let trunc_mask = self.number(!0x1fff_u32);
        let rounded = self.on_ints(op::BitwiseAnd, &[sum, trunc_mask]);
        let ovf_limit = self.number(0x4780_0000);
        let inf_bits = self.number(0x7f80_0000);
        let is_ovf = self.on_truths(op::UGreaterThanEqual, &[rounded, ovf_limit]);
        let normal = self.on_ints(op::Select, &[is_ovf, inf_bits, rounded]);

        let mag_f = self.emit(op::Bitcast, float, &[magnitude]);
        let scale_up = self.float_constant(16_777_216.0);
        let scale_down = self.float_constant(f32::from_bits(0x3380_0000)); // 2^-24
        let scaled = self.emit(op::FMul, float, &[mag_f, scale_up]);
        let whole = self.library(float, GLSL_ROUND_EVEN, &[scaled]);
        let sub_f = self.emit(op::FMul, float, &[whole, scale_down]);
        let subnormal = self.on_ints(op::Bitcast, &[sub_f]);

        let min_normal = self.number(0x3880_0000);
        let is_normal = self.on_truths(op::UGreaterThanEqual, &[magnitude, min_normal]);
        let finite = self.on_ints(op::Select, &[is_normal, normal, subnormal]);

        let is_inf_or_nan = self.on_truths(op::UGreaterThanEqual, &[magnitude, inf_bits]);
        let result = self.on_ints(op::Select, &[is_inf_or_nan, magnitude, finite]);
        let sign = self.on_ints(op::BitwiseAnd, &[bits, sign_mask]);
        let signed = self.on_ints(op::BitwiseOr, &[result, sign]);
        self.emit(op::Bitcast, float, &[signed])
    }
}
