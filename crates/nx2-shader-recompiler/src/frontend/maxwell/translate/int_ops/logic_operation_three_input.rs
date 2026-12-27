//! Maxwell `LOP3` (three-input bitwise LUT logic operation) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/logic_operation_three_input.cpp`,
//! including all 256 LUT3 truth-table cases.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{IREmitter, Pred, Reg, U32};
use crate::frontend::maxwell::translate::common_funcs::predicate_operation;
use crate::frontend::maxwell::translate::{PredicateOp, TranslatorVisitor, bit, bits};

macro_rules! lut {
    ($ir:ident, (not $x:tt)) => {{
        let x = lut!($ir, $x);
        $ir.bitwise_not(x)
    }};
    ($ir:ident, (and $x:tt $y:tt)) => {{
        let x = lut!($ir, $x);
        let y = lut!($ir, $y);
        $ir.bitwise_and(x, y)
    }};
    ($ir:ident, (or $x:tt $y:tt)) => {{
        let x = lut!($ir, $x);
        let y = lut!($ir, $y);
        $ir.bitwise_or(x, y)
    }};
    ($ir:ident, (xor $x:tt $y:tt)) => {{
        let x = lut!($ir, $x);
        let y = lut!($ir, $y);
        $ir.bitwise_xor(x, y)
    }};
    ($ir:ident, $e:ident) => {
        $e
    };
}

/// Emulates GPU `LOP3.LUT` (three-input logic operation with 8-bit truth table).
fn apply_lut(ir: &mut IREmitter<'_>, a: U32, b: U32, c: U32, ttbl: u64) -> U32 {
    match ttbl {
        0 => ir.imm32(0),
        1 => lut!(ir, (not (or a (or b c)))),
        2 => lut!(ir, (and c (not (or a b)))),
        3 => lut!(ir, (not (or a b))),
        4 => lut!(ir, (and b (not (or a c)))),
        5 => lut!(ir, (not (or a c))),
        6 => lut!(ir, (and (not a) (xor b c))),
        7 => lut!(ir, (not (or a (and b c)))),
        8 => lut!(ir, (and (and b c) (not a))),
        9 => lut!(ir, (not (or a (xor b c)))),
        10 => lut!(ir, (and c (not a))),
        11 => lut!(ir, (and (not a) (or c (not b)))),
        12 => lut!(ir, (and b (not a))),
        13 => lut!(ir, (and (not a) (or b (not c)))),
        14 => lut!(ir, (and (not a) (or b c))),
        15 => lut!(ir, (not a)),
        16 => lut!(ir, (and a (not (or b c)))),
        17 => lut!(ir, (not (or b c))),
        18 => lut!(ir, (and (not b) (xor a c))),
        19 => lut!(ir, (not (or b (and a c)))),
        20 => lut!(ir, (and (not c) (xor a b))),
        21 => lut!(ir, (not (or c (and a b)))),
        22 => lut!(ir, (xor (or a b) (or c (and a b)))),
        23 => lut!(ir, (xor (and (xor a b) (xor a c)) (not a))),
        24 => lut!(ir, (and (xor a b) (xor a c))),
        25 => lut!(ir, (not (or (and a b) (xor b c)))),
        26 => lut!(ir, (and (or c (not b)) (xor a c))),
        27 => lut!(ir, (xor (or a (not c)) (or b c))),
        28 => lut!(ir, (and (or b (not c)) (xor a b))),
        29 => lut!(ir, (xor (or a (not b)) (or b c))),
        30 => lut!(ir, (xor a (or b c))),
        31 => lut!(ir, (not (and a (or b c)))),
        32 => lut!(ir, (and (and a c) (not b))),
        33 => lut!(ir, (not (or b (xor a c)))),
        34 => lut!(ir, (and c (not b))),
        35 => lut!(ir, (and (not b) (or c (not a)))),
        36 => lut!(ir, (and (xor a b) (xor b c))),
        37 => lut!(ir, (not (or (and a b) (xor a c)))),
        38 => lut!(ir, (and (or c (not a)) (xor b c))),
        39 => lut!(ir, (xor (or a c) (or b (not c)))),
        40 => lut!(ir, (and c (xor a b))),
        41 => lut!(ir, (xor (or a b) (or (and a b) (not c)))),
        42 => lut!(ir, (and c (not (and a b)))),
        43 => lut!(ir, (xor (or a (not c)) (or b (xor a c)))),
        44 => lut!(ir, (and (or b c) (xor a b))),
        45 => lut!(ir, (xor a (or b (not c)))),
        46 => lut!(ir, (xor (and a b) (or b c))),
        47 => lut!(ir, (or (and c (not b)) (not a))),
        48 => lut!(ir, (and a (not b))),
        49 => lut!(ir, (and (not b) (or a (not c)))),
        50 => lut!(ir, (and (not b) (or a c))),
        51 => lut!(ir, (not b)),
        52 => lut!(ir, (and (or a (not c)) (xor a b))),
        53 => lut!(ir, (xor (or a c) (or b (not a)))),
        54 => lut!(ir, (xor b (or a c))),
        55 => lut!(ir, (not (and b (or a c)))),
        56 => lut!(ir, (and (or a c) (xor a b))),
        57 => lut!(ir, (xor b (or a (not c)))),
        58 => lut!(ir, (xor (and a b) (or a c))),
        59 => lut!(ir, (or (and c (not a)) (not b))),
        60 => lut!(ir, (xor a b)),
        61 => lut!(ir, (or (not (or a c)) (xor a b))),
        62 => lut!(ir, (or (and c (not a)) (xor a b))),
        63 => lut!(ir, (not (and a b))),
        64 => lut!(ir, (and (and a b) (not c))),
        65 => lut!(ir, (not (or c (xor a b)))),
        66 => lut!(ir, (and (xor a c) (xor b c))),
        67 => lut!(ir, (not (or (and a c) (xor a b)))),
        68 => lut!(ir, (and b (not c))),
        69 => lut!(ir, (and (not c) (or b (not a)))),
        70 => lut!(ir, (and (or b (not a)) (xor b c))),
        71 => lut!(ir, (xor (or a b) (or c (not b)))),
        72 => lut!(ir, (and b (xor a c))),
        73 => lut!(ir, (xor (or a c) (or (and a c) (not b)))),
        74 => lut!(ir, (and (or b c) (xor a c))),
        75 => lut!(ir, (xor a (or c (not b)))),
        76 => lut!(ir, (and b (not (and a c)))),
        77 => lut!(ir, (xor (or a (not b)) (or c (xor a b)))),
        78 => lut!(ir, (xor (and a c) (or b c))),
        79 => lut!(ir, (or (and b (not c)) (not a))),
        80 => lut!(ir, (and a (not c))),
        81 => lut!(ir, (and (not c) (or a (not b)))),
        82 => lut!(ir, (and (or a (not b)) (xor a c))),
        83 => lut!(ir, (xor (or a b) (or c (not a)))),
        84 => lut!(ir, (and (not c) (or a b))),
        85 => lut!(ir, (not c)),
        86 => lut!(ir, (xor c (or a b))),
        87 => lut!(ir, (not (and c (or a b)))),
        88 => lut!(ir, (and (or a b) (xor a c))),
        89 => lut!(ir, (xor c (or a (not b)))),
        90 => lut!(ir, (xor a c)),
        91 => lut!(ir, (or (not (or a b)) (xor a c))),
        92 => lut!(ir, (xor (and a c) (or a b))),
        93 => lut!(ir, (or (and b (not a)) (not c))),
        94 => lut!(ir, (or (and b (not a)) (xor a c))),
        95 => lut!(ir, (not (and a c))),
        96 => lut!(ir, (and a (xor b c))),
        97 => lut!(ir, (xor (or b c) (or (and b c) (not a)))),
        98 => lut!(ir, (and (or a c) (xor b c))),
        99 => lut!(ir, (xor b (or c (not a)))),
        100 => lut!(ir, (and (or a b) (xor b c))),
        101 => lut!(ir, (xor c (or b (not a)))),
        102 => lut!(ir, (xor b c)),
        103 => lut!(ir, (or (not (or a b)) (xor b c))),
        104 => lut!(ir, (and (or a b) (xor c (and a b)))),
        105 => lut!(ir, (xor (not a) (xor b c))),
        106 => lut!(ir, (xor c (and a b))),
        107 => lut!(ir, (xor (and c (or a b)) (xor a (not b)))),
        108 => lut!(ir, (xor b (and a c))),
        109 => lut!(ir, (xor (and b (or a c)) (xor a (not c)))),
        110 => lut!(ir, (or (and b (not a)) (xor b c))),
        111 => lut!(ir, (or (not a) (xor b c))),
        112 => lut!(ir, (and a (not (and b c)))),
        113 => lut!(ir, (xor (or b (not a)) (or c (xor a b)))),
        114 => lut!(ir, (xor (and b c) (or a c))),
        115 => lut!(ir, (or (and a (not c)) (not b))),
        116 => lut!(ir, (xor (and b c) (or a b))),
        117 => lut!(ir, (or (and a (not b)) (not c))),
        118 => lut!(ir, (or (and a (not b)) (xor b c))),
        119 => lut!(ir, (not (and b c))),
        120 => lut!(ir, (xor a (and b c))),
        121 => lut!(ir, (xor (and a (or b c)) (xor b (not c)))),
        122 => lut!(ir, (or (and a (not b)) (xor a c))),
        123 => lut!(ir, (or (not b) (xor a c))),
        124 => lut!(ir, (or (and a (not c)) (xor a b))),
        125 => lut!(ir, (or (not c) (xor a b))),
        126 => lut!(ir, (or (xor a b) (xor a c))),
        127 => lut!(ir, (not (and a (and b c)))),
        128 => lut!(ir, (and a (and b c))),
        129 => lut!(ir, (not (or (xor a b) (xor a c)))),
        130 => lut!(ir, (and c (xor a (not b)))),
        131 => lut!(ir, (and (or c (not a)) (xor a (not b)))),
        132 => lut!(ir, (and b (xor a (not c)))),
        133 => lut!(ir, (and (or b (not a)) (xor a (not c)))),
        134 => lut!(ir, (and (or b c) (xor a (xor b c)))),
        135 => lut!(ir, (xor (and b c) (not a))),
        136 => lut!(ir, (and b c)),
        137 => lut!(ir, (and (or b (not a)) (xor b (not c)))),
        138 => lut!(ir, (and c (or b (not a)))),
        139 => lut!(ir, (or (and b c) (not (or a b)))),
        140 => lut!(ir, (and b (or c (not a)))),
        141 => lut!(ir, (or (and b c) (not (or a c)))),
        142 => lut!(ir, (xor a (or (xor a b) (xor a c)))),
        143 => lut!(ir, (or (and b c) (not a))),
        144 => lut!(ir, (and a (xor b (not c)))),
        145 => lut!(ir, (and (or a (not b)) (xor b (not c)))),
        146 => lut!(ir, (and (or a c) (xor a (xor b c)))),
        147 => lut!(ir, (xor (and a c) (not b))),
        148 => lut!(ir, (and (or a b) (xor a (xor b c)))),
        149 => lut!(ir, (xor (and a b) (not c))),
        150 => lut!(ir, (xor a (xor b c))),
        151 => lut!(ir, (or (not (or a b)) (xor a (xor b c)))),
        152 => lut!(ir, (and (or a b) (xor b (not c)))),
        153 => lut!(ir, (xor b (not c))),
        154 => lut!(ir, (xor c (and a (not b)))),
        155 => lut!(ir, (not (and (or a b) (xor b c)))),
        156 => lut!(ir, (xor b (and a (not c)))),
        157 => lut!(ir, (not (and (or a c) (xor b c)))),
        158 => lut!(ir, (or (and b c) (xor a (or b c)))),
        159 => lut!(ir, (not (and a (xor b c)))),
        160 => lut!(ir, (and a c)),
        161 => lut!(ir, (and (or a (not b)) (xor a (not c)))),
        162 => lut!(ir, (and c (or a (not b)))),
        163 => lut!(ir, (or (and a c) (not (or a b)))),
        164 => lut!(ir, (and (or a b) (xor a (not c)))),
        165 => lut!(ir, (xor a (not c))),
        166 => lut!(ir, (xor c (and b (not a)))),
        167 => lut!(ir, (not (and (or a b) (xor a c)))),
        168 => lut!(ir, (and c (or a b))),
        169 => lut!(ir, (xor (not c) (or a b))),
        170 => c,
        171 => lut!(ir, (or c (not (or a b)))),
        172 => lut!(ir, (and (or a b) (or c (not a)))),
        173 => lut!(ir, (or (and b c) (xor a (not c)))),
        174 => lut!(ir, (or c (and b (not a)))),
        175 => lut!(ir, (or c (not a))),
        176 => lut!(ir, (and a (or c (not b)))),
        177 => lut!(ir, (or (and a c) (not (or b c)))),
        178 => lut!(ir, (xor b (or (xor a b) (xor a c)))),
        179 => lut!(ir, (or (and a c) (not b))),
        180 => lut!(ir, (xor a (and b (not c)))),
        181 => lut!(ir, (not (and (or b c) (xor a c)))),
        182 => lut!(ir, (or (and a c) (xor b (or a c)))),
        183 => lut!(ir, (not (and b (xor a c)))),
        184 => lut!(ir, (and (or a b) (or c (not b)))),
        185 => lut!(ir, (or (and a c) (xor b (not c)))),
        186 => lut!(ir, (or c (and a (not b)))),
        187 => lut!(ir, (or c (not b))),
        188 => lut!(ir, (or (and a c) (xor a b))),
        189 => lut!(ir, (or (xor a b) (xor a (not c)))),
        190 => lut!(ir, (or c (xor a b))),
        191 => lut!(ir, (or c (not (and a b)))),
        192 => lut!(ir, (and a b)),
        193 => lut!(ir, (and (or a (not c)) (xor a (not b)))),
        194 => lut!(ir, (and (or a c) (xor a (not b)))),
        195 => lut!(ir, (xor a (not b))),
        196 => lut!(ir, (and b (or a (not c)))),
        197 => lut!(ir, (or (and a b) (not (or a c)))),
        198 => lut!(ir, (xor b (and c (not a)))),
        199 => lut!(ir, (not (and (or a c) (xor a b)))),
        200 => lut!(ir, (and b (or a c))),
        201 => lut!(ir, (xor (not b) (or a c))),
        202 => lut!(ir, (and (or a c) (or b (not a)))),
        203 => lut!(ir, (or (and b c) (xor a (not b)))),
        204 => b,
        205 => lut!(ir, (or b (not (or a c)))),
        206 => lut!(ir, (or b (and c (not a)))),
        207 => lut!(ir, (or b (not a))),
        208 => lut!(ir, (and a (or b (not c)))),
        209 => lut!(ir, (or (and a b) (not (or b c)))),
        210 => lut!(ir, (xor a (and c (not b)))),
        211 => lut!(ir, (not (and (or b c) (xor a b)))),
        212 => lut!(ir, (xor c (or (xor a b) (xor a c)))),
        213 => lut!(ir, (or (and a b) (not c))),
        214 => lut!(ir, (or (and a b) (xor c (or a b)))),
        215 => lut!(ir, (not (and c (xor a b)))),
        216 => lut!(ir, (and (or a c) (or b (not c)))),
        217 => lut!(ir, (or (and a b) (xor b (not c)))),
        218 => lut!(ir, (or (and a b) (xor a c))),
        219 => lut!(ir, (or (xor a c) (xor a (not b)))),
        220 => lut!(ir, (or b (and a (not c)))),
        221 => lut!(ir, (or b (not c))),
        222 => lut!(ir, (or b (xor a c))),
        223 => lut!(ir, (or b (not (and a c)))),
        224 => lut!(ir, (and a (or b c))),
        225 => lut!(ir, (xor (not a) (or b c))),
        226 => lut!(ir, (and (or a (not b)) (or b c))),
        227 => lut!(ir, (or (and a c) (xor a (not b)))),
        228 => lut!(ir, (and (or a (not c)) (or b c))),
        229 => lut!(ir, (or (and a b) (xor a (not c)))),
        230 => lut!(ir, (or (and a b) (xor b c))),
        231 => lut!(ir, (or (xor a (not b)) (xor b c))),
        232 => lut!(ir, (and (or a b) (or c (and a b)))),
        233 => lut!(ir, (or (and a b) (xor (not c) (or a b)))),
        234 => lut!(ir, (or c (and a b))),
        235 => lut!(ir, (or c (xor a (not b)))),
        236 => lut!(ir, (or b (and a c))),
        237 => lut!(ir, (or b (xor a (not c)))),
        238 => lut!(ir, (or b c)),
        239 => lut!(ir, (or (not a) (or b c))),
        240 => a,
        241 => lut!(ir, (or a (not (or b c)))),
        242 => lut!(ir, (or a (and c (not b)))),
        243 => lut!(ir, (or a (not b))),
        244 => lut!(ir, (or a (and b (not c)))),
        245 => lut!(ir, (or a (not c))),
        246 => lut!(ir, (or a (xor b c))),
        247 => lut!(ir, (or a (not (and b c)))),
        248 => lut!(ir, (or a (and b c))),
        249 => lut!(ir, (or a (xor b (not c)))),
        250 => lut!(ir, (or a c)),
        251 => lut!(ir, (or (not b) (or a c))),
        252 => lut!(ir, (or a b)),
        253 => lut!(ir, (or (not c) (or a b))),
        254 => lut!(ir, (or a (or b c))),
        255 => ir.imm32(0xFFFF_FFFF),
        _ => throw_not_implemented("LOP3 with out of range ttbl"),
    }
}

fn lop3<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    op_b: U32,
    op_c: U32,
    lut_val: u64,
) -> U32 {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let cc = bit(insn, 47);

    if cc {
        throw_not_implemented("LOP3 CC");
    }

    let op_a = v.x(src_reg);
    let result = apply_lut(&mut v.ir, op_a, op_b, op_c, lut_val);
    v.set_x(dest_reg, result);
    result
}

#[inline]
const fn get_lut48(insn: u64) -> u64 {
    bits(insn, 48, 8)
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn LOP3_reg(&mut self, insn: u64) {
        let lut_val = bits(insn, 28, 8);
        let pred_op = PredicateOp::from_u64(bits(insn, 36, 2));
        let x = bit(insn, 38);
        let pred = Pred::from_u32(bits(insn, 48, 3) as u32);

        if x {
            throw_not_implemented("LOP3 X");
        }
        let op_b = self.get_reg20(insn);
        let op_c = self.get_reg39(insn);
        let result = lop3(self, insn, op_b, op_c, lut_val);
        let pred_result = predicate_operation(&mut self.ir, result, pred_op);
        self.ir.set_pred(pred, pred_result);
    }

    pub fn LOP3_cbuf(&mut self, insn: u64) {
        let op_b = self.get_cbuf(insn);
        let op_c = self.get_reg39(insn);
        lop3(self, insn, op_b, op_c, get_lut48(insn));
    }

    pub fn LOP3_imm(&mut self, insn: u64) {
        let op_b = self.get_imm20(insn);
        let op_c = self.get_reg39(insn);
        lop3(self, insn, op_b, op_c, get_lut48(insn));
    }
}
