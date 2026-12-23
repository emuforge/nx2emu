//! Makes `nak.txt`: random instructions, encoded by NAK's own `sm70_encode.rs`, with the text that ours should have.
//! `nak.sh` builds it against a checkout of Mesa. It is not part of the crate.
#![allow(dead_code, unused)]
mod api;
mod builder;
mod const_tracker;
mod ir;
mod legalize;
mod liveness;
mod reg_tracker;
mod sm20;
mod sm30_instr_latencies;
mod sm32;
mod sm50;
mod sm70;
mod sm70_encode;
mod sm75_instr_latencies;
mod sm80_instr_latencies;
mod sph;
mod ssa_value;

use compiler::cfg::CFGBuilder;
use ir::*;
use rustc_hash::FxBuildHasher;

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn flag(&mut self) -> bool {
        self.next() >> 7 & 1 != 0
    }
    fn pick<T: Clone>(&mut self, of: &[T]) -> T {
        of[self.below(of.len() as u64) as usize].clone()
    }
}

/// The name of a flag, or nothing.
fn on(flag: bool, name: &str) -> String {
    if flag { format!(".{name}") } else { String::new() }
}
fn hex(value: i64) -> String {
    format!("{}{:#x}", if value < 0 { "-" } else { "" }, value.unsigned_abs())
}
fn key(name: &str, value: u64) -> String {
    if value == 0 { String::new() } else { format!(", {name}={value:#x}") }
}

#[derive(Clone, Copy, PartialEq)]
enum Mods {
    None,
    Neg,
    Float,
    Not,
    Pair,
    Half,
}
const NONE: Mods = Mods::None;
const NEG: Mods = Mods::Neg;
const FLOAT: Mods = Mods::Float;
const PAIR: Mods = Mods::Pair;

#[derive(Clone, Copy, PartialEq)]
enum Is {
    Reg,
    Ureg,
    Imm,
    Constant,
}
const WIDE: [Is; 4] = [Is::Reg, Is::Ureg, Is::Imm, Is::Constant];
const UNIFORM: [Is; 2] = [Is::Ureg, Is::Imm];

struct Gen {
    r: Random,
    lines: Vec<String>,
}

type T<V> = (V, String);

impl Gen {
    fn reg(&mut self, comps: u8) -> T<RegRef> {
        let n = self.r.below(255) as u32;
        (RegRef::new(RegFile::GPR, n, comps), format!("R{n}"))
    }
    fn ureg(&mut self, comps: u8) -> T<RegRef> {
        let n = self.r.below(63) as u32;
        (RegRef::new(RegFile::UGPR, n, comps), format!("UR{n}"))
    }
    fn dst(&mut self) -> T<Dst> {
        if self.r.below(8) == 0 {
            return (Dst::None, "RZ".into());
        }
        let (r, t) = self.reg(1);
        (r.into(), t)
    }
    fn udst(&mut self) -> T<Dst> {
        let (r, t) = self.ureg(1);
        (r.into(), t)
    }
    fn pdst(&mut self) -> T<Dst> {
        self.pdst_in(RegFile::Pred, "P")
    }
    fn updst(&mut self) -> T<Dst> {
        self.pdst_in(RegFile::UPred, "UP")
    }
    fn pdst_in(&mut self, file: RegFile, prefix: &str) -> T<Dst> {
        match self.r.below(8) as u32 {
            7 => (Dst::None, format!("{prefix}T")),
            n => (RegRef::new(file, n, 1).into(), format!("{prefix}{n}")),
        }
    }
    fn psrc_in(&mut self, file: RegFile, prefix: &str) -> T<Src> {
        let n = self.r.below(8) as u32;
        let not = self.r.flag();
        let bang = if not { "!" } else { "" };
        if n == 7 {
            let src = if not { SrcRef::False } else { SrcRef::True };
            return (src.into(), format!("{bang}{prefix}T"));
        }
        let mut src: Src = SrcRef::Reg(RegRef::new(file, n, 1)).into();
        src.src_mod = if not { SrcMod::BNot } else { SrcMod::None };
        (src, format!("{bang}{prefix}{n}"))
    }
    fn psrc(&mut self) -> T<Src> {
        self.psrc_in(RegFile::Pred, "P")
    }
    fn upsrc(&mut self) -> T<Src> {
        self.psrc_in(RegFile::UPred, "UP")
    }
    /// A register, or zero.
    fn gsrc(&mut self) -> T<Src> {
        if self.r.below(8) == 0 {
            return (Src::ZERO, "RZ".into());
        }
        let (r, t) = self.reg(1);
        (SrcRef::Reg(r).into(), t)
    }
    fn src(&mut self, is: Is, mods: Mods) -> T<Src> {
        let (mut src, mut text): T<Src> = match is {
            Is::Reg => self.gsrc(),
            Is::Ureg => {
                let (r, t) = self.ureg(1);
                (SrcRef::Reg(r).into(), t)
            }
            Is::Imm => {
                let v = self.r.next() as u32;
                return (SrcRef::Imm32(v).into(), format!("{v:#x}"));
            }
            Is::Constant => {
                let offset = self.r.next() as u16 & !3;
                if self.r.flag() {
                    let bank = self.r.below(18) as u8;
                    let buf = CBuf::Binding(bank);
                    (SrcRef::CBuf(CBufRef { buf, offset }).into(), format!("c[{bank:#x}][{offset:#x}]"))
                } else {
                    let (r, t) = self.ureg(2);
                    let buf = CBuf::BindlessUGPR(r);
                    (SrcRef::CBuf(CBufRef { buf, offset }).into(), format!("cx[{t}][{offset:#x}]"))
                }
            }
        };
        match mods {
            Mods::Pair => {
                let (s, t) =
                    self.r.pick(&[(SrcSwizzle::None, ""), (SrcSwizzle::Xx, ".H0_H0"), (SrcSwizzle::Yy, ".H1_H1")]);
                src.src_swizzle = s;
                text += t;
            }
            Mods::Half => {
                let (s, t) = self.r.pick(&[(SrcSwizzle::Xx, ""), (SrcSwizzle::Yy, ".H1")]);
                src.src_swizzle = s;
                text += t;
            }
            _ => {}
        }
        let of: &[(SrcMod, &str, &str)] = match mods {
            Mods::None => &[(SrcMod::None, "", "")],
            Mods::Neg => &[(SrcMod::None, "", ""), (SrcMod::INeg, "-", "")],
            Mods::Not => &[(SrcMod::None, "", ""), (SrcMod::BNot, "~", "")],
            _ => &[
                (SrcMod::None, "", ""),
                (SrcMod::FNeg, "-", ""),
                (SrcMod::FAbs, "|", "|"),
                (SrcMod::FNegAbs, "-|", "|"),
            ],
        };
        let (m, before, after) = self.r.pick(of);
        src.src_mod = m;
        (src, format!("{before}{text}{after}"))
    }
    fn wide(&mut self, mods: Mods) -> T<Src> {
        let is = self.r.pick(&WIDE);
        self.src(is, mods)
    }
    /// The second and the third source, of which one at most is not a register.
    fn two(&mut self, b: Mods, c: Mods, uniform: bool) -> (T<Src>, T<Src>) {
        let (reg, of): (Is, &[Is]) = if uniform { (Is::Ureg, &UNIFORM) } else { (Is::Reg, &WIDE) };
        let is = self.r.pick(of);
        if self.r.flag() { (self.src(is, b), self.src(reg, c)) } else { (self.src(reg, b), self.src(is, c)) }
    }
    fn round(&mut self) -> T<FRndMode> {
        let (m, t) = self.r.pick(&[
            (FRndMode::NearestEven, ""),
            (FRndMode::NegInf, ".RM"),
            (FRndMode::PosInf, ".RP"),
            (FRndMode::Zero, ".RZ"),
        ]);
        (m, t.into())
    }
    fn fcmp(&mut self) -> T<FloatCmpOp> {
        use FloatCmpOp::*;
        let (m, t) = self.r.pick(&[
            (OrdEq, ".EQ"),
            (OrdNe, ".NE"),
            (OrdLt, ".LT"),
            (OrdLe, ".LE"),
            (OrdGt, ".GT"),
            (OrdGe, ".GE"),
            (UnordEq, ".EQU"),
            (UnordNe, ".NEU"),
            (UnordLt, ".LTU"),
            (UnordLe, ".LEU"),
            (UnordGt, ".GTU"),
            (UnordGe, ".GEU"),
            (IsNum, ".NUM"),
            (IsNan, ".NAN"),
        ]);
        (m, t.into())
    }
    fn icmp(&mut self) -> T<IntCmpOp> {
        use IntCmpOp::*;
        let (m, t) = self.r.pick(&[
            (False, ".F"),
            (True, ".T"),
            (Eq, ".EQ"),
            (Ne, ".NE"),
            (Lt, ".LT"),
            (Le, ".LE"),
            (Gt, ".GT"),
            (Ge, ".GE"),
        ]);
        (m, t.into())
    }
    fn set_op(&mut self) -> T<PredSetOp> {
        let (m, t) = self.r.pick(&[(PredSetOp::And, ".AND"), (PredSetOp::Or, ".OR"), (PredSetOp::Xor, ".XOR")]);
        (m, t.into())
    }
    fn tex_dim(&mut self) -> T<TexDim> {
        let (m, t) = self.r.pick(&[
            (TexDim::_1D, ".1D"),
            (TexDim::Array1D, ".ARRAY_1D"),
            (TexDim::_2D, ".2D"),
            (TexDim::Array2D, ".ARRAY_2D"),
            (TexDim::_3D, ".3D"),
            (TexDim::Cube, ".CUBE"),
            (TexDim::ArrayCube, ".ARRAY_CUBE"),
        ]);
        (m, t.into())
    }
    fn image_dim(&mut self) -> T<ImageDim> {
        let (m, t) = self.r.pick(&[
            (ImageDim::_1D, ".1D"),
            (ImageDim::_1DBuffer, ".BUFFER"),
            (ImageDim::_1DArray, ".ARRAY_1D"),
            (ImageDim::_2D, ".2D"),
            (ImageDim::_2DArray, ".ARRAY_2D"),
            (ImageDim::_3D, ".3D"),
        ]);
        (m, t.into())
    }
    fn lod(&mut self, explicit: bool) -> T<TexLodMode> {
        let all = [
            (TexLodMode::Zero, ".LZ"),
            (TexLodMode::Lod, ".LL"),
            (TexLodMode::Auto, ""),
            (TexLodMode::Bias, ".LB"),
            (TexLodMode::Clamp, ".LC"),
            (TexLodMode::BiasClamp, ".LBC"),
        ];
        let (m, t) = self.r.pick(if explicit { &all[..2] } else { &all });
        (m, t.into())
    }
    fn priority(&mut self) -> T<MemEvictionPriority> {
        use MemEvictionPriority::*;
        let (m, t) = self.r.pick(&[
            (First, ".EF"),
            (Normal, ""),
            (Last, ".EL"),
            (LastUse, ".LU"),
            (Unchanged, ".EU"),
            (NoAllocate, ".NA"),
        ]);
        (m, t.into())
    }
    fn order(&mut self) -> T<MemOrder> {
        let (m, t) = self.r.pick(&[
            (MemOrder::Constant, ".CONSTANT"),
            (MemOrder::Weak, ""),
            (MemOrder::Strong(MemScope::CTA), ".STRONG_CTA"),
            (MemOrder::Strong(MemScope::GPU), ".STRONG_GPU"),
            (MemOrder::Strong(MemScope::System), ".STRONG_SYS"),
        ]);
        (m, t.into())
    }
    fn mem_type(&mut self) -> T<MemType> {
        let (m, t) = self.r.pick(&[
            (MemType::U8, ".U8"),
            (MemType::I8, ".S8"),
            (MemType::U16, ".U16"),
            (MemType::I16, ".S16"),
            (MemType::B32, ".B32"),
            (MemType::B64, ".B64"),
            (MemType::B128, ".B128"),
        ]);
        (m, t.into())
    }
    fn atom_type(&mut self) -> T<AtomType> {
        let (m, t) = self.r.pick(&[
            (AtomType::F16v2, ".F16X2"),
            (AtomType::U32, ".U32"),
            (AtomType::I32, ".S32"),
            (AtomType::F32, ".F32"),
            (AtomType::U64, ".U64"),
            (AtomType::I64, ".S64"),
            (AtomType::F64, ".F64"),
        ]);
        (m, t.into())
    }
    fn atom_op(&mut self, exchange: bool) -> T<AtomOp> {
        let all = [
            (AtomOp::Add, ".ADD"),
            (AtomOp::Min, ".MIN"),
            (AtomOp::Max, ".MAX"),
            (AtomOp::Inc, ".INC"),
            (AtomOp::Dec, ".DEC"),
            (AtomOp::And, ".AND"),
            (AtomOp::Or, ".OR"),
            (AtomOp::Xor, ".XOR"),
            (AtomOp::Exch, ".EXCH"),
        ];
        let (m, t) = self.r.pick(if exchange { &all } else { &all[..8] });
        (m, t.into())
    }
    fn stride(&mut self) -> T<OffsetStride> {
        let (m, t) = self.r.pick(&[
            (OffsetStride::X1, ""),
            (OffsetStride::X4, ".X4"),
            (OffsetStride::X8, ".X8"),
            (OffsetStride::X16, ".X16"),
        ]);
        (m, t.into())
    }
    fn offset24(&mut self) -> T<i32> {
        let v = (self.r.next() as i32) >> 8;
        (v, hex(v.into()))
    }
    fn gpr_addr(&mut self, name: &str) -> (Src, String, String) {
        let wide = self.r.flag();
        let (r, t) = self.reg(if wide { 2 } else { 1 });
        (SrcRef::Reg(r).into(), t, on(wide, name))
    }
    fn uniform_addr(&mut self) -> (Src, String, String) {
        if self.r.below(6) == 0 {
            return (Src::ZERO, "URZ".into(), ".UR64".into());
        }
        let wide = self.r.flag();
        let (r, t) = self.ureg(if wide { 2 } else { 1 });
        (SrcRef::Reg(r).into(), t, on(wide, "UR64"))
    }
    fn uniform_base(&mut self) -> T<Src> {
        if self.r.below(6) == 0 {
            return (Src::ZERO, "URZ".into());
        }
        let (r, t) = self.ureg(1);
        (SrcRef::Reg(r).into(), t)
    }

    /// Encodes `op`, with a random guard and random scheduling, and keeps it with the text it should have.
    /// `before` and `after` are how many other instructions stand on each side, for targets.
    fn put_at(
        &mut self,
        op: impl Into<Op>,
        text: String,
        uniform: bool,
        before: usize,
        block: Label,
        after: Option<Label>,
    ) {
        let op: Op = op.into();
        let mut instr = Instr::new(op);
        let mut guard = String::new();
        if self.r.below(3) == 0 {
            let n = self.r.below(7) as u32;
            let not = self.r.flag();
            let file = if uniform { RegFile::UPred } else { RegFile::Pred };
            instr.pred = Pred { pred_ref: PredRef::Reg(RegRef::new(file, n, 1)), pred_inv: not };
            let (bang, prefix) = (if not { "!" } else { "" }, if uniform { "UP" } else { "P" });
            guard = format!("@{bang}{prefix}{n} ");
        }
        let mut schedule = String::new();
        let mut say = |key: &str, value: u64| {
            schedule += &format!("{}{key}={value:#x}", if schedule.is_empty() { "; " } else { " " });
        };
        let stall = self.r.below(16) as u8;
        instr.deps.set_delay(stall);
        if stall != 0 {
            say("stall", stall.into());
        }
        if self.r.below(4) == 0 {
            instr.deps.set_yield(true);
            say("yield", 1);
        }
        if self.r.below(3) == 0 {
            let n = self.r.below(6) as u8;
            instr.deps.set_wr_bar(n);
            say("wr", n.into());
        }
        if self.r.below(3) == 0 {
            let n = self.r.below(6) as u8;
            instr.deps.set_rd_bar(n);
            say("rd", n.into());
        }
        let wait = self.r.below(64) as u8;
        if wait != 0 && self.r.flag() {
            instr.deps.add_wt_bar_mask(wait);
            say("wait", wait.into());
        }
        let reuse = self.r.below(16) as u8;
        if reuse != 0 && self.r.flag() {
            instr.deps.reuse_mask = reuse;
            say("reuse", reuse.into());
        }

        let nop = |label| Instr::new(OpNop { label });
        let mut instrs: Vec<Instr> = (0..before).map(|_| nop(None)).collect();
        instrs.push(instr);
        if after.is_some() {
            instrs.push(nop(None));
            instrs.push(nop(after));
        }
        let mut cfg = CFGBuilder::<_, _, FxBuildHasher>::new();
        cfg.add_node(0, BasicBlock { label: block, uniform: true, instrs });
        let function =
            Function { ssa_alloc: SSAValueAllocator::new(), phi_alloc: PhiAllocator::new(), blocks: cfg.as_cfg(true) };
        let info = ShaderInfo {
            internal: true,
            max_warps_per_sm: 0,
            num_gprs: 0,
            num_control_barriers: 0,
            num_instrs: 0,
            num_static_cycles: 0,
            num_spills_to_mem: 0,
            num_fills_from_mem: 0,
            num_spills_to_reg: 0,
            num_fills_from_reg: 0,
            slm_size: 0,
            max_crs_depth: 0,
            uses_global_mem: true,
            writes_global_mem: true,
            uses_fp64: false,
            uses_ttu: false,
            stage: ShaderStageInfo::Compute(ComputeShaderInfo { local_size: [32, 1, 1], smem_size: 0 }),
            io: ShaderIoInfo::None,
        };
        let sm = ShaderModelInfo::new(86, 0);
        let shader = Shader { sm: &sm, info, functions: vec![function] };
        let words = sm.encode_shader(&shader);
        let w = &words[before * 4..before * 4 + 4];
        self.lines.push(format!("{:08x}{:08x}{:08x}{:08x} {guard}{text}{schedule}", w[3], w[2], w[1], w[0]));
    }
    fn put(&mut self, op: impl Into<Op>, text: String) {
        let label = LabelAllocator::new().alloc();
        self.put_at(op, text, false, 0, label, None);
    }
    fn uput(&mut self, op: impl Into<Op>, text: String) {
        let label = LabelAllocator::new().alloc();
        self.put_at(op, text, true, 0, label, None);
    }

    fn floats(&mut self) {
        let (dst, d) = self.dst();
        let (a, at) = self.src(Is::Reg, FLOAT);
        let (b, bt) = self.wide(FLOAT);
        let (sat, ftz, dnz) = (self.r.flag(), self.r.flag(), self.r.flag());
        let (rnd, rt) = self.round();
        let third =
            if matches!(b.src_ref, SrcRef::Reg(r) if r.file() == RegFile::GPR) || matches!(b.src_ref, SrcRef::Zero) {
                ""
            } else {
                ", unused64=0xff, place=c"
            };
        let (s, f, z) = (on(sat, "SAT"), on(ftz, "FTZ"), on(dnz, "DNZ"));
        let mut t = vec![];
        t.push(format!("FADD{s}{rt}{f} {d}, {at}, {bt}{third}"));
        self.put(
            OpFAdd { dst: dst.clone(), srcs: [a.clone(), b.clone()], saturate: sat, rnd_mode: rnd, ftz },
            t.pop().unwrap(),
        );
        self.put(
            OpFMul { dst: dst.clone(), srcs: [a.clone(), b.clone()], saturate: sat, rnd_mode: rnd, ftz, dnz },
            format!("FMUL{z}{s}{rt}{f} {d}, {at}, {bt}, unused64=0xff"),
        );
        let (min, mt) = self.psrc();
        let (nan, xorsign) = (self.r.flag(), self.r.flag());
        self.put(
            OpFMnMx { dst: dst.clone(), srcs: [a.clone(), b.clone()], min, ftz, nan, xorsign },
            format!("FMNMX{f}{}{} {d}, {at}, {bt}, {mt}", on(nan, "NAN"), on(xorsign, "XORSIGN")),
        );
        let (cmp_op, ct) = self.fcmp();
        self.put(
            OpFSet { dst: dst.clone(), cmp_op, srcs: [a.clone(), b.clone()], ftz },
            format!("FSET.AND{ct}{f} {d}, {at}, {bt}, PT"),
        );
        let (set_op, st) = self.set_op();
        let (accum, pt) = self.psrc();
        let (p, pd) = self.pdst();
        self.put(
            OpFSetP { dst: p, set_op, cmp_op, srcs: [a, b], accum, ftz },
            format!("FSETP{st}{ct}{f} {pd}, PT, {at}, {bt}, {pt}"),
        );
        let (a, at) = self.src(Is::Reg, NEG);
        let ((b, bt), (c, ct)) = self.two(NEG, NEG, false);
        self.put(
            OpFFma { dst: dst.clone(), srcs: [a, b, c], saturate: sat, rnd_mode: rnd, ftz, dnz },
            format!("FFMA{z}{s}{rt}{f} {d}, {at}, {bt}, {ct}"),
        );
        let ((a, at), (b, bt)) = (self.gsrc(), self.gsrc());
        let ops = [0; 4].map(|_| self.r.below(4) as usize);
        let of = [FSwzAddOp::Add, FSwzAddOp::SubLeft, FSwzAddOp::SubRight, FSwzAddOp::MoveLeft];
        let table = ops.iter().fold(0, |all, op| all << 2 | op);
        let ndv = self.r.flag();
        self.put(
            OpFSwzAdd {
                dst: dst.clone(),
                srcs: [a, b],
                rnd_mode: rnd,
                ftz,
                deriv_mode: if ndv { TexDerivMode::NonDivergent } else { TexDerivMode::Auto },
                ops: ops.map(|op| of[op]),
            },
            format!("FSWZADD{}{rt}{f} {d}, {at}, {bt}, {table:#x}", on(ndv, "NDV")),
        );
        let (op, mt) = self.r.pick(&[
            (MuFuOp::Cos, "COS"),
            (MuFuOp::Sin, "SIN"),
            (MuFuOp::Exp2, "EX2"),
            (MuFuOp::Log2, "LG2"),
            (MuFuOp::Rcp, "RCP"),
            (MuFuOp::Rsq, "RSQ"),
            (MuFuOp::Rcp64H, "RCP64H"),
            (MuFuOp::Rsq64H, "RSQ64H"),
            (MuFuOp::Sqrt, "SQRT"),
            (MuFuOp::Tanh, "TANH"),
        ]);
        let half = self.r.flag();
        let (src, bt) = self.wide(if half { Mods::Half } else { FLOAT });
        let op_type = if half { FloatType::F16 } else { FloatType::F32 };
        self.put(OpMuFu { dst, op, src, op_type }, format!("MUFU.{mt}{} {d}, {bt}", on(half, "F16")));
    }

    fn doubles(&mut self) {
        let (dst, d) = self.dst();
        let (a, at) = self.src(Is::Reg, FLOAT);
        let (b, bt) = self.wide(FLOAT);
        let (rnd_mode, rt) = self.round();
        self.put(
            OpDAdd { dst: dst.clone(), srcs: [a.clone(), b.clone()], rnd_mode },
            format!("DADD{rt} {d}, {at}, {bt}"),
        );
        self.put(
            OpDMul { dst: dst.clone(), srcs: [a.clone(), b.clone()], rnd_mode },
            format!("DMUL{rt} {d}, {at}, {bt}"),
        );
        let ((set_op, st), (cmp_op, ct), (accum, pt), (p, pd)) = (self.set_op(), self.fcmp(), self.psrc(), self.pdst());
        let third = if bt.contains("UR") || bt.contains('[') || bt.starts_with("0x") { ", place=c" } else { "" };
        self.put(
            OpDSetP { dst: p, set_op, cmp_op, srcs: [a, b], accum },
            format!("DSETP{st}{ct} {pd}, PT, {at}, {bt}, {pt}{third}"),
        );
        let (a, at) = self.src(Is::Reg, NEG);
        let ((b, bt), (c, ct)) = self.two(NEG, NEG, false);
        self.put(OpDFma { dst, srcs: [a, b, c], rnd_mode }, format!("DFMA{rt} {d}, {at}, {bt}, {ct}"));
    }

    fn halves(&mut self) {
        let (dst, d) = self.dst();
        let (a, at) = self.src(Is::Reg, PAIR);
        let (b, bt) = self.wide(PAIR);
        let third = if bt.contains("UR") || bt.contains('[') || bt.starts_with("0x") { ", place=c" } else { "" };
        let (saturate, ftz, dnz, f32) = (self.r.flag(), self.r.flag(), self.r.flag(), self.r.flag());
        let (s, f, z, w) = (on(saturate, "SAT"), on(ftz, "FTZ"), on(dnz, "DNZ"), on(f32, "F32_OUT"));
        let srcs = [a, b];
        self.put(
            OpHAdd2 { dst: dst.clone(), srcs: srcs.clone(), saturate, ftz, f32 },
            format!("HADD2{s}{w}{f} {d}, {at}, {bt}{third}"),
        );
        self.put(
            OpHMul2 { dst: dst.clone(), srcs: srcs.clone(), saturate, ftz, dnz },
            format!("HMUL2{z}{s}{f} {d}, {at}, {bt}"),
        );
        let ((set_op, st), (cmp_op, ct), (accum, pt)) = (self.set_op(), self.fcmp(), self.psrc());
        self.put(
            OpHSet2 { dst: dst.clone(), set_op, cmp_op, srcs: srcs.clone(), accum: accum.clone(), ftz },
            format!("HSET2{st}.BF{ct}{f} {d}, {at}, {bt}, {pt}{third}"),
        );
        let ((p, pd), (q, qd)) = (self.pdst(), self.pdst());
        let horizontal = self.r.flag();
        self.put(
            OpHSetP2 { dsts: [p, q], set_op, cmp_op, srcs: srcs.clone(), accum: accum.clone(), ftz, horizontal },
            format!("HSETP2{st}{}{ct}{f} {pd}, {qd}, {at}, {bt}, {pt}{third}", on(horizontal, "H_AND")),
        );
        let (nan, xorsign) = (self.r.flag(), self.r.flag());
        self.put(
            OpHMnMx2 { dst: dst.clone(), srcs, min: accum, ftz, nan, xorsign },
            format!("HMNMX2{f}{}{} {d}, {at}, {bt}, {pt}", on(nan, "NAN"), on(xorsign, "XORSIGN")),
        );
        let (a, at) = self.src(Is::Reg, PAIR);
        let ((b, bt), (c, ct)) = self.two(PAIR, PAIR, false);
        self.put(
            OpHFma2 { dst, srcs: [a, b, c], saturate, ftz, dnz, f32 },
            format!("HFMA2{z}{s}{w}{f} {d}, {at}, {bt}, {ct}"),
        );
    }

    /// The instructions that have a uniform form too.
    fn integers(&mut self, uniform: bool) {
        let u = if uniform { "U" } else { "" };
        let reg = if uniform { Is::Ureg } else { Is::Reg };
        let one: &[Is] = if uniform { &UNIFORM } else { &WIDE };
        let (dst, d) = if uniform { self.udst() } else { self.dst() };
        let (pt, zero) = if uniform { ("UPT", "URZ") } else { ("PT", "RZ") };
        let put = if uniform { Self::uput } else { |g: &mut Self, op: Op, t| g.put(op, t) };
        let pdst = if uniform { Self::updst } else { Self::pdst };
        let psrc = if uniform { Self::upsrc } else { Self::psrc };

        let (a, at) = self.src(reg, NONE);
        let ((b, bt), (c, ct)) = self.two(NEG, NEG, uniform);
        let ((p, pd), (q, qd)) = (pdst(self), pdst(self));
        put(
            self,
            OpIAdd3 { dst: dst.clone(), overflow: [p.clone(), q.clone()], srcs: [a.clone(), b.clone(), c.clone()] }
                .into(),
            format!("{u}IADD3 {d}, {pd}, {qd}, {at}, {bt}, {ct}, !{pt}, !{pt}"),
        );
        let ((x, xt), (y, yt)) = (psrc(self), psrc(self));
        put(
            self,
            OpIAdd3X { dst: dst.clone(), overflow: [p.clone(), q], srcs: [a.clone(), b, c], carry: [x, y] }.into(),
            format!("{u}IADD3.X {d}, {pd}, {qd}, {at}, {bt}, {ct}, {xt}, {yt}"),
        );
        let ((b, bt), (c, ct)) = self.two(NONE, NONE, uniform);
        let signed = self.r.flag();
        let s = if signed { ".S32" } else { ".U32" };
        let srcs = [a.clone(), b.clone(), c.clone()];
        let none = if uniform { "UP0" } else { "P0" };
        put(
            self,
            OpIMad { dst: dst.clone(), srcs: srcs.clone(), signed }.into(),
            format!("{u}IMAD{s} {d}, {pt}, {at}, {bt}, {ct}, {none}"),
        );
        if !matches!(c.src_ref, SrcRef::Imm32(_)) {
            put(
                self,
                OpIMad64 { dst: dst.clone(), srcs: srcs.clone(), signed }.into(),
                format!("{u}IMAD.WIDE{s} {d}, {pt}, {at}, {bt}, {ct}, {none}"),
            );
        }
        let lut = self.r.next() as u8;
        put(
            self,
            OpLop3 { dst: dst.clone(), srcs, op: LogicOp3 { lut } }.into(),
            format!("{u}LOP3 {d}, {pt}, {at}, {bt}, {ct}, {lut:#x}, !{pt}"),
        );
        let (mode, mt) = self.r.pick(&[
            (PrmtMode::Index, ""),
            (PrmtMode::Forward4Extract, ".F4E"),
            (PrmtMode::Backward4Extract, ".B4E"),
            (PrmtMode::Replicate8, ".RC8"),
            (PrmtMode::EdgeClampLeft, ".ECL"),
            (PrmtMode::EdgeClampRight, ".ECR"),
            (PrmtMode::Replicate16, ".RC16"),
        ]);
        put(
            self,
            OpPrmt { dst: dst.clone(), srcs: [a.clone(), c.clone()], sel: b.clone(), mode }.into(),
            format!("{u}PRMT{mt} {d}, {at}, {bt}, {ct}"),
        );
        let (right, wrap, dst_high) = (self.r.flag(), self.r.flag(), self.r.flag());
        let (w, h) = (on(wrap, "W"), on(dst_high, "HI"));
        let (data_type, tt) = self.r.pick(&[
            (IntType::I64, ".S64"),
            (IntType::U64, ".U64"),
            (IntType::I32, ".S32"),
            (IntType::U32, ".U32"),
        ]);
        put(
            self,
            OpShf {
                dst: dst.clone(),
                low: a.clone(),
                high: c.clone(),
                shift: b.clone(),
                right,
                wrap,
                data_type,
                dst_high,
            }
            .into(),
            format!("{u}SHF.{}{tt}{w}{h} {d}, {at}, {bt}, {ct}", if right { "R" } else { "L" }),
        );
        // LEA: only one of the shifted value and B can be negated.
        let shift = self.r.below(32) as u8;
        let sh = key("shift", shift.into());
        let negate = self.r.flag();
        let ((b, bt), high) = if self.r.flag() {
            let is = self.r.pick(one);
            (self.src(is, if negate { NONE } else { NEG }), None)
        } else {
            (self.src(reg, NONE), Some(self.src(reg, NONE)))
        };
        let zero_text = zero.to_string();
        let (a_high, ht) = high.unwrap_or((Src::ZERO, zero_text));
        let dst_high = ht != zero;
        let h = on(dst_high, "HI");
        let intermediate_mod = if negate { SrcMod::INeg } else { SrcMod::None };
        let n = on(negate, "NEGA");
        // NAK leaves a third source that is not used at an immediate of zero, which takes the place of B.
        if dst_high {
            put(
                self,
                OpLea {
                    dst: dst.clone(),
                    overflow: p.clone(),
                    a: a.clone(),
                    b: b.clone(),
                    a_high: a_high.clone(),
                    shift,
                    dst_high,
                    intermediate_mod,
                }
                .into(),
                format!("{u}LEA{h}{n} {d}, {pd}, {at}, {bt}, {ht}, {none}{sh}"),
            );
        }
        let (carry, xt) = psrc(self);
        let intermediate_mod = if negate { SrcMod::BNot } else { SrcMod::None };
        put(
            self,
            OpLeaX { dst: dst.clone(), overflow: p, a: a.clone(), b, a_high, carry, shift, dst_high, intermediate_mod }
                .into(),
            format!("{u}LEA{h}.X{n} {d}, {pd}, {at}, {bt}, {ht}, {xt}{sh}"),
        );
        let is = self.r.pick(one);
        let (b, bt) = self.src(is, NONE);
        put(
            self,
            OpBMsk { dst: dst.clone(), pos: a.clone(), width: b.clone(), wrap }.into(),
            format!("{u}BMSK{w} {d}, {at}, {bt}"),
        );
        put(
            self,
            OpSgxt { dst: dst.clone(), a: a.clone(), bits: b.clone(), signed }.into(),
            format!("{u}SGXT{s} {d}, {at}, {bt}"),
        );
        put(self, OpBRev { dst: dst.clone(), src: b.clone() }.into(), format!("{u}BREV {d}, {bt}"));
        let (cond, xt) = psrc(self);
        put(
            self,
            OpSel { dst: dst.clone(), cond, srcs: [a.clone(), b.clone()] }.into(),
            format!("{u}SEL {d}, {at}, {bt}, {xt}"),
        );
        let ((p, pd), (set_op, st), (cmp_op, it)) = (pdst(self), self.set_op(), self.icmp());
        // NAK tells the uniform form by the predicate that is written, so there has to be one.
        let (p, pd) = if uniform && matches!(p, Dst::None) {
            (RegRef::new(RegFile::UPred, 3, 1).into(), "UP3".to_string())
        } else {
            (p, pd)
        };
        let ((accum, xt), (low_cmp, lt), ex) = (psrc(self), psrc(self), self.r.flag());
        let cmp_type = if signed { IntCmpType::I32 } else { IntCmpType::U32 };
        put(
            self,
            OpISetP { dst: p, set_op, cmp_op, cmp_type, ex, srcs: [a, b], accum, low_cmp }.into(),
            format!("{u}ISETP{s}{}{st}{it} {pd}, {pt}, {at}, {bt}, {xt}, {lt}", on(ex, "EX")),
        );
        let is = self.r.pick(one);
        let (mut src, mut bt) = self.src(is, if is == Is::Imm { NONE } else { Mods::Not });
        // NAK puts the inversion over the highest bit of an immediate, so it is zero here.
        if let SrcRef::Imm32(v) = src.src_ref {
            let v = v >> 1;
            (src, bt) = (SrcRef::Imm32(v).into(), format!("{v:#x}"));
        }
        let return_shift_amount = self.r.flag();
        put(
            self,
            OpFlo { dst: dst.clone(), src: src.clone(), signed, return_shift_amount }.into(),
            format!("{u}FLO{s}{} {d}, {pt}, {bt}", on(return_shift_amount, "SH")),
        );
        put(self, OpPopC { dst, src }.into(), format!("{u}POPC {d}, {bt}"));
    }

    fn registers_only(&mut self) {
        let (dst, d) = self.dst();
        let (b, bt) = self.wide(NONE);
        self.put(OpIAbs { dst: dst.clone(), src: b.clone() }, format!("IABS {d}, {bt}"));
        let lanes = self.r.below(16) as u8;
        self.put(
            OpMov { dst: dst.clone(), src: b.clone(), quad_lanes: lanes },
            format!("MOV {d}, {bt}{}", key("lanes", lanes.into())),
        );
        let ((a, at), signed, (min, mt)) = (self.gsrc(), self.r.flag(), self.psrc());
        let (cmp_type, s) = if signed { (IntCmpType::I32, "S32") } else { (IntCmpType::U32, "U32") };
        self.put(
            OpIMnMx { dst: dst.clone(), cmp_type, srcs: [a.clone(), b.clone()], min },
            format!("IMNMX.{s} {d}, {at}, {bt}, {mt}"),
        );
        let ((b, bt), (c, ct)) = self.two(NONE, NONE, false);
        let (sa, sb) = (self.r.flag(), self.r.flag());
        let int = |signed| if signed { IntType::I8 } else { IntType::U8 };
        self.put(
            OpIDp4 { dst: dst.clone(), src_types: [int(sa), int(sb)], srcs: [a.clone(), b, c] },
            format!("IDP.{}.{}.4A {d}, {at}, {bt}, {ct}", if sa { "SA" } else { "UA" }, if sb { "SB" } else { "UB" }),
        );
        let is = self.r.pick(&UNIFORM);
        let ((udst, ud), (src, st)) = (self.udst(), self.src(is, NONE));
        self.uput(OpMov { dst: udst.clone(), src, quad_lanes: 15 }, format!("UMOV {ud}, {st}"));

        let ((x, xt), (y, yt), (z, zt)) = (self.psrc(), self.psrc(), self.psrc());
        let ((p, pd), (q, qd)) = (self.pdst(), self.pdst());
        let ops = [LogicOp3 { lut: self.r.next() as u8 }, LogicOp3 { lut: self.r.next() as u8 }];
        let luts = format!("{:#x}, {:#x}", ops[0].lut, ops[1].lut);
        self.put(
            OpPLop3 { dsts: [p.clone(), q.clone()], srcs: [x.clone(), y.clone(), z], ops },
            format!("PLOP3 {pd}, {qd}, {xt}, {yt}, {zt}, {luts}"),
        );
        // NAK gives a constant as an ordinary predicate, so only a register shows bit 67.
        let n = self.r.below(7) as u32;
        let z: Src = SrcRef::Reg(RegRef::new(RegFile::UPred, n, 1)).into();
        self.put(
            OpPLop3 { dsts: [p, q], srcs: [x, y, z], ops },
            format!("PLOP3 {pd}, {qd}, {xt}, {yt}, UP{n}, {luts}"),
        );
        let ((x, xt), (y, yt), (z, zt)) = (self.upsrc(), self.upsrc(), self.upsrc());
        let n = self.r.below(7) as u32;
        let ((q, qd), p) = (self.updst(), RegRef::new(RegFile::UPred, n, 1));
        self.uput(
            OpPLop3 { dsts: [p.into(), q], srcs: [x, y, z], ops },
            format!("UPLOP3 UP{n}, {qd}, {xt}, {yt}, {zt}, {luts}"),
        );
        self.put(OpR2UR { dst: udst.clone(), src: a.clone() }, format!("R2UR {ud}, PT, {at}"));
        let (op, rt) = self.r.pick(&[
            (ReduxOp::And, "U32.AND"),
            (ReduxOp::Or, "U32.OR"),
            (ReduxOp::Xor, "U32.XOR"),
            (ReduxOp::Sum, "U32.SUM"),
            (ReduxOp::Min(IntCmpType::U32), "U32.MIN"),
            (ReduxOp::Max(IntCmpType::U32), "U32.MAX"),
            (ReduxOp::Min(IntCmpType::I32), "S32.MIN"),
            (ReduxOp::Max(IntCmpType::I32), "S32.MAX"),
        ]);
        self.put(OpRedux { dst: udst.clone(), src: a.clone(), op }, format!("REDUX.{rt} {ud}, {at}"));
        let (op, st) =
            self.r.pick(&[(ShflOp::Idx, "IDX"), (ShflOp::Up, "UP"), (ShflOp::Down, "DOWN"), (ShflOp::Bfly, "BFLY")]);
        let ((in_bounds, pd), (g, gt), (h, ht)) = (self.pdst(), self.gsrc(), self.gsrc());
        let (il, ic) = (self.r.below(32) as u32, self.r.below(1 << 13) as u32);
        let (lane, lt) = if self.r.flag() { (g, gt) } else { (SrcRef::Imm32(il).into(), format!("{il:#x}")) };
        let (c, ct) = if self.r.flag() { (h, ht) } else { (SrcRef::Imm32(ic).into(), format!("{ic:#x}")) };
        self.put(
            OpShfl { dst: dst.clone(), in_bounds, src: a.clone(), lane, c, op },
            format!("SHFL.{st} {d}, {pd}, {at}, {lt}, {ct}"),
        );
        let idx = self.r.next() as u8;
        self.put(OpS2R { dst: dst.clone(), idx }, format!("S2R {d}, {idx:#x}"));
        self.put(OpS2R { dst: udst.clone(), idx }, format!("S2UR {ud}, {idx:#x}"));
        let wide = self.r.flag();
        let (r, rt) = self.reg(1 + u8::from(wide));
        self.put(OpCS2R { dst: r.into(), idx }, format!("CS2R.{} {rt}, {idx:#x}", if wide { "64" } else { "32" }));
        let vote_ops: [(fn() -> VoteOp, &str); 3] =
            [(|| VoteOp::All, "ALL"), (|| VoteOp::Any, "ANY"), (|| VoteOp::Eq, "EQ")];
        let (op, vt) = self.r.pick(&vote_ops);
        let ((vote, pd), (pred, pt)) = (self.pdst(), self.psrc());
        self.put(
            OpVote { op: op(), ballot: dst.clone(), vote, pred: pred.clone() },
            format!("VOTE.{vt} {d}, {pd}, {pt}"),
        );
        let (vote, pd) = self.updst();
        self.put(OpVote { op: op(), ballot: udst, vote, pred }, format!("VOTEU.{vt} {ud}, {pd}, {pt}"));
        let (all, u64) = (self.r.flag(), self.r.flag());
        let (pred, pd) = if all { self.pdst() } else { (Dst::None, "PT".into()) };
        let (op, mt) = if all { (MatchOp::All, "ALL") } else { (MatchOp::Any, "ANY") };
        self.put(
            OpMatch { pred, mask: dst.clone(), src: a, op, u64 },
            format!("MATCH.{}.{mt} {d}, {pd}, {at}", if u64 { "B64" } else { "B32" }),
        );
        let values: [(fn() -> PixVal, &str); 5] = [
            (|| PixVal::MsCount, "COUNT"),
            (|| PixVal::CovMask, "COVMASK"),
            (|| PixVal::CentroidOffset, "CENTROID"),
            (|| PixVal::MyIndex, "MY_INDEX"),
            (|| PixVal::InnerCoverage, "INNER_COVERAGE"),
        ];
        let (val, vt) = self.r.pick(&values);
        self.put(OpPixLd { dst, val: val() }, format!("PIXLD.{vt} {d}, PT"));
    }

    fn conversions(&mut self) {
        let (dst, d) = self.dst();
        let floats = [(FloatType::F16, "F16"), (FloatType::F32, "F32"), (FloatType::F64, "F64")];
        let ints = [
            (IntType::U8, "U", "8"),
            (IntType::I8, "S", "8"),
            (IntType::U16, "U", "16"),
            (IntType::I16, "S", "16"),
            (IntType::U32, "U", "32"),
            (IntType::I32, "S", "32"),
            (IntType::U64, "U", "64"),
            (IntType::I64, "S", "64"),
        ];
        let ((to, tt), (from, ft)) = (self.r.pick(&floats), self.r.pick(&floats));
        let (src, bt) = self.wide(if from == FloatType::F16 { Mods::Half } else { FLOAT });
        let ((rnd_mode, rt), ftz) = (self.round(), self.r.flag());
        let f = on(ftz, "FTZ");
        let wide = if tt == "F64" || ft == "F64" { ".64" } else { "" };
        self.put(
            OpF2F {
                dst: dst.clone(),
                src: src.clone(),
                src_type: from,
                dst_type: to,
                rnd_mode,
                ftz,
                integer_rnd: false,
            },
            format!("F2F{wide}.TO_{tt}.FROM_{ft}{rt}{f} {d}, {bt}"),
        );
        self.put(
            OpFRnd { dst: dst.clone(), src: src.clone(), dst_type: to, src_type: from, rnd_mode, ftz },
            format!("FRND{wide}.TO_{tt}.FROM_{ft}{rt}{f} {d}, {bt}"),
        );
        let (int, sign, size) = self.r.pick(&ints);
        let wide = if size == "64" || ft == "F64" { ".64" } else { "" };
        self.put(
            OpF2I { dst: dst.clone(), src, src_type: from, dst_type: int, rnd_mode, ftz },
            format!("F2I{wide}.{sign}.TO_{size}.FROM_{ft}{rt}{f} {d}, {bt}"),
        );
        let (mut src, mut bt) = self.wide(NONE);
        // NAK puts the part of a source over bits 28 and 29 of an immediate, so they are zero here.
        if let SrcRef::Imm32(v) = src.src_ref {
            let v = v & !(3 << 28);
            (src, bt) = (SrcRef::Imm32(v).into(), format!("{v:#x}"));
        }
        let wide = if size == "64" || tt == "F64" { ".64" } else { "" };
        self.put(
            OpI2F { dst: dst.clone(), src, dst_type: to, src_type: int, rnd_mode },
            format!("I2F{wide}.{sign}.TO_{tt}.FROM_{size}{rt} {d}, {bt}"),
        );
        let ((a, at), (b, bt)) = (self.gsrc(), self.wide(NONE));
        self.put(OpF2FP { dst, srcs: [a, b], rnd_mode }, format!("F2FP{rt} {d}, {at}, {bt}, RZ"));
        let is = self.r.pick(&UNIFORM);
        let ((dst, d), (a, at), (b, bt)) = (self.udst(), self.src(Is::Ureg, NONE), self.src(is, NONE));
        self.uput(OpF2FP { dst, srcs: [a, b], rnd_mode }, format!("UF2FP.TO_F16.FROM_F32{rt} {d}, {at}, {bt}, URZ"));
    }

    fn textures(&mut self) {
        let dsts = [self.dst(), self.dst()];
        let ds = format!("{}, {}", dsts[0].1, dsts[1].1);
        let dsts = dsts.map(|dst| dst.0);
        let (fault, pd) = self.pdst();
        let srcs = [self.gsrc(), self.gsrc()];
        let ss = format!("{}, {}", srcs[0].1, srcs[1].1);
        let first = srcs[0].clone();
        let srcs = srcs.map(|src| src.0);
        let (tex, h) = if self.r.flag() {
            let (idx, offset) = (self.r.below(18) as u8, self.r.next() as u16 & !3);
            (TexRef::CBuf(TexCBufRef { idx, offset }), format!(", c[{idx:#x}][{offset:#x}]"))
        } else {
            (TexRef::Bindless, String::new())
        };
        let ((dim, dt), (mem_eviction_priority, et)) = (self.tex_dim(), self.priority());
        let (aoffi, ndv, z_cmpr, nodep, scalar) =
            (self.r.flag(), self.r.flag(), self.r.flag(), self.r.flag(), self.r.flag());
        let offset_mode = if aoffi { TexOffsetMode::AddOffI } else { TexOffsetMode::None };
        let deriv_mode = if ndv { TexDerivMode::NonDivergent } else { TexDerivMode::Auto };
        let mask = 1 + self.r.below(15) as u8;
        let channel_mask = ChannelMask::new(mask);
        let m = key("mask", mask.into());
        let (o, n, z, l, s) =
            (on(aoffi, "AOFFI"), on(ndv, "NDV"), on(z_cmpr, "DC"), on(nodep, "NODEP"), on(scalar, "SCR"));
        let (lod_mode, lt) = self.lod(false);
        self.put(
            OpTex {
                dsts: dsts.clone(),
                fault: fault.clone(),
                tex,
                srcs: srcs.clone(),
                dim,
                lod_mode,
                deriv_mode,
                z_cmpr,
                offset_mode,
                mem_eviction_priority,
                nodep,
                channel_mask,
                scalar,
            },
            format!("TEX{s}{dt}{o}{n}{z}{et}{lt}{l} {ds}, {pd}, {ss}{h}{m}"),
        );
        let ((lod_mode, lt), is_ms) = (self.lod(true), self.r.flag());
        self.put(
            OpTld {
                dsts: dsts.clone(),
                fault: fault.clone(),
                tex,
                srcs: srcs.clone(),
                dim,
                is_ms,
                lod_mode,
                offset_mode,
                mem_eviction_priority,
                nodep,
                channel_mask,
                scalar,
            },
            format!("TLD{s}{dt}{o}{}{et}{lt}{l} {ds}, {pd}, {ss}{h}{m}", on(is_ms, "MS")),
        );
        let (gather, gt) = self.r.pick(&[
            (TexOffsetMode::None, ""),
            (TexOffsetMode::AddOffI, ".AOFFI"),
            (TexOffsetMode::PerPx, ".PTP"),
        ]);
        let comp = self.r.below(4) as u8;
        self.put(
            OpTld4 {
                dsts: dsts.clone(),
                fault: fault.clone(),
                tex,
                srcs: srcs.clone(),
                dim,
                comp,
                offset_mode: gather,
                z_cmpr,
                mem_eviction_priority,
                nodep,
                channel_mask,
                scalar,
            },
            format!("TLD4{s}{dt}{gt}{z}{et}.{}{l} {ds}, {pd}, {ss}{h}{m}", ["R", "G", "B", "A"][comp as usize]),
        );
        self.put(
            OpTmml { dsts: dsts.clone(), tex, srcs: srcs.clone(), dim, deriv_mode, nodep, channel_mask },
            format!("TMML{dt}{n}{l} {ds}, {ss}{h}{m}"),
        );
        self.put(
            OpTxd {
                dsts: dsts.clone(),
                fault,
                tex,
                srcs,
                dim,
                offset_mode,
                mem_eviction_priority,
                nodep,
                channel_mask,
            },
            format!("TXD{dt}{o}{et}{l} {ds}, {pd}, {ss}{h}{m}"),
        );
        let (query, qt) = self.r.pick(&[
            (TexQuery::Dimension, "DIMENSION"),
            (TexQuery::TextureType, "TEXTURE_TYPE"),
            (TexQuery::SamplerPos, "SAMPLER_POS"),
        ]);
        self.put(
            OpTxq { dsts, tex, src: first.0, query, nodep, channel_mask },
            format!("TXQ.{qt}{l} {ds}, {}{h}{m}", first.1),
        );
    }

    fn images(&mut self) {
        let ((dst, d), (fault, pd)) = (self.dst(), self.pdst());
        let ((coord, ct), (handle, ht), (data, xt)) = (self.gsrc(), self.gsrc(), self.gsrc());
        let ((image_dim, dt), (mem_order, ot), (mem_eviction_priority, et)) =
            (self.image_dim(), self.order(), self.priority());
        let raw = self.r.flag();
        let ((mem_type, tt), mask) = (self.mem_type(), self.r.pick(&[1u8, 3, 15]));
        let image_access =
            if raw { ImageAccess::Binary(mem_type) } else { ImageAccess::Formatted(ChannelMask::new(mask)) };
        let (kind, tt, m) = if raw { ("D", tt, String::new()) } else { ("P", String::new(), key("mask", mask.into())) };
        self.put(
            OpSuLd {
                dst: dst.clone(),
                fault: fault.clone(),
                image_access,
                image_dim,
                mem_order,
                mem_eviction_priority,
                handle: handle.clone(),
                coord: coord.clone(),
            },
            format!("SULD.{kind}{dt}{tt}{ot}{et} {d}, {pd}, {ct}, {ht}{m}"),
        );
        self.put(
            OpSuSt {
                image_access,
                image_dim,
                mem_order,
                mem_eviction_priority,
                handle: handle.clone(),
                coord: coord.clone(),
                data: data.clone(),
            },
            format!("SUST.{kind}{dt}{tt}{ot}{et} {ct}, {xt}, {ht}{m}"),
        );
        let (atom_type, tt) = self.atom_type();
        let atom = |dst: Dst, fault: Dst, atom_op| OpSuAtom {
            dst,
            fault,
            image_dim,
            atom_op,
            atom_type,
            mem_order,
            mem_eviction_priority,
            handle: handle.clone(),
            coord: coord.clone(),
            data: data.clone(),
        };
        let (r, rt) = self.reg(1);
        let (op, at) = self.atom_op(true);
        self.put(atom(r.into(), fault.clone(), op), format!("SUATOM{dt}{tt}{ot}{et}{at} {rt}, {pd}, {ct}, {xt}, {ht}"));
        self.put(
            atom(r.into(), fault, AtomOp::CmpExch(AtomCmpSrc::Packed)),
            format!("SUATOM.CAS{dt}{tt}{ot}{et} {rt}, {pd}, {ct}, {xt}, {ht}"),
        );
        let (op, at) = self.atom_op(false);
        self.put(
            atom(Dst::None, Dst::None, op),
            format!("SURED{dt}{tt}{ot}{et}{at} {ct}, {xt}, {ht}, unused16=0xff, unused81=0x7"),
        );
    }

    fn memory(&mut self) {
        let ((dst, d), (data, xt)) = (self.dst(), self.gsrc());
        let ((mem_type, tt), (order, ot), (eviction_priority, et)) = (self.mem_type(), self.order(), self.priority());
        let (addr, at, a64) = self.gpr_addr("A64");
        let (uniform_addr, ut, u64) = self.uniform_addr();
        let ((offset, oft), (pred, pt)) = (self.offset24(), self.psrc());
        let space = MemSpace::Global(MemAddrType::A64);
        let access = MemAccess { mem_type, space, order, eviction_priority };
        self.put(
            OpLd {
                dst: dst.clone(),
                addr: addr.clone(),
                uniform_addr: uniform_addr.clone(),
                pred,
                offset,
                stride: OffsetStride::X1,
                access: access.clone(),
            },
            format!("LDG{a64}{u64}{tt}{ot}{et} {d}, PT, {at}, {ut}, {oft}, {pt}"),
        );
        self.put(
            OpSt {
                addr: addr.clone(),
                data: data.clone(),
                uniform_addr: uniform_addr.clone(),
                offset,
                stride: OffsetStride::X1,
                access,
            },
            format!("STG{a64}{u64}{tt}{ot}{et} {at}, {ut}, {oft}, {xt}"),
        );
        let ((base, bt), (stride, st), (la, lat)) = (self.uniform_base(), self.stride(), self.gsrc());
        for (space, load, store, stride, st) in [
            (MemSpace::Local, "LDL", "STL", OffsetStride::X1, ""),
            (MemSpace::Shared, "LDS", "STS", stride, st.as_str()),
        ] {
            let access = MemAccess {
                mem_type,
                space,
                order: MemOrder::Strong(MemScope::CTA),
                eviction_priority: MemEvictionPriority::Normal,
            };
            self.put(
                OpLd {
                    dst: dst.clone(),
                    addr: la.clone(),
                    uniform_addr: base.clone(),
                    pred: true.into(),
                    offset,
                    stride,
                    access: access.clone(),
                },
                format!("{load}{tt}{st} {d}, {lat}, {bt}, {oft}"),
            );
            self.put(
                OpSt { addr: la.clone(), data: data.clone(), uniform_addr: base.clone(), offset, stride, access },
                format!("{store}{tt}{st} {lat}, {bt}, {oft}, {xt}"),
            );
        }
        // Constant buffers.
        let (bank, place) = (self.r.below(18) as u8, self.r.next() as u16);
        let cb: Src = SrcRef::CBuf(CBufRef { buf: CBuf::Binding(bank), offset: place }).into();
        let (mode, mt) = self.r.pick(&[
            (LdcMode::Indexed, ""),
            (LdcMode::IndexedLinear, ".IL"),
            (LdcMode::IndexedSegmented, ".IS"),
            (LdcMode::IndexedSegmentedLinear, ".ISL"),
        ]);
        self.put(
            OpLdc { dst: dst.clone(), cb: cb.clone(), offset: la.clone(), mode, mem_type },
            format!("LDC{tt}{mt} {d}, {lat}, c[{bank:#x}][{place:#x}]"),
        );
        let (udst, ud) = self.udst();
        let uldc = |cb: Src| OpLdc { dst: udst.clone(), cb, offset: Src::ZERO, mode: LdcMode::Indexed, mem_type };
        self.uput(uldc(cb), format!("ULDC{tt} {ud}, c[{bank:#x}][{place:#x}]"));
        let (h, ht) = self.ureg(2);
        let cx: Src = SrcRef::CBuf(CBufRef { buf: CBuf::BindlessUGPR(h), offset: place }).into();
        self.uput(uldc(cx.clone()), format!("ULDC.CX{tt} {ud}, {ht}, {place:#x}"));
        self.put(
            OpLdc { dst: dst.clone(), cb: cx, offset: la.clone(), mode: LdcMode::Indexed, mem_type },
            format!("LDC.CX{tt} {d}, {lat}, {ht}, {place:#x}"),
        );
        if mem_type != MemType::B128 {
            let ((a, at), wide, (pred, pt)) = (self.ureg(2), self.r.next() as i32, self.upsrc());
            self.uput(
                OpLdcg { dst: udst, addr: SrcRef::Reg(a).into(), pred, offset: wide.into(), mem_type },
                format!("ULDCG{tt} {ud}, {at}, {}, {pt}", hex(wide.into())),
            );
        }
        // Atomics.
        let ((atom_type, tt), (atom_op, opt)) = (self.atom_type(), self.atom_op(true));
        let ((r, rt), (cmpr, cmt)) = (self.reg(1), self.gsrc());
        let global = |dst: Dst, addr: Src, uniform_address: Src, atom_op| OpAtom {
            dst,
            addr,
            uniform_address,
            cmpr: cmpr.clone(),
            data: data.clone(),
            atom_op,
            atom_type,
            addr_offset: offset,
            addr_stride: OffsetStride::X1,
            mem_space: space,
            mem_order: order,
            mem_eviction_priority: eviction_priority,
        };
        self.put(
            global(r.into(), addr.clone(), uniform_addr.clone(), atom_op),
            format!("ATOMG{a64}{u64}{tt}{ot}{et}{opt} {rt}, PT, {at}, {ut}, {oft}, {xt}"),
        );
        let (red, redt) = self.atom_op(false);
        self.put(
            global(Dst::None, addr.clone(), uniform_addr, red),
            format!("RED{a64}{u64}{tt}{ot}{et}{redt} {at}, {ut}, {oft}, {xt}, unused16=0xff"),
        );
        self.put(
            global(r.into(), addr, Src::ZERO, AtomOp::CmpExch(AtomCmpSrc::Separate)),
            format!(
                "ATOMG.CAS{}{tt}{ot}{et} {rt}, PT, {at}, {oft}, {cmt}, {xt}",
                if a64.is_empty() { "" } else { ".E" }
            ),
        );
        let (op, opt) = if matches!(atom_type, AtomType::U64) {
            (AtomOp::Exch, ".EXCH".to_string())
        } else if atom_type.is_float() {
            (AtomOp::Add, ".ADD".to_string())
        } else {
            self.atom_op(true)
        };
        let shared = |uniform_address: Src, atom_op| OpAtom {
            dst: dst.clone(),
            addr: la.clone(),
            uniform_address,
            cmpr: cmpr.clone(),
            data: data.clone(),
            atom_op,
            atom_type,
            addr_offset: offset,
            addr_stride: stride,
            mem_space: MemSpace::Shared,
            mem_order: MemOrder::Strong(MemScope::CTA),
            mem_eviction_priority: MemEvictionPriority::Normal,
        };
        self.put(shared(base, op), format!("ATOMS{tt}{st}{opt} {d}, {lat}, {bt}, {oft}, {xt}"));
        self.put(
            shared(Src::ZERO, AtomOp::CmpExch(AtomCmpSrc::Separate)),
            format!("ATOMS.CAS{tt}{st} {d}, {lat}, {oft}, {cmt}, {xt}"),
        );
        let (op, ct) = self.r.pick(&[
            (CCtlOp::PF1, "PF1"),
            (CCtlOp::PF2, "PF2"),
            (CCtlOp::WB, "WB"),
            (CCtlOp::IV, "IV"),
            (CCtlOp::IVAll, "IVALL"),
            (CCtlOp::RS, "RS"),
            (CCtlOp::IVAllP, "IVALLP"),
            (CCtlOp::WBAll, "WBALL"),
            (CCtlOp::WBAllP, "WBALLP"),
        ]);
        let far = self.r.next() as i32;
        self.put(
            OpCCtl { op, mem_space: space, addr: la, addr_offset: far },
            format!("CCTL.{ct} {lat}, {}", hex(far.into())),
        );
        let (scope, st) = self.r.pick(&[(MemScope::CTA, "CTA"), (MemScope::GPU, "GPU"), (MemScope::System, "SYS")]);
        self.put(OpMemBar { scope }, format!("MEMBAR.{st}"));
    }

    fn stages(&mut self) {
        let ((dst, d), (a, at), (vtx, vt), (data, xt)) = (self.dst(), self.gsrc(), self.gsrc(), self.gsrc());
        let addr = self.r.below(1 << 10) as u16;
        let (output, patch, phys) = (self.r.flag(), self.r.flag(), self.r.flag());
        let (o, p, h) = (on(output, "O"), on(patch, "P"), on(phys, "PHYS"));
        let comps = 1 + self.r.below(4) as u8;
        let more = key("more", u64::from(comps) - 1);
        self.put(
            OpAL2P { dst: dst.clone(), offset: a.clone(), addr, comps, output },
            format!("AL2P{o} {d}, {at}, {addr:#x}"),
        );
        self.put(
            OpALd { dst: dst.clone(), vtx: vtx.clone(), offset: a.clone(), addr, comps, patch, output, phys },
            format!("ALD{p}{h}{o} {d}, {at}, {addr:#x}, {vt}{more}"),
        );
        self.put(
            OpASt { vtx, offset: a.clone(), data: data.clone(), addr, comps, patch, phys },
            format!("AST{p}{h} {at}, {addr:#x}, {vt}, {xt}{more}"),
        );
        let (freq, ft) =
            self.r.pick(&[(InterpFreq::Pass, "PASS"), (InterpFreq::Constant, "CONSTANT"), (InterpFreq::State, "SC")]);
        let (loc, lt) = self.r.pick(&[
            (InterpLoc::Default, ""),
            (InterpLoc::Centroid, ".CENTROID"),
            (InterpLoc::Offset, ".OFFSET"),
        ]);
        self.put(
            OpIpa { dst: dst.clone(), addr: addr & !3, freq, loc, inv_w: Src::ZERO, offset: data.clone() },
            format!("IPA{lt}.{ft} {d}, PT, {:#x}, {xt}", addr >> 2),
        );
        let use_c = self.r.flag();
        self.put(
            OpLdTram { dst: dst.clone(), addr: addr & !3, use_c },
            format!("LDTRAM.{} {d}, URZ, {:#x}", if use_c { "C" } else { "AB" }, addr >> 2),
        );
        let (mem_type, tt) = self.r.pick(&[(MemType::U8, "U8"), (MemType::U16, "U16"), (MemType::B32, "B32")]);
        let (access_type, rt) = self.r.pick(&[
            (IsbeAccessType::Map, "MAP"),
            (IsbeAccessType::Attribute, "ATTR"),
            (IsbeAccessType::Patch, "PATCH"),
            (IsbeAccessType::Primitive, "PRIM"),
        ]);
        let (imm_offset, skew) = (self.r.next() as u16, self.r.flag());
        let k = on(skew, "SKEW");
        self.put(
            OpIsberd { dst: dst.clone(), offset: a.clone(), imm_offset, mem_type, access_type, output, skew },
            format!("ISBERD.{tt}.{rt}{k}{o} {d}, {at}, {imm_offset:#x}"),
        );
        let (access_type, rt) = self.r.pick(&[(IsbeAccessType::Map, "MAP"), (IsbeAccessType::Attribute, "ATTR")]);
        self.put(
            OpIsbewr { offset: a.clone(), data: data.clone(), imm_offset, mem_type, access_type, output, skew },
            format!("ISBEWR.{tt}.{rt}{k}{o} {at}, {imm_offset:#x}, {xt}"),
        );
        let (out_type, ot) =
            self.r.pick(&[(OutType::Emit, "EMIT"), (OutType::Cut, "CUT"), (OutType::EmitThenCut, "EMIT_THEN_CUT")]);
        let is = self.r.pick(&[Is::Reg, Is::Imm]);
        let (stream, st) = self.src(is, NONE);
        self.put(OpOut { dst, handle: a.clone(), stream, out_type }, format!("OUT.{ot} {d}, {at}, {st}"));
        self.put(OpOutFinal { handle: a }, format!("OUT.FINAL RZ, {at}, RZ"));
    }

    fn flow(&mut self) {
        let mut labels = LabelAllocator::new();
        let (start, end) = (labels.alloc(), labels.alloc());
        let before = self.r.below(20) as usize;
        let (target, tt) = if self.r.flag() { (start, hex(-16 * (before as i64 + 1))) } else { (end, hex(16)) };
        let (cond, pt) = self.psrc();
        self.put_at(OpBra { target, cond: cond.clone() }, format!("BRA {tt}, {pt}"), false, before, start, Some(end));
        let (n, not) = (self.r.below(7) as u32, self.r.flag());
        let mut ucond: Src = SrcRef::Reg(RegRef::new(RegFile::UPred, n, 1)).into();
        ucond.src_mod = if not { SrcMod::BNot } else { SrcMod::None };
        let bang = if not { "!" } else { "" };
        self.put_at(
            OpBra { target, cond: ucond },
            format!("BRA.U {bang}UP{n}, {tt}, PT"),
            false,
            before,
            start,
            Some(end),
        );
        let b = self.r.below(16) as u32;
        let bar = RegRef::new(RegFile::Bar, b, 1);
        let bar_in: Src = SrcRef::Reg(bar).into();
        self.put_at(
            OpBSSy { bar_out: bar.into(), bar_in: bar_in.clone(), cond: cond.clone(), target },
            format!("BSSY B{b}, {tt}, {pt}"),
            false,
            before,
            start,
            Some(end),
        );
        self.put(OpBSync { bar: bar_in.clone(), cond: cond.clone() }, format!("BSYNC B{b}, {pt}"));
        self.put(OpBreak { bar_out: bar.into(), bar_in: bar_in.clone(), cond }, format!("BREAK B{b}, {pt}"));
        self.put(OpBClear { dst: bar.into() }, format!("BMOV.CLEAR RZ, B{b}"));
        let ((dst, d), (src, st), clear) = (self.dst(), self.gsrc(), self.r.flag());
        let c = on(clear, "CLEAR");
        self.put(OpBMov { dst, src: bar_in, clear }, format!("BMOV{c} {d}, B{b}"));
        self.put(OpBMov { dst: bar.into(), src, clear }, format!("BMOV{c} B{b}, {st}"));
        self.put(OpExit {}, "EXIT PT".into());
        self.put(OpKill {}, "KILL PT".into());
        self.put(OpNop { label: None }, "NOP".into());
        self.put(OpBar {}, "BAR.SYNC".into());
        let mask = self.r.next() as u32;
        self.put(OpWarpSync { mask }, format!("WARPSYNC {mask:#x}, PT"));
        let is = self.r.pick(&WIDE);
        let (time, tt) = self.src(is, NONE);
        self.put(OpNanosleep { time }, format!("NANOSLEEP {tt}, PT"));
    }

    fn matrices(&mut self) {
        let (dst, d) = self.dst();
        let srcs = [self.gsrc(), self.gsrc(), self.gsrc()];
        let ss = format!("{}, {}, {}", srcs[0].1, srcs[1].1, srcs[2].1);
        let srcs = srcs.map(|src| src.0);
        let (mat_size, mt) = self.r.pick(&[
            (HmmaSize::M16N8K16, "M16N8K16"),
            (HmmaSize::M16N8K8, "M16N8K8"),
            (HmmaSize::M16N8K4, "M16N8K4"),
        ]);
        let (dst_type, tt) = self.r.pick(&[(FloatType::F16, "TO_F16"), (FloatType::F32, "TO_F32")]);
        self.put(
            OpHmma { dst: dst.clone(), mat_size, src_type: FloatType::F16, dst_type, srcs: srcs.clone() },
            format!("HMMA.{mt}.{tt}.F16 {d}, {ss}"),
        );
        let (mat_size, mt) = self.r.pick(&[(ImmaSize::M8N8K16, "M8N8K16"), (ImmaSize::M16N8K16, "M16N8K16")]);
        let (sa, sb, saturate) = (self.r.flag(), self.r.flag(), self.r.flag());
        let int = |signed| if signed { IntType::I8 } else { IntType::U8 };
        self.put(
            OpImma { dst: dst.clone(), mat_size, src_types: [int(sa), int(sb)], saturate, srcs },
            format!(
                "IMMA.COL.{mt}.{}.{}{} {d}, {ss}",
                if sa { "SA" } else { "UA" },
                if sb { "SB" } else { "UB" },
                on(saturate, "SAT")
            ),
        );
        let ((src, st), (offset, ot), (r, rt)) = (self.gsrc(), self.offset24(), self.ureg(1));
        self.put(OpMovm { dst: dst.clone(), src: src.clone() }, format!("MOVM.MT88 {d}, {st}"));
        let mat_count = self.r.pick(&[1u8, 2, 4]);
        let (mat_size, mt) = self.r.pick(&[(LdsmSize::M8N8, "M88"), (LdsmSize::MT8N8, "MT88")]);
        self.put(
            OpLdsm { dst, mat_size, mat_count, addr: src, uniform_addr: SrcRef::Reg(r).into(), offset },
            format!("LDSM.{mat_count}.{mt} {d}, {st}, {rt}, {ot}"),
        );
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let rounds: u32 = args.next().map_or(8, |n| n.parse().unwrap());
    let seed: u64 = args.next().map_or(1, |n| n.parse().unwrap());
    let each: usize = args.next().map_or(usize::MAX, |n| n.parse().unwrap());
    let mut g = Gen { r: Random(seed), lines: Vec::new() };
    for _ in 0..rounds {
        g.floats();
        g.doubles();
        g.halves();
        g.integers(false);
        g.integers(true);
        g.registers_only();
        g.conversions();
        g.textures();
        g.images();
        g.memory();
        g.stages();
        g.flow();
        g.matrices();
    }
    let mut out = String::new();
    let mut seen = std::collections::HashMap::new();
    for line in &g.lines {
        // The last three digits of the bits are the opcode.
        let count = seen.entry(line[29..32].to_string()).or_insert(0);
        *count += 1;
        if *count > each {
            continue;
        }
        out += line;
        out.push('\n');
    }
    print!("{out}");
}
