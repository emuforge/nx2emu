//! Reading textures.

use super::{Code, Error, Field, Lift, isa, unsupported};
use crate::ir::{Atomic, Function, Op, Rounding, Sampling, Texture, Value};
use crate::isa::Instruction;
use crate::{Environment, Stage, TexelKind, TextureKind};

/// The operands of an instruction, in their order: a first group in A, and the rest in B.
struct Operands {
    values: Vec<Value>,
    next: usize,
}

impl Operands {
    fn take(&mut self) -> Value {
        self.next += 1;
        self.values[self.next - 1]
    }
}

/// A deferred texture handle resolution for handles that could not be traced during lifting
/// (for example, loop-invariant phis).
pub(super) struct PendingTexture {
    pub(super) slot: u16,
    pub(super) handle: Value,
    pub(super) guard: Value,
    pub(super) inst_kind: Option<TextureKind>,
    pub(super) depth: bool,
    pub(super) ms: bool,
    pub(super) is_texel: bool,
    pub(super) offset: u32,
    pub(super) instruction: Instruction,
    /// For `TXQ.DIMENSION`: `(value, requested_component)` pairs whose `place` depends on `kind`.
    pub(super) query_components: Vec<(Value, u8)>,
}

/// A deferred image handle resolution for loop-invariant phis.
pub(super) struct PendingImage {
    pub(super) slot: u16,
    pub(super) handle: Value,
    pub(super) guard: Value,
    pub(super) inst_kind: TextureKind,
    pub(super) for_atomic: bool,
    pub(super) offset: u32,
    pub(super) instruction: Instruction,
}

/// A deferred packed texel offset resolution for loop-invariant phis or predicated selects
/// on instructions that require constant offsets (`TEX`, `TLD4`, `TLD4.PTP`, `TXD`).
pub(super) struct PendingOffset {
    pub(super) samples: Vec<Value>,
    pub(super) packed: Value,
    pub(super) packed2: Option<Value>,
    pub(super) guard: Value,
    pub(super) axes: usize,
    pub(super) stride: u32,
    pub(super) width: u32,
    pub(super) offset: u32,
    pub(super) instruction: Instruction,
}

fn unpack_offsets(packed: u32, axes: usize, stride: u32, width: u32) -> [i8; 3] {
    let mut offsets = [0_i8; 3];
    for (axis, offset) in offsets.iter_mut().enumerate().take(axes) {
        let shift_left = 32 - (stride * axis as u32 + width);
        *offset = ((packed << shift_left) as i32 >> (32 - width)) as i8;
    }
    offsets
}

fn unpack_ptp_offsets(packed0: u32, packed1: u32) -> [[i8; 2]; 4] {
    let ext6 = |word: u32, shift: u32| -> i8 { (((word << (26 - shift)) as i32) >> 26) as i8 };
    [
        [ext6(packed0, 0), ext6(packed0, 8)],
        [ext6(packed0, 16), ext6(packed0, 24)],
        [ext6(packed1, 0), ext6(packed1, 8)],
        [ext6(packed1, 16), ext6(packed1, 24)],
    ]
}

/// Returns whether `guard` implies `cond == want`.
fn guard_implies(program: &crate::ir::Program, guard: Value, cond: Value, want: bool) -> bool {
    if want {
        if guard == cond {
            return true;
        }
        if program.op(guard) == Op::Invert
            && program.op(cond) == Op::Invert
            && program.arguments(guard)[0] == program.arguments(cond)[0]
        {
            return true;
        }
    } else if (program.op(guard) == Op::Invert && program.arguments(guard)[0] == cond)
        || (program.op(cond) == Op::Invert && program.arguments(cond)[0] == guard)
    {
        return true;
    }
    if program.op(guard) == Op::Both {
        let args = program.arguments(guard);
        return guard_implies(program, args[0], cond, want)
            || guard_implies(program, args[1], cond, want);
    }
    false
}

/// Unwraps predicated `Op::Select` values whose condition is implied by the instruction's `guard`.
fn resolve_under_guard(program: &crate::ir::Program, mut value: Value, guard: Value) -> Value {
    for _ in 0..16 {
        if matches!(program.op(value), Op::Select | Op::SelectBool) {
            let args = program.arguments(value);
            if guard_implies(program, guard, args[0], true) {
                value = args[1];
                continue;
            }
            if guard_implies(program, guard, args[0], false) {
                value = args[2];
                continue;
            }
        }
        break;
    }
    value
}

/// Traces a handle value through predicated selects and uniform broadcasts (`R2UR` -> `Op::Shuffle`)
/// to a constant buffer load.
fn trace_cbuf_handle(
    program: &crate::ir::Program,
    mut handle: Value,
    guard: Value,
) -> Option<(u8, u16)> {
    for _ in 0..16 {
        handle = resolve_under_guard(program, handle, guard);
        match program.op(handle) {
            Op::Shuffle => handle = program.arguments(handle)[0],
            Op::LoadConstant { bank } => {
                let offset = program.constant(program.arguments(handle)[0])?;
                return Some((bank, u16::try_from(offset).ok()?));
            }
            _ => return None,
        }
    }
    None
}

fn query_place(kind: TextureKind, component: u8) -> Option<u8> {
    let (axes, is_array) = kind.axes();
    let is_cube = matches!(kind, TextureKind::Cube | TextureKind::CubeArray);
    let axes = if is_cube { 2 } else { axes };
    match component {
        3 => Some(3),
        2 if is_array && !is_cube => Some(axes as u8),
        axis if usize::from(axis) < axes => Some(axis),
        _ => None,
    }
}

fn resolved_texture_kind(
    inst_kind: Option<TextureKind>,
    bound_kind: TextureKind,
    is_texel: bool,
) -> TextureKind {
    match inst_kind {
        None => bound_kind,
        Some(TextureKind::D2) if bound_kind == TextureKind::D2Rect && !is_texel => {
            TextureKind::D2Rect
        }
        Some(TextureKind::D1) if bound_kind == TextureKind::Buffer && is_texel => {
            TextureKind::Buffer
        }
        Some(kind) => kind,
    }
}

impl Lift {
    /// `TEX`, `TLD` and `TLD4`.
    ///
    /// The first group is the layer, as a whole number, and the coordinates. The second is the handle, the level or what is
    /// added to it, the offsets, and what a depth is compared with. With `SCR`, up to four operands are halved between A and
    /// B. NAK writes them like this (`nak_nir_lower_tex.c`), and the upstream reference reads them like this.
    pub(super) fn texture(
        &mut self,
        instruction: &Instruction,
        environment: &mut dyn Environment,
    ) -> Result<(), Error> {
        let offset = self.offset;
        let error = || unsupported(offset, instruction);
        if instruction.flag(Field::Clamp) || Self::writes(instruction, Field::PredicateOut) {
            return Err(error());
        }
        let kind = match instruction.named(Field::Dimension) {
            Some("1D") => TextureKind::D1,
            Some("2D") => TextureKind::D2,
            Some("3D") => TextureKind::D3,
            Some("CUBE") => TextureKind::Cube,
            Some("ARRAY_1D") => TextureKind::D1Array,
            Some("ARRAY_2D") => TextureKind::D2Array,
            Some("ARRAY_CUBE") => TextureKind::CubeArray,
            _ => return Err(error()),
        };
        let (axes, is_array) = kind.axes();
        let is_cube = matches!(kind, TextureKind::Cube | TextureKind::CubeArray);
        let is_ms = instruction.flag(Field::Samples);
        if is_ms
            && (instruction.op() != Code::Tld
                || !matches!(kind, TextureKind::D2 | TextureKind::D2Array))
        {
            return Err(error());
        }
        let is_pixel = self.stage == Stage::Fragment;
        // Non-fragment implicit-LOD TEX lowers to explicit LOD 0 (matching hardware & the upstream reference).
        let (mut how, has_level, drop_bias) =
            match (instruction.op(), instruction.named(Field::Lod)) {
                (Code::Tld4, _) if is_cube || axes == 2 => (
                    Sampling::Gather(instruction.value(Field::Component).unwrap_or(0) as u8),
                    false,
                    false,
                ),
                (Code::Tld, Some("" | "LZ")) if is_ms => (Sampling::TexelSample, true, false),
                (Code::Tld, Some("LZ")) if !is_cube => (Sampling::Texel, false, false),
                (Code::Tld, Some("LL")) if !is_cube && !is_ms => (Sampling::Texel, true, false),
                (Code::Tex, Some("LZ")) => (Sampling::Level, false, false),
                (Code::Tex, Some("LL")) => (Sampling::Level, true, false),
                (Code::Tex, Some("LB")) if is_pixel => (Sampling::Bias, true, false),
                (Code::Tex, Some("LB")) => (Sampling::Level, true, true),
                (Code::Tex, Some("") | None) if is_pixel => (Sampling::Automatic, false, false),
                (Code::Tex, Some("") | None) => (Sampling::Level, false, false),
                _ => return Err(error()),
            };
        // TEX/TLD pack 4-bit signed offsets at 4-bit stride; TLD4 packs 6-bit signed offsets at 8-bit stride.
        let (offset_stride, offset_width) =
            if instruction.op() == Code::Tld4 { (8, 6) } else { (4, 4) };
        let offset_mode = instruction.value(Field::TexelOffsets).unwrap_or(0);
        let is_ptp = instruction.op() == Code::Tld4 && offset_mode == 2 && !is_cube;
        let has_offsets = match offset_mode {
            0 => false,
            1 if !is_cube => true,
            2 if is_ptp => true,
            _ => return Err(error()),
        };
        let depth = instruction.flag(Field::Depth);
        let bound = instruction.source(Field::Handle).map(|source| source.value);

        let first = axes + usize::from(is_array);
        let extra_offset_reg = usize::from(is_ptp);
        let rest = [bound.is_none(), has_level, has_offsets, depth];
        let all = first + rest.iter().filter(|&&is| is).count() + extra_offset_reg;
        let is_halved = instruction.flag(Field::Scalar) && all <= 4 && !is_ptp;
        let in_a = if is_halved { all.div_ceil(2) } else { first };
        let mut operands = Operands { values: Vec::new(), next: 0 };
        for at in 0..all {
            let (field, at) = if at < in_a { (Field::A, at) } else { (Field::B, at - in_a) };
            operands.values.push(self.plain(instruction, field, at as u8)?);
        }

        // Hardware reads only the low 16 bits of the array layer register.
        let layer = is_array.then(|| {
            let raw = operands.take();
            self.with(Op::And, raw, 0xffff)
        });
        let mut arguments: Vec<Value> = (0..axes).map(|_| operands.take()).collect();
        arguments.extend(layer);
        let handle = match bound {
            None => Some(operands.take()),
            Some(value @ isa::Value::Uniform(_)) => self.register(value, 0),
            Some(_) => None,
        };
        if has_level {
            let level = operands.take();
            if drop_bias {
                arguments.push(self.number(0));
            } else {
                arguments.push(level);
            }
        } else if matches!(how, Sampling::Level | Sampling::Texel) {
            arguments.push(self.number(0));
        }
        let packed =
            has_offsets.then(|| resolve_under_guard(&self.program, operands.take(), self.guard));
        let packed2 =
            is_ptp.then(|| resolve_under_guard(&self.program, operands.take(), self.guard));
        let known = packed.and_then(|packed| self.program.constant(packed));
        let known2 = packed2.and_then(|packed2| self.program.constant(packed2));
        let mut offsets = [0_i8; 3];
        if is_ptp {
            let comp = match how {
                Sampling::Gather(c) => c,
                _ => 0,
            };
            let ptp = match (known, known2) {
                (Some(p0), Some(p1)) => unpack_ptp_offsets(p0, p1),
                _ => [[0; 2]; 4],
            };
            how = Sampling::GatherPtp { component: comp, offsets: ptp };
        } else if let Some(packed) = known {
            offsets = unpack_offsets(packed, axes, offset_stride, offset_width);
        }
        if depth {
            arguments.push(operands.take());
        }

        let is_texel = matches!(how, Sampling::Texel | Sampling::TexelSample);
        let texture = self.resolve_or_defer_texture(
            instruction,
            bound,
            handle,
            Some(kind),
            depth,
            is_ms,
            is_texel,
            environment,
        )?;
        let mut defer_offset: Option<(Value, Option<Value>)> = None;
        if is_ptp {
            if (known.is_none() || known2.is_none())
                && let (Some(p0), Some(p1)) = (packed, packed2)
            {
                defer_offset = Some((p0, Some(p1)));
            }
        } else if let Some(packed) = packed.filter(|_| known.is_none()) {
            // Hosts take only offsets that are known. Others are added to the coordinates, where the level is known: the
            // first one for a sample. Otherwise defer resolution until post-lift phi collapse & constant folding.
            if matches!(how, Sampling::Texel | Sampling::TexelSample)
                || how == Sampling::Level && !has_level
            {
                let first_level = self.number(0);
                for (axis, coordinate) in arguments.iter_mut().enumerate().take(axes) {
                    let high = self.with(Op::ShiftLeft, packed, 28 - 4 * axis as u32);
                    let texels = self.with(Op::ShiftRight { signed: true }, high, 28);
                    if matches!(how, Sampling::Texel | Sampling::TexelSample) {
                        *coordinate = self.emit(Op::Add, &[*coordinate, texels]);
                        continue;
                    }
                    let size = Op::TextureSize { texture, place: axis as u8 };
                    let size = self.emit(size, &[first_level]);
                    let size = self.emit(Op::ToFloat { signed: false }, &[size]);
                    let texels = self.emit(Op::ToFloat { signed: true }, &[texels]);
                    let part = self.emit(
                        Op::FloatFunction { function: Function::Reciprocal, flush: false },
                        &[size],
                    );
                    let part = self.emit(Op::FloatMul { flush: false }, &[texels, part]);
                    *coordinate = self.emit(Op::FloatAdd { flush: false }, &[*coordinate, part]);
                }
            } else {
                defer_offset = Some((packed, None));
            }
        }
        let components = self.components(instruction);
        let values: Vec<Value> = components
            .into_iter()
            .map(|component| {
                let sample = Op::Sample { texture, how, component, offsets };
                self.emit(sample, &arguments)
            })
            .collect();
        if let Some((packed, packed2)) = defer_offset {
            self.pending_offsets.push(PendingOffset {
                samples: values.clone(),
                packed,
                packed2,
                guard: self.guard,
                axes,
                stride: offset_stride,
                width: offset_width,
                offset,
                instruction: *instruction,
            });
        }
        self.write_components(instruction, values)
    }

    /// `TXD`: texture sample with explicit derivatives (`dPdx`, `dPdy`).
    /// For `0x36d` (`TXD.B`), `A+0` holds the bindless handle before the coordinates.
    /// For arrays (`ARRAY_1D`/`ARRAY_2D`/`ARRAY_CUBE`), the layer follows the coordinates in `A`.
    pub(super) fn texture_gradient(
        &mut self,
        instruction: &Instruction,
        environment: &mut dyn Environment,
    ) -> Result<(), Error> {
        let offset = self.offset;
        let error = || unsupported(offset, instruction);
        if Self::writes(instruction, Field::PredicateOut) {
            return Err(error());
        }
        let kind = match instruction.named(Field::Dimension) {
            Some("1D") => TextureKind::D1,
            Some("2D") => TextureKind::D2,
            Some("3D") => TextureKind::D3,
            Some("CUBE") => TextureKind::Cube,
            Some("ARRAY_1D") => TextureKind::D1Array,
            Some("ARRAY_2D") => TextureKind::D2Array,
            Some("ARRAY_CUBE") => TextureKind::CubeArray,
            _ => return Err(error()),
        };
        let (axes, is_array) = kind.axes();
        let is_cube = matches!(kind, TextureKind::Cube | TextureKind::CubeArray);
        let has_offsets = instruction.flag(Field::TexelOffsets);
        if has_offsets && is_cube {
            return Err(error());
        }
        let bound = instruction.source(Field::Handle).map(|source| source.value);
        let mut a_idx = 0_u8;
        let handle = match bound {
            None => {
                let h = self.plain(instruction, Field::A, a_idx)?;
                a_idx += 1;
                Some(h)
            }
            Some(value @ isa::Value::Uniform(_)) => self.register(value, 0),
            Some(_) => None,
        };
        let mut arguments = Vec::new();
        for _ in 0..axes {
            arguments.push(self.plain(instruction, Field::A, a_idx)?);
            a_idx += 1;
        }
        if is_array {
            let raw_layer = self.plain(instruction, Field::A, a_idx)?;
            arguments.push(self.with(Op::And, raw_layer, 0xffff));
        }
        // B holds dPdx[0..axes], then dPdy[0..axes].
        for b_idx in 0..(axes * 2) as u8 {
            arguments.push(self.plain(instruction, Field::B, b_idx)?);
        }
        let packed = if has_offsets {
            // Packed offsets sit in A after coordinates/layer (per Maxwell TXD.AOFFI, bits 16..23).
            Some(self.plain(instruction, Field::A, a_idx)?)
        } else {
            None
        };
        let known = packed.and_then(|p| self.program.constant(p));
        let offsets = known.map(|p| unpack_offsets(p >> 16, axes, 4, 4)).unwrap_or([0; 3]);
        if packed.is_some() && known.is_none() {
            return Err(error());
        }
        let texture = self.resolve_or_defer_texture(
            instruction,
            bound,
            handle,
            Some(kind),
            false,
            false,
            false,
            environment,
        )?;
        let components = self.components(instruction);
        let values: Vec<Value> = components
            .into_iter()
            .map(|component| {
                let sample = Op::Sample { texture, how: Sampling::Gradient, component, offsets };
                self.emit(sample, &arguments)
            })
            .collect();
        self.write_components(instruction, values)
    }

    /// `TXQ.DIMENSION`: width, height, depth or layers, and how many levels there are. The level is in A.
    pub(super) fn texture_size(
        &mut self,
        instruction: &Instruction,
        environment: &mut dyn Environment,
    ) -> Result<(), Error> {
        let offset = self.offset;
        let error = || unsupported(offset, instruction);
        if instruction.named(Field::Operation) != Some("DIMENSION") {
            return Err(error());
        }
        let bound = instruction.source(Field::Handle).map(|source| source.value);
        let (handle, level) = match bound {
            None => {
                (Some(self.plain(instruction, Field::A, 0)?), self.plain(instruction, Field::A, 1)?)
            }
            Some(value) => {
                let handle = match value {
                    isa::Value::Uniform(_) => self.register(value, 0),
                    _ => None,
                };
                (handle, self.plain(instruction, Field::A, 0)?)
            }
        };
        let pending_before = self.pending_textures.len();
        let texture = self.resolve_or_defer_texture(
            instruction,
            bound,
            handle,
            None,
            false,
            false,
            false,
            environment,
        )?;
        let is_deferred = self.pending_textures.len() > pending_before;
        let mut values = Vec::new();
        for component in self.components(instruction) {
            if is_deferred {
                let val = self.emit(Op::TextureSize { texture, place: component }, &[level]);
                self.pending_textures
                    .last_mut()
                    .expect("deferred")
                    .query_components
                    .push((val, component));
                values.push(val);
            } else {
                let kind = self.program.textures[usize::from(texture)].kind;
                let place = query_place(kind, component).ok_or_else(error)?;
                values.push(self.emit(Op::TextureSize { texture, place }, &[level]));
            }
        }
        self.write_components(instruction, values)
    }

    /// `TMML`: the level that a sample would take, in steps of 1/256 and 16 bits. The first result is the one that the size
    /// asks for, with a sign, and the second is one that the texture has. After NAK and the upstream reference.
    pub(super) fn texture_level(
        &mut self,
        instruction: &Instruction,
        environment: &mut dyn Environment,
    ) -> Result<(), Error> {
        let offset = self.offset;
        let error = || unsupported(offset, instruction);
        let (kind, count) = match instruction.named(Field::Dimension) {
            Some("1D") => (TextureKind::D1, 1),
            Some("2D") => (TextureKind::D2, 2),
            Some("3D") => (TextureKind::D3, 3),
            Some("CUBE") => (TextureKind::Cube, 3),
            _ => return Err(error()),
        };
        let components = self.components(instruction);
        let bound = instruction.source(Field::Handle).map(|source| source.value);
        if self.stage != Stage::Fragment || components.iter().any(|&component| component > 1) {
            return Err(error());
        }
        let b = instruction.source(Field::B).map(|source| source.value);
        // Without a handle to hold, B has the second half of the coordinates, if it has anything. after the reference.
        let is_halved = bound.is_some() && b != Some(isa::Value::Register(255));
        let in_a = if is_halved { usize::div_ceil(count, 2) } else { count };
        let mut arguments = Vec::new();
        for at in 0..count {
            let (field, at) = if at < in_a { (Field::A, at) } else { (Field::B, at - in_a) };
            arguments.push(self.plain(instruction, field, at as u8)?);
        }
        let handle = match bound {
            None => Some(self.plain(instruction, Field::B, 0)?),
            Some(value @ isa::Value::Uniform(_)) => self.register(value, 0),
            Some(_) => None,
        };
        let texture = self.resolve_or_defer_texture(
            instruction,
            bound,
            handle,
            Some(kind),
            false,
            false,
            false,
            environment,
        )?;
        let mut values = Vec::new();
        for component in components {
            let is_kept = component == 1;
            let level = self.emit(Op::TextureLevel { texture, is_kept }, &arguments);
            let whole = self.number(256.0_f32.to_bits());
            let steps = self.follow(Op::FloatMul { flush: false }, &[level, whole]);
            let steps = self.emit(Op::ToInteger { signed: !is_kept }, &[steps]);
            values.push(self.with(Op::And, steps, 0xffff));
        }
        self.write_components(instruction, values)
    }

    /// `SULD.P`, `SUST.P`, `SUATOM`, `SUATOM.CAS` and `SURED`: whole numbers for the place, the layer behind them, and components in the image's format. The
    /// fields and the order of the operands are NAK's.
    pub(super) fn image(
        &mut self,
        instruction: &Instruction,
        environment: &mut dyn Environment,
    ) -> Result<(), Error> {
        let offset = self.offset;
        let error = || unsupported(offset, instruction);
        let kind = match instruction.named(Field::Dimension) {
            Some("1D") => TextureKind::D1,
            Some("BUFFER") => TextureKind::Buffer,
            Some("ARRAY_1D") => TextureKind::D1Array,
            Some("2D") => TextureKind::D2,
            Some("ARRAY_2D") => TextureKind::D2Array,
            Some("3D") => TextureKind::D3,
            _ => return Err(error()),
        };
        if Self::writes(instruction, Field::PredicateOut) {
            return Err(error());
        }
        let (axes, is_array) = kind.axes();
        let mut arguments = Vec::new();
        for at in 0..axes {
            arguments.push(self.plain(instruction, Field::A, at as u8)?);
        }
        // Hardware reads only the low 16 bits of the array layer register.
        if is_array {
            let layer = self.plain(instruction, Field::A, axes as u8)?;
            arguments.push(self.with(Op::And, layer, 0xffff));
        }
        let bound = instruction.source(Field::Handle).map(|source| source.value);
        let handle = match bound {
            Some(value @ (isa::Value::Register(_) | isa::Value::Uniform(_))) => {
                self.register(value, 0)
            }
            _ => None,
        };
        let is_atomic = matches!(instruction.op(), Code::Suatom | Code::SuatomCas | Code::Sured);
        let pending_before = self.pending_images.len();
        let image =
            self.resolve_or_defer_image(instruction, bound, handle, kind, is_atomic, environment)?;
        let is_deferred = self.pending_images.len() > pending_before;
        let order = instruction.named(Field::Order);
        let strong = matches!(order, Some("STRONG_CTA" | "STRONG_GPU" | "STRONG_SYS"));
        if strong {
            self.program.coherent_image = true;
        }
        let fence_workgroup = order == Some("STRONG_CTA");
        let guard = self.guard;
        if is_atomic {
            let atomic = if instruction.op() == Code::SuatomCas {
                let kind_name = instruction.named(Field::Type).unwrap_or_default();
                if !matches!(kind_name, "U32" | "S32") {
                    return Err(error());
                }
                Atomic::CompareExchange
            } else {
                Self::atomic(instruction).ok_or_else(error)?
            };
            let texel = self.program.images[usize::from(image)].texel;
            if instruction.flag(Field::ByteAddressed)
                || (!is_deferred && texel == TexelKind::Float)
                || atomic == Atomic::FloatAdd
            {
                return Err(error());
            }
            if atomic == Atomic::CompareExchange {
                // SUATOM.CAS: Data+0 is comparator, Data+1 is new value.
                // Op::ImageAtomic takes value before comparator (matching Op::Atomic).
                let compare = self.plain(instruction, Field::Data, 0)?;
                let value = self.plain(instruction, Field::Data, 1)?;
                arguments.push(value);
                arguments.push(compare);
            } else {
                arguments.push(self.plain(instruction, Field::Data, 0)?);
            }
            arguments.push(guard);
            let old = self.emit(Op::ImageAtomic { image, atomic }, &arguments);
            let gives = matches!(instruction.op(), Code::Suatom | Code::SuatomCas);
            return if gives { self.write(instruction, &[old]) } else { Ok(()) };
        }
        let components = self.components(instruction);
        if instruction.op() == Code::SuldFormatted {
            if strong {
                self.emit(Op::Fence { workgroup: fence_workgroup }, &[]);
            }
            arguments.push(guard);
            let load = |lift: &mut Self, component| {
                lift.emit(Op::ImageLoad { image, component }, &arguments)
            };
            let values: Vec<Value> =
                components.into_iter().map(|component| load(self, component)).collect();
            if strong {
                self.emit(Op::Fence { workgroup: fence_workgroup }, &[]);
            }
            return self.write(instruction, &values);
        }
        // What a store without all components does to the others is not known. For formats that lack them it does not matter.
        if components.is_empty() || components.iter().zip(0..).any(|(&at, place)| at != place) {
            return Err(error());
        }
        for at in 0..4_u8 {
            let is_there = usize::from(at) < components.len();
            let value =
                if is_there { self.plain(instruction, Field::Data, at)? } else { self.number(0) };
            arguments.push(value);
        }
        if strong {
            self.emit(Op::Fence { workgroup: fence_workgroup }, &[]);
        }
        arguments.push(guard);
        self.emit(Op::ImageStore { image }, &arguments);
        if strong {
            self.emit(Op::Fence { workgroup: fence_workgroup }, &[]);
        }
        Ok(())
    }

    /// Resolves a texture handle immediately if known, or defers it if it flows through an open phi.
    #[expect(clippy::too_many_arguments)]
    fn resolve_or_defer_texture(
        &mut self,
        instruction: &Instruction,
        bound: Option<isa::Value>,
        handle: Option<Value>,
        inst_kind: Option<TextureKind>,
        depth: bool,
        ms: bool,
        is_texel: bool,
        environment: &mut dyn Environment,
    ) -> Result<u16, Error> {
        let place = match (bound, handle) {
            (Some(isa::Value::Constant { bank, offset }), _) => Some((bank, offset)),
            (_, Some(handle)) => trace_cbuf_handle(&self.program, handle, self.guard),
            _ => None,
        };
        if let Some((bank, offset)) = place {
            let texture = self.lookup_texture(self.offset, bank, offset, environment)?;
            let kind = resolved_texture_kind(inst_kind, texture.kind, is_texel);
            return Ok(self.texture_number(Texture { kind, depth, ms, ..texture }));
        }
        if let Some(handle) = handle {
            let placeholder = Texture {
                bank: 0,
                offset: 0,
                kind: inst_kind.unwrap_or(TextureKind::D2),
                texel: if depth { TexelKind::Float } else { TexelKind::Uint },
                depth,
                ms,
                handle_program: u32::MAX,
            };
            let slot = self.program.textures.len() as u16;
            self.program.textures.push(placeholder);
            self.pending_textures.push(PendingTexture {
                slot,
                handle,
                guard: self.guard,
                inst_kind,
                depth,
                ms,
                is_texel,
                offset: self.offset,
                instruction: *instruction,
                query_components: Vec::new(),
            });
            return Ok(slot);
        }
        let at = self.offset;
        Err(Error::Other(format!(
            "the handle of {instruction} at {at:#x} does not come straight from a constant buffer"
        )))
    }

    /// Resolves an image handle immediately if known, or defers it if it flows through an open phi.
    fn resolve_or_defer_image(
        &mut self,
        instruction: &Instruction,
        bound: Option<isa::Value>,
        handle: Option<Value>,
        inst_kind: TextureKind,
        for_atomic: bool,
        environment: &mut dyn Environment,
    ) -> Result<u16, Error> {
        let place = match (bound, handle) {
            (Some(isa::Value::Constant { bank, offset }), _) => Some((bank, offset)),
            (_, Some(handle)) => trace_cbuf_handle(&self.program, handle, self.guard),
            _ => None,
        };
        if let Some((bank, offset)) = place {
            let image = self.lookup_texture(self.offset, bank, offset, environment)?;
            let image = Texture { kind: inst_kind, ms: false, ..image };
            let known = self.program.images.iter().position(|other| *other == image);
            return Ok(known.unwrap_or_else(|| {
                self.program.images.push(image);
                self.program.images.len() - 1
            }) as u16);
        }
        if let Some(handle) = handle {
            let placeholder = Texture {
                bank: 0,
                offset: 0,
                kind: inst_kind,
                texel: TexelKind::Uint,
                depth: false,
                ms: false,
                handle_program: u32::MAX,
            };
            let slot = self.program.images.len() as u16;
            self.program.images.push(placeholder);
            self.pending_images.push(PendingImage {
                slot,
                handle,
                guard: self.guard,
                inst_kind,
                for_atomic,
                offset: self.offset,
                instruction: *instruction,
            });
            return Ok(slot);
        }
        let at = self.offset;
        Err(Error::Other(format!(
            "the handle of {instruction} at {at:#x} does not come straight from a constant buffer"
        )))
    }

    fn lookup_texture(
        &self,
        at: u32,
        bank: u8,
        offset: u16,
        environment: &mut dyn Environment,
    ) -> Result<Texture, Error> {
        let Some((kind, texel)) = environment.texture_in(bank.into(), offset.into()) else {
            return Err(Error::Other(format!(
                "the shader reads a texture at {at:#x}, and c[{bank:#x}][{offset:#x}] has none"
            )));
        };
        Ok(Texture { bank, offset, kind, texel, depth: false, ms: false, handle_program: u32::MAX })
    }

    /// Runs phi collapse and constant folding, then resolves any deferred texture/image handles
    /// and packed offsets that depended on loop-invariant phis.
    pub(super) fn resolve_pending(
        &mut self,
        environment: &mut dyn Environment,
    ) -> Result<(), Error> {
        let mut tracked = Vec::with_capacity(
            self.pending_textures.len() * 2
                + self.pending_images.len() * 2
                + self.pending_offsets.len() * 3,
        );
        for item in &self.pending_textures {
            tracked.push(item.handle);
            tracked.push(item.guard);
        }
        for item in &self.pending_images {
            tracked.push(item.handle);
            tracked.push(item.guard);
        }
        for item in &self.pending_offsets {
            tracked.push(item.packed);
            if let Some(p2) = item.packed2 {
                tracked.push(p2);
            }
            tracked.push(item.guard);
        }
        self.program.collapse_and_fold(&mut tracked);
        let mut cursor = 0;
        let pending_textures = std::mem::take(&mut self.pending_textures);
        let pending_images = std::mem::take(&mut self.pending_images);
        let pending_offsets = std::mem::take(&mut self.pending_offsets);

        let mut tex_remap: Vec<(u16, u16)> = Vec::new();
        for item in pending_textures {
            let handle = tracked[cursor];
            let guard = tracked[cursor + 1];
            cursor += 2;
            let Some((bank, cbuf_offset)) = trace_cbuf_handle(&self.program, handle, guard) else {
                let Some(kind) = item.inst_kind else {
                    return Err(Error::Other(format!(
                        "the handle of {} at {:#x} does not come straight from a constant buffer",
                        item.instruction, item.offset
                    )));
                };
                self.program.textures[usize::from(item.slot)] = Texture {
                    bank: 0,
                    offset: 0,
                    kind,
                    texel: TexelKind::Float,
                    depth: item.depth,
                    ms: item.ms,
                    handle_program: u32::MAX,
                };
                self.program.deferred_handles.push(crate::ir::DeferredHandle {
                    is_image: false,
                    slot: item.slot,
                    handle,
                    guard,
                    offset: item.offset,
                    label: item.instruction.to_string(),
                });
                continue;
            };
            let resolved = self.lookup_texture(item.offset, bank, cbuf_offset, environment)?;
            let kind = resolved_texture_kind(item.inst_kind, resolved.kind, item.is_texel);
            let texel = if item.depth { TexelKind::Float } else { resolved.texel };
            let final_tex = Texture {
                bank,
                offset: cbuf_offset,
                kind,
                texel,
                depth: item.depth,
                ms: item.ms,
                handle_program: u32::MAX,
            };
            for (val, component) in item.query_components {
                let place = query_place(kind, component)
                    .ok_or_else(|| unsupported(item.offset, &item.instruction))?;
                if let Op::TextureSize { place: p, .. } =
                    &mut self.program.instructions[val.index()].op
                {
                    *p = place;
                }
            }
            // Deduplicate against earlier resolved textures.
            let earlier = self.program.textures[..usize::from(item.slot)]
                .iter()
                .position(|other| *other == final_tex);
            self.program.textures[usize::from(item.slot)] = final_tex;
            if let Some(earlier) = earlier {
                tex_remap.push((item.slot, earlier as u16));
            }
        }

        let mut img_remap: Vec<(u16, u16)> = Vec::new();
        for item in pending_images {
            let handle = tracked[cursor];
            let guard = tracked[cursor + 1];
            cursor += 2;
            let Some((bank, cbuf_offset)) = trace_cbuf_handle(&self.program, handle, guard) else {
                self.program.images[usize::from(item.slot)] = Texture {
                    bank: 0,
                    offset: 0,
                    kind: item.inst_kind,
                    texel: TexelKind::Uint,
                    depth: false,
                    ms: false,
                    handle_program: u32::MAX,
                };
                self.program.deferred_handles.push(crate::ir::DeferredHandle {
                    is_image: true,
                    slot: item.slot,
                    handle,
                    guard,
                    offset: item.offset,
                    label: item.instruction.to_string(),
                });
                continue;
            };
            let resolved = self.lookup_texture(item.offset, bank, cbuf_offset, environment)?;
            if item.for_atomic && resolved.texel == TexelKind::Float {
                return Err(unsupported(item.offset, &item.instruction));
            }
            let final_img = Texture {
                bank,
                offset: cbuf_offset,
                kind: item.inst_kind,
                texel: resolved.texel,
                depth: false,
                ms: false,
                handle_program: u32::MAX,
            };
            let earlier = self.program.images[..usize::from(item.slot)]
                .iter()
                .position(|other| *other == final_img);
            self.program.images[usize::from(item.slot)] = final_img;
            if let Some(earlier) = earlier {
                img_remap.push((item.slot, earlier as u16));
            }
        }

        for item in pending_offsets {
            let packed_raw = tracked[cursor];
            cursor += 1;
            let packed2_raw = item.packed2.map(|_| {
                let v = tracked[cursor];
                cursor += 1;
                v
            });
            let guard = tracked[cursor];
            cursor += 1;
            let packed_val = resolve_under_guard(&self.program, packed_raw, guard);
            let packed2_val = packed2_raw.map(|v| resolve_under_guard(&self.program, v, guard));
            let Some(packed) = self.program.constant(packed_val) else {
                return Err(unsupported(item.offset, &item.instruction));
            };
            if let Some(p2_val) = packed2_val {
                let Some(packed2) = self.program.constant(p2_val) else {
                    return Err(unsupported(item.offset, &item.instruction));
                };
                let ptp = unpack_ptp_offsets(packed, packed2);
                for sample in item.samples {
                    if let Op::Sample { how: Sampling::GatherPtp { offsets, .. }, .. } =
                        &mut self.program.instructions[sample.index()].op
                    {
                        *offsets = ptp;
                    }
                }
            } else {
                let unpacked = unpack_offsets(packed, item.axes, item.stride, item.width);
                for sample in item.samples {
                    if let Op::Sample { offsets, .. } =
                        &mut self.program.instructions[sample.index()].op
                    {
                        *offsets = unpacked;
                    }
                }
            }
        }

        // Apply deduplication remaps if any deferred slot matched an earlier texture/image.
        if !tex_remap.is_empty() || !img_remap.is_empty() {
            for inst in &mut self.program.instructions {
                match &mut inst.op {
                    Op::Sample { texture, .. }
                    | Op::TextureSize { texture, .. }
                    | Op::TextureLevel { texture, .. } => {
                        if let Some(&(_, to)) =
                            tex_remap.iter().find(|&&(from, _)| from == *texture)
                        {
                            *texture = to;
                        }
                    }
                    Op::ImageLoad { image, .. }
                    | Op::ImageStore { image }
                    | Op::ImageAtomic { image, .. } => {
                        if let Some(&(_, to)) = img_remap.iter().find(|&&(from, _)| from == *image)
                        {
                            *image = to;
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn texture_number(&mut self, texture: Texture) -> u16 {
        // A depth that is compared is read as a float, whatever else is known of it.
        let texel = if texture.depth { TexelKind::Float } else { texture.texel };
        let texture = Texture { texel, ..texture };
        let known = self.program.textures.iter().position(|other| *other == texture);
        known.unwrap_or_else(|| {
            self.program.textures.push(texture);
            self.program.textures.len() - 1
        }) as u16
    }

    /// Which components an instruction gives.
    fn components(&self, instruction: &Instruction) -> Vec<u8> {
        let mask = instruction.value(Field::Components).unwrap_or_default();
        (0..4).filter(|component| mask >> component & 1 != 0).collect()
    }

    /// The first two components go to one place, and the others to another. With `F16`, each place is one register with the
    /// first of its two in the lower half, as in the upstream reference.
    fn write_components(
        &mut self,
        instruction: &Instruction,
        mut values: Vec<Value>,
    ) -> Result<(), Error> {
        let second = match instruction.source(Field::Destination2).map(|source| source.value) {
            Some(isa::Value::Register(255)) | None => None,
            Some(isa::Value::Register(number)) => Some(usize::from(number)),
            _ => return Err(unsupported(self.offset, instruction)),
        };
        if values.is_empty() || (values.len() > 2) != second.is_some() {
            return Err(unsupported(self.offset, instruction));
        }
        let mut more = values.split_off(values.len().min(2));
        if instruction.flag(Field::Half) {
            for part in [&mut values, &mut more] {
                let halves: Vec<Value> =
                    part.iter().map(|&value| self.pack(value, Rounding::Even)).collect();
                if let [low, rest @ ..] = &halves[..] {
                    let mut word = *low;
                    if let [high] = rest {
                        let high = self.with(Op::ShiftLeft, *high, 16);
                        word = self.emit(Op::Or, &[word, high]);
                    }
                    *part = vec![word];
                }
            }
        }
        self.write(instruction, &values)?;
        if let Some(second) = second {
            if second + more.len() > 255 {
                return Err(unsupported(self.offset, instruction));
            }
            for (place, value) in more.into_iter().enumerate() {
                self.set(second + place, value);
            }
        }
        Ok(())
    }
}
