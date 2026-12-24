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

impl Lift {
    /// `TEX`, `TLD` and `TLD4`.
    ///
    /// The first group is the layer, as a whole number, and the coordinates. The second is the handle, the level or what is
    /// added to it, the offsets, and what a depth is compared with. With `SCR`, up to four operands are halved between A and
    /// B. NAK writes them like this (`nak_nir_lower_tex.c`), and Lichii reads them like this.
    pub(super) fn texture(
        &mut self,
        instruction: &Instruction,
        environment: &mut dyn Environment,
    ) -> Result<(), Error> {
        let offset = self.offset;
        let error = || unsupported(offset, instruction);
        let others = [Field::Clamp, Field::Samples];
        if others.iter().any(|&field| instruction.flag(field))
            || Self::writes(instruction, Field::PredicateOut)
        {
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
        // Only pixels have neighbours to take a level from.
        let is_pixel = self.stage == Stage::Fragment && !instruction.flag(Field::NonDivergent);
        let (how, has_level) = match (instruction.op(), instruction.named(Field::Lod)) {
            (Code::Tld4, _) if is_cube || axes == 2 => {
                (Sampling::Gather(instruction.value(Field::Component).unwrap_or(0) as u8), false)
            }
            (Code::Tld, Some("LZ")) if !is_cube => (Sampling::Texel, false),
            (Code::Tld, Some("LL")) if !is_cube => (Sampling::Texel, true),
            (Code::Tex, Some("LZ")) => (Sampling::Level, false),
            (Code::Tex, Some("LL")) => (Sampling::Level, true),
            (Code::Tex, Some("LB")) if is_pixel => (Sampling::Bias, true),
            (Code::Tex, Some("") | None) if is_pixel => (Sampling::Automatic, false),
            _ => return Err(error()),
        };
        // Four bits for each axis, or eight. `TLD4` can have an offset for each of its four texels instead, which is refused.
        let offset_bits = if instruction.op() == Code::Tld4 { 8 } else { 4 };
        let has_offsets = match instruction.value(Field::TexelOffsets).unwrap_or(0) {
            0 => false,
            1 if !is_cube => true,
            _ => return Err(error()),
        };
        let depth = instruction.flag(Field::Depth);
        let bound = instruction.source(Field::Handle).map(|source| source.value);

        let first = axes + usize::from(is_array);
        let rest = [bound.is_none(), has_level, has_offsets, depth];
        let all = first + rest.iter().filter(|&&is| is).count();
        let is_halved = instruction.flag(Field::Scalar) && all <= 4;
        let in_a = if is_halved { all.div_ceil(2) } else { first };
        let mut operands = Operands { values: Vec::new(), next: 0 };
        for at in 0..all {
            let (field, at) = if at < in_a { (Field::A, at) } else { (Field::B, at - in_a) };
            operands.values.push(self.plain(instruction, field, at as u8)?);
        }

        let layer = is_array.then(|| operands.take());
        let mut arguments: Vec<Value> = (0..axes).map(|_| operands.take()).collect();
        arguments.extend(layer);
        let handle = match bound {
            None => Some(operands.take()),
            Some(value @ isa::Value::Uniform(_)) => self.register(value, 0),
            Some(_) => None,
        };
        if has_level {
            arguments.push(operands.take());
        } else if matches!(how, Sampling::Level | Sampling::Texel) {
            arguments.push(self.number(0));
        }
        let mut offsets = [0_i8; 3];
        let packed = has_offsets.then(|| operands.take());
        let known = packed.and_then(|packed| self.program.constant(packed));
        if let Some(packed) = known {
            for (axis, offset) in offsets.iter_mut().enumerate().take(axes) {
                let above = 32 - offset_bits * (axis as u32 + 1);
                *offset = ((packed << above) as i32 >> (32 - offset_bits)) as i8;
            }
        }
        if depth {
            arguments.push(operands.take());
        }

        let texture = self.bound(instruction, bound, handle, environment)?;
        let texture = self.texture_number(Texture { kind, depth, ..texture });
        if let Some(packed) = packed.filter(|_| known.is_none()) {
            // Hosts take only offsets that are known. Others are added to the coordinates, where the level is known: the
            // first one for a sample.
            if !(how == Sampling::Texel || how == Sampling::Level && !has_level) {
                return Err(error());
            }
            let first_level = self.number(0);
            for (axis, coordinate) in arguments.iter_mut().enumerate().take(axes) {
                let high = self.with(Op::ShiftLeft, packed, 28 - 4 * axis as u32);
                let texels = self.with(Op::ShiftRight { signed: true }, high, 28);
                if how == Sampling::Texel {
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
        }
        let components = self.components(instruction);
        if depth && !matches!(how, Sampling::Gather(_)) && components != [0] {
            return Err(error());
        }
        let values = components
            .into_iter()
            .map(|component| {
                let sample = Op::Sample { texture, how, component, offsets };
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
        let texture = self.bound(instruction, bound, handle, environment)?;
        let (axes, is_array) = texture.kind.axes();
        let is_cube = matches!(texture.kind, TextureKind::Cube | TextureKind::CubeArray);
        let axes = if is_cube { 2 } else { axes };
        let texture = self.texture_number(texture);
        let mut values = Vec::new();
        for component in self.components(instruction) {
            // Where the host's answer has it. What the console gives for an axis that a texture does not have is not known,
            // nor whether it counts the faces of cubes in an array.
            let place = match component {
                3 => 3,
                2 if is_array && !is_cube => axes as u8,
                axis if usize::from(axis) < axes => axis,
                _ => return Err(error()),
            };
            values.push(self.emit(Op::TextureSize { texture, place }, &[level]));
        }
        self.write_components(instruction, values)
    }

    /// `TMML`: the level that a sample would take, in steps of 1/256 and 16 bits. The first result is the one that the size
    /// asks for, with a sign, and the second is one that the texture has. After NAK and Lichii.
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
        if self.stage != Stage::Fragment
            || instruction.flag(Field::NonDivergent)
            || components.iter().any(|&component| component > 1)
        {
            return Err(error());
        }
        let b = instruction.source(Field::B).map(|source| source.value);
        // Without a handle to hold, B has the second half of the coordinates, if it has anything. After Lichii.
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
        let texture = self.bound(instruction, bound, handle, environment)?;
        let texture = self.texture_number(Texture { kind, ..texture });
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

    /// `SULD.P`, `SUST.P`, `SUATOM` and `SURED`: whole numbers for the place, the layer behind them, and components in the image's format. The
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
        for at in 0..axes + usize::from(is_array) {
            arguments.push(self.plain(instruction, Field::A, at as u8)?);
        }
        let bound = instruction.source(Field::Handle).map(|source| source.value);
        let handle = match bound {
            Some(value @ (isa::Value::Register(_) | isa::Value::Uniform(_))) => {
                self.register(value, 0)
            }
            _ => None,
        };
        let image = self.bound(instruction, bound, handle, environment)?;
        let image = Texture { kind, ..image };
        let known = self.program.images.iter().position(|other| *other == image);
        let image = known.unwrap_or_else(|| {
            self.program.images.push(image);
            self.program.images.len() - 1
        }) as u16;
        let guard = self.guard;
        if matches!(instruction.op(), Code::Suatom | Code::Sured) {
            let texel = self.program.images[usize::from(image)].texel;
            let atomic = Self::atomic(instruction).ok_or_else(error)?;
            let others = [Atomic::Increment, Atomic::Decrement, Atomic::FloatAdd];
            if instruction.flag(Field::ByteAddressed)
                || texel == TexelKind::Float
                || others.contains(&atomic)
            {
                return Err(error());
            }
            arguments.push(self.plain(instruction, Field::Data, 0)?);
            arguments.push(guard);
            let old = self.emit(Op::ImageAtomic { image, atomic }, &arguments);
            let gives = instruction.op() == Code::Suatom;
            return if gives { self.write(instruction, &[old]) } else { Ok(()) };
        }
        let components = self.components(instruction);
        if instruction.op() == Code::SuldFormatted {
            arguments.push(guard);
            let load = |lift: &mut Self, component| {
                lift.emit(Op::ImageLoad { image, component }, &arguments)
            };
            let values: Vec<Value> =
                components.into_iter().map(|component| load(self, component)).collect();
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
        arguments.push(guard);
        self.emit(Op::ImageStore { image }, &arguments);
        Ok(())
    }

    /// The texture that an instruction names. Its handle has to come from a known place in a constant buffer.
    fn bound(
        &self,
        instruction: &Instruction,
        bound: Option<isa::Value>,
        handle: Option<Value>,
        environment: &mut dyn Environment,
    ) -> Result<Texture, Error> {
        let place = match (bound, handle) {
            (Some(isa::Value::Constant { bank, offset }), _) => Some((bank, offset)),
            (_, Some(handle)) => match self.program.op(handle) {
                Op::LoadConstant { bank } => self
                    .program
                    .constant(self.program.arguments(handle)[0])
                    .and_then(|offset| Some((bank, u16::try_from(offset).ok()?))),
                _ => None,
            },
            _ => None,
        };
        let Some((bank, offset)) = place else {
            let at = self.offset;
            return Err(Error::Other(format!(
                "the handle of {instruction} at {at:#x} does not come straight from a constant buffer"
            )));
        };
        let Some((kind, texel)) = environment.texture_in(bank.into(), offset.into()) else {
            let at = self.offset;
            return Err(Error::Other(format!(
                "the shader reads a texture at {at:#x}, and c[{bank:#x}][{offset:#x}] has none"
            )));
        };
        if kind == TextureKind::Buffer {
            return Err(unsupported(self.offset, instruction));
        }
        Ok(Texture { bank, offset, kind, texel, depth: false })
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
    /// first of its two in the lower half, as in Lichii.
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
