//! Reading textures.

use super::{Code, Error, Field, Lift, isa, unsupported};
use crate::ir::{Op, Sampling, Texture};
use crate::isa::Instruction;
use crate::{Environment, Stage, TextureKind};

impl Lift {
    /// `TEX` and `TLD` of a 2D texture whose handle is in a constant buffer.
    ///
    /// With `SCR`, two operands are one in A and one in B, and three are two in A and one in B. This rests on Lichii.
    pub(super) fn texture(
        &mut self,
        instruction: &Instruction,
        environment: &mut dyn Environment,
    ) -> Result<(), Error> {
        let error = || unsupported(self.offset, instruction);
        let others = [Field::TexelOffsets, Field::Depth, Field::Half, Field::Clamp, Field::Samples];
        let refused = !instruction.flag(Field::Scalar)
            || instruction.named(Field::Dimension) != Some("2D")
            || others.iter().any(|&field| instruction.flag(field))
            || Self::writes(instruction, Field::PredicateOut);
        let handle = instruction.source(Field::Handle).map(|source| source.value);
        let Some(isa::Value::Constant { bank, offset }) = handle.filter(|_| !refused) else {
            return Err(error());
        };
        let fetches = instruction.op() == Code::Tld;
        // Only pixels have neighbours to take a level from.
        let is_pixel = self.stage == Stage::Fragment && !instruction.flag(Field::NonDivergent);
        let (how, has_level) = match instruction.named(Field::Lod).unwrap_or_default() {
            "" if !fetches && is_pixel => (Sampling::Automatic, false),
            "LB" if !fetches && is_pixel => (Sampling::Bias, true),
            "LZ" if fetches => (Sampling::Texel, false),
            "LL" if fetches => (Sampling::Texel, true),
            "LZ" => (Sampling::Level, false),
            "LL" => (Sampling::Level, true),
            _ => return Err(error()),
        };
        let bound = environment.texture_in(bank.into(), offset.into());
        let Some((TextureKind::D2, texel)) = bound else {
            return Err(Error::Other(format!(
                "the shader at {:#x} reads a 2D texture, and c[{bank:#x}][{offset:#x}] has {bound:?}",
                self.offset
            )));
        };
        let texture = Texture { bank, offset, kind: TextureKind::D2, texel };
        let known = self.program.textures.iter().position(|other| *other == texture);
        let at = known.unwrap_or_else(|| {
            self.program.textures.push(texture);
            self.program.textures.len() - 1
        });

        let mut arguments = vec![self.plain(instruction, Field::A, 0)?];
        if has_level {
            arguments.push(self.plain(instruction, Field::A, 1)?);
        }
        arguments.push(self.plain(instruction, Field::B, 0)?);
        if !has_level && how != Sampling::Automatic {
            arguments.push(self.number(0));
        }
        // The first two components go to one place and the others to another, if there is one.
        let mask = instruction.value(Field::Components).unwrap_or_default();
        let mut values = Vec::new();
        for component in (0..4).filter(|component| mask >> component & 1 != 0) {
            let sample = Op::Sample { texture: at as u16, how, component };
            values.push(self.emit(sample, &arguments));
        }
        let second = match instruction.source(Field::Destination2).map(|source| source.value) {
            Some(isa::Value::Register(255)) | None => None,
            Some(isa::Value::Register(number)) => Some(usize::from(number)),
            _ => return Err(unsupported(self.offset, instruction)),
        };
        if values.is_empty() || (values.len() > 2) != second.is_some() {
            return Err(unsupported(self.offset, instruction));
        }
        let more = values.split_off(values.len().min(2));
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
