//! Programs of a host that draws with more or fewer pixels than the console. after the reference `RescalingPass`
//! (`shader_recompiler/ir_opt/rescaling_pass.cpp`) and its push constants (`backend/spirv/spirv_emit_context.cpp`).
//!
//! What a program knows about pixels stays the console's: where a pixel is, how large a texture is and which texel is read.
//! Whether a texture is scaled is a bit that the draw pushes.
//!
//! One difference: the upstream reference takes the bits of a position that goes through a shuffle for a whole number, and multiplies that.
//! Here a position is divided before the shuffle, as everywhere else.

use super::{Id, PUSHED, Writer, op, put};
use crate::ir::{Input, Op};
use crate::{Resource, Stage, TextureKind};

/// Words of a bit for each texture, and for each image behind them. Then comes the factor.
const TEXTURE_WORDS: u32 = 4;
const IMAGE_WORDS: u32 = 2;

/// The scale of what a host draws, for a program's translation. The words that a draw pushes are four with a bit for each texture
/// that is scaled, two with one for each image, and behind them, but not for compute programs, how many of the console's pixels
/// one of the bound targets' is, as a float.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rescaling {
    /// Sizes are multiplied by this,
    pub up_scale: u32,
    /// and then shifted to the right by this.
    pub down_shift: u32,
    /// The bit of the program's first texture. Its others follow in the order of [`Translation::resources`](crate::Translation::resources).
    pub first_texture: u32,
    /// The same for its first image.
    pub first_image: u32,
}

impl Rescaling {
    fn up_factor(self) -> f32 {
        self.up_scale as f32 / (1_u32 << self.down_shift) as f32
    }
    fn down_factor(self) -> f32 {
        (1_u32 << self.down_shift) as f32 / self.up_scale as f32
    }
}

/// `IsTextureTypeRescalable`
fn is_rescalable(kind: TextureKind) -> bool {
    matches!(kind, TextureKind::D2 | TextureKind::D2Array | TextureKind::D2Rect)
}

impl Writer<'_> {
    pub(super) fn float_constant(&mut self, value: f32) -> Id {
        let float = self.float();
        self.global(op::Constant, &[float, value.to_bits()])
    }

    /// `DefineRescalingInputPushConstant`
    pub(super) fn rescaling_words(&mut self) -> Id {
        if let Some(variable) = self.rescaling_words {
            return variable;
        }
        if self.host.bindless_bda {
            let variable = self.unified_pushed_var();
            self.rescaling_words = Some(variable);
            return variable;
        }
        let (int, float) = (self.int(), self.float());
        // These types have a layout, so they are not those that other variables share.
        let [textures, images] = [TEXTURE_WORDS, IMAGE_WORDS].map(|count| {
            let count = self.number(count);
            let array = self.id();
            put(&mut self.globals, op::TypeArray, &[array, int, count]);
            put(&mut self.decorations, op::Decorate, &[array, 6, 4]);
            array
        });
        let block = self.id();
        let mut members = vec![textures, images];
        if self.stage != Stage::Compute {
            members.push(float);
        }
        put(&mut self.globals, op::TypeStruct, &[&[block], &members[..]].concat());
        put(&mut self.decorations, op::Decorate, &[block, 2]);
        let start = self.host.push_constants_at;
        let offsets = [0, 4 * TEXTURE_WORDS, 4 * (TEXTURE_WORDS + IMAGE_WORDS)];
        for (member, offset) in (0..members.len() as u32).zip(offsets) {
            put(&mut self.decorations, op::MemberDecorate, &[block, member, 35, start + offset]);
        }
        let variable = self.pushed(block);
        self.rescaling_words = Some(variable);
        variable
    }

    /// A variable of push constants.
    pub(super) fn pushed(&mut self, block: Id) -> Id {
        let kind = self.pointer(PUSHED, block);
        let variable = self.id();
        put(&mut self.globals, op::Variable, &[kind, variable, PUSHED]);
        self.others.push(variable);
        variable
    }

    /// `ResolutionDownFactor`
    fn down_factor(&mut self) -> Id {
        self.reads_rescaling = true;
        let float = self.float();
        let (words, member) = (self.rescaling_words(), self.number(2));
        let kind = self.pointer(PUSHED, float);
        let at = self.emit(op::AccessChain, kind, &[words, member]);
        self.emit(op::Load, float, &[at])
    }

    /// `IsScaled`: a bit of a member of the words
    fn is_scaled(&mut self, member: u32, bit: u32) -> Id {
        let int = self.int();
        let count = if member == 0 { TEXTURE_WORDS } else { IMAGE_WORDS };
        if bit / 32 >= count {
            let truth = self.truth();
            return self.global(op::ConstantFalse, &[truth]);
        }
        self.reads_rescaling = true;
        let words = self.rescaling_words();
        let [member, word, bit] = [member, bit / 32, 1 << (bit % 32)].map(|x| self.number(x));
        let kind = self.pointer(PUSHED, int);
        let at = self.emit(op::AccessChain, kind, &[words, member, word]);
        let word = self.emit(op::Load, int, &[at]);
        let bit = self.on_ints(op::BitwiseAnd, &[word, bit]);
        let zero = self.number(0);
        self.on_truths(op::INotEqual, &[bit, zero])
    }

    /// `IsTextureScaled`, of a texture that is bound
    fn is_texture_scaled(&mut self, number: u16, rescaling: Rescaling) -> Id {
        let texture = self.program.textures[usize::from(number)];
        let is_this = |resource: &Resource| {
            matches!(*resource, Resource::Texture { bank, offset, kind, depth, .. }
                if (bank, offset) == (texture.bank.into(), texture.offset.into())
                    && (kind, depth) == (texture.kind, texture.depth))
        };
        let is_texture = |resource: &&Resource| matches!(resource, Resource::Texture { kind, .. } if *kind != TextureKind::Buffer);
        let before = self.resources.iter().take_while(|&resource| !is_this(resource));
        let bit = rescaling.first_texture + before.filter(is_texture).count() as u32;
        self.is_scaled(0, bit)
    }

    /// `IsImageScaled`, of an image that is bound
    fn is_image_scaled(&mut self, number: u16, rescaling: Rescaling) -> Id {
        let image = self.program.images[usize::from(number)];
        let is_this = |resource: &Resource| {
            matches!(*resource, Resource::Image { bank, offset, kind, .. }
                if (bank, offset, kind) == (image.bank.into(), image.offset.into(), image.kind))
        };
        let is_image = |resource: &&Resource| matches!(resource, Resource::Image { kind, .. } if *kind != TextureKind::Buffer);
        let before = self.resources.iter().take_while(|&resource| !is_this(resource));
        let bit = rescaling.first_image + before.filter(is_image).count() as u32;
        self.is_scaled(1, bit)
    }

    /// `PatchFragCoord`: a component of the pixel's place, as bits
    pub(super) fn rescaled_position(&mut self, place: u8, bits: Id) -> Id {
        if self.host.rescaling.is_none()
            || self.stage != Stage::Fragment
            || !matches!(place, 28 | 29)
        {
            return bits;
        }
        let float = self.float();
        let factor = self.down_factor();
        let place = self.emit(op::Bitcast, float, &[bits]);
        let place = self.emit(op::FMul, float, &[place, factor]);
        self.on_ints(op::Bitcast, &[place])
    }

    /// `PatchPointSize`
    pub(super) fn rescaled_point_size(&mut self, bits: Id) -> Id {
        if self.host.rescaling.is_none() {
            return bits;
        }
        let float = self.float();
        let (factor, one) = (self.down_factor(), self.float_constant(1.0));
        let factor = self.emit(op::FDiv, float, &[one, factor]);
        let size = self.emit(op::Bitcast, float, &[bits]);
        let size = self.emit(op::FMul, float, &[size, factor]);
        self.on_ints(op::Bitcast, &[size])
    }

    /// `Scale`: a coordinate or an offset in the host's texels
    fn scale(&mut self, rescaling: Rescaling, is_scaled: Id, value: Id) -> Id {
        let mut scaled = value;
        if rescaling.up_scale != 1 {
            let by = self.number(rescaling.up_scale);
            scaled = self.on_ints(op::IMul, &[scaled, by]);
        }
        if rescaling.down_shift != 0 {
            let by = self.number(rescaling.down_shift);
            scaled = self.on_ints(op::ShiftRightArithmetic, &[scaled, by]);
        }
        self.on_ints(op::Select, &[is_scaled, scaled, value])
    }

    /// `SubScale`: the same in a pixel program, where each of the host's pixels takes the texel at its own place inside of the
    /// console's
    fn sub_scale(&mut self, rescaling: Rescaling, is_scaled: Id, value: Id, axis: u8) -> Id {
        let float = self.float();
        let [up, down] =
            [rescaling.up_factor(), rescaling.down_factor()].map(|x| self.float_constant(x));
        let base = self.emit(op::ConvertUToF, float, &[value]);
        let base = self.emit(op::FMul, float, &[base, up]);
        let pixel = self.attribute(28 + axis, Op::Input(Input::Quad));
        let pixel = self.emit(op::Bitcast, float, &[pixel]);
        let whole = self.emit(op::FMul, float, &[pixel, down]);
        let whole = self.library(float, 8, &[whole]);
        let whole = self.emit(op::FMul, float, &[up, whole]);
        let more = self.emit(op::FSub, float, &[pixel, whole]);
        let place = self.emit(op::FAdd, float, &[base, more]);
        let place = self.on_ints(op::ConvertFToU, &[place]);
        self.on_ints(op::Select, &[is_scaled, place, value])
    }

    fn scale_place(&mut self, rescaling: Rescaling, is_scaled: Id, place: &mut [Id]) {
        for (axis, part) in (0..2).zip(place) {
            *part = if self.stage == Stage::Fragment {
                self.sub_scale(rescaling, is_scaled, *part, axis)
            } else {
                self.scale(rescaling, is_scaled, *part)
            };
        }
    }

    /// `SubScaleImageFetch` and `PatchImageFetch`: changes the place of a texel, and adds the offsets to it. Whether it did.
    pub(super) fn rescale_texel(
        &mut self,
        number: u16,
        offsets: [i8; 3],
        place: &mut [Id],
    ) -> bool {
        let Some(rescaling) = self.host.rescaling else { return false };
        if !is_rescalable(self.program.textures[usize::from(number)].kind) {
            return false;
        }
        let is_scaled = self.is_texture_scaled(number, rescaling);
        self.scale_place(rescaling, is_scaled, place);
        if offsets != [0; 3] {
            for (part, offset) in place.iter_mut().zip(&offsets[..2]) {
                let offset = self.number(i32::from(*offset) as u32);
                let offset = self.scale(rescaling, is_scaled, offset);
                *part = self.on_ints(op::IAdd, &[*part, offset]);
            }
        }
        true
    }

    /// `SubScaleImageRead` and `PatchImageRead`. Writes and atomic operations are left as they are.
    pub(super) fn rescale_image_read(&mut self, number: u16, place: &mut [Id]) {
        let Some(rescaling) = self.host.rescaling else { return };
        if is_rescalable(self.program.images[usize::from(number)].kind) {
            let is_scaled = self.is_image_scaled(number, rescaling);
            self.scale_place(rescaling, is_scaled, place);
        }
    }

    /// `PatchImageQueryDimensions`: the width or height that the console's texture has
    pub(super) fn rescaled_size(&mut self, number: u16, axis: u8, size: Id) -> Id {
        let Some(rescaling) = self.host.rescaling else { return size };
        if axis > 1 || !is_rescalable(self.program.textures[usize::from(number)].kind) {
            return size;
        }
        let is_scaled = self.is_texture_scaled(number, rescaling);
        // `DownScale`
        let mut scaled = size;
        if rescaling.down_shift != 0 {
            let by = self.number(rescaling.down_shift);
            scaled = self.on_ints(op::ShiftLeftLogical, &[scaled, by]);
        }
        if rescaling.up_scale != 1 {
            let by = self.number(rescaling.up_scale);
            scaled = self.on_ints(op::UDiv, &[scaled, by]);
        }
        self.on_ints(op::Select, &[is_scaled, scaled, size])
    }
}
