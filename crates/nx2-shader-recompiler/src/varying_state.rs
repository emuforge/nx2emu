//! Per-stage varying attribute bitmask (ported from upstream `varying_state.h`).

use crate::frontend::ir::attribute::{Attribute, NUM_FIXED_FNC_TEXTURE};

/// 512-bit mask tracking which IR attributes are loaded, stored, or passed through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VaryingState {
    pub mask: [u64; 8],
}

impl VaryingState {
    /// Sets or clears the bit for `attribute`.
    pub fn set(&mut self, attribute: Attribute, state: bool) {
        self.set_raw(attribute.as_usize(), state);
    }

    /// Sets or clears bit `index` (`0..512`).
    pub fn set_raw(&mut self, index: usize, state: bool) {
        let word = index >> 6;
        let bit = 1u64 << (index & 63);
        if state {
            self.mask[word] |= bit;
        } else {
            self.mask[word] &= !bit;
        }
    }

    /// Returns whether `attribute` is set.
    #[must_use]
    pub const fn get(&self, attribute: Attribute) -> bool {
        self.get_raw(attribute.as_usize())
    }

    /// Returns whether raw bit `index` (`0..512`) is set.
    #[must_use]
    pub const fn get_raw(&self, index: usize) -> bool {
        let word = index >> 6;
        let bit = 1u64 << (index & 63);
        (self.mask[word] & bit) != 0
    }

    /// Bitwise OR assignment from another `VaryingState`.
    pub fn bitor_assign(&mut self, rhs: &Self) {
        for i in 0..8 {
            self.mask[i] |= rhs.mask[i];
        }
    }

    /// Returns true if any of the 4 consecutive components starting at `base` is set.
    #[must_use]
    pub const fn any_component(&self, base: Attribute) -> bool {
        let i = base.as_usize();
        self.get_raw(i) || self.get_raw(i + 1) || self.get_raw(i + 2) || self.get_raw(i + 3)
    }

    /// Returns true if all 4 consecutive components starting at `base` are set.
    #[must_use]
    pub const fn all_components(&self, base: Attribute) -> bool {
        let i = base.as_usize();
        self.get_raw(i) && self.get_raw(i + 1) && self.get_raw(i + 2) && self.get_raw(i + 3)
    }

    /// Returns true if either all 4 components are set or none of them are set.
    #[must_use]
    pub const fn is_uniform(&self, base: Attribute) -> bool {
        self.any_component(base) == self.all_components(base)
    }

    /// Returns whether generic `index` (`0..32`), `component` (`0..4`) is set.
    #[must_use]
    pub const fn generic(&self, index: usize, component: usize) -> bool {
        self.get_raw(Attribute::Generic0X.as_usize() + index * 4 + component)
    }

    /// Returns whether any component of generic `index` (`0..32`) is set.
    #[must_use]
    pub const fn any_generic(&self, index: usize) -> bool {
        self.generic(index, 0)
            || self.generic(index, 1)
            || self.generic(index, 2)
            || self.generic(index, 3)
    }

    /// Returns true if any clip distance (`0..8`) is set.
    #[must_use]
    pub const fn clip_distances(&self) -> bool {
        self.any_component(Attribute::ClipDistance0) || self.any_component(Attribute::ClipDistance4)
    }

    /// Returns true if any fixed-function legacy varying (color, fog, texcoord) is set.
    #[must_use]
    pub const fn legacy(&self) -> bool {
        self.any_component(Attribute::ColorFrontDiffuseR)
            || self.any_component(Attribute::ColorFrontSpecularR)
            || self.any_component(Attribute::ColorBackDiffuseR)
            || self.any_component(Attribute::ColorBackSpecularR)
            || self.fixed_function_texture()
            || self.get(Attribute::FogCoordinate)
    }

    /// Returns true if any fixed-function texture coordinate (`0..10`) is set.
    #[must_use]
    pub const fn fixed_function_texture(&self) -> bool {
        let mut index = 0;
        while index < NUM_FIXED_FNC_TEXTURE {
            if self.any_component(Attribute::FixedFncTexture0S.add(index * 4)) {
                return true;
            }
            index += 1;
        }
        false
    }
}
