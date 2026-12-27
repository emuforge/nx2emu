//! Maxwell texture and surface instruction translators.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/`:
//! - `surface_atomic_operations.cpp`
//! - `surface_load_store.cpp`
//! - `texture_fetch.cpp`
//! - `texture_fetch_swizzled.cpp`
//! - `texture_gather.cpp`
//! - `texture_gather_swizzled.cpp`
//! - `texture_gradient.cpp`
//! - `texture_load.cpp`
//! - `texture_load_swizzled.cpp`
//! - `texture_mipmap_level.cpp`
//! - `texture_query.cpp`

mod surface_atomic_operations;
mod surface_load_store;
mod texture_fetch;
mod texture_fetch_swizzled;
mod texture_gather;
mod texture_gather_swizzled;
mod texture_gradient;
mod texture_load;
mod texture_load_swizzled;
mod texture_mipmap_level;
mod texture_query;

use crate::frontend::ir::Reg;

/// Post-increments an IR register, returning its previous value.
///
/// Mirrors the reference `IR::Reg::operator++(int)`: `RZ` stays `RZ`, and overflowing
/// past `R254` triggers a logic error via [`Reg::offset`].
#[inline]
pub(super) fn post_inc_reg(reg: &mut Reg) -> Reg {
    let prev = *reg;
    *reg = reg.offset(1);
    prev
}
