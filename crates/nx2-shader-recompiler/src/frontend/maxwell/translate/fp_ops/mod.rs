//! Maxwell floating-point, double-precision, half-precision, and conversion instruction translators.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/`:
//! - `double_add.cpp`, `double_compare_and_set.cpp`, `double_fused_multiply_add.cpp`,
//!   `double_min_max.cpp`, `double_multiply.cpp`, `double_set_predicate.cpp`
//! - `floating_point_add.cpp`, `floating_point_compare.cpp`, `floating_point_compare_and_set.cpp`,
//!   `floating_point_conversion_floating_point.cpp`, `floating_point_conversion_integer.cpp`,
//!   `floating_point_fused_multiply_add.cpp`, `floating_point_min_max.cpp`,
//!   `floating_point_multi_function.cpp`, `floating_point_multiply.cpp`,
//!   `floating_point_range_reduction.cpp`, `floating_point_set_predicate.cpp`,
//!   `floating_point_swizzled_add.cpp`
//! - `half_floating_point_add.cpp`, `half_floating_point_fused_multiply_add.cpp`,
//!   `half_floating_point_multiply.cpp`, `half_floating_point_set.cpp`,
//!   `half_floating_point_set_predicate.cpp`
//! - `integer_floating_point_conversion.cpp`

mod double_ops;
mod fp_arith;
mod fp_compare;
mod fp_convert;
mod half_ops;
