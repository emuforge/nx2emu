//! Maxwell integer, bitfield, logic, shift, predicate, move, select, LEA, and video translators.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/`.

mod bitfield_extract;
mod bitfield_insert;
mod condition_code_set;
mod find_leading_one;
mod integer_add;
mod integer_add_three_input;
mod integer_byte_permute;
mod integer_compare;
mod integer_compare_and_set;
mod integer_funnel_shift;
mod integer_minimum_maximum;
mod integer_popcount;
mod integer_scaled_add;
mod integer_set_predicate;
mod integer_shift_left;
mod integer_shift_right;
mod integer_short_multiply_add;
mod integer_to_integer_conversion;
mod load_effective_address;
mod logic_operation;
mod logic_operation_three_input;
mod move_predicate_to_register;
mod move_register;
mod move_register_to_predicate;
mod predicate_set_predicate;
mod predicate_set_register;
mod select_source_with_predicate;
mod video_minimum_maximum;
mod video_multiply_add;
mod video_set_predicate;
