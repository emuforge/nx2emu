//! SSA Intermediate Representation (ported 1:1 from the upstream reference `frontend/ir/`).

pub mod abstract_syntax_list;
pub mod attribute;
pub mod basic_block;
pub mod breadth_first_search;
pub mod condition;
pub mod flow_test;
pub mod ir_emitter;
pub mod modifiers;
pub mod opcodes;
pub mod patch;
pub mod post_order;
pub mod pred;
pub mod program;
pub mod reg;
pub mod ty;
pub mod value;

pub use abstract_syntax_list::{AbstractSyntaxList, AbstractSyntaxNode};
pub use attribute::{Attribute, NUM_FIXED_FNC_TEXTURE, NUM_GENERICS};
pub use basic_block::{Block, BlockInstIter, BlockInstRevIter, BlockList, IrArena, SsaVariable};
pub use breadth_first_search::{breadth_first_search, breadth_first_search_pruned};
pub use condition::Condition;
pub use flow_test::FlowTest;
pub use ir_emitter::IREmitter;
pub use modifiers::{FmzMode, FpControl, FpRounding, TextureInstInfo};
pub use opcodes::{NUM_OPCODES, Opcode, arg_type_of, name_of as opcode_name, num_args_of, type_of};
pub use patch::Patch;
pub use post_order::post_order;
pub use pred::{NUM_PREDS, NUM_USER_PREDS, Pred};
pub use program::{Program, dump_program};
pub use reg::{NUM_REGS, NUM_USER_REGS, Reg};
pub use ty::Type;
pub use value::{
    AssociatedInsts, BlockRef, F16, F16F32F64, F32, F32F64, F64, Inst, InstRef, U1, U8,
    U8U16U32U64, U16, U16U32U64, U32, U32U64, U64, UAny, Value,
};
