//! Global memory to storage buffer lowering pass
//! (ported 1:1 from the upstream reference `ir_opt/global_memory_to_storage_buffer_pass.cpp`).

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use crate::environment::Environment;
use crate::exception::{throw_invalid_argument, throw_not_implemented};
use crate::frontend::ir::abstract_syntax_list::AbstractSyntaxNode;
use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::breadth_first_search::breadth_first_search_pruned;
use crate::frontend::ir::ir_emitter::IREmitter;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::ty::Type;
use crate::frontend::ir::value::{BlockRef, InstRef, U32, Value};
use crate::host_translate_info::HostTranslateInfo;
use crate::shader_info::{Info, StorageBufferDescriptor};
use crate::stage::Stage;
use crate::storage_write_extent::{StorageWriteExtent, merge_storage_write_extent};

#[inline]
const fn is_aligned(value: u32, alignment: u32) -> bool {
    (value & (alignment - 1)) == 0
}

/// Sorted flat set backed by a `Vec`, providing deterministic sorted iteration and O(log n)
/// membership / index queries matching `boost::container::flat_set`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FlatSet<T> {
    items: Vec<T>,
}

impl<T> Default for FlatSet<T> {
    fn default() -> Self {
        Self { items: Vec::new() }
    }
}

impl<T: Ord> FlatSet<T> {
    fn insert(&mut self, value: T) -> bool {
        match self.items.binary_search(&value) {
            Ok(_) => false,
            Err(pos) => {
                self.items.insert(pos, value);
                true
            }
        }
    }

    fn contains(&self, value: &T) -> bool {
        self.items.binary_search(value).is_ok()
    }

    fn index_of(&self, value: &T) -> Option<usize> {
        self.items.binary_search(value).ok()
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn iter(&self) -> std::slice::Iter<'_, T> {
        self.items.iter()
    }

    fn extend_from(&mut self, other: &Self)
    where
        T: Copy,
    {
        for &item in &other.items {
            self.insert(item);
        }
    }
}

/// Address in constant buffers to the storage buffer descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct StorageBufferAddr {
    index: u32,
    offset: u32,
    /// Offset of the buffer pointer in the memory the constant buffer pointer points to.
    indirect: u32,
    is_bindless_cbuf: bool,
}

impl StorageBufferAddr {
    const fn new(index: u32, offset: u32) -> Self {
        Self { index, offset, indirect: u32::MAX, is_bindless_cbuf: false }
    }

    const fn with_indirect(index: u32, offset: u32, indirect: u32) -> Self {
        Self { index, offset, indirect, is_bindless_cbuf: false }
    }
}

/// Global memory instruction and the storage buffer it uses.
#[derive(Debug, Clone, Copy)]
struct StorageInst {
    storage_buffer: StorageBufferAddr,
    inst: InstRef,
    block: BlockRef,
}

/// Bias towards a certain range of constant buffers when looking for storage buffers.
#[derive(Debug, Clone, Copy)]
struct Bias {
    index: u32,
    offset_begin: u32,
    offset_end: u32,
    alignment: u32,
}

type StorageBufferSet = FlatSet<StorageBufferAddr>;
type StorageWritesSet = FlatSet<StorageBufferAddr>;

/// Slots `first + n * stride` of a pointer array read at a dynamic offset (stride is not zero).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PointerArray {
    first: StorageBufferAddr,
    stride: u32,
}

/// The pointers a native global access's address can come from, see `native_pointer_candidates`.
#[derive(Debug, Clone, Default)]
struct NativeCandidates {
    pointers: Vec<StorageBufferAddr>,
    /// Arrays the pointers were read from at a dynamic offset. The search takes their first slots
    /// only, and any slot is one the address can come from.
    arrays: Vec<PointerArray>,
    /// Every path of the address reaches one of the pointers. Otherwise a path goes through an
    /// instruction the search does not follow, or a table entry it left out, and can carry a
    /// pointer bound for another access.
    complete: bool,
    /// The access block the table holder search left phi inputs out for (see `allows_phi`).
    pruned_at: Option<BlockRef>,
}

/// A global access left for the backend to route among its own candidate buffers.
#[derive(Debug, Clone)]
struct RoutedAccess {
    inst: InstRef,
    buffers: StorageBufferSet,
    arrays: Vec<PointerArray>,
}

#[derive(Debug, Default)]
struct NativeSearchScratch {
    node_index: HashMap<InstRef, u32>,
    pending: Vec<InstRef>,
    /// 0 = not a source, 1 = source false, 2 = source true
    sources: Vec<u8>,
    load_global64_nodes: Vec<u32>,
    edge_begin: Vec<u32>,
    edges: Vec<u32>,
    /// True when any operand of a Phi/Select/Shuffle/Extract was an immediate (forces complete=false).
    has_immediate_arg: Vec<u8>,
    complete: Vec<u8>,
    foreign_queue: Vec<(u32, u8)>,
    foreign_seen: Vec<u8>,
    foreign_load: Vec<u8>,
}

struct StorageInfo {
    set: StorageBufferSet,
    to_replace: Vec<StorageInst>,
    writes: StorageWritesSet,
    /// Constant buffer words that step strided iterators, see `collect_iterator_words`.
    iterator_words: StorageBufferSet,
    /// Constant buffer pointers a global atomic uses as its address, see `collect_atomic_pointers`.
    atomic_pointers: StorageBufferSet,
    /// Track results by the instruction the search starts from, with and without the NVN bias:
    /// accesses through the same address share them, and a search can walk thousands of
    /// instructions (the IR does not change while storage buffers are collected).
    biased_tracks: HashMap<InstRef, Option<StorageBufferAddr>>,
    unbiased_tracks: HashMap<InstRef, Option<StorageBufferAddr>>,
    /// Instructions from which a search with (or without) the bias cannot succeed, so later
    /// searches from other addresses skip what failed ones walked.
    biased_exhausted: HashSet<InstRef>,
    unbiased_exhausted: HashSet<InstRef>,
    native_candidates: HashMap<InstRef, NativeCandidates>,
    native_scratch: NativeSearchScratch,
    /// Accesses left global whose candidates are complete and all bound.
    routed: Vec<RoutedAccess>,
    /// Native accesses whose candidates include slots of a dynamically indexed pointer array.
    native_dynamic: HashSet<InstRef>,
    /// A native access with several candidate pointers was left global.
    native_runtime_bounds: bool,
    /// Paired accesses bind the loaded pointers that compete with their pair; cleared when those
    /// leave too few bindings.
    bind_competing_loaded: bool,
    /// A paired access bound the loaded pointers that compete with its pair.
    competing_loaded_bound: bool,
    /// Pointer table entries reached through a phi or select of table pointers, or through a
    /// table pointer read from a dynamically indexed constant buffer array. They are bound only
    /// in the bindings the program's other storage buffers leave free (`table_budget`).
    tables_enabled: bool,
    tables_seen: bool,
    table_budget: usize,
    table_used: usize,
    /// The storage buffers the pass without table entries bound; bound again, they take nothing
    /// from `table_budget`, which they were left out of.
    counted: StorageBufferSet,
    table_candidates: Vec<StorageBufferAddr>,
    /// Buffers a store or atomic that stayed global may write to (at run time, at any offset).
    unbounded_writes: StorageBufferSet,
    /// A store or atomic stayed global without a buffer: it may land in any written buffer.
    untracked_writes: bool,
}

impl StorageInfo {
    fn new() -> Self {
        Self {
            set: StorageBufferSet::default(),
            to_replace: Vec::new(),
            writes: StorageWritesSet::default(),
            iterator_words: StorageBufferSet::default(),
            atomic_pointers: StorageBufferSet::default(),
            biased_tracks: HashMap::new(),
            unbiased_tracks: HashMap::new(),
            biased_exhausted: HashSet::new(),
            unbiased_exhausted: HashSet::new(),
            native_candidates: HashMap::new(),
            native_scratch: NativeSearchScratch::default(),
            routed: Vec::new(),
            native_dynamic: HashSet::new(),
            native_runtime_bounds: false,
            bind_competing_loaded: true,
            competing_loaded_bound: false,
            tables_enabled: false,
            tables_seen: false,
            table_budget: 0,
            table_used: 0,
            counted: StorageBufferSet::default(),
            table_candidates: Vec::new(),
            unbounded_writes: StorageBufferSet::default(),
            untracked_writes: false,
        }
    }
}

/// Returns true when the opcode is a global memory instruction.
const fn is_global_memory(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::LoadGlobalS8
            | Opcode::LoadGlobalU8
            | Opcode::LoadGlobalS16
            | Opcode::LoadGlobalU16
            | Opcode::LoadGlobal32
            | Opcode::LoadGlobal64
            | Opcode::LoadGlobal128
            | Opcode::WriteGlobalS8
            | Opcode::WriteGlobalU8
            | Opcode::WriteGlobalS16
            | Opcode::WriteGlobalU16
            | Opcode::WriteGlobal32
            | Opcode::WriteGlobal64
            | Opcode::WriteGlobal128
            | Opcode::GlobalAtomicIAdd32
            | Opcode::GlobalAtomicSMin32
            | Opcode::GlobalAtomicUMin32
            | Opcode::GlobalAtomicSMax32
            | Opcode::GlobalAtomicUMax32
            | Opcode::GlobalAtomicInc32
            | Opcode::GlobalAtomicDec32
            | Opcode::GlobalAtomicAnd32
            | Opcode::GlobalAtomicOr32
            | Opcode::GlobalAtomicXor32
            | Opcode::GlobalAtomicExchange32
            | Opcode::GlobalAtomicCompareExchange32
            | Opcode::GlobalAtomicIAdd64
            | Opcode::GlobalAtomicSMin64
            | Opcode::GlobalAtomicUMin64
            | Opcode::GlobalAtomicSMax64
            | Opcode::GlobalAtomicUMax64
            | Opcode::GlobalAtomicAnd64
            | Opcode::GlobalAtomicOr64
            | Opcode::GlobalAtomicXor64
            | Opcode::GlobalAtomicExchange64
            | Opcode::GlobalAtomicIAdd32x2
            | Opcode::GlobalAtomicSMin32x2
            | Opcode::GlobalAtomicUMin32x2
            | Opcode::GlobalAtomicSMax32x2
            | Opcode::GlobalAtomicUMax32x2
            | Opcode::GlobalAtomicAnd32x2
            | Opcode::GlobalAtomicOr32x2
            | Opcode::GlobalAtomicXor32x2
            | Opcode::GlobalAtomicExchange32x2
            | Opcode::GlobalAtomicAddF32
            | Opcode::GlobalAtomicAddF16x2
            | Opcode::GlobalAtomicAddF32x2
            | Opcode::GlobalAtomicMinF16x2
            | Opcode::GlobalAtomicMinF32x2
            | Opcode::GlobalAtomicMaxF16x2
            | Opcode::GlobalAtomicMaxF32x2
    )
}

/// Returns true when the backend can pick a global access's buffer among the bound ones at run time.
const fn is_runtime_routable(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::LoadGlobal32
            | Opcode::LoadGlobal64
            | Opcode::LoadGlobal128
            | Opcode::WriteGlobal32
            | Opcode::WriteGlobal64
            | Opcode::WriteGlobal128
            | Opcode::GlobalAtomicIAdd32
            | Opcode::GlobalAtomicUMax32
            | Opcode::GlobalAtomicCompareExchange32
    )
}

/// Returns true when the opcode writes or atomically modifies global memory.
const fn is_global_memory_write(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::WriteGlobalS8
            | Opcode::WriteGlobalU8
            | Opcode::WriteGlobalS16
            | Opcode::WriteGlobalU16
            | Opcode::WriteGlobal32
            | Opcode::WriteGlobal64
            | Opcode::WriteGlobal128
            | Opcode::GlobalAtomicIAdd32
            | Opcode::GlobalAtomicSMin32
            | Opcode::GlobalAtomicUMin32
            | Opcode::GlobalAtomicSMax32
            | Opcode::GlobalAtomicUMax32
            | Opcode::GlobalAtomicInc32
            | Opcode::GlobalAtomicDec32
            | Opcode::GlobalAtomicAnd32
            | Opcode::GlobalAtomicOr32
            | Opcode::GlobalAtomicXor32
            | Opcode::GlobalAtomicExchange32
            | Opcode::GlobalAtomicCompareExchange32
            | Opcode::GlobalAtomicIAdd64
            | Opcode::GlobalAtomicSMin64
            | Opcode::GlobalAtomicUMin64
            | Opcode::GlobalAtomicSMax64
            | Opcode::GlobalAtomicUMax64
            | Opcode::GlobalAtomicAnd64
            | Opcode::GlobalAtomicOr64
            | Opcode::GlobalAtomicXor64
            | Opcode::GlobalAtomicExchange64
            | Opcode::GlobalAtomicIAdd32x2
            | Opcode::GlobalAtomicSMin32x2
            | Opcode::GlobalAtomicUMin32x2
            | Opcode::GlobalAtomicSMax32x2
            | Opcode::GlobalAtomicUMax32x2
            | Opcode::GlobalAtomicAnd32x2
            | Opcode::GlobalAtomicOr32x2
            | Opcode::GlobalAtomicXor32x2
            | Opcode::GlobalAtomicExchange32x2
            | Opcode::GlobalAtomicAddF32
            | Opcode::GlobalAtomicAddF16x2
            | Opcode::GlobalAtomicAddF32x2
            | Opcode::GlobalAtomicMinF16x2
            | Opcode::GlobalAtomicMinF32x2
            | Opcode::GlobalAtomicMaxF16x2
            | Opcode::GlobalAtomicMaxF32x2
    )
}

/// Returns true when the opcode is a storage buffer access instruction taking a binding at arg 0.
const fn is_storage_memory(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::LoadStorageU8
            | Opcode::LoadStorageS8
            | Opcode::LoadStorageU16
            | Opcode::LoadStorageS16
            | Opcode::LoadStorage32
            | Opcode::LoadStorage64
            | Opcode::LoadStorage128
            | Opcode::WriteStorageU8
            | Opcode::WriteStorageS8
            | Opcode::WriteStorageU16
            | Opcode::WriteStorageS16
            | Opcode::WriteStorage32
            | Opcode::WriteStorage64
            | Opcode::WriteStorage128
            | Opcode::StorageAtomicIAdd32
            | Opcode::StorageAtomicSMin32
            | Opcode::StorageAtomicUMin32
            | Opcode::StorageAtomicSMax32
            | Opcode::StorageAtomicUMax32
            | Opcode::StorageAtomicInc32
            | Opcode::StorageAtomicDec32
            | Opcode::StorageAtomicAnd32
            | Opcode::StorageAtomicOr32
            | Opcode::StorageAtomicXor32
            | Opcode::StorageAtomicExchange32
            | Opcode::StorageAtomicCompareExchange32
            | Opcode::StorageAtomicIAdd64
            | Opcode::StorageAtomicSMin64
            | Opcode::StorageAtomicUMin64
            | Opcode::StorageAtomicSMax64
            | Opcode::StorageAtomicUMax64
            | Opcode::StorageAtomicAnd64
            | Opcode::StorageAtomicOr64
            | Opcode::StorageAtomicXor64
            | Opcode::StorageAtomicExchange64
            | Opcode::StorageAtomicIAdd32x2
            | Opcode::StorageAtomicSMin32x2
            | Opcode::StorageAtomicUMin32x2
            | Opcode::StorageAtomicSMax32x2
            | Opcode::StorageAtomicUMax32x2
            | Opcode::StorageAtomicAnd32x2
            | Opcode::StorageAtomicOr32x2
            | Opcode::StorageAtomicXor32x2
            | Opcode::StorageAtomicExchange32x2
            | Opcode::StorageAtomicAddF32
            | Opcode::StorageAtomicAddF16x2
            | Opcode::StorageAtomicAddF32x2
            | Opcode::StorageAtomicMinF16x2
            | Opcode::StorageAtomicMinF32x2
            | Opcode::StorageAtomicMaxF16x2
            | Opcode::StorageAtomicMaxF32x2
    )
}

/// Converts a global memory opcode to its storage buffer equivalent.
fn global_to_storage(opcode: Opcode) -> Opcode {
    match opcode {
        Opcode::LoadGlobalS8 => Opcode::LoadStorageS8,
        Opcode::LoadGlobalU8 => Opcode::LoadStorageU8,
        Opcode::LoadGlobalS16 => Opcode::LoadStorageS16,
        Opcode::LoadGlobalU16 => Opcode::LoadStorageU16,
        Opcode::LoadGlobal32 => Opcode::LoadStorage32,
        Opcode::LoadGlobal64 => Opcode::LoadStorage64,
        Opcode::LoadGlobal128 => Opcode::LoadStorage128,
        Opcode::WriteGlobalS8 => Opcode::WriteStorageS8,
        Opcode::WriteGlobalU8 => Opcode::WriteStorageU8,
        Opcode::WriteGlobalS16 => Opcode::WriteStorageS16,
        Opcode::WriteGlobalU16 => Opcode::WriteStorageU16,
        Opcode::WriteGlobal32 => Opcode::WriteStorage32,
        Opcode::WriteGlobal64 => Opcode::WriteStorage64,
        Opcode::WriteGlobal128 => Opcode::WriteStorage128,
        Opcode::GlobalAtomicIAdd32 => Opcode::StorageAtomicIAdd32,
        Opcode::GlobalAtomicSMin32 => Opcode::StorageAtomicSMin32,
        Opcode::GlobalAtomicUMin32 => Opcode::StorageAtomicUMin32,
        Opcode::GlobalAtomicSMax32 => Opcode::StorageAtomicSMax32,
        Opcode::GlobalAtomicUMax32 => Opcode::StorageAtomicUMax32,
        Opcode::GlobalAtomicInc32 => Opcode::StorageAtomicInc32,
        Opcode::GlobalAtomicDec32 => Opcode::StorageAtomicDec32,
        Opcode::GlobalAtomicAnd32 => Opcode::StorageAtomicAnd32,
        Opcode::GlobalAtomicOr32 => Opcode::StorageAtomicOr32,
        Opcode::GlobalAtomicXor32 => Opcode::StorageAtomicXor32,
        Opcode::GlobalAtomicExchange32 => Opcode::StorageAtomicExchange32,
        Opcode::GlobalAtomicCompareExchange32 => Opcode::StorageAtomicCompareExchange32,
        Opcode::GlobalAtomicIAdd64 => Opcode::StorageAtomicIAdd64,
        Opcode::GlobalAtomicSMin64 => Opcode::StorageAtomicSMin64,
        Opcode::GlobalAtomicUMin64 => Opcode::StorageAtomicUMin64,
        Opcode::GlobalAtomicSMax64 => Opcode::StorageAtomicSMax64,
        Opcode::GlobalAtomicUMax64 => Opcode::StorageAtomicUMax64,
        Opcode::GlobalAtomicAnd64 => Opcode::StorageAtomicAnd64,
        Opcode::GlobalAtomicOr64 => Opcode::StorageAtomicOr64,
        Opcode::GlobalAtomicXor64 => Opcode::StorageAtomicXor64,
        Opcode::GlobalAtomicExchange64 => Opcode::StorageAtomicExchange64,
        Opcode::GlobalAtomicIAdd32x2 => Opcode::StorageAtomicIAdd32x2,
        Opcode::GlobalAtomicSMin32x2 => Opcode::StorageAtomicSMin32x2,
        Opcode::GlobalAtomicUMin32x2 => Opcode::StorageAtomicUMin32x2,
        Opcode::GlobalAtomicSMax32x2 => Opcode::StorageAtomicSMax32x2,
        Opcode::GlobalAtomicUMax32x2 => Opcode::StorageAtomicUMax32x2,
        Opcode::GlobalAtomicAnd32x2 => Opcode::StorageAtomicAnd32x2,
        Opcode::GlobalAtomicOr32x2 => Opcode::StorageAtomicOr32x2,
        Opcode::GlobalAtomicXor32x2 => Opcode::StorageAtomicXor32x2,
        Opcode::GlobalAtomicExchange32x2 => Opcode::StorageAtomicExchange32x2,
        Opcode::GlobalAtomicAddF32 => Opcode::StorageAtomicAddF32,
        Opcode::GlobalAtomicAddF16x2 => Opcode::StorageAtomicAddF16x2,
        Opcode::GlobalAtomicMinF16x2 => Opcode::StorageAtomicMinF16x2,
        Opcode::GlobalAtomicMaxF16x2 => Opcode::StorageAtomicMaxF16x2,
        Opcode::GlobalAtomicAddF32x2 => Opcode::StorageAtomicAddF32x2,
        Opcode::GlobalAtomicMinF32x2 => Opcode::StorageAtomicMinF32x2,
        Opcode::GlobalAtomicMaxF32x2 => Opcode::StorageAtomicMaxF32x2,
        _ => throw_invalid_argument(format!("Invalid global memory opcode {opcode}")),
    }
}

/// Returns true when a storage buffer address satisfies a bias.
fn meets_bias(storage_buffer: StorageBufferAddr, bias: Bias) -> bool {
    storage_buffer.index == bias.index
        && (bias.offset_begin..bias.offset_end).contains(&storage_buffer.offset)
}

#[derive(Debug, Clone, Copy)]
struct LowAddrInfo {
    value: U32,
    high: U32,
    imm_offset: i32,
}

/// Tries to track the first 32 bits of a global memory instruction.
fn track_low_address(arena: &IrArena, inst: InstRef) -> Option<LowAddrInfo> {
    // The first argument is the low-level GPU pointer to the global memory instruction.
    let addr = arena.inst(inst).arg(0);
    if addr.is_immediate(arena) {
        return None;
    }
    // This address is expected to be a PackUint2x32, an IAdd64, or a CompositeConstructU32x2.
    let mut addr_inst = addr.inst_recursive(arena);
    let mut imm_offset: i32 = 0;
    if arena.inst(addr_inst).opcode() == Opcode::IAdd64 {
        // Expects canonicalized IAdd64 with address on arg 0 and immediate offset on arg 1.
        let imm_offset_value = arena.inst(addr_inst).arg(1);
        if !imm_offset_value.is_immediate(arena) {
            return None;
        }
        imm_offset = (imm_offset_value.u64(arena) as i64) as i32;
        let iadd_addr = arena.inst(addr_inst).arg(0);
        if iadd_addr.is_immediate(arena) {
            return None;
        }
        addr_inst = iadd_addr.inst_recursive(arena);
    }
    // With IAdd64 handled, PackUint2x32 is expected.
    if arena.inst(addr_inst).opcode() == Opcode::PackUint2x32 {
        let vector = arena.inst(addr_inst).arg(0);
        if vector.is_immediate(arena) {
            return None;
        }
        addr_inst = vector.inst_recursive(arena);
    }
    // The vector is expected to be a CompositeConstructU32x2.
    if arena.inst(addr_inst).opcode() != Opcode::CompositeConstructU32x2 {
        return None;
    }
    let inst_data = arena.inst(addr_inst);
    Some(LowAddrInfo { value: inst_data.arg(0), high: inst_data.arg(1), imm_offset })
}

/// Tries to track the storage buffer address used by a global memory instruction.
fn track(
    arena: &IrArena,
    value: Value,
    bias: Option<Bias>,
    exhausted: &mut HashSet<InstRef>,
) -> Option<StorageBufferAddr> {
    let pred = |inst_ref: InstRef| -> Option<StorageBufferAddr> {
        let inst = arena.inst(inst_ref);
        if inst.opcode() != Opcode::GetCbufU32 && inst.opcode() != Opcode::GetCbufU32x2 {
            return None;
        }
        let index = inst.arg(0);
        let offset = inst.arg(1);
        if !index.is_immediate(arena) || !offset.is_immediate(arena) {
            return None;
        }
        let storage_buffer = StorageBufferAddr::new(index.u32(arena), offset.u32(arena));
        let alignment = bias.map_or(8, |b| b.alignment);
        if !is_aligned(storage_buffer.offset, alignment) {
            return None;
        }
        if let Some(b) = bias
            && !meets_bias(storage_buffer, b)
        {
            return None;
        }
        Some(storage_buffer)
    };
    // A pointer loaded from memory is a new address, not an offset into the buffer that supplied
    // it. Do not follow that load back to its own constant-buffer descriptor. Nor follow a 1-bit
    // value (a comparison, a select's condition): it decides which value the address takes, and a
    // word it compares is no part of the address.
    let stop_at_memory_or_bool = |operand: Value| -> Value {
        if !operand.is_immediate(arena)
            && (is_global_memory(arena.inst(operand.inst_recursive(arena)).opcode())
                || operand.ty(arena) == Type::U1)
        {
            return Value::U32(0);
        }
        operand
    };
    breadth_first_search_pruned(arena, value, pred, exhausted, stop_at_memory_or_bool)
}

/// Finds the one constant buffer word added directly into the low address, which is the base
/// pointer even when other constant buffer reads feed the computed offset.
fn track_addend(arena: &IrArena, value: Value) -> Option<StorageBufferAddr> {
    let mut result: Option<StorageBufferAddr> = None;
    let mut ambiguous = false;
    // Explicit stack instead of recursion to avoid host stack overflow on long IAdd32 chains.
    // Pushing arg 1 first keeps arg 0 first.
    let mut pending = vec![value];
    while let Some(term) = pending.pop() {
        if ambiguous {
            break;
        }
        if term.is_immediate(arena) {
            continue;
        }
        let inst = arena.inst(term.inst_recursive(arena));
        if inst.opcode() == Opcode::IAdd32 {
            pending.push(inst.arg(1));
            pending.push(inst.arg(0));
            continue;
        }
        if inst.opcode() != Opcode::GetCbufU32
            || !inst.arg(0).is_immediate(arena)
            || !inst.arg(1).is_immediate(arena)
            || !is_aligned(inst.arg(1).u32(arena), 8)
        {
            continue;
        }
        let found = StorageBufferAddr::new(inst.arg(0).u32(arena), inst.arg(1).u32(arena));
        ambiguous = result.is_some();
        result = Some(found);
    }
    if ambiguous { None } else { result }
}

/// Returns the constant buffer word an instruction reads, including one half of a 64-bit read.
fn cbuf_word(arena: &IrArena, inst_ref: InstRef) -> Option<StorageBufferAddr> {
    let inst = arena.inst(inst_ref);
    if inst.opcode() == Opcode::CompositeExtractU32x2 && !inst.arg(0).is_immediate(arena) {
        let vector = arena.inst(inst.arg(0).inst_recursive(arena));
        if vector.opcode() != Opcode::GetCbufU32x2
            || !vector.arg(0).is_immediate(arena)
            || !vector.arg(1).is_immediate(arena)
        {
            return None;
        }
        return Some(StorageBufferAddr::new(
            vector.arg(0).u32(arena),
            vector.arg(1).u32(arena).wrapping_add(inst.arg(1).u32(arena).wrapping_mul(4)),
        ));
    }
    if inst.opcode() != Opcode::GetCbufU32
        || !inst.arg(0).is_immediate(arena)
        || !inst.arg(1).is_immediate(arena)
    {
        return None;
    }
    Some(StorageBufferAddr::new(inst.arg(0).u32(arena), inst.arg(1).u32(arena)))
}

type Predicate = (Value, bool);

#[derive(Debug, Clone, Copy)]
struct ConditionScope {
    condition: Predicate,
    header: Option<BlockRef>,
    merge: BlockRef,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BitKey {
    inst: InstRef,
    assumed_inst: Option<InstRef>,
    bit: u32,
    assumed_tag: i32,
}

#[derive(Debug, Clone, Copy)]
struct BitCacheEntry {
    value: Option<Predicate>,
    in_progress: bool,
}

struct TrackingConditions {
    owners: HashMap<InstRef, BlockRef>,
    scopes: HashMap<BlockRef, Vec<ConditionScope>>,
    merges: HashMap<BlockRef, Vec<ConditionScope>>,
    loops: HashMap<BlockRef, Option<BlockRef>>,
    current: Option<BlockRef>,
    bit_cache: HashMap<BitKey, BitCacheEntry>,
    queried_merges: HashSet<BlockRef>,
}

impl TrackingConditions {
    fn new(program: &Program) -> Self {
        let mut this = Self {
            owners: HashMap::new(),
            scopes: HashMap::new(),
            merges: HashMap::new(),
            loops: HashMap::new(),
            current: None,
            bit_cache: HashMap::new(),
            queried_merges: HashSet::new(),
        };
        let arena = &program.arena;
        for &block in &program.post_order_blocks {
            for inst_ref in arena.block_iter(block) {
                if arena.inst(inst_ref).opcode() == Opcode::Phi {
                    this.owners.insert(inst_ref, block);
                }
            }
        }
        let mut active: Vec<ConditionScope> = Vec::new();
        let mut loop_stack: Vec<BlockRef> = Vec::new();
        let mut previous: Option<BlockRef> = None;
        for &node in &program.syntax_list {
            match node {
                AbstractSyntaxNode::Block(blk) => {
                    previous = Some(blk);
                    this.scopes.insert(blk, active.clone());
                    this.loops.insert(blk, loop_stack.last().copied());
                }
                AbstractSyntaxNode::If { cond, merge, .. } => {
                    let mut literal_unstable = false;
                    let condition = this.literal(arena, cond, 256, Some(&mut literal_unstable));
                    let scope = ConditionScope { condition, header: previous, merge };
                    if literal_unstable || this.queried_merges.contains(&scope.merge) {
                        this.bit_cache.clear();
                        this.queried_merges.clear();
                    }
                    this.merges.entry(scope.merge).or_default().push(scope);
                    active.push(scope);
                }
                AbstractSyntaxNode::EndIf { .. } => {
                    active.pop();
                }
                AbstractSyntaxNode::Loop { body, .. } => {
                    loop_stack.push(body);
                }
                AbstractSyntaxNode::Repeat { .. } => {
                    loop_stack.pop();
                }
                _ => {}
            }
        }
        this
    }

    fn constant(arena: &IrArena, value: Predicate) -> Option<bool> {
        if value.0.is_immediate(arena) && value.0.ty(arena) == Type::U1 {
            Some(value.0.u1(arena) == value.1)
        } else {
            None
        }
    }

    fn bit(
        &mut self,
        arena: &IrArena,
        value: Value,
        bit: u32,
        depth: u32,
        unstable: &mut bool,
        assumed: Option<Predicate>,
    ) -> Option<Predicate> {
        if value.is_immediate(arena) {
            return self.bit_impl(arena, value, bit, depth, unstable, assumed);
        }
        let assumed_tag = match assumed {
            Some(a) => match Self::constant(arena, a) {
                Some(c) => 4 + i32::from(c),
                None => 1 + i32::from(a.1),
            },
            None => 0,
        };
        let key = BitKey {
            inst: value.inst_recursive(arena),
            assumed_inst: assumed.and_then(|a| a.0.try_inst_recursive(arena)),
            bit,
            assumed_tag,
        };
        if let Some(&found) = self.bit_cache.get(&key) {
            if found.in_progress {
                *unstable = true;
            }
            return found.value;
        }
        self.bit_cache.insert(key, BitCacheEntry { value: None, in_progress: true });
        let mut child_unstable = false;
        let result = self.bit_impl(arena, value, bit, depth, &mut child_unstable, assumed);
        if child_unstable {
            *unstable = true;
        }
        self.bit_cache.insert(key, BitCacheEntry { value: result, in_progress: false });
        result
    }

    fn bit_impl(
        &mut self,
        arena: &IrArena,
        value: Value,
        bit: u32,
        depth: u32,
        unstable: &mut bool,
        assumed: Option<Predicate>,
    ) -> Option<Predicate> {
        if bit >= 32 {
            return None;
        }
        if depth == 0 {
            *unstable = true;
            return None;
        }
        if value.is_immediate(arena) {
            return Some((Value::U1(((value.u32(arena) >> bit) & 1) != 0), true));
        }
        let inst_ref = value.inst_recursive(arena);
        let inst = arena.inst(inst_ref);
        let op = inst.opcode();
        if op == Opcode::Phi && inst.num_args() == 2 {
            if let Some(&owner_block) = self.owners.get(&inst_ref) {
                self.queried_merges.insert(owner_block);
                let single_branch =
                    self.merges.get(&owner_block).filter(|m| m.len() == 1).map(|m| m[0]);
                if let Some(branch) = single_branch {
                    let phi_b0 = inst.phi_block(0);
                    let phi_b1 = inst.phi_block(1);
                    let bypass = if Some(phi_b0) == branch.header { 0 } else { 1 };
                    let bypass_block = if bypass == 0 { phi_b0 } else { phi_b1 };
                    let other_block = if bypass == 0 { phi_b1 } else { phi_b0 };
                    if Some(bypass_block) == branch.header
                        && arena.block(other_block).order() < arena.block(owner_block).order()
                    {
                        let arg_bypass = inst.arg(bypass);
                        let arg_other = inst.arg(1 - bypass);
                        if let Some(a) = assumed
                            && a.0 == branch.condition.0
                        {
                            let take_body = a.1 == branch.condition.1;
                            let chosen = if take_body { arg_other } else { arg_bypass };
                            return self.bit(arena, chosen, bit, depth - 1, unstable, assumed);
                        }
                        let false_guard = (branch.condition.0, !branch.condition.1);
                        let no = self.bit(
                            arena,
                            arg_bypass,
                            bit,
                            depth - 1,
                            unstable,
                            Some(false_guard),
                        );
                        let yes = self.bit(
                            arena,
                            arg_other,
                            bit,
                            depth - 1,
                            unstable,
                            Some(branch.condition),
                        );
                        if let (Some(n), Some(y)) = (no, yes) {
                            if n == y {
                                return Some(n);
                            }
                            if let (Some(nc), Some(yc)) =
                                (Self::constant(arena, n), Self::constant(arena, y))
                            {
                                if nc == yc {
                                    return Some((Value::U1(yc), true));
                                }
                                let mut result = branch.condition;
                                result.1 = result.1 == yc;
                                return Some(result);
                            }
                        }
                    }
                }
            }
            return None;
        }
        if op == Opcode::SelectU32 {
            let arg0 = inst.arg(0);
            let arg1 = inst.arg(1);
            let arg2 = inst.arg(2);
            let yes = self.bit(arena, arg1, bit, depth - 1, unstable, assumed);
            let no = self.bit(arena, arg2, bit, depth - 1, unstable, assumed);
            if let (Some(y), Some(n)) = (yes, no) {
                if y == n {
                    return Some(y);
                }
                if let (Some(yc), Some(nc)) = (Self::constant(arena, y), Self::constant(arena, n)) {
                    if nc == yc {
                        return Some((Value::U1(yc), true));
                    }
                    let mut cond = self.literal(arena, arg0, depth - 1, Some(unstable));
                    cond.1 = cond.1 == yc;
                    return Some(cond);
                }
            }
        }
        if op == Opcode::BitwiseOr32 || op == Opcode::BitwiseAnd32 {
            let arg0 = inst.arg(0);
            let arg1 = inst.arg(1);
            let lhs = self.bit(arena, arg0, bit, depth - 1, unstable, assumed);
            let rhs = self.bit(arena, arg1, bit, depth - 1, unstable, assumed);
            let is_or = op == Opcode::BitwiseOr32;
            if let Some(l) = lhs
                && let Some(c) = Self::constant(arena, l)
            {
                return if c == is_or { lhs } else { rhs };
            }
            if let Some(r) = rhs
                && let Some(c) = Self::constant(arena, r)
            {
                return if c == is_or { rhs } else { lhs };
            }
        }
        if op == Opcode::BitFieldUExtract {
            let arg0 = inst.arg(0);
            let arg1 = inst.arg(1);
            let arg2 = inst.arg(2);
            if arg1.is_immediate(arena) && arg2.is_immediate(arena) {
                if bit >= arg2.u32(arena) {
                    return Some((Value::U1(false), true));
                }
                return self.bit(
                    arena,
                    arg0,
                    bit.wrapping_add(arg1.u32(arena)),
                    depth - 1,
                    unstable,
                    assumed,
                );
            }
        }
        None
    }

    fn literal(
        &mut self,
        arena: &IrArena,
        value: Value,
        depth: u32,
        outer_unstable: Option<&mut bool>,
    ) -> Predicate {
        let value = value.resolve(arena);
        if value.is_immediate(arena) {
            return (value, true);
        }
        if depth == 0 {
            if let Some(u) = outer_unstable {
                *u = true;
            }
            return (value, true);
        }
        let inst_ref = value.inst_recursive(arena);
        let inst = arena.inst(inst_ref);
        let op = inst.opcode();
        match op {
            Opcode::ConditionRef => {
                let arg0 = inst.arg(0);
                return self.literal(arena, arg0, depth - 1, outer_unstable);
            }
            Opcode::LogicalNot => {
                let arg0 = inst.arg(0);
                let mut result = self.literal(arena, arg0, depth - 1, outer_unstable);
                result.1 = !result.1;
                return result;
            }
            Opcode::SelectU1 => {
                let arg0 = inst.arg(0);
                let arg1 = inst.arg(1);
                let arg2 = inst.arg(2);
                let mut local_unstable = false;
                let cond_pred = self.literal(arena, arg0, depth - 1, Some(&mut local_unstable));
                let mut outer_u = outer_unstable;
                if local_unstable && let Some(u) = outer_u.as_deref_mut() {
                    *u = true;
                }
                if let Some(c) = Self::constant(arena, cond_pred) {
                    return self.literal(arena, if c { arg1 } else { arg2 }, depth - 1, outer_u);
                }
            }
            Opcode::IEqual | Opcode::INotEqual | Opcode::GetZeroFromOp => {
                let can_inspect = match op {
                    Opcode::IEqual | Opcode::INotEqual => {
                        let arg1 = inst.arg(1);
                        arg1.is_immediate(arena) && arg1.u32(arena) == 0
                    }
                    Opcode::GetZeroFromOp => true,
                    _ => false,
                };
                if can_inspect {
                    let is_zero = op != Opcode::INotEqual;
                    let input = inst.arg(0).resolve(arena);
                    if input.is_immediate(arena) && input.ty(arena) == Type::U32 {
                        return (Value::U1(input.u32(arena) == 0), is_zero);
                    }
                    if !input.is_immediate(arena) {
                        let extract_ref = input.inst_recursive(arena);
                        let extract = arena.inst(extract_ref);
                        let extract_op = extract.opcode();
                        if extract_op == Opcode::BitwiseAnd32 {
                            let mut outer_u = outer_unstable;
                            for arg in 0..2 {
                                let mask = extract.arg(arg).resolve(arena);
                                if mask.is_immediate(arena) && mask.u32(arena).is_power_of_two() {
                                    let other = extract.arg(1 - arg);
                                    let bit_idx = mask.u32(arena).trailing_zeros();
                                    let mut local_unstable = false;
                                    let bit_res = self.bit(
                                        arena,
                                        other,
                                        bit_idx,
                                        depth - 1,
                                        &mut local_unstable,
                                        None,
                                    );
                                    if local_unstable && let Some(u) = outer_u.as_deref_mut() {
                                        *u = true;
                                    }
                                    if let Some(mut result) = bit_res {
                                        result.1 = result.1 != is_zero;
                                        return result;
                                    }
                                }
                            }
                        } else if extract_op == Opcode::BitFieldUExtract
                            && extract.arg(2).is_immediate(arena)
                            && extract.arg(2).u32(arena) == 1
                        {
                            let mut local_unstable = false;
                            let bit_res =
                                self.bit(arena, input, 0, depth - 1, &mut local_unstable, None);
                            if local_unstable && let Some(u) = outer_unstable {
                                *u = true;
                            }
                            if let Some(mut result) = bit_res {
                                result.1 = result.1 != is_zero;
                                return result;
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        (Value::Inst(inst_ref), true)
    }

    fn is_back_edge(&self, arena: &IrArena, phi: InstRef, arg: usize) -> bool {
        self.owners.get(&phi).is_some_and(|&owner| {
            arena.block(arena.inst(phi).phi_block(arg)).order() >= arena.block(owner).order()
        })
    }

    fn allows_phi(&self, arena: &IrArena, phi: InstRef, arg: usize) -> bool {
        let Some(&owner) = self.owners.get(&phi) else {
            return true;
        };
        let Some(current) = self.current else {
            return true;
        };
        let (Some(&owner_loop), Some(&current_loop)) =
            (self.loops.get(&owner), self.loops.get(&current))
        else {
            return true;
        };
        if owner_loop != current_loop {
            return true;
        }
        let (Some(merge), Some(current_scopes)) =
            (self.merges.get(&owner), self.scopes.get(&current))
        else {
            return true;
        };
        let phi_block = arena.inst(phi).phi_block(arg);
        for branch in merge {
            let (condition, positive) = branch.condition;
            for known in current_scopes {
                let (known_condition, known_positive) = known.condition;
                if condition != known_condition {
                    continue;
                }
                let taken = positive == known_positive;
                let bypass = Some(phi_block) == branch.header;
                if bypass == taken {
                    return false;
                }
            }
        }
        true
    }
}

/// Visits the constant buffer words summed into a value, nearest first, looking through phis.
fn for_each_summed_word<F>(
    arena: &IrArena,
    value: Value,
    conditions: Option<&TrackingConditions>,
    mut func: F,
) where
    F: FnMut(StorageBufferAddr, u32),
{
    let mut queue: VecDeque<(Value, u32, bool)> = VecDeque::new();
    queue.push_back((value, 0, true));
    let mut visited: [HashSet<InstRef>; 2] = [HashSet::new(), HashSet::new()];
    while let Some((term, depth, same_iteration)) = queue.pop_front() {
        if term.is_immediate(arena) {
            continue;
        }
        let inst_ref = term.inst_recursive(arena);
        if !visited[usize::from(same_iteration)].insert(inst_ref) {
            continue;
        }
        if let Some(word) = cbuf_word(arena, inst_ref) {
            func(word, depth);
            continue;
        }
        let inst = arena.inst(inst_ref);
        let op = inst.opcode();
        if op == Opcode::IAdd32 || op == Opcode::Phi || op == Opcode::SelectU32 {
            let start_arg = usize::from(op == Opcode::SelectU32);
            for arg in start_arg..inst.num_args() {
                if op == Opcode::Phi
                    && same_iteration
                    && let Some(conds) = conditions
                    && !conds.allows_phi(arena, inst_ref, arg)
                {
                    continue;
                }
                let is_back_edge = op == Opcode::Phi
                    && conditions.is_some_and(|c| c.is_back_edge(arena, inst_ref, arg));
                let next_iteration = same_iteration && !is_back_edge;
                queue.push_back((inst.arg(arg), depth + 1, next_iteration));
            }
        }
    }
}

struct WordSum {
    words: StorageBufferSet,
    budget: u32,
    reaches_loop: bool,
}

impl WordSum {
    fn new() -> Self {
        Self { words: StorageBufferSet::default(), budget: 64, reaches_loop: false }
    }
}

/// Collects the constant buffer words of an addition tree and returns false when another value
/// feeds it. Reaching the phi given as the loop variable is recorded in the sum.
fn sum_words(arena: &IrArena, value: Value, loop_phi: Option<InstRef>, sum: &mut WordSum) -> bool {
    if value.is_immediate(arena) {
        return true;
    }
    if sum.budget == 0 {
        return false;
    }
    sum.budget -= 1;
    let inst_ref = value.inst_recursive(arena);
    if Some(inst_ref) == loop_phi {
        sum.reaches_loop = true;
        return false;
    }
    if let Some(word) = cbuf_word(arena, inst_ref) {
        sum.words.insert(word);
        return true;
    }
    let inst = arena.inst(inst_ref);
    if inst.opcode() != Opcode::IAdd32 {
        return false;
    }
    let lhs = sum_words(arena, inst.arg(0), loop_phi, sum);
    if !lhs && loop_phi.is_none() {
        return false;
    }
    let rhs = sum_words(arena, inst.arg(1), loop_phi, sum);
    lhs && rhs
}

/// Finds the constant buffer words that step strided iterators (matrix kernel parameters):
/// words added to a loop-carried value on its back edge, and words summed with two or more other
/// words into an offset table. A base pointer is neither.
fn collect_iterator_words(program: &Program) -> StorageBufferSet {
    let arena = &program.arena;
    let mut result = StorageBufferSet::default();
    for &block in &program.post_order_blocks {
        for inst_ref in arena.block_iter(block) {
            let inst = arena.inst(inst_ref);
            if inst.opcode() == Opcode::Phi {
                for arg in 0..inst.num_args() {
                    let mut sum = WordSum::new();
                    sum_words(arena, inst.arg(arg), Some(inst_ref), &mut sum);
                    if sum.reaches_loop {
                        result.extend_from(&sum.words);
                    }
                }
            } else if inst.opcode() == Opcode::IAdd32 {
                let mut sum = WordSum::new();
                if sum_words(arena, Value::Inst(inst_ref), None, &mut sum) && sum.words.len() >= 3 {
                    result.extend_from(&sum.words);
                }
            }
        }
    }

    struct VisitFrame {
        inst: InstRef,
        next_arg: usize,
    }
    let mut indices: HashMap<InstRef, u32> = HashMap::new();
    let mut lowlinks: HashMap<InstRef, u32> = HashMap::new();
    let mut on_stack: HashSet<InstRef> = HashSet::new();
    let mut stack: Vec<InstRef> = Vec::new();
    let mut next_index: u32 = 0;
    let mut pending: Vec<VisitFrame> = Vec::new();

    for &block in &program.post_order_blocks {
        for root in arena.block_iter(block) {
            if arena.inst(root).opcode() != Opcode::Phi || indices.contains_key(&root) {
                continue;
            }
            let idx = next_index;
            next_index += 1;
            indices.insert(root, idx);
            lowlinks.insert(root, idx);
            stack.push(root);
            on_stack.insert(root);
            pending.push(VisitFrame {
                inst: root,
                next_arg: usize::from(arena.inst(root).opcode() == Opcode::SelectU32),
            });

            while !pending.is_empty() {
                let (inst_ref, next_arg) = {
                    let frame = pending.last().unwrap();
                    (frame.inst, frame.next_arg)
                };
                let inst = arena.inst(inst_ref);
                let op = inst.opcode();
                let follows_args = matches!(op, Opcode::IAdd32 | Opcode::Phi | Opcode::SelectU32);
                if follows_args && next_arg < inst.num_args() {
                    pending.last_mut().unwrap().next_arg += 1;
                    let arg = inst.arg(next_arg);
                    if arg.is_immediate(arena) {
                        continue;
                    }
                    let next = arg.inst_recursive(arena);
                    if let std::collections::hash_map::Entry::Vacant(entry) = indices.entry(next) {
                        let new_idx = next_index;
                        next_index += 1;
                        entry.insert(new_idx);
                        lowlinks.insert(next, new_idx);
                        stack.push(next);
                        on_stack.insert(next);
                        pending.push(VisitFrame {
                            inst: next,
                            next_arg: usize::from(arena.inst(next).opcode() == Opcode::SelectU32),
                        });
                    } else if on_stack.contains(&next) {
                        let next_i = indices[&next];
                        let cur_low = lowlinks.get_mut(&inst_ref).unwrap();
                        if next_i < *cur_low {
                            *cur_low = next_i;
                        }
                    }
                    continue;
                }
                pending.pop();
                let inst_low = lowlinks[&inst_ref];
                if let Some(parent_frame) = pending.last() {
                    let parent_low = lowlinks.get_mut(&parent_frame.inst).unwrap();
                    if inst_low < *parent_low {
                        *parent_low = inst_low;
                    }
                }
                if inst_low != indices[&inst_ref] {
                    continue;
                }
                let mut component: Vec<InstRef> = Vec::new();
                while let Some(member) = stack.pop() {
                    on_stack.remove(&member);
                    component.push(member);
                    if member == inst_ref {
                        break;
                    }
                }
                if component.len() < 2 {
                    continue;
                }
                let members: HashSet<InstRef> = component.iter().copied().collect();
                for &add_ref in &component {
                    let add = arena.inst(add_ref);
                    if add.opcode() != Opcode::IAdd32 {
                        continue;
                    }
                    for arg in 0..add.num_args() {
                        let term = add.arg(arg);
                        if !term.is_immediate(arena)
                            && members.contains(&term.inst_recursive(arena))
                        {
                            continue;
                        }
                        for_each_summed_word(arena, term, None, |word, _| {
                            result.insert(word);
                        });
                    }
                }
            }
        }
    }
    result
}

/// Returns true when a condition reads a constant buffer word, as the carry out of an addition to
/// that word does.
fn reads_cbuf_word(arena: &IrArena, condition: Value, word: StorageBufferAddr) -> bool {
    let mut queue = VecDeque::new();
    queue.push_back(condition);
    let mut visited: HashSet<InstRef> = HashSet::new();
    while let Some(value) = queue.pop_front() {
        if visited.len() >= 64 {
            break;
        }
        if value.is_immediate(arena) {
            continue;
        }
        let inst_ref = value.inst_recursive(arena);
        if !visited.insert(inst_ref) {
            continue;
        }
        if cbuf_word(arena, inst_ref) == Some(word) {
            return true;
        }
        let inst = arena.inst(inst_ref);
        for arg in 0..inst.num_args() {
            queue.push_back(inst.arg(arg));
        }
    }
    false
}

/// Finds the 64-bit constant buffer pointers a global atomic's address is based on: the whole
/// address apart from an immediate offset, or a 64-bit sum whose high half adds the pointer's high
/// word and the carry out of its low word. An atomic has no global fallback, so such a pointer is a
/// buffer even while it is unmapped. A 32-bit scalar added to a pointer carries nothing.
fn collect_atomic_pointers(program: &Program) -> StorageBufferSet {
    let arena = &program.arena;
    let word = |value: U32| -> Option<StorageBufferAddr> {
        if value.is_immediate(arena) { None } else { cbuf_word(arena, value.inst_recursive(arena)) }
    };
    let mut result = StorageBufferSet::default();
    for &block in &program.post_order_blocks {
        for inst_ref in arena.block_iter(block) {
            let inst = arena.inst(inst_ref);
            if !is_global_memory_write(inst.opcode()) || inst.ty() == Type::VOID {
                continue;
            }
            let Some(addr) = track_low_address(arena, inst_ref) else {
                continue;
            };
            if let Some(low) = word(addr.value)
                && is_aligned(low.offset, 8)
                && word(addr.high) == Some(StorageBufferAddr::new(low.index, low.offset + 4))
            {
                result.insert(low);
                continue;
            }
            let mut high_words = StorageBufferSet::default();
            let mut carries: Vec<Value> = Vec::with_capacity(2);
            let mut pending = vec![addr.high];
            let mut visited: HashSet<InstRef> = HashSet::new();
            while let Some(term) = pending.pop() {
                if term.is_immediate(arena) {
                    continue;
                }
                let term_ref = term.inst_recursive(arena);
                if !visited.insert(term_ref) {
                    continue;
                }
                if let Some(high_word) = cbuf_word(arena, term_ref) {
                    high_words.insert(high_word);
                    continue;
                }
                let term_inst = arena.inst(term_ref);
                match term_inst.opcode() {
                    Opcode::IAdd32 | Opcode::Phi => {
                        for arg in 0..term_inst.num_args() {
                            pending.push(term_inst.arg(arg));
                        }
                    }
                    Opcode::SelectU32
                        if term_inst.arg(1).is_immediate(arena)
                            && term_inst.arg(2).is_immediate(arena) =>
                    {
                        carries.push(term_inst.arg(0));
                    }
                    _ => {}
                }
            }
            if carries.is_empty() {
                continue;
            }
            for_each_summed_word(arena, addr.value, None, |pointer, _| {
                if is_aligned(pointer.offset, 8)
                    && high_words
                        .contains(&StorageBufferAddr::new(pointer.index, pointer.offset + 4))
                    && carries.iter().any(|&carry| reads_cbuf_word(arena, carry, pointer))
                {
                    result.insert(pointer);
                }
            });
        }
    }
    result
}

/// Matches the 49-bit GPU VA decoded from an Ampere bindless constant buffer descriptor
/// (`cx[URn][offset]`): `low = lo_word << 4`, `high = ((hi_word & 0x1fff) << 4) | (lo_word >> 28)`,
/// where `lo_word` and `hi_word` are adjacent aligned words of a constant buffer.
fn track_bindless_cbuf_descriptor(
    arena: &IrArena,
    addr: &LowAddrInfo,
) -> Option<StorageBufferAddr> {
    if addr.value.is_immediate(arena) || addr.high.is_immediate(arena) {
        return None;
    }
    let low_inst = arena.inst(addr.value.inst_recursive(arena));
    if low_inst.opcode() != Opcode::ShiftLeftLogical32
        || !low_inst.arg(1).is_immediate(arena)
        || low_inst.arg(1).u32(arena) != 4
        || low_inst.arg(0).is_immediate(arena)
    {
        return None;
    }
    let lo_word = cbuf_word(arena, low_inst.arg(0).inst_recursive(arena))?;
    if !is_aligned(lo_word.offset, 8) {
        return None;
    }
    let high_inst = arena.inst(addr.high.inst_recursive(arena));
    if high_inst.opcode() != Opcode::BitwiseOr32 {
        return None;
    }
    let is_lo_carry = |v: Value| -> bool {
        if v.is_immediate(arena) {
            return false;
        }
        let inst = arena.inst(v.inst_recursive(arena));
        inst.opcode() == Opcode::ShiftRightLogical32
            && inst.arg(1).is_immediate(arena)
            && inst.arg(1).u32(arena) == 28
            && !inst.arg(0).is_immediate(arena)
            && cbuf_word(arena, inst.arg(0).inst_recursive(arena)) == Some(lo_word)
    };
    let is_hi_shifted = |v: Value| -> bool {
        if v.is_immediate(arena) {
            return false;
        }
        let shl = arena.inst(v.inst_recursive(arena));
        if shl.opcode() != Opcode::ShiftLeftLogical32
            || !shl.arg(1).is_immediate(arena)
            || shl.arg(1).u32(arena) != 4
            || shl.arg(0).is_immediate(arena)
        {
            return false;
        }
        let masked = arena.inst(shl.arg(0).inst_recursive(arena));
        if masked.opcode() != Opcode::BitwiseAnd32 {
            return false;
        }
        let mut src = masked.arg(0);
        let mut mask = masked.arg(1);
        if src.is_immediate(arena) {
            std::mem::swap(&mut src, &mut mask);
        }
        if src.is_immediate(arena) || !mask.is_immediate(arena) || mask.u32(arena) != 0x1fff {
            return false;
        }
        cbuf_word(arena, src.inst_recursive(arena)).is_some_and(|hi_word| {
            hi_word.index == lo_word.index && hi_word.offset == lo_word.offset + 4
        })
    };
    let matched = (is_hi_shifted(high_inst.arg(0)) && is_lo_carry(high_inst.arg(1)))
        || (is_hi_shifted(high_inst.arg(1)) && is_lo_carry(high_inst.arg(0)));
    if !matched {
        return None;
    }
    Some(StorageBufferAddr {
        index: lo_word.index,
        offset: lo_word.offset,
        indirect: u32::MAX,
        is_bindless_cbuf: true,
    })
}

/// Finds the 64-bit constant buffer pointer summed into an address: its low word is summed into
/// the low half and its high word into the high half. Iterator steps and 32-bit scalars such as
/// strides and sizes are skipped. Competing bases require the legacy nearest-word fallback.
fn track_pointer_addend(
    arena: &IrArena,
    addr: &LowAddrInfo,
    iterator_words: &StorageBufferSet,
    conditions: &TrackingConditions,
    legacy_nearest: bool,
) -> Option<StorageBufferAddr> {
    let mut high_words = StorageBufferSet::default();
    for_each_summed_word(arena, addr.high, Some(conditions), |word, _| {
        high_words.insert(word);
    });
    let mut result: Option<StorageBufferAddr> = None;
    let mut result_depth: u32 = 0;
    let mut tied = false;
    let mut candidates = StorageBufferSet::default();
    for_each_summed_word(arena, addr.value, Some(conditions), |word, depth| {
        if !is_aligned(word.offset, 8)
            || iterator_words.contains(&word)
            || !high_words.contains(&StorageBufferAddr::new(word.index, word.offset + 4))
        {
            return;
        }
        candidates.insert(word);
        if result.is_none() || depth < result_depth {
            result = Some(word);
            result_depth = depth;
            tied = false;
        } else if depth == result_depth && result != Some(word) {
            tied = true;
        }
    });
    if tied || (!legacy_nearest && candidates.len() != 1) { None } else { result }
}

/// The first slot and stride of a pointer array read at a dynamic constant buffer offset:
/// `(index << shift) + base` or `index * stride + base`.
fn dynamic_pointer_slots(arena: &IrArena, offset: Value) -> Option<(u32, u32)> {
    let stride_of = |value: Value| -> Option<u32> {
        if value.is_immediate(arena) {
            return None;
        }
        let inst = arena.inst(value.inst_recursive(arena));
        if inst.opcode() == Opcode::ShiftLeftLogical32
            && inst.arg(1).is_immediate(arena)
            && inst.arg(1).u32(arena) < 16
        {
            return Some(1u32 << inst.arg(1).u32(arena));
        }
        if inst.opcode() == Opcode::IMul32 && inst.arg(1).is_immediate(arena) {
            return Some(inst.arg(1).u32(arena));
        }
        None
    };
    let mut base: u32 = 0;
    let mut stride = stride_of(offset);
    if stride.is_none()
        && !offset.is_immediate(arena)
        && arena.inst(offset.inst_recursive(arena)).opcode() == Opcode::IAdd32
    {
        let add = arena.inst(offset.inst_recursive(arena));
        for arg in 0..2 {
            if stride.is_some() {
                break;
            }
            if add.arg(arg ^ 1).is_immediate(arena) {
                base = add.arg(arg ^ 1).u32(arena);
                stride = stride_of(add.arg(arg));
            }
        }
    }
    let s = stride?;
    if s < 8 || !is_aligned(s, 8) {
        return None;
    }
    Some((base, s))
}

/// Slots of a pointer array read at a dynamic offset, following phis and selects of the offset.
/// A stride of zero is a single slot. Returns false when a path of the offset matches no slot
/// pattern.
fn collect_pointer_slots(
    arena: &IrArena,
    offset: Value,
    slots: &mut Vec<(u32, u32)>,
    visited: &mut HashSet<InstRef>,
) -> bool {
    if offset.is_immediate(arena) {
        let entry = (offset.u32(arena), 0u32);
        if !slots.contains(&entry) {
            slots.push(entry);
        }
        return true;
    }
    let inst_ref = offset.inst_recursive(arena);
    if !visited.insert(inst_ref) {
        return true;
    }
    if let Some(pattern) = dynamic_pointer_slots(arena, offset) {
        if !slots.contains(&pattern) {
            slots.push(pattern);
        }
        return true;
    }
    let inst = arena.inst(inst_ref);
    match inst.opcode() {
        Opcode::Phi => {
            let mut complete = true;
            for arg in 0..inst.num_args() {
                complete &= collect_pointer_slots(arena, inst.arg(arg), slots, visited);
            }
            complete
        }
        Opcode::SelectU32 => {
            let lhs = collect_pointer_slots(arena, inst.arg(1), slots, visited);
            collect_pointer_slots(arena, inst.arg(2), slots, visited) && lhs
        }
        _ => false,
    }
}

const fn is_native_pointer_node(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::IAdd32
            | Opcode::Phi
            | Opcode::SelectU32
            | Opcode::ShuffleIndex
            | Opcode::CompositeExtractU32x2
            | Opcode::GetCbufU32
            | Opcode::GetCbufU32x2
            | Opcode::LoadGlobal64
    )
}

/// Peels offset additions and low-word extracts that cannot introduce pointer candidates so
/// accesses sharing a base pointer reuse the same `native_pointer_candidates` cache entry.
fn canonical_native_pointer_root(arena: &IrArena, mut inst: InstRef) -> InstRef {
    for _ in 0..64 {
        let data = arena.inst(inst);
        match data.opcode() {
            Opcode::CompositeExtractU32x2 => {
                if data.arg(1).is_immediate(arena)
                    && data.arg(1).u32(arena) == 0
                    && !data.arg(0).is_immediate(arena)
                {
                    inst = data.arg(0).inst_recursive(arena);
                    continue;
                }
                return inst;
            }
            Opcode::IAdd32 => {
                let a0 = data.arg(0);
                let a1 = data.arg(1);
                let f0 = !a0.is_immediate(arena)
                    && is_native_pointer_node(arena.inst(a0.inst_recursive(arena)).opcode());
                let f1 = !a1.is_immediate(arena)
                    && is_native_pointer_node(arena.inst(a1.inst_recursive(arena)).opcode());
                if f0 && !f1 {
                    inst = a0.inst_recursive(arena);
                    continue;
                }
                if f1 && !f0 {
                    inst = a1.inst_recursive(arena);
                    continue;
                }
                return inst;
            }
            _ => return inst,
        }
    }
    inst
}

fn enqueue_native_edge(
    arena: &IrArena,
    scratch: &mut NativeSearchScratch,
    node_idx: usize,
    value: Value,
) {
    if value.is_immediate(arena) {
        scratch.has_immediate_arg[node_idx] = 1;
        return;
    }
    let target = value.inst_recursive(arena);
    let target_idx = *scratch.node_index.entry(target).or_insert_with(|| {
        let new_idx = scratch.pending.len() as u32;
        scratch.pending.push(target);
        scratch.sources.push(0);
        scratch.has_immediate_arg.push(0);
        new_idx
    });
    scratch.edges.push(target_idx);
}

fn add_table_candidate(
    pointer: StorageBufferAddr,
    table: bool,
    stage: Stage,
    tables_enabled: bool,
    tables_seen: &mut bool,
    table_candidates: &mut Vec<StorageBufferAddr>,
    pointers: &mut Vec<StorageBufferAddr>,
    dynamic: &mut bool,
    table_complete: &mut bool,
) {
    if pointers.contains(&pointer) {
        return;
    }
    if table && stage != Stage::Compute {
        *table_complete = false;
        return;
    }
    if table {
        *tables_seen = true;
        if !tables_enabled {
            *table_complete = false;
            return;
        }
        if !table_candidates.contains(&pointer) {
            table_candidates.push(pointer);
        }
    }
    pointers.push(pointer);
    *dynamic = true;
}

fn enqueue_table_holder(
    arena: &IrArena,
    value: Value,
    via_phi: bool,
    foreign: bool,
    branch: bool,
    back_edge: bool,
    holders: &mut Vec<(InstRef, bool, bool)>,
    holder_visited: &mut [HashSet<InstRef>; 2],
    table_complete: &mut bool,
) {
    let next_foreign = foreign || back_edge;
    if value.is_immediate(arena) {
        *table_complete = false;
        return;
    }
    let target = value.inst_recursive(arena);
    if holders.len() >= 8 && !holder_visited[usize::from(next_foreign)].contains(&target) {
        *table_complete = false;
        return;
    }
    if holder_visited[usize::from(next_foreign)].insert(target) {
        holders.push((target, via_phi || branch, next_foreign));
    }
}

/// Native programs: every constant buffer pointer the low address can come from, following only
/// additions, selects and phis. A predicated address assignment becomes a phi whose other input
/// can point into a different buffer, so the search does not stop at the first pointer. A pointer
/// read from an array at a dynamic offset contributes every mapped slot of the array.
fn native_pointer_candidates(
    arena: &IrArena,
    root: InstRef,
    env: &mut dyn Environment,
    dynamic: &mut bool,
    info: &mut StorageInfo,
    conditions: &TrackingConditions,
) -> NativeCandidates {
    let mut result = NativeCandidates::default();
    if !is_native_pointer_node(arena.inst(root).opcode()) {
        return result;
    }
    let StorageInfo {
        native_scratch: scratch, tables_seen, tables_enabled, table_candidates, ..
    } = info;
    let tables_enabled = *tables_enabled;

    scratch.node_index.clear();
    scratch.pending.clear();
    scratch.sources.clear();
    scratch.load_global64_nodes.clear();
    scratch.edge_begin.clear();
    scratch.edges.clear();
    scratch.has_immediate_arg.clear();

    {
        let idx = scratch.pending.len() as u32;
        scratch.node_index.insert(root, idx);
        scratch.pending.push(root);
        scratch.sources.push(0);
        scratch.has_immediate_arg.push(0);
    }

    let mut next = 0usize;
    while next < scratch.pending.len() {
        let inst_ref = scratch.pending[next];
        let inst = arena.inst(inst_ref);
        scratch.edge_begin.push(scratch.edges.len() as u32);
        match inst.opcode() {
            Opcode::GetCbufU32 | Opcode::GetCbufU32x2 => {
                let index = inst.arg(0);
                let offset = inst.arg(1);
                if index.is_immediate(arena) && !offset.is_immediate(arena) {
                    const MAX_SLOTS: u32 = 16;
                    let index_u32 = index.u32(arena);
                    let mut slots: Vec<(u32, u32)> = Vec::with_capacity(4);
                    let mut slot_visited: HashSet<InstRef> = HashSet::new();
                    let complete =
                        collect_pointer_slots(arena, offset, &mut slots, &mut slot_visited)
                            && !slots.is_empty();
                    for &(first, stride) in &slots {
                        if stride != 0 {
                            result.arrays.push(PointerArray {
                                first: StorageBufferAddr::new(index_u32, first),
                                stride,
                            });
                        }
                        let slot_count = if stride != 0 { MAX_SLOTS } else { 1 };
                        for slot in 0..slot_count {
                            let pointer = StorageBufferAddr::new(
                                index_u32,
                                first.wrapping_add(slot.wrapping_mul(stride)),
                            );
                            if is_aligned(pointer.offset, 8)
                                && !result.pointers.contains(&pointer)
                                && env.is_cbuf_storage_buffer_pointer(pointer.index, pointer.offset)
                            {
                                result.pointers.push(pointer);
                                *dynamic = true;
                            }
                        }
                    }
                    scratch.sources[next] = if complete { 2 } else { 1 };
                } else if index.is_immediate(arena) && offset.is_immediate(arena) {
                    let pointer = StorageBufferAddr::new(index.u32(arena), offset.u32(arena));
                    let is_pointer = is_aligned(pointer.offset, 8)
                        && env.is_cbuf_storage_buffer_pointer(pointer.index, pointer.offset);
                    if is_pointer && !result.pointers.contains(&pointer) {
                        result.pointers.push(pointer);
                    }
                    scratch.sources[next] = if is_pointer { 2 } else { 1 };
                }
            }
            Opcode::IAdd32 | Opcode::Phi => {
                for arg in (0..inst.num_args()).rev() {
                    enqueue_native_edge(arena, scratch, next, inst.arg(arg));
                }
            }
            Opcode::SelectU32 => {
                enqueue_native_edge(arena, scratch, next, inst.arg(1));
                enqueue_native_edge(arena, scratch, next, inst.arg(2));
            }
            Opcode::ShuffleIndex => {
                // A pointer made uniform (R2UR broadcasts the first active lane's value).
                enqueue_native_edge(arena, scratch, next, inst.arg(0));
            }
            Opcode::CompositeExtractU32x2 => {
                if inst.arg(1).is_immediate(arena) && inst.arg(1).u32(arena) == 0 {
                    enqueue_native_edge(arena, scratch, next, inst.arg(0));
                } else {
                    scratch.has_immediate_arg[next] = 1;
                }
            }
            Opcode::LoadGlobal64 => {
                scratch.load_global64_nodes.push(next as u32);
            }
            _ => {}
        }
        next += 1;
    }
    scratch.edge_begin.push(scratch.edges.len() as u32);

    if !scratch.load_global64_nodes.is_empty() {
        // Table loads whose pointer reaches the address from another iteration (a loop back edge)
        // or another lane (a shuffle): the access's conditions say nothing about their table
        // pointer.
        let n = scratch.pending.len();
        scratch.foreign_seen.clear();
        scratch.foreign_seen.resize(n * 2, 0);
        scratch.foreign_load.clear();
        scratch.foreign_load.resize(n, 0);
        scratch.foreign_queue.clear();
        scratch.foreign_queue.push((0u32, 0u8));
        let mut head = 0usize;
        while head < scratch.foreign_queue.len() {
            let (idx, foreign) = scratch.foreign_queue[head];
            head += 1;
            let seen_slot = (idx as usize) * 2 + (foreign as usize);
            if scratch.foreign_seen[seen_slot] != 0 {
                continue;
            }
            scratch.foreign_seen[seen_slot] = 1;
            let inst_ref = scratch.pending[idx as usize];
            let inst = arena.inst(inst_ref);
            let mut follow = |value: Value, next_foreign: u8| {
                if !value.is_immediate(arena)
                    && let Some(&target_idx) = scratch.node_index.get(&value.inst_recursive(arena))
                {
                    scratch.foreign_queue.push((target_idx, next_foreign));
                }
            };
            match inst.opcode() {
                Opcode::IAdd32 | Opcode::Phi => {
                    let is_phi = inst.opcode() == Opcode::Phi;
                    for arg in 0..inst.num_args() {
                        let next_foreign = u8::from(
                            foreign != 0
                                || (is_phi && conditions.is_back_edge(arena, inst_ref, arg)),
                        );
                        follow(inst.arg(arg), next_foreign);
                    }
                }
                Opcode::SelectU32 => {
                    follow(inst.arg(1), foreign);
                    follow(inst.arg(2), foreign);
                }
                Opcode::ShuffleIndex => {
                    follow(inst.arg(0), 1);
                }
                Opcode::CompositeExtractU32x2 => {
                    if inst.arg(1).is_immediate(arena) && inst.arg(1).u32(arena) == 0 {
                        follow(inst.arg(0), foreign);
                    }
                }
                Opcode::LoadGlobal64 if foreign != 0 => {
                    scratch.foreign_load[idx as usize] = 1;
                }
                _ => {}
            }
        }

        for &load_idx in &scratch.load_global64_nodes {
            let inst_ref = scratch.pending[load_idx as usize];
            // A pointer loaded from the memory a constant buffer pointer points to (the binding
            // reads it again for every dispatch and draw).
            // The table address: a tracked low word, or a constant buffer pointer packed whole.
            let holder_addr = track_low_address(arena, inst_ref);
            let has_holder_addr = holder_addr.is_some();
            let (holder_root, holder_offset) = if let Some(addr) = holder_addr {
                if addr.value.is_immediate(arena) {
                    continue;
                }
                (addr.value.inst_recursive(arena), addr.imm_offset)
            } else {
                let mut address = arena.inst(inst_ref).arg(0);
                let mut offset = 0i32;
                if !address.is_immediate(arena) {
                    let addr_inst = arena.inst(address.inst_recursive(arena));
                    if addr_inst.opcode() == Opcode::IAdd64 && addr_inst.arg(1).is_immediate(arena)
                    {
                        offset = (addr_inst.arg(1).u64(arena) as i64) as i32;
                        address = addr_inst.arg(0);
                    }
                }
                if address.is_immediate(arena) {
                    continue;
                }
                let pack_inst = arena.inst(address.inst_recursive(arena));
                if pack_inst.opcode() != Opcode::PackUint2x32
                    || pack_inst.arg(0).is_immediate(arena)
                {
                    continue;
                }
                (pack_inst.arg(0).inst_recursive(arena), offset)
            };
            if holder_offset < 0 || !is_aligned(holder_offset as u32, 8) {
                continue;
            }
            let indirect = holder_offset as u32;
            let mut table_complete = true;
            let initial_foreign = scratch.foreign_load[load_idx as usize] != 0;
            let mut holders: Vec<(InstRef, bool, bool)> = Vec::with_capacity(4);
            holders.push((holder_root, false, initial_foreign));
            let mut holder_visited: [HashSet<InstRef>; 2] = [HashSet::new(), HashSet::new()];
            holder_visited[usize::from(initial_foreign)].insert(holder_root);

            let mut pending_holder = 0usize;
            while pending_holder < holders.len() {
                let (holder_ref, via_phi, foreign) = holders[pending_holder];
                pending_holder += 1;
                let holder = arena.inst(holder_ref);
                match holder.opcode() {
                    Opcode::CompositeExtractU32x2 => {
                        if holder.arg(1).is_immediate(arena) && holder.arg(1).u32(arena) == 0 {
                            enqueue_table_holder(
                                arena,
                                holder.arg(0),
                                via_phi,
                                foreign,
                                false,
                                false,
                                &mut holders,
                                &mut holder_visited,
                                &mut table_complete,
                            );
                        } else {
                            table_complete = false;
                        }
                        continue;
                    }
                    Opcode::Phi => {
                        let num_args = holder.num_args();
                        let mut feasible: Vec<usize> = Vec::with_capacity(4);
                        for arg in 0..num_args {
                            if foreign || conditions.allows_phi(arena, holder_ref, arg) {
                                feasible.push(arg);
                            }
                        }
                        if feasible.is_empty() {
                            for arg in 0..num_args {
                                feasible.push(arg);
                            }
                        } else if feasible.len() < num_args {
                            result.pruned_at = conditions.current;
                        }
                        let multi = feasible.len() > 1;
                        for arg in feasible {
                            enqueue_table_holder(
                                arena,
                                holder.arg(arg),
                                via_phi,
                                foreign,
                                multi,
                                conditions.is_back_edge(arena, holder_ref, arg),
                                &mut holders,
                                &mut holder_visited,
                                &mut table_complete,
                            );
                        }
                        continue;
                    }
                    Opcode::SelectU32 => {
                        enqueue_table_holder(
                            arena,
                            holder.arg(1),
                            via_phi,
                            foreign,
                            true,
                            false,
                            &mut holders,
                            &mut holder_visited,
                            &mut table_complete,
                        );
                        enqueue_table_holder(
                            arena,
                            holder.arg(2),
                            via_phi,
                            foreign,
                            true,
                            false,
                            &mut holders,
                            &mut holder_visited,
                            &mut table_complete,
                        );
                        continue;
                    }
                    Opcode::GetCbufU32 | Opcode::GetCbufU32x2 => {}
                    _ => {
                        table_complete = false;
                        continue;
                    }
                }
                if !holder.arg(0).is_immediate(arena) {
                    table_complete = false;
                    continue;
                }
                let index = holder.arg(0).u32(arena);
                if holder.arg(1).is_immediate(arena) {
                    let pointer =
                        StorageBufferAddr::with_indirect(index, holder.arg(1).u32(arena), indirect);
                    if is_aligned(pointer.offset, 8)
                        && env.is_cbuf_storage_buffer_pointer(pointer.index, pointer.offset)
                    {
                        let stage = env.shader_stage();
                        add_table_candidate(
                            pointer,
                            via_phi || !has_holder_addr,
                            stage,
                            tables_enabled,
                            tables_seen,
                            table_candidates,
                            &mut result.pointers,
                            dynamic,
                            &mut table_complete,
                        );
                    } else {
                        table_complete = false;
                    }
                    continue;
                }
                const MAX_SLOTS: u32 = 16;
                let mut slots: Vec<(u32, u32)> = Vec::with_capacity(4);
                let mut slot_visited: HashSet<InstRef> = HashSet::new();
                table_complete &=
                    collect_pointer_slots(arena, holder.arg(1), &mut slots, &mut slot_visited)
                        && !slots.is_empty();
                for &(first, stride) in &slots {
                    if stride != 0 {
                        result.arrays.push(PointerArray {
                            first: StorageBufferAddr::with_indirect(index, first, indirect),
                            stride,
                        });
                    }
                    let slot_count = if stride != 0 { MAX_SLOTS } else { 1 };
                    for slot in 0..slot_count {
                        let pointer = StorageBufferAddr::with_indirect(
                            index,
                            first.wrapping_add(slot.wrapping_mul(stride)),
                            indirect,
                        );
                        if is_aligned(pointer.offset, 8)
                            && env.is_cbuf_indirect_storage_buffer_pointer(
                                pointer.index,
                                pointer.offset,
                                pointer.indirect,
                            )
                        {
                            let stage = env.shader_stage();
                            add_table_candidate(
                                pointer,
                                true,
                                stage,
                                tables_enabled,
                                tables_seen,
                                table_candidates,
                                &mut result.pointers,
                                dynamic,
                                &mut table_complete,
                            );
                        }
                    }
                }
            }
            scratch.sources[load_idx as usize] = if table_complete { 2 } else { 1 };
        }
    }

    // The pointer is in one input of an addition (the others are offsets), in every input of a phi
    // or select. A greatest fixed point: a phi reached again through a loop is complete when the
    // values entering the loop are.
    let n = scratch.pending.len();
    scratch.complete.clear();
    scratch.complete.resize(n, 1);
    let mut changed = true;
    while changed {
        changed = false;
        for idx in (0..n).rev() {
            let inst_ref = scratch.pending[idx];
            let begin = scratch.edge_begin[idx] as usize;
            let end = scratch.edge_begin[idx + 1] as usize;
            let value = match arena.inst(inst_ref).opcode() {
                Opcode::IAdd32 => {
                    let mut any = 0u8;
                    for &edge in &scratch.edges[begin..end] {
                        if scratch.complete[edge as usize] != 0 {
                            any = 1;
                            break;
                        }
                    }
                    any
                }
                Opcode::Phi
                | Opcode::SelectU32
                | Opcode::ShuffleIndex
                | Opcode::CompositeExtractU32x2 => {
                    if scratch.has_immediate_arg[idx] != 0 {
                        0
                    } else {
                        let mut all = 1u8;
                        for &edge in &scratch.edges[begin..end] {
                            if scratch.complete[edge as usize] == 0 {
                                all = 0;
                                break;
                            }
                        }
                        all
                    }
                }
                _ => u8::from(scratch.sources[idx] == 2),
            };
            if value != scratch.complete[idx] {
                scratch.complete[idx] = value;
                changed = true;
            }
        }
    }
    result.complete = scratch.complete[0] != 0;
    result
}

/// Collects the storage buffer used by a global memory instruction and the instruction itself.
/// Returns false when the access stays global without a buffer.
fn collect_storage_buffers(
    arena: &IrArena,
    block: BlockRef,
    inst_ref: InstRef,
    info: &mut StorageInfo,
    env: &mut dyn Environment,
    conditions: &TrackingConditions,
) -> bool {
    // NVN puts storage buffers in a specific range; bias towards these addresses to avoid false
    // positives.
    const NVN_BIAS: Bias = Bias { index: 0, offset_begin: 0x100, offset_end: 0x700, alignment: 16 };
    let inst_op = arena.inst(inst_ref).opcode();
    let Some(low_addr_info) = track_low_address(arena, inst_ref) else {
        // Failed to track the low address, use NVN fallbacks.
        return false;
    };
    if let Some(bindless_cbuf) = track_bindless_cbuf_descriptor(arena, &low_addr_info) {
        info.set.insert(bindless_cbuf);
        info.to_replace.push(StorageInst { storage_buffer: bindless_cbuf, inst: inst_ref, block });
        return true;
    }
    // First try to find storage buffers in the NVN address.
    let low_addr = low_addr_info.value;
    let paired_pointer =
        track_pointer_addend(arena, &low_addr_info, &info.iterator_words, conditions, false);
    let mut storage_buffer = paired_pointer;
    let native = env.is_native_program();
    if native
        && let Some(sb) = storage_buffer
        && !env.is_cbuf_storage_buffer_pointer(sb.index, sb.offset)
    {
        storage_buffer = None;
    }
    // A paired constant buffer pointer can be only one input of a select or phi whose other input
    // is a pointer loaded from that buffer. Rebasing on the constant buffer pointer then reads the
    // loaded path out of bounds as zeros, so look for loaded pointers here as well.
    let paired_found = storage_buffer.is_some();
    if native && !low_addr.is_immediate(arena) {
        let start = canonical_native_pointer_root(arena, low_addr.inst_recursive(arena));
        let pruned_mismatch = info
            .native_candidates
            .get(&start)
            .is_some_and(|c| c.pruned_at.is_some() && c.pruned_at != conditions.current);
        if pruned_mismatch {
            // Searched for an access in another block whose conditions left other inputs out.
            info.native_candidates.remove(&start);
        }
        if !info.native_candidates.contains_key(&start) {
            let mut dynamic = false;
            let cands =
                native_pointer_candidates(arena, start, env, &mut dynamic, info, conditions);
            info.native_candidates.insert(start, cands);
            if dynamic {
                info.native_dynamic.insert(start);
            }
        }
        let cands = info.native_candidates[&start].clone();
        let candidates = &cands.pointers;
        let has_loaded_pointer = candidates.iter().any(|c| c.indirect != u32::MAX);
        if paired_found
            && (!has_loaded_pointer || !info.bind_competing_loaded || !is_runtime_routable(inst_op))
        {
            // No pointer loaded from memory competes with the paired one, or the access cannot
            // stay global: keep the pair.
        } else if candidates.len() > 1
            || paired_found
            || (!candidates.is_empty() && info.native_dynamic.contains(&start))
        {
            // Bind every candidate and keep the access global; the backend picks the buffer at
            // run time. Rebasing on one of them drops the other path's accesses.
            let mut accepted = false;
            // Its own buffers, routed among alone when the candidates are complete and all bound.
            let mut routed = RoutedAccess {
                inst: inst_ref,
                buffers: StorageBufferSet::default(),
                arrays: cands.arrays,
            };
            let mut all_bound = cands.complete;
            if let Some(sb) = storage_buffer {
                // The paired pointer is the other input of the select or phi; bind it too.
                info.competing_loaded_bound = true;
                info.set.insert(sb);
                routed.buffers.insert(sb);
                if is_global_memory_write(inst_op) {
                    info.writes.insert(sb);
                }
            }
            for &candidate in candidates {
                if info.table_candidates.contains(&candidate) {
                    let holder = StorageBufferAddr::new(candidate.index, candidate.offset);
                    let takes_binding = |buffer: StorageBufferAddr| -> bool {
                        !info.set.contains(&buffer) && !info.counted.contains(&buffer)
                    };
                    let added = usize::from(takes_binding(candidate))
                        + usize::from(candidate.indirect != u32::MAX && takes_binding(holder));
                    if info.table_used + added > info.table_budget {
                        all_bound = false;
                        continue;
                    }
                    info.table_used += added;
                }
                info.set.insert(candidate);
                routed.buffers.insert(candidate);
                if is_global_memory_write(inst_op) {
                    info.writes.insert(candidate);
                    info.unbounded_writes.insert(candidate);
                }
                if candidate.indirect != u32::MAX {
                    // The backend reads the pointer through the buffer that holds it.
                    info.set.insert(StorageBufferAddr::new(candidate.index, candidate.offset));
                }
                accepted = true;
            }
            if accepted {
                info.native_runtime_bounds = true;
                if all_bound {
                    info.routed.push(routed);
                } else if is_global_memory_write(inst_op) {
                    info.untracked_writes = true;
                }
                return true;
            }
            // Only table entries, and no free binding for them: as if none had been found.
        } else if candidates.len() == 1 && !paired_found {
            // The one pointer the address is built from. The NVN search below only takes 16-byte
            // aligned slots, so for a pointer at an 8-byte slot it can return a dimension or stride
            // the address arithmetic reads instead, and the access then lands in the wrong buffer.
            storage_buffer = Some(candidates[0]);
        }
    }
    if native && storage_buffer.is_none() {
        // A pointer that is an atomic's address keeps its buffer while unmapped, for the atomic
        // and every access based on it. The binding reads the pointer again for every dispatch.
        let Some(pp) = paired_pointer else {
            return false;
        };
        if !info.atomic_pointers.contains(&pp) {
            return false;
        }
        storage_buffer = Some(pp);
    }
    let cached_track = |bias: Option<Bias>,
                        cache: &mut HashMap<InstRef, Option<StorageBufferAddr>>,
                        exhausted: &mut HashSet<InstRef>|
     -> Option<StorageBufferAddr> {
        if low_addr.is_immediate(arena) {
            return track(arena, low_addr, bias, exhausted);
        }
        let start = low_addr.inst_recursive(arena);
        if let Some(&cached) = cache.get(&start) {
            return cached;
        }
        let result = track(arena, low_addr, bias, exhausted);
        cache.insert(start, result);
        result
    };
    if storage_buffer.is_none() {
        storage_buffer =
            track_pointer_addend(arena, &low_addr_info, &info.iterator_words, conditions, true);
    }
    if storage_buffer.is_none() {
        storage_buffer = track_addend(arena, low_addr);
    }
    if storage_buffer.is_none() {
        storage_buffer =
            cached_track(Some(NVN_BIAS), &mut info.biased_tracks, &mut info.biased_exhausted);
    }
    if storage_buffer.is_none() {
        // If it fails, track without a bias.
        storage_buffer =
            cached_track(None, &mut info.unbiased_tracks, &mut info.unbiased_exhausted);
    }
    let Some(sb) = storage_buffer else {
        // Failed to track, fall back to global memory.
        return false;
    };
    if is_global_memory_write(inst_op) {
        info.writes.insert(sb);
    }
    info.set.insert(sb);
    info.to_replace.push(StorageInst { storage_buffer: sb, inst: inst_ref, block });
    true
}

/// Bytes a global store or atomic writes.
const fn store_size(opcode: Opcode) -> u32 {
    match opcode {
        Opcode::WriteGlobalS8 | Opcode::WriteGlobalU8 => 1,
        Opcode::WriteGlobalS16 | Opcode::WriteGlobalU16 => 2,
        Opcode::WriteGlobal64
        | Opcode::GlobalAtomicIAdd64
        | Opcode::GlobalAtomicSMin64
        | Opcode::GlobalAtomicUMin64
        | Opcode::GlobalAtomicSMax64
        | Opcode::GlobalAtomicUMax64
        | Opcode::GlobalAtomicAnd64
        | Opcode::GlobalAtomicOr64
        | Opcode::GlobalAtomicXor64
        | Opcode::GlobalAtomicExchange64
        | Opcode::GlobalAtomicIAdd32x2
        | Opcode::GlobalAtomicSMin32x2
        | Opcode::GlobalAtomicUMin32x2
        | Opcode::GlobalAtomicSMax32x2
        | Opcode::GlobalAtomicUMax32x2
        | Opcode::GlobalAtomicAnd32x2
        | Opcode::GlobalAtomicOr32x2
        | Opcode::GlobalAtomicXor32x2
        | Opcode::GlobalAtomicExchange32x2
        | Opcode::GlobalAtomicAddF32x2
        | Opcode::GlobalAtomicMinF32x2
        | Opcode::GlobalAtomicMaxF32x2 => 8,
        Opcode::WriteGlobal128 => 16,
        _ => 4,
    }
}

/// An upper bound of an unsigned 32-bit value for every invocation of a dispatch:
/// `c + sum(coef[i] * id[i])` over `gl_LocalInvocationID.xyz` (0-2) and `gl_WorkGroupID.xyz`
/// (3-5), plus `base` times the storage buffer's pointer word. All coefficients are non-negative,
/// so the bound is largest at the largest ids.
///
/// An exact bound is the value itself modulo 2^32, so a negative `c` means the value can wrap below
/// zero and is no bound for an unsigned operation. An inexact bound (a select, mask, shift or field
/// extract) is only an upper bound, with `c >= 0`: subtracting from it or scaling a value that can
/// wrap by it can wrap too, so those leave the value unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IdBound {
    c: i64,
    coef: [u64; 6],
    base: u32,
    exact: bool,
}

impl Default for IdBound {
    fn default() -> Self {
        Self { c: 0, coef: [0; 6], base: 0, exact: true }
    }
}

impl IdBound {
    fn is_constant(&self) -> bool {
        self.base == 0 && self.coef.iter().all(|&v| v == 0)
    }

    const fn has_group_terms(&self) -> bool {
        self.coef[3] != 0 || self.coef[4] != 0 || self.coef[5] != 0
    }
}

/// Proves where a program's stores to one storage buffer can land relative to its pointer word.
/// Anything not provably affine in the invocation and workgroup ids with constant non-negative
/// strides (a value loaded from memory or read from another constant buffer word, a loop-carried
/// index, a signed or 64-bit computation) leaves the extent unknown.
struct StoreExtentAnalysis {
    buffer: StorageBufferAddr,
    workgroup: [u32; 3],
    memo: HashMap<InstRef, Option<IdBound>>,
    active: HashSet<InstRef>,
    guard: Option<IdBound>,
    guard_failed: bool,
}

impl StoreExtentAnalysis {
    const CONST_LIMIT: i64 = 1i64 << 40;
    const COEF_LIMIT: u64 = 1u64 << 32;
    const MAX_DEPTH: u32 = 256;

    fn new(buffer: StorageBufferAddr, workgroup: [u32; 3]) -> Self {
        Self {
            buffer,
            workgroup,
            memo: HashMap::new(),
            active: HashSet::new(),
            guard: None,
            guard_failed: false,
        }
    }

    /// Extent of one store, merged into `extent`.
    fn add_store(&mut self, arena: &IrArena, inst: InstRef, extent: &mut StorageWriteExtent) {
        let Some(store) = self.store_extent(arena, inst) else {
            *extent = StorageWriteExtent::default();
            return;
        };
        merge_storage_write_extent(extent, &store);
    }

    fn store_extent(&mut self, arena: &IrArena, inst: InstRef) -> Option<StorageWriteExtent> {
        let addr = track_low_address(arena, inst)?;
        let low = self.evaluate(arena, addr.value, 0)?;
        if low.base != 1 || self.guard_failed {
            return None;
        }
        // Below zero, invocation 0's offset wraps modulo 2^32 (see IdBound).
        let start = low.c + i64::from(addr.imm_offset);
        let end = start + i64::from(store_size(arena.inst(inst).opcode()));
        if start < 0 || end > 0xffff_ffff_i64 {
            return None;
        }
        let mut result = StorageWriteExtent {
            bounded: true,
            const_end: end as u32,
            ..StorageWriteExtent::default()
        };
        for i in 0..3 {
            if low.coef[i] >= Self::COEF_LIMIT || low.coef[i + 3] >= Self::COEF_LIMIT {
                return None;
            }
            result.local_stride[i] = low.coef[i] as u32;
            result.group_stride[i] = low.coef[i + 3] as u32;
        }
        if let Some(g) = self.guard {
            if g.c > 0xffff_i64 {
                return None;
            }
            result.guarded = true;
            result.guard_const = g.c.max(0) as u32;
            for i in 0..3 {
                if g.coef[i] > 0xffff || g.coef[i + 3] > 0xffff {
                    return None;
                }
                result.guard_local_stride[i] = g.coef[i] as u32;
                result.guard_group_stride[i] = g.coef[i + 3] as u32;
            }
        }
        Some(result)
    }

    fn checked(value: IdBound) -> Option<IdBound> {
        if !(-Self::CONST_LIMIT..=Self::CONST_LIMIT).contains(&value.c) || value.base > 1 {
            return None;
        }
        for coef in value.coef {
            if coef >= Self::COEF_LIMIT {
                return None;
            }
        }
        Some(value)
    }

    fn constant(value: i64) -> IdBound {
        IdBound { c: value, ..IdBound::default() }
    }

    fn inexact(mut value: IdBound) -> IdBound {
        value.exact = false;
        value
    }

    fn sum(lhs: &IdBound, rhs: &IdBound) -> Option<IdBound> {
        // An upper bound minus a constant: the value itself can be below the constant.
        if (!lhs.exact && rhs.c < 0) || (!rhs.exact && lhs.c < 0) {
            return None;
        }
        let result = IdBound {
            c: lhs.c + rhs.c,
            coef: std::array::from_fn(|i| lhs.coef[i] + rhs.coef[i]),
            base: lhs.base + rhs.base,
            exact: lhs.exact && rhs.exact,
        };
        Self::checked(result)
    }

    /// Component-wise maximum: a bound of either value (ids are non-negative). A value that can
    /// wrap below zero is larger than any bound of the other.
    fn max(lhs: &IdBound, rhs: &IdBound) -> Option<IdBound> {
        if lhs.base != rhs.base || lhs.c < 0 || rhs.c < 0 {
            return None;
        }
        let result = IdBound {
            c: lhs.c.max(rhs.c),
            coef: std::array::from_fn(|i| lhs.coef[i].max(rhs.coef[i])),
            base: lhs.base,
            exact: false,
        };
        Some(result)
    }

    /// `value * factor`, where an inexact factor only bounds the multiplier: then the value must
    /// not wrap below zero.
    fn scale(value: &IdBound, factor: u64, exact_factor: bool) -> Option<IdBound> {
        if value.base != 0 || factor >= Self::COEF_LIMIT || (!exact_factor && value.c < 0) {
            return None;
        }
        // Before multiplying: |c| is at most 2^40 and factor is below 2^32, so the product could
        // overflow 64 bits (either sign).
        let magnitude = value.c.unsigned_abs();
        if magnitude != 0 && factor > (Self::CONST_LIMIT as u64) / magnitude {
            return None;
        }
        let mut result = IdBound {
            c: value.c * (factor as i64),
            coef: [0; 6],
            base: 0,
            exact: value.exact && exact_factor,
        };
        for (dst, &src) in result.coef.iter_mut().zip(&value.coef) {
            if src != 0 && factor > (Self::COEF_LIMIT - 1) / src {
                return None;
            }
            *dst = src * factor;
        }
        Self::checked(result)
    }

    /// `value >> shift`, rounded up term by term (the sum of the rounded terms bounds the shifted
    /// sum).
    fn shift_down(value: &IdBound, shift: u32) -> Option<IdBound> {
        if value.base != 0 || value.c < 0 || shift >= 32 {
            return None;
        }
        let up = |x: u64| -> u64 { (x + (1u64 << shift) - 1) >> shift };
        let result = IdBound {
            c: up(value.c as u64) as i64,
            coef: std::array::from_fn(|i| up(value.coef[i])),
            base: 0,
            exact: false,
        };
        Some(result)
    }

    /// The value's bound when only its local-id terms vary (the workgroup size is fixed), or
    /// `None` when it has workgroup terms or the pointer.
    fn static_max(&self, value: &IdBound) -> Option<u64> {
        if value.base != 0 || value.has_group_terms() || value.c < 0 {
            return None;
        }
        let mut total = value.c as u64;
        for (&coef, &wg) in value.coef[..3].iter().zip(&self.workgroup) {
            if wg == 0 {
                return None;
            }
            total = total.wrapping_add(coef.wrapping_mul(u64::from(wg - 1)));
        }
        Some(total)
    }

    /// Requires a value to stay below 2^16 for the bound to hold.
    fn guard(&mut self, value: &IdBound) {
        if value.base != 0 || value.c < 0 {
            self.guard_failed = true;
            return;
        }
        let Some(existing) = self.guard else {
            self.guard = Some(*value);
            return;
        };
        let Some(merged) = Self::max(&existing, value) else {
            self.guard_failed = true;
            return;
        };
        self.guard = Some(merged);
    }

    fn bit_field_extract(
        &mut self,
        arena: &IrArena,
        inst_ref: InstRef,
        depth: u32,
    ) -> Option<IdBound> {
        let inst = arena.inst(inst_ref);
        let arg0 = inst.arg(0);
        let arg1 = inst.arg(1);
        let arg2 = inst.arg(2);
        if !arg1.is_immediate(arena) || !arg2.is_immediate(arena) {
            return None;
        }
        let offset = arg1.u32(arena);
        let count = arg2.u32(arena);
        if offset >= 32 || !(1..=32).contains(&count) {
            return None;
        }
        if arg0.is_immediate(arena) {
            let field = (u64::from(arg0.u32(arena)) >> offset) & ((1u64 << count) - 1);
            return Some(Self::constant(field as i64));
        }
        let source = self.evaluate(arena, arg0, depth + 1);
        let field_max = if count <= 24 {
            Some(Self::inexact(IdBound { c: (1i64 << count) - 1, ..IdBound::default() }))
        } else {
            None
        };
        let Some(src) = source else {
            return field_max;
        };
        if src.base != 0 || src.c < 0 {
            return field_max;
        }
        if let Some(static_max) = self.static_max(&src)
            && (static_max >> offset) == 0
        {
            return Some(Self::constant(0));
        }
        if offset == 0 {
            // A low field is at most the whole value.
            return Some(if count == 32 { src } else { Self::inexact(src) });
        }
        if offset >= 16 {
            // The high half of a lowered 32-bit multiplication's operand: zero while the operand
            // stays below 2^16, which the dispatch checks.
            self.guard(&src);
            return Some(Self::constant(0));
        }
        Self::shift_down(&src, offset)
    }

    fn evaluate(&mut self, arena: &IrArena, value: Value, depth: u32) -> Option<IdBound> {
        if value.is_immediate(arena) {
            if value.ty(arena) != Type::U32 {
                return None;
            }
            return Some(Self::constant(i64::from(value.u32(arena) as i32)));
        }
        if depth > Self::MAX_DEPTH {
            return None;
        }
        let inst = value.inst_recursive(arena);
        if let Some(&cached) = self.memo.get(&inst) {
            return cached;
        }
        if !self.active.insert(inst) {
            // A cycle: a loop-carried value.
            return None;
        }
        let result = self.evaluate_inst(arena, inst, depth);
        self.active.remove(&inst);
        self.memo.insert(inst, result);
        result
    }

    fn evaluate_inst(&mut self, arena: &IrArena, inst_ref: InstRef, depth: u32) -> Option<IdBound> {
        if let Some(word) = cbuf_word(arena, inst_ref) {
            return if word == self.buffer {
                Some(IdBound { base: 1, ..IdBound::default() })
            } else {
                None
            };
        }
        let inst = arena.inst(inst_ref);
        match inst.opcode() {
            Opcode::CompositeExtractU32x3 => {
                if inst.arg(0).is_immediate(arena)
                    || !inst.arg(1).is_immediate(arena)
                    || inst.arg(1).u32(arena) > 2
                {
                    return None;
                }
                let vector = arena.inst(inst.arg(0).inst_recursive(arena)).opcode();
                let element = inst.arg(1).u32(arena) as usize;
                let mut result = IdBound::default();
                if vector == Opcode::LocalInvocationId {
                    result.coef[element] = 1;
                } else if vector == Opcode::WorkgroupId {
                    result.coef[3 + element] = 1;
                } else {
                    return None;
                }
                Some(result)
            }
            Opcode::IAdd32 => {
                let lhs = self.evaluate(arena, inst.arg(0), depth + 1)?;
                let rhs = self.evaluate(arena, inst.arg(1), depth + 1)?;
                Self::sum(&lhs, &rhs)
            }
            Opcode::ISub32 => {
                let lhs = self.evaluate(arena, inst.arg(0), depth + 1)?;
                let rhs = self.evaluate(arena, inst.arg(1), depth + 1)?;
                // Subtracting a bound of the subtrahend bounds nothing.
                if !rhs.is_constant() || !rhs.exact {
                    return None;
                }
                Self::sum(&lhs, &IdBound { c: -rhs.c, ..IdBound::default() })
            }
            Opcode::IMul32 => {
                let lhs = self.evaluate(arena, inst.arg(0), depth + 1)?;
                let rhs = self.evaluate(arena, inst.arg(1), depth + 1)?;
                if rhs.is_constant() && rhs.c >= 0 {
                    return Self::scale(&lhs, rhs.c as u64, rhs.exact);
                }
                if lhs.is_constant() && lhs.c >= 0 {
                    return Self::scale(&rhs, lhs.c as u64, lhs.exact);
                }
                None
            }
            Opcode::ShiftLeftLogical32 => {
                if !inst.arg(1).is_immediate(arena) || inst.arg(1).u32(arena) >= 32 {
                    return None;
                }
                let shift = inst.arg(1).u32(arena);
                let lhs = self.evaluate(arena, inst.arg(0), depth + 1)?;
                Self::scale(&lhs, 1u64 << shift, true)
            }
            Opcode::ShiftRightLogical32 => {
                if !inst.arg(1).is_immediate(arena) {
                    return None;
                }
                let shift = inst.arg(1).u32(arena);
                let lhs = self.evaluate(arena, inst.arg(0), depth + 1)?;
                Self::shift_down(&lhs, shift)
            }
            Opcode::BitwiseAnd32 => {
                // x & y <= min(x, y) for unsigned values.
                let lhs = self.evaluate(arena, inst.arg(0), depth + 1);
                let rhs = self.evaluate(arena, inst.arg(1), depth + 1);
                let usable = |bound: Option<IdBound>| -> Option<IdBound> {
                    bound.filter(|b| b.base == 0 && b.c >= 0)
                };
                for side in [rhs, lhs] {
                    if let Some(b) = usable(side)
                        && b.is_constant()
                        && b.c <= 0xff_ffff
                    {
                        return Some(Self::inexact(b));
                    }
                }
                for side in [lhs, rhs] {
                    if let Some(b) = usable(side) {
                        return Some(Self::inexact(b));
                    }
                }
                None
            }
            Opcode::BitwiseOr32 | Opcode::BitwiseXor32 | Opcode::UMax32 => {
                // x | y, x ^ y and max(x, y) are at most x + y for unsigned values.
                let lhs = self.evaluate(arena, inst.arg(0), depth + 1)?;
                let rhs = self.evaluate(arena, inst.arg(1), depth + 1)?;
                if lhs.base != 0 || rhs.base != 0 || lhs.c < 0 || rhs.c < 0 {
                    return None;
                }
                Self::sum(&lhs, &rhs).map(Self::inexact)
            }
            Opcode::UMin32 => {
                let lhs = self.evaluate(arena, inst.arg(0), depth + 1);
                let rhs = self.evaluate(arena, inst.arg(1), depth + 1);
                for side in [rhs, lhs] {
                    if let Some(b) = side
                        && b.base == 0
                        && b.c >= 0
                    {
                        return Some(Self::inexact(b));
                    }
                }
                None
            }
            Opcode::BitFieldUExtract => self.bit_field_extract(arena, inst_ref, depth),
            Opcode::BitFieldInsert => {
                // (base & ~mask) | ((insert << offset) & mask) <= base + (insert << offset)
                if !inst.arg(2).is_immediate(arena)
                    || !inst.arg(3).is_immediate(arena)
                    || inst.arg(2).u32(arena) >= 32
                {
                    return None;
                }
                let shift = inst.arg(2).u32(arena);
                let base_value = self.evaluate(arena, inst.arg(0), depth + 1)?;
                let insert = self.evaluate(arena, inst.arg(1), depth + 1)?;
                if base_value.base != 0 || insert.base != 0 || base_value.c < 0 || insert.c < 0 {
                    return None;
                }
                let shifted = Self::scale(&insert, 1u64 << shift, true)?;
                Self::sum(&base_value, &shifted).map(Self::inexact)
            }
            Opcode::SelectU32 => {
                let lhs = self.evaluate(arena, inst.arg(1), depth + 1)?;
                let rhs = self.evaluate(arena, inst.arg(2), depth + 1)?;
                Self::max(&lhs, &rhs)
            }
            Opcode::Phi => {
                let mut result: Option<IdBound> = None;
                for index in 0..inst.num_args() {
                    let incoming = self.evaluate(arena, inst.arg(index), depth + 1)?;
                    result = match result {
                        Some(existing) => Some(Self::max(&existing, &incoming)?),
                        None => Some(incoming),
                    };
                }
                result
            }
            _ => None,
        }
    }
}

/// Returns the byte offset for an equivalent storage instruction.
fn storage_offset(
    arena: &mut IrArena,
    block: BlockRef,
    inst: InstRef,
    buffer: StorageBufferAddr,
    alignment: u32,
) -> U32 {
    let low_addr = track_low_address(arena, inst);
    let mut ir = IREmitter::at(arena, block, Some(inst));
    let offset = if let Some(low) = low_addr {
        let mut off = low.value;
        if low.imm_offset != 0 {
            let imm = ir.imm32_i32(low.imm_offset);
            off = ir.iadd(off, imm);
        }
        off
    } else {
        let arg0 = ir.arena.inst(inst).arg(0);
        ir.uconvert(32, arg0)
    };
    // Subtract the least significant 32 bits from the guest offset. The result is the storage
    // buffer offset in bytes.
    let cbuf_idx = ir.imm32(buffer.index);
    let cbuf_off = ir.imm32(buffer.offset);
    let mut low_cbuf = ir.get_cbuf(cbuf_idx, cbuf_off);
    if buffer.is_bindless_cbuf {
        let shift = ir.imm32(4);
        low_cbuf = ir.shift_left_logical(low_cbuf, shift);
    }
    // Align the offset base to match the host alignment requirements.
    let align_mask = ir.imm32(!alignment.wrapping_sub(1));
    low_cbuf = ir.bitwise_and(low_cbuf, align_mask);
    ir.isub(offset, low_cbuf)
}

/// Replace a global memory load instruction with its storage buffer equivalent.
fn replace_load(
    arena: &mut IrArena,
    block: BlockRef,
    inst: InstRef,
    storage_index: U32,
    offset: U32,
) {
    let (new_opcode, flags) = {
        let i = arena.inst(inst);
        (global_to_storage(i.opcode()), i.flags_raw())
    };
    let new_inst =
        arena.prepend_new_inst(block, Some(inst), new_opcode, &[storage_index, offset], flags);
    arena.replace_uses_with(inst, Value::Inst(new_inst));
}

/// Replace a global memory write instruction with its storage buffer equivalent.
fn replace_write(
    arena: &mut IrArena,
    block: BlockRef,
    inst: InstRef,
    storage_index: U32,
    offset: U32,
) {
    let (new_opcode, arg1) = {
        let i = arena.inst(inst);
        (global_to_storage(i.opcode()), i.arg(1))
    };
    arena.prepend_new_inst(block, Some(inst), new_opcode, &[storage_index, offset, arg1], 0);
    arena.invalidate(inst);
}

/// Replace an atomic operation on global memory with its storage buffer equivalent.
fn replace_atomic(
    arena: &mut IrArena,
    block: BlockRef,
    inst: InstRef,
    storage_index: U32,
    offset: U32,
) {
    let (new_opcode, arg1) = {
        let i = arena.inst(inst);
        (global_to_storage(i.opcode()), i.arg(1))
    };
    let new_inst =
        arena.prepend_new_inst(block, Some(inst), new_opcode, &[storage_index, offset, arg1], 0);
    arena.replace_uses_with(inst, Value::Inst(new_inst));
}

/// Replace a global compare-exchange with its storage buffer equivalent, keeping both operands.
fn replace_atomic_compare_exchange(
    arena: &mut IrArena,
    block: BlockRef,
    inst: InstRef,
    storage_index: U32,
    offset: U32,
) {
    let (new_opcode, arg1, arg2) = {
        let i = arena.inst(inst);
        (global_to_storage(i.opcode()), i.arg(1), i.arg(2))
    };
    let new_inst = arena.prepend_new_inst(
        block,
        Some(inst),
        new_opcode,
        &[storage_index, offset, arg1, arg2],
        0,
    );
    arena.replace_uses_with(inst, Value::Inst(new_inst));
}

/// Replace a global memory instruction with its storage buffer equivalent.
fn replace(arena: &mut IrArena, block: BlockRef, inst: InstRef, storage_index: U32, offset: U32) {
    let op = arena.inst(inst).opcode();
    match op {
        Opcode::LoadGlobalS8
        | Opcode::LoadGlobalU8
        | Opcode::LoadGlobalS16
        | Opcode::LoadGlobalU16
        | Opcode::LoadGlobal32
        | Opcode::LoadGlobal64
        | Opcode::LoadGlobal128 => replace_load(arena, block, inst, storage_index, offset),
        Opcode::WriteGlobalS8
        | Opcode::WriteGlobalU8
        | Opcode::WriteGlobalS16
        | Opcode::WriteGlobalU16
        | Opcode::WriteGlobal32
        | Opcode::WriteGlobal64
        | Opcode::WriteGlobal128 => replace_write(arena, block, inst, storage_index, offset),
        Opcode::GlobalAtomicIAdd32
        | Opcode::GlobalAtomicSMin32
        | Opcode::GlobalAtomicUMin32
        | Opcode::GlobalAtomicSMax32
        | Opcode::GlobalAtomicUMax32
        | Opcode::GlobalAtomicInc32
        | Opcode::GlobalAtomicDec32
        | Opcode::GlobalAtomicAnd32
        | Opcode::GlobalAtomicOr32
        | Opcode::GlobalAtomicXor32
        | Opcode::GlobalAtomicExchange32
        | Opcode::GlobalAtomicIAdd64
        | Opcode::GlobalAtomicSMin64
        | Opcode::GlobalAtomicUMin64
        | Opcode::GlobalAtomicSMax64
        | Opcode::GlobalAtomicUMax64
        | Opcode::GlobalAtomicAnd64
        | Opcode::GlobalAtomicOr64
        | Opcode::GlobalAtomicXor64
        | Opcode::GlobalAtomicExchange64
        | Opcode::GlobalAtomicIAdd32x2
        | Opcode::GlobalAtomicSMin32x2
        | Opcode::GlobalAtomicUMin32x2
        | Opcode::GlobalAtomicSMax32x2
        | Opcode::GlobalAtomicUMax32x2
        | Opcode::GlobalAtomicAnd32x2
        | Opcode::GlobalAtomicOr32x2
        | Opcode::GlobalAtomicXor32x2
        | Opcode::GlobalAtomicExchange32x2
        | Opcode::GlobalAtomicAddF32
        | Opcode::GlobalAtomicAddF16x2
        | Opcode::GlobalAtomicAddF32x2
        | Opcode::GlobalAtomicMinF16x2
        | Opcode::GlobalAtomicMinF32x2
        | Opcode::GlobalAtomicMaxF16x2
        | Opcode::GlobalAtomicMaxF32x2 => replace_atomic(arena, block, inst, storage_index, offset),
        Opcode::GlobalAtomicCompareExchange32 => {
            replace_atomic_compare_exchange(arena, block, inst, storage_index, offset)
        }
        _ => throw_invalid_argument(format!("Invalid global memory opcode {op}")),
    }
}

fn collect_pass(
    arena: &IrArena,
    post_order_blocks: &[BlockRef],
    info: &mut StorageInfo,
    env: &mut dyn Environment,
    conditions: &mut TrackingConditions,
) {
    for &block in post_order_blocks {
        for inst_ref in arena.block_iter(block) {
            let op = arena.inst(inst_ref).opcode();
            if !is_global_memory(op) {
                continue;
            }
            conditions.current = Some(block);
            let bound = collect_storage_buffers(arena, block, inst_ref, info, env, conditions);
            info.untracked_writes |= !bound && is_global_memory_write(op);
        }
    }
}

/// Returns the maximum number of storage buffers a single stage may bind under `host_info`.
#[must_use]
pub fn storage_buffer_limit(host_info: &HostTranslateInfo) -> usize {
    let mut limit = Info::MAX_SSBOS;
    for device_limit in [
        host_info.max_per_stage_descriptor_storage_buffers,
        host_info.max_descriptor_set_storage_buffers,
    ] {
        if device_limit != 0 {
            limit = limit.min(device_limit as usize);
        }
    }
    limit
}

/// Lowers tracked global memory accesses into storage buffer descriptors and instructions,
/// builds per-access routing sets for native multi-candidate pointers, and computes symbolic
/// store write extents.
pub fn global_memory_to_storage_buffer_pass(
    env: &mut dyn Environment,
    program: &mut Program,
    host_info: &HostTranslateInfo,
) {
    let has_global_memory = program.post_order_blocks.iter().any(|&block| {
        program
            .arena
            .block_iter(block)
            .any(|inst| is_global_memory(program.arena.inst(inst).opcode()))
    });
    if !has_global_memory {
        return;
    }
    let max_ssbos = storage_buffer_limit(host_info);
    let mut conditions = TrackingConditions::new(program);
    let mut info = StorageInfo::new();
    // Without 64-bit integers the backend cannot route global accesses among bound buffers.
    info.bind_competing_loaded = host_info.support_int64;
    info.iterator_words = collect_iterator_words(program);
    info.atomic_pointers = collect_atomic_pointers(program);

    collect_pass(&program.arena, &program.post_order_blocks, &mut info, env, &mut conditions);
    if info.competing_loaded_bound && info.set.len() > max_ssbos {
        // Not enough bindings for the loaded pointers that compete with paired ones: keep the
        // pairs, as if no loaded pointer competed.
        let mut paired = StorageInfo::new();
        paired.iterator_words = info.iterator_words;
        paired.atomic_pointers = info.atomic_pointers;
        paired.bind_competing_loaded = false;
        info = paired;
        collect_pass(&program.arena, &program.post_order_blocks, &mut info, env, &mut conditions);
    }
    if info.tables_seen && info.set.len() < max_ssbos {
        // Again with pointer table entries, in the bindings the first pass left free.
        let mut with_tables = StorageInfo::new();
        with_tables.iterator_words = info.iterator_words.clone();
        with_tables.atomic_pointers = info.atomic_pointers.clone();
        with_tables.bind_competing_loaded = info.bind_competing_loaded;
        with_tables.tables_enabled = true;
        with_tables.table_budget = max_ssbos - info.set.len();
        with_tables.counted = info.set.clone();
        std::mem::swap(&mut info, &mut with_tables);
        collect_pass(&program.arena, &program.post_order_blocks, &mut info, env, &mut conditions);
        if info.set.len() > max_ssbos {
            // Never more storage buffers than a stage binds: without the table entries, then.
            info = with_tables;
        }
    }
    if info.set.len() > max_ssbos {
        // Binding only some of them would drop the accesses through the others.
        throw_not_implemented(format!(
            "Binding {} storage buffers to a stage that binds {max_ssbos}",
            info.set.len()
        ));
    }
    program.info.native_global_bounds |= info.native_runtime_bounds;
    // Store extents, before the accesses are rebased (the analysis reads the guest addresses).
    // None while a store stays global: the backend routes it to the descriptor whose pointer is the
    // closest one at or below the address, which need not be one of the store's candidates.
    let mut extents: BTreeMap<StorageBufferAddr, StorageWriteExtent> = BTreeMap::new();
    if !info.untracked_writes && info.unbounded_writes.is_empty() {
        let mut analyses: BTreeMap<StorageBufferAddr, StoreExtentAnalysis> = BTreeMap::new();
        for &storage_inst in &info.to_replace {
            let op = program.arena.inst(storage_inst.inst).opcode();
            if !is_global_memory_write(op)
                || info.unbounded_writes.contains(&storage_inst.storage_buffer)
            {
                continue;
            }
            let analysis = analyses.entry(storage_inst.storage_buffer).or_insert_with(|| {
                // An empty bounded extent, widened by every store.
                extents.insert(
                    storage_inst.storage_buffer,
                    StorageWriteExtent { bounded: true, ..StorageWriteExtent::default() },
                );
                StoreExtentAnalysis::new(storage_inst.storage_buffer, program.workgroup_size)
            });
            let extent = extents
                .get_mut(&storage_inst.storage_buffer)
                .expect("extent inserted alongside analysis");
            analysis.add_store(&program.arena, storage_inst.inst, extent);
        }
    }
    for routed in &mut info.routed {
        // A dynamic index can reach slots past those searched, bound for other accesses.
        let is_write = is_global_memory_write(program.arena.inst(routed.inst).opcode());
        for array in &routed.arrays {
            for &buffer in info.set.iter() {
                if buffer.index == array.first.index
                    && buffer.indirect == array.first.indirect
                    && buffer.offset >= array.first.offset
                    && (buffer.offset - array.first.offset).is_multiple_of(array.stride)
                {
                    routed.buffers.insert(buffer);
                    if is_write {
                        info.writes.insert(buffer);
                    }
                }
            }
        }
    }
    let mark_all_native_written = info.untracked_writes && program.info.native_global_bounds;
    for &storage_buffer in info.set.iter() {
        let is_written = mark_all_native_written || info.writes.contains(&storage_buffer);
        let write_extent = if is_written {
            extents.get(&storage_buffer).copied().unwrap_or_default()
        } else {
            StorageWriteExtent::default()
        };
        program.info.storage_buffers_descriptors.push(StorageBufferDescriptor {
            cbuf_index: storage_buffer.index,
            cbuf_offset: storage_buffer.offset,
            count: 1,
            is_written,
            indirect_offset: storage_buffer.indirect,
            write_extent,
            is_bindless_cbuf: storage_buffer.is_bindless_cbuf,
        });
    }
    // Among every bound buffer, the closest base at or below the address can belong to a buffer
    // bound for another access. An access whose candidates are complete was built from one of
    // them, so the backend routes it among them alone (one routing function per distinct set).
    let mut route_indices: BTreeMap<Vec<u32>, u32> = BTreeMap::new();
    for routed in &info.routed {
        if routed.buffers.len() == info.set.len() {
            continue;
        }
        let mut buffers = Vec::with_capacity(routed.buffers.len());
        for buffer in routed.buffers.iter() {
            let idx =
                info.set.index_of(buffer).expect("routed buffer must exist in info.set") as u32;
            buffers.push(idx);
        }
        let route_idx = match route_indices.entry(buffers) {
            std::collections::btree_map::Entry::Occupied(e) => *e.get(),
            std::collections::btree_map::Entry::Vacant(e) => {
                let next_idx = program.global_memory_routes.len() as u32;
                program.global_memory_routes.push(e.key().clone());
                *e.insert(next_idx)
            }
        };
        program.global_memory_route.insert(routed.inst, route_idx);
    }
    for &storage_inst in &info.to_replace {
        let storage_buffer = storage_inst.storage_buffer;
        let idx = info.set.index_of(&storage_buffer).expect("storage buffer must exist in info.set")
            as u32;
        let index = Value::U32(idx);
        let offset = storage_offset(
            &mut program.arena,
            storage_inst.block,
            storage_inst.inst,
            storage_buffer,
            host_info.min_ssbo_alignment as u32,
        );
        replace(&mut program.arena, storage_inst.block, storage_inst.inst, index, offset);
    }
}

/// Merges `source`'s storage buffer descriptors into `base` (up to `limit`) and returns the
/// binding index remapping vector for `source`'s descriptors.
pub fn join_storage_info(base: &mut Info, source: &mut Info, limit: usize) -> Vec<u32> {
    base.requires_coherent_global_memory |= source.requires_coherent_global_memory;
    base.native_global_bounds |= source.native_global_bounds;
    let descriptors = &mut base.storage_buffers_descriptors;
    let mut bindings = Vec::with_capacity(source.storage_buffers_descriptors.len());
    for desc in &source.storage_buffers_descriptors {
        if let Some(pos) = descriptors.iter().position(|existing| {
            desc.cbuf_index == existing.cbuf_index
                && desc.cbuf_offset == existing.cbuf_offset
                && desc.count == existing.count
                && desc.indirect_offset == existing.indirect_offset
                && desc.is_bindless_cbuf == existing.is_bindless_cbuf
        }) {
            let existing = &mut descriptors[pos];
            if desc.is_written {
                if existing.is_written {
                    merge_storage_write_extent(&mut existing.write_extent, &desc.write_extent);
                } else {
                    existing.write_extent = desc.write_extent;
                }
            }
            existing.is_written |= desc.is_written;
            bindings.push(pos as u32);
            continue;
        }
        if descriptors.len() >= limit {
            throw_not_implemented(format!(
                "Binding {} storage buffers to a stage that binds {limit}",
                descriptors.len() + 1
            ));
        }
        bindings.push(descriptors.len() as u32);
        descriptors.push(*desc);
    }
    bindings
}

/// Rewrites the storage buffer binding index operand (arg 0) of all storage memory instructions
/// in `program` according to `bindings`.
pub fn remap_storage_bindings(program: &mut Program, bindings: &[u32]) {
    for &block in &program.post_order_blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            let op = program.arena.inst(inst_ref).opcode();
            if is_storage_memory(op) {
                let binding = program.arena.inst(inst_ref).arg(0);
                if binding.is_immediate(&program.arena) {
                    let idx = binding.u32(&program.arena) as usize;
                    if idx < bindings.len() {
                        program.arena.set_arg(inst_ref, 0, Value::U32(bindings[idx]));
                    }
                }
            }
            cur = next;
        }
    }
}
