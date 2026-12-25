//! Memory with a handle: shared memory of a service, and transfer memory of the program.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nx2_mem::{Permission, PhysicalMemory};
use nx2_types::{PAGE_SIZE, PAddr, Table, VAddr};

use crate::blocks::State;
use crate::handles::Target;
use crate::ipc::{MemoryId, MemoryKind, SystemMemory};
use crate::machine::Machine;
use crate::memory::TOTAL_APPLICATION_POOL;
use crate::pages::{Holds, Pool};
use crate::results::*;

/// Stretches of main memory: where, and how many bytes.
pub type Pieces = Vec<(PAddr, u64)>;

enum Kind {
    /// The system's, for the program to map.
    Shared { writable: bool, mapped: u32 },
    /// The program's, which it lends to a service or maps via `MapTransferMemory`.
    Transfer { at: VAddr, size: u64, mapped: u32 },
    /// Code memory created by `CreateCodeMemory`.
    Code { at: VAddr, size: u64, mapped: Option<VAddr>, owner_mapped: Option<VAddr> },
}

struct Entry {
    pieces: Pieces,
    kind: Kind,
    /// How many services have it.
    kept: u32,
}

/// All of them, and the system's part of main memory.
pub struct Memories {
    names: Table<MemoryKind>,
    all: HashMap<MemoryId, Entry>,
    system: Arc<System>,
}

/// The system's part of main memory.
struct System(Mutex<Pool>);

impl System {
    fn pool(&self) -> MutexGuard<'_, Pool> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl SystemMemory for System {
    fn take(&self, size: u64) -> Option<Pieces> {
        self.pool().take(size.next_multiple_of(PAGE_SIZE))
    }
    fn give_back(&self, pieces: &[(PAddr, u64)]) {
        let mut pool = self.pool();
        for &(start, size) in pieces {
            pool.give_back(start, size.next_multiple_of(PAGE_SIZE));
        }
    }
}

impl Memories {
    pub fn new(memory: PhysicalMemory, holds: Arc<Holds>) -> Self {
        let end = memory.size();
        let system = Pool::new(memory, TOTAL_APPLICATION_POOL, end, holds);
        let system = Arc::new(System(Mutex::new(system)));
        Self { names: Table::default(), all: HashMap::new(), system }
    }

    pub fn transfer_count(&self) -> usize {
        self.all.values().filter(|entry| matches!(entry.kind, Kind::Transfer { .. })).count()
    }

    fn add(&mut self, pieces: Pieces, kind: Kind, kept: u32) -> MemoryId {
        let id = self.names.insert(MemoryKind);
        self.all.insert(id, Entry { pieces, kind, kept });
        id
    }

    pub fn pieces(&self, id: MemoryId) -> Pieces {
        self.all.get(&id).map(|entry| entry.pieces.clone()).unwrap_or_default()
    }

    pub fn keep(&mut self, id: MemoryId) {
        if let Some(entry) = self.all.get_mut(&id) {
            entry.kept += 1;
        }
    }

    pub fn take(&mut self, size: u64) -> Result<Pieces> {
        self.system.take(size).ok_or(OUT_OF_MEMORY)
    }

    pub fn give_back(&mut self, pieces: &[(PAddr, u64)]) {
        self.system.give_back(pieces);
    }

    pub fn system(&self) -> Arc<dyn SystemMemory> {
        self.system.clone()
    }
}

impl Machine {
    /// Shared memory that a service made and keeps.
    pub fn new_shared_memory(&mut self, size: u64, writable: bool) -> Result<MemoryId> {
        let pieces = self.memories.take(size)?;
        Ok(self.memories.add(pieces, Kind::Shared { writable, mapped: 0 }, 1))
    }

    /// `CreateSharedMemory` (SVC 0x50).
    pub fn create_shared(&mut self, size: u64, owner_perm: u32, remote_perm: u32) -> Result<u32> {
        check(size > 0 && size.is_multiple_of(PAGE_SIZE), INVALID_SIZE)?;
        check(matches!(owner_perm, 1 | 3), INVALID_NEW_PERMISSION)?;
        check(matches!(remote_perm, 0 | 1 | 3 | 0x1000_0000), INVALID_NEW_PERMISSION)?;
        let pieces = self.memories.take(size)?;
        let id =
            self.memories.add(pieces, Kind::Shared { writable: owner_perm == 3, mapped: 0 }, 0);
        let handle = self.process.handles.add(Target::Memory(id));
        if handle.is_err() {
            self.forget_memory(id, false);
        }
        handle
    }

    /// `CreateTransferMemory`.
    pub fn create_transfer(&mut self, at: VAddr, size: u64, permission: u32) -> Result<u32> {
        let pieces = self.process.memory.lock_transfer(at, size, permission)?;
        let id = self.memories.add(pieces, Kind::Transfer { at, size, mapped: 0 }, 0);
        let handle = self.process.handles.add(Target::Memory(id));
        if handle.is_err() {
            self.forget_memory(id, false);
        }
        handle
    }

    /// `MapTransferMemory` (with `Some(permission)`) and `UnmapTransferMemory` (`None`).
    pub fn map_transfer(
        &mut self,
        handle: u32,
        at: VAddr,
        size: u64,
        permission: Option<u32>,
    ) -> Result<()> {
        crate::memory::aligned(at, size)?;
        check(at.0.checked_add(size).is_some(), INVALID_CURRENT_MEMORY)?;
        let permission = match permission {
            None => None,
            Some(0) => Some(Permission::NONE),
            Some(1) => Some(Permission::R),
            Some(3) => Some(Permission::RW),
            Some(_) => return Err(INVALID_STATE),
        };
        let Some(Target::Memory(id)) = self.process.handles.get(handle) else {
            return Err(INVALID_HANDLE);
        };
        let entry = self.memories.all.get_mut(&id).ok_or(INVALID_HANDLE)?;
        let Kind::Transfer { mapped, .. } = &mut entry.kind else {
            return Err(INVALID_HANDLE);
        };
        let memory = &mut self.process.memory;
        check(memory.can_share(at, size), INVALID_MEMORY_REGION)?;
        check(entry.pieces.iter().map(|(_, part)| part).sum::<u64>() == size, INVALID_SIZE)?;
        if let Some(permission) = permission {
            memory.map_transfer(at, &entry.pieces, permission)?;
            *mapped += 1;
        } else {
            memory.unmap_transfer(at, &entry.pieces)?;
            *mapped -= 1;
        }
        Ok(())
    }

    /// `CreateCodeMemory` (SVC 0x4b).
    pub fn create_code_memory(&mut self, at: VAddr, size: u64) -> Result<u32> {
        let pieces = self.process.memory.lock_code_memory(at, size)?;
        let id =
            self.memories.add(pieces, Kind::Code { at, size, mapped: None, owner_mapped: None }, 0);
        let handle = self.process.handles.add(Target::Memory(id));
        if handle.is_err() {
            self.forget_memory(id, false);
        }
        handle
    }

    /// `ControlCodeMemory` (SVC 0x4c).
    pub fn control_code_memory(
        &mut self,
        handle: u32,
        operation: u32,
        at: VAddr,
        size: u64,
        permission: u32,
    ) -> Result<()> {
        crate::memory::aligned(at, size)?;
        check(at.0.checked_add(size).is_some(), INVALID_CURRENT_MEMORY)?;
        let Some(Target::Memory(id)) = self.process.handles.get(handle) else {
            return Err(INVALID_HANDLE);
        };
        let entry = self.memories.all.get_mut(&id).ok_or(INVALID_HANDLE)?;
        let Kind::Code { size: total, mapped, owner_mapped, .. } = &mut entry.kind else {
            return Err(INVALID_HANDLE);
        };
        check(*total == size, INVALID_SIZE)?;
        let memory = &mut self.process.memory;
        match operation {
            // Map (RW)
            0 => {
                check(permission == 3, INVALID_NEW_PERMISSION)?;
                check(mapped.is_none(), INVALID_STATE)?;
                memory.map_code_pages(at, &entry.pieces, State::CODE_OUT, Permission::RW)?;
                *mapped = Some(at);
            }
            // MapToOwner (R or RX)
            1 => {
                let perm = match permission {
                    1 => Permission::R,
                    5 => Permission::RX,
                    _ => return Err(INVALID_NEW_PERMISSION),
                };
                check(owner_mapped.is_none(), INVALID_STATE)?;
                memory.map_code_pages(at, &entry.pieces, State::GENERATED_CODE, perm)?;
                *owner_mapped = Some(at);
            }
            // Unmap
            2 => {
                check(permission == 0, INVALID_NEW_PERMISSION)?;
                check(*mapped == Some(at), INVALID_STATE)?;
                memory.unmap_code_pages(at, &entry.pieces, State::CODE_OUT)?;
                *mapped = None;
            }
            // UnmapFromOwner
            3 => {
                check(permission == 0, INVALID_NEW_PERMISSION)?;
                check(*owner_mapped == Some(at), INVALID_STATE)?;
                memory.unmap_code_pages(at, &entry.pieces, State::GENERATED_CODE)?;
                *owner_mapped = None;
            }
            _ => return Err(INVALID_ENUM_VALUE),
        }
        Ok(())
    }

    /// A handle for memory was closed, or a service let go of it.
    pub fn forget_memory(&mut self, id: MemoryId, let_go: bool) {
        let Some(entry) = self.memories.all.get_mut(&id) else { return };
        if let_go {
            entry.kept = entry.kept.saturating_sub(1);
        }
        let mapped = match entry.kind {
            Kind::Shared { mapped, .. } | Kind::Transfer { mapped, .. } => mapped > 0,
            Kind::Code { mapped, owner_mapped, .. } => mapped.is_some() || owner_mapped.is_some(),
        };
        if entry.kept > 0 || mapped || self.process.handles.any(Target::Memory(id)) {
            return;
        }
        let Some(entry) = self.memories.all.remove(&id) else { return };
        self.memories.names.remove(id);
        match entry.kind {
            Kind::Shared { .. } => self.memories.give_back(&entry.pieces),
            Kind::Transfer { at, size, .. } => self.process.memory.unlock_transfer(at, size),
            Kind::Code { at, size, .. } => self.process.memory.unlock_code_memory(at, size),
        }
    }

    /// `MapSharedMemory`, and `UnmapSharedMemory` without a permission.
    pub fn map_shared(
        &mut self,
        handle: u32,
        at: VAddr,
        size: u64,
        permission: Option<u32>,
    ) -> Result<()> {
        crate::memory::aligned(at, size)?;
        check(at.0.checked_add(size).is_some(), INVALID_CURRENT_MEMORY)?;
        let permission = match permission {
            None => None,
            Some(1) => Some(Permission::R),
            Some(3) => Some(Permission::RW),
            Some(_) => return Err(INVALID_NEW_PERMISSION),
        };
        let Some(Target::Memory(id)) = self.process.handles.get(handle) else {
            return Err(INVALID_HANDLE);
        };
        let entry = self.memories.all.get_mut(&id).ok_or(INVALID_HANDLE)?;
        let Kind::Shared { writable, mapped } = &mut entry.kind else {
            return Err(INVALID_HANDLE);
        };
        let memory = &mut self.process.memory;
        check(memory.can_share(at, size), INVALID_MEMORY_REGION)?;
        check(entry.pieces.iter().map(|(_, part)| part).sum::<u64>() == size, INVALID_SIZE)?;
        if let Some(permission) = permission {
            check(permission.write == *writable, INVALID_NEW_PERMISSION)?;
            memory.map_shared(at, &entry.pieces, permission)?;
            *mapped += 1;
        } else {
            memory.unmap_shared(at, &entry.pieces)?;
            *mapped -= 1;
        }
        Ok(())
    }
}
