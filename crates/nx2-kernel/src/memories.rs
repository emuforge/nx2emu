//! Memory with a handle: shared memory of a service, and transfer memory of the program.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nx2_mem::{Permission, PhysicalMemory};
use nx2_types::{PAGE_SIZE, PAddr, Table, VAddr};

use crate::handles::Target;
use crate::ipc::{MemoryId, MemoryKind, SystemMemory};
use crate::machine::Machine;
use crate::memory::APPLICATION_POOL;
use crate::pages::{Holds, Pool};
use crate::results::*;

/// Stretches of main memory: where, and how many bytes.
pub type Pieces = Vec<(PAddr, u64)>;

enum Kind {
    /// The system's, for the program to map.
    Shared { writable: bool, mapped: u32 },
    /// The program's, which it lends to a service. It is locked until then.
    Transfer { at: VAddr, size: u64 },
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
        let system = Pool::new(memory, APPLICATION_POOL, end, holds);
        let system = Arc::new(System(Mutex::new(system)));
        Self { names: Table::default(), all: HashMap::new(), system }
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

    /// `CreateTransferMemory`.
    pub fn create_transfer(&mut self, at: VAddr, size: u64, permission: u32) -> Result<u32> {
        let pieces = self.process.memory.lock_transfer(at, size, permission)?;
        let id = self.memories.add(pieces, Kind::Transfer { at, size }, 0);
        let handle = self.process.handles.add(Target::Memory(id));
        if handle.is_err() {
            self.forget_memory(id, false);
        }
        handle
    }

    /// A handle for memory was closed, or a service let go of it.
    pub fn forget_memory(&mut self, id: MemoryId, let_go: bool) {
        let Some(entry) = self.memories.all.get_mut(&id) else { return };
        if let_go {
            entry.kept = entry.kept.saturating_sub(1);
        }
        let mapped = matches!(entry.kind, Kind::Shared { mapped, .. } if mapped > 0);
        if entry.kept > 0 || mapped || self.process.handles.any(Target::Memory(id)) {
            return;
        }
        let Some(entry) = self.memories.all.remove(&id) else { return };
        self.memories.names.remove(id);
        match entry.kind {
            Kind::Shared { .. } => self.memories.give_back(&entry.pieces),
            Kind::Transfer { at, size } => self.process.memory.unlock_transfer(at, size),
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
