//! A process's memory: its regions, what is mapped, and the system calls that change it.
//!
//! The regions' sizes and the checks are the reference (`k_address_space_info.cpp`, `k_page_table_base.cpp`). Where the
//! regions are is random on the console. Here it is always the same, so that a run can be repeated.

use std::ops::Range;
use std::sync::Arc;

use nx2_mem::{AddressSpace, Permission, PhysicalMemory};
use nx2_types::{PAGE_SIZE, PAddr, VAddr};

use crate::blocks::{Block, Blocks, State, attribute};
use crate::pages::{Holds, Pool};
use crate::results::*;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// The size of an application's address space, as a power of two.
pub const BITS: u32 = 39;
/// Application pool reported via `GetInfo(6)`/`GetInfo(21)` (9809 MiB base + 1152 MiB headroom, game-agnostic).
pub const APPLICATION_POOL: u64 = (9809 + 1152) * MIB;
/// Switch 2 remote memory reported via `GetInfo(31)` (upstream `Nx2RemoteMemorySize`, game-agnostic).
pub const REMOTE_MEMORY_SIZE: u64 = 512 * MIB;
/// Total physical pool backing both the application and its Switch 2 remote memory.
pub const TOTAL_APPLICATION_POOL: u64 = APPLICATION_POOL + REMOTE_MEMORY_SIZE;
/// Where the first module goes. The addresses from 128 MiB on are allowed, and the upstream reference leaves some free before it.
pub const CODE_START: u64 = 2 * GIB;
/// The heap grows and shrinks by this.
const HEAP_STEP: u64 = 2 * MIB;
/// Pages that stay free on both sides of what the kernel places.
const GUARD: u64 = 4 * PAGE_SIZE;

/// Where things go in an application's address space.
#[derive(Clone, Debug)]
pub struct Regions {
    /// Code, and all others.
    pub aslr: Range<u64>,
    /// What other processes send, and in its upper half what the program places itself.
    pub alias: Range<u64>,
    pub heap: Range<u64>,
    pub stack: Range<u64>,
    /// What the kernel places: thread-local pages.
    pub kernel: Range<u64>,
}

impl Regions {
    /// The regions behind code that ends at `code_end`.
    fn new(code_end: u64) -> Self {
        let mut next = code_end.next_multiple_of(GIB) + GIB;
        let mut region = |size| {
            let start = next;
            // Between two regions a GiB stays free: running over an end is a fault.
            next = start + size + GIB;
            start..start + size
        };
        Self {
            aslr: 128 * MIB..1 << BITS,
            alias: region(64 * GIB),
            heap: region(16 * GIB),
            stack: region(2 * GIB),
            kernel: region(64 * GIB),
        }
    }
}

/// How much memory the process may have and has.
#[derive(Clone, Copy, Debug, Default)]
pub struct Usage {
    /// Its modules.
    pub code: u64,
    /// Its first thread's stack.
    pub stack: u64,
    /// What it asked for in its metadata, for page tables.
    pub system_resource: u64,
    /// What `MapPhysicalMemory` mapped.
    pub physical: u64,
    /// The heap.
    pub heap: u64,
}

impl Usage {
    /// All but the system resource.
    pub const fn non_system(&self) -> u64 {
        self.code + self.stack + self.physical + self.heap
    }
    pub const fn total(&self) -> u64 {
        self.non_system() + self.system_resource
    }
}

/// The memory of the process.
pub struct Memory {
    pub space: AddressSpace,
    pub regions: Regions,
    pub usage: Usage,
    blocks: Blocks,
    pool: Pool,
    /// What the services hold of all main memory.
    pub holds: Arc<Holds>,
}

fn range(at: VAddr, size: u64) -> Range<u64> {
    at.0..at.0 + size
}

impl Memory {
    /// Memory for a process with `code` bytes of modules, which are mapped and that nothing can use yet.
    pub fn new(memory: PhysicalMemory, code: u64, system_resource: u64) -> Result<Self> {
        let holds = Arc::new(Holds::default());
        let mut this = Self {
            space: AddressSpace::new(memory.clone(), BITS),
            regions: Regions::new(CODE_START + code),
            usage: Usage { system_resource, ..Usage::default() },
            blocks: Blocks::new(1 << BITS),
            pool: Pool::new(memory, 0, TOTAL_APPLICATION_POOL, holds.clone()),
            holds,
        };
        check(system_resource <= TOTAL_APPLICATION_POOL, LIMIT_REACHED)?;
        this.map_new(VAddr(CODE_START), code, Block::new(State::CODE, Permission::NONE))?;
        this.usage.code = code;
        Ok(this)
    }

    /// What the process may still take.
    pub const fn left(&self) -> u64 {
        TOTAL_APPLICATION_POOL - self.usage.total()
    }

    /// Whether a range is inside of the address space, and not empty.
    pub fn contains(at: VAddr, size: u64) -> bool {
        size > 0 && at.0.checked_add(size).is_some_and(|end| end <= 1 << BITS)
    }

    /// Maps new memory at a place that is free.
    fn map_new(&mut self, at: VAddr, size: u64, block: Block) -> Result<()> {
        check(size <= self.left(), LIMIT_REACHED)?;
        let mut to = at;
        for (from, part) in self.pool.take_aligned(size, at.0).ok_or(OUT_OF_MEMORY)? {
            self.space.map(to, from, part, block.permission).expect("a free place");
            to = to.add(part);
        }
        self.blocks.update(range(at, size), |b| *b = block);
        Ok(())
    }

    /// Where a range is in main memory, in pieces. It has to be mapped.
    fn pieces(&self, range: Range<u64>) -> Vec<(PAddr, u64)> {
        let mut pieces: Vec<(PAddr, u64)> = Vec::new();
        for at in range.step_by(PAGE_SIZE as usize) {
            let page = self.space.translate(VAddr(at)).expect("a page that is mapped");
            match pieces.last_mut() {
                Some((start, size)) if start.add(*size) == page => *size += PAGE_SIZE,
                _ => pieces.push((page, PAGE_SIZE)),
            }
        }
        pieces
    }

    /// Unmaps memory and frees its pages.
    fn unmap(&mut self, range: Range<u64>) {
        let pieces = self.pieces(range.clone());
        self.space.unmap(VAddr(range.start), range.end - range.start).expect("mapped memory");
        for (start, size) in pieces {
            self.pool.give_back(start, size);
        }
        self.blocks.update(range, |b| *b = Block::FREE);
    }

    /// A free place in a region, with free pages on both sides.
    fn place(&self, region: &Range<u64>, size: u64) -> Result<VAddr> {
        self.blocks
            .within(region.clone())
            .find(|(free, block)| {
                block.state == State::FREE && free.end - free.start >= size + 2 * GUARD
            })
            .map(|(free, _)| VAddr(free.start + GUARD))
            .ok_or(OUT_OF_MEMORY)
    }

    /// Maps the first thread's stack, and gives its lower end.
    pub fn map_stack(&mut self, size: u64) -> Result<VAddr> {
        let at = self.place(&self.regions.stack, size)?;
        self.map_new(at, size, Block::new(State::STACK, Permission::RW))?;
        self.usage.stack = size;
        Ok(at)
    }

    /// Maps a page for threads' own storage. It is the kernel's, and does not count as the process's.
    pub fn map_thread_local(&mut self) -> Result<VAddr> {
        let at = self.place(&self.regions.kernel, PAGE_SIZE)?;
        self.map_new(at, PAGE_SIZE, Block::new(State::THREAD_LOCAL, Permission::RW))?;
        Ok(at)
    }

    /// Writes to a module, whatever is allowed there.
    pub fn write_code(&self, at: VAddr, bytes: &[u8]) {
        let whole = at.0..(at.0 + bytes.len() as u64).next_multiple_of(PAGE_SIZE);
        let mut rest = bytes;
        for (start, size) in self.pieces(whole) {
            let (part, next) = rest.split_at(rest.len().min(size as usize));
            self.space.memory().copy_in(start, part);
            rest = next;
        }
    }

    /// Makes a segment of a module usable: variables when it can be written, and else code.
    pub fn protect_code(&mut self, at: VAddr, size: u64, permission: Permission) {
        if size == 0 {
            return;
        }
        let state = if permission.write { State::CODE_DATA } else { State::CODE };
        self.space.protect(at, size, permission).expect("a module that is mapped");
        self.blocks.update(range(at, size), |b| *b = Block::new(state, permission));
    }

    /// Fails unless all blocks of the range are as they should be.
    fn expect(&self, range: Range<u64>, good: impl Fn(&Block) -> bool) -> Result<()> {
        let all = self.blocks.within(range).all(|(_, block)| good(&block));
        check(all, INVALID_CURRENT_MEMORY)
    }

    /// `SetHeapSize`: gives the heap's start.
    pub fn set_heap_size(&mut self, size: u64) -> Result<VAddr> {
        check(size.is_multiple_of(HEAP_STEP), INVALID_SIZE)?;
        check(size <= self.regions.heap.end - self.regions.heap.start, OUT_OF_MEMORY)?;
        let start = self.regions.heap.start;
        let (old, new) = (start + self.usage.heap, start + size);
        if new < old {
            let heap = Block::new(State::NORMAL, Permission::RW);
            self.expect(new..old, |b| *b == heap)?;
            self.unmap(new..old);
        } else if new > old {
            let heap = Block::new(State::NORMAL, Permission::RW);
            self.map_new(VAddr(old), new - old, heap)?;
        }
        self.usage.heap = size;
        Ok(VAddr(start))
    }

    /// `SetMemoryPermission`.
    pub fn set_permission(&mut self, at: VAddr, size: u64, permission: u32) -> Result<()> {
        aligned(at, size)?;
        let permission = match permission {
            0 => Permission::NONE,
            1 => Permission::R,
            3 => Permission::RW,
            _ => return Err(INVALID_NEW_PERMISSION),
        };
        check(Self::contains(at, size), INVALID_CURRENT_MEMORY)?;
        let state = self.blocks.find(at).ok_or(INVALID_CURRENT_MEMORY)?.1.state;
        self.expect(range(at, size), |b| {
            b.state == state && state.has(State::CAN_REPROTECT) && b.attribute == 0
        })?;
        self.space.protect(at, size, permission).expect("memory that is mapped");
        self.blocks.update(range(at, size), |b| b.permission = permission);
        Ok(())
    }

    /// `SetMemoryAttribute`, and `SetGpuMemoryAttribute` with `allowed` as its one bit.
    pub fn set_attribute(
        &mut self,
        at: VAddr,
        size: u64,
        mask: u32,
        value: u32,
        allowed: u32,
    ) -> Result<()> {
        use attribute::{DEVICE_SHARED, GPU, PERMISSION_LOCKED, UNCACHED};
        aligned(at, size)?;
        check(value & !mask == 0 && mask & !allowed == 0, INVALID_COMBINATION)?;
        // The lock can be set and never taken away.
        check((mask ^ value) & PERMISSION_LOCKED == 0, INVALID_COMBINATION)?;
        check(Self::contains(at, size), INVALID_CURRENT_MEMORY)?;
        let mut needs = 0;
        if mask & (UNCACHED | GPU) != 0 {
            needs |= State::CAN_CHANGE_ATTRIBUTE;
        }
        if mask & PERMISSION_LOCKED != 0 {
            needs |= State::CAN_LOCK_PERMISSION;
        }
        let ignored = UNCACHED | PERMISSION_LOCKED | GPU | DEVICE_SHARED;
        let first = self.blocks.find(at).ok_or(INVALID_CURRENT_MEMORY)?.1;
        self.expect(range(at, size), |b| {
            b.state.has(needs)
                && b.attribute & !ignored == 0
                && (b.state, b.permission) == (first.state, first.permission)
        })?;
        self.blocks.update(range(at, size), |b| b.attribute = b.attribute & !mask | value);
        Ok(())
    }

    /// `MapMemory`: moves memory to another place, for the stacks of threads.
    pub fn map_alias(&mut self, to: VAddr, from: VAddr, size: u64) -> Result<()> {
        self.check_alias(to, from, size)?;
        let source = |b: &Block| {
            b.state.has(State::CAN_ALIAS) && b.permission == Permission::RW && b.attribute == 0
        };
        self.expect(range(from, size), source)?;
        self.expect(range(to, size), |b| b.state == State::FREE)?;
        let mut at = to;
        for (page, part) in self.pieces(range(from, size)) {
            self.space.map(at, page, part, Permission::RW).expect("a free place");
            at = at.add(part);
        }
        self.space.protect(from, size, Permission::NONE).expect("memory that is mapped");
        self.blocks.update(range(from, size), |b| {
            b.permission = Permission::NONE;
            b.attribute = attribute::LOCKED;
        });
        self.blocks.update(range(to, size), |b| *b = Block::new(State::STACK, Permission::RW));
        Ok(())
    }

    /// `UnmapMemory`: takes [`Memory::map_alias`] back.
    pub fn unmap_alias(&mut self, to: VAddr, from: VAddr, size: u64) -> Result<()> {
        self.check_alias(to, from, size)?;
        let source = |b: &Block| {
            b.state.has(State::CAN_ALIAS)
                && b.permission == Permission::NONE
                && b.attribute == attribute::LOCKED
        };
        self.expect(range(from, size), source)?;
        self.expect(range(to, size), |b| b.state == State::STACK && b.attribute == 0)?;
        let same = self.pieces(range(from, size)) == self.pieces(range(to, size));
        check(same, INVALID_MEMORY_REGION)?;
        self.space.unmap(to, size).expect("memory that is mapped");
        self.space.protect(from, size, Permission::RW).expect("memory that is mapped");
        self.blocks.update(range(from, size), |b| {
            b.permission = Permission::RW;
            b.attribute = 0;
        });
        self.blocks.update(range(to, size), |b| *b = Block::FREE);
        Ok(())
    }

    /// Locks memory that the program lends to a service, with the permission that the program keeps, and says where it is.
    pub fn lock_transfer(
        &mut self,
        at: VAddr,
        size: u64,
        permission: u32,
    ) -> Result<Vec<(PAddr, u64)>> {
        aligned(at, size)?;
        check(at.0.checked_add(size).is_some(), INVALID_CURRENT_MEMORY)?;
        let permission = match permission {
            0 => Permission::NONE,
            1 => Permission::R,
            3 => Permission::RW,
            _ => return Err(INVALID_NEW_PERMISSION),
        };
        check(Self::contains(at, size), INVALID_MEMORY_REGION)?;
        let first = self.blocks.find(at).ok_or(INVALID_CURRENT_MEMORY)?.1.state;
        self.expect(range(at, size), |b| {
            b.state == first
                && b.state.has(State::CAN_TRANSFER)
                && b.permission == Permission::RW
                && b.attribute == 0
        })?;
        self.space.protect(at, size, permission).expect("memory that is mapped");
        self.blocks.update(range(at, size), |b| {
            (b.permission, b.attribute) = (permission, attribute::LOCKED);
        });
        Ok(self.pieces(range(at, size)))
    }

    /// Takes [`Memory::lock_transfer`] back.
    pub fn unlock_transfer(&mut self, at: VAddr, size: u64) {
        self.space.protect(at, size, Permission::RW).expect("locked memory stays mapped");
        self.blocks.update(range(at, size), |b| {
            (b.permission, b.attribute) = (Permission::RW, 0);
        });
    }

    /// Whether a service's memory may be mapped here: not in the heap's region or the alias region.
    pub fn can_share(&self, at: VAddr, size: u64) -> bool {
        let apart = |region: &Range<u64>| at.0 + size <= region.start || region.end <= at.0;
        let aslr = &self.regions.aslr;
        aslr.start <= at.0
            && at.0 + size <= aslr.end
            && apart(&self.regions.heap)
            && apart(&self.regions.alias)
    }

    pub fn map_shared(
        &mut self,
        at: VAddr,
        pieces: &[(PAddr, u64)],
        permission: Permission,
    ) -> Result<()> {
        let size = pieces.iter().map(|(_, part)| part).sum();
        self.expect(range(at, size), |b| b.state == State::FREE)?;
        let mut to = at;
        for &(page, part) in pieces {
            self.space.map(to, page, part, permission).expect("a free place");
            to = to.add(part);
        }
        self.blocks.update(range(at, size), |b| *b = Block::new(State::SHARED, permission));
        Ok(())
    }

    pub fn unmap_shared(&mut self, at: VAddr, pieces: &[(PAddr, u64)]) -> Result<()> {
        let size = pieces.iter().map(|(_, part)| part).sum();
        self.expect(range(at, size), |b| b.state == State::SHARED)?;
        let same = pieces.iter().try_fold(at, |at, &(page, part)| {
            (self.space.translate(at) == Some(page)).then(|| at.add(part))
        });
        check(same.is_some(), INVALID_CURRENT_MEMORY)?;
        self.space.unmap(at, size).expect("memory that is mapped");
        self.blocks.update(range(at, size), |b| *b = Block::FREE);
        Ok(())
    }

    /// `MapTransferMemory`: maps transfer memory pieces into the ASLR region.
    pub fn map_transfer(
        &mut self,
        at: VAddr,
        pieces: &[(PAddr, u64)],
        permission: Permission,
    ) -> Result<()> {
        let size = pieces.iter().map(|(_, part)| part).sum();
        self.expect(range(at, size), |b| b.state == State::FREE)?;
        let mut to = at;
        for &(page, part) in pieces {
            self.space.map(to, page, part, permission).expect("a free place");
            to = to.add(part);
        }
        self.blocks.update(range(at, size), |b| *b = Block::new(State::TRANSFERRED, permission));
        Ok(())
    }

    /// `UnmapTransferMemory`: takes [`Memory::map_transfer`] back.
    pub fn unmap_transfer(&mut self, at: VAddr, pieces: &[(PAddr, u64)]) -> Result<()> {
        let size = pieces.iter().map(|(_, part)| part).sum();
        self.expect(range(at, size), |b| b.state == State::TRANSFERRED)?;
        let same = pieces.iter().try_fold(at, |at, &(page, part)| {
            (self.space.translate(at) == Some(page)).then(|| at.add(part))
        });
        check(same.is_some(), INVALID_CURRENT_MEMORY)?;
        self.space.unmap(at, size).expect("memory that is mapped");
        self.blocks.update(range(at, size), |b| *b = Block::FREE);
        Ok(())
    }

    /// Locks normal RW pages for `CreateCodeMemory`.
    pub fn lock_code_memory(&mut self, at: VAddr, size: u64) -> Result<Vec<(PAddr, u64)>> {
        aligned(at, size)?;
        check(Self::contains(at, size), INVALID_CURRENT_MEMORY)?;
        self.expect(range(at, size), |b| {
            b.state == State::NORMAL && b.permission == Permission::RW && b.attribute == 0
        })?;
        self.space.protect(at, size, Permission::NONE).expect("memory that is mapped");
        self.blocks.update(range(at, size), |b| {
            b.permission = Permission::NONE;
            b.attribute = attribute::LOCKED;
        });
        Ok(self.pieces(range(at, size)))
    }

    /// Unlocks pages locked by [`Memory::lock_code_memory`].
    pub fn unlock_code_memory(&mut self, at: VAddr, size: u64) {
        self.space.protect(at, size, Permission::RW).expect("locked memory stays mapped");
        self.blocks.update(range(at, size), |b| {
            b.permission = Permission::RW;
            b.attribute = 0;
        });
    }

    /// Maps code memory pieces at `at` with the given state and permission.
    pub fn map_code_pages(
        &mut self,
        at: VAddr,
        pieces: &[(PAddr, u64)],
        state: State,
        permission: Permission,
    ) -> Result<()> {
        let size = pieces.iter().map(|(_, part)| part).sum();
        check(self.can_share(at, size), INVALID_MEMORY_REGION)?;
        self.expect(range(at, size), |b| b.state == State::FREE)?;
        let mut to = at;
        for &(page, part) in pieces {
            self.space.map(to, page, part, permission).expect("a free place");
            to = to.add(part);
        }
        self.blocks.update(range(at, size), |b| *b = Block::new(state, permission));
        Ok(())
    }

    /// Unmaps code memory pieces from `at`.
    pub fn unmap_code_pages(
        &mut self,
        at: VAddr,
        pieces: &[(PAddr, u64)],
        state: State,
    ) -> Result<()> {
        let size = pieces.iter().map(|(_, part)| part).sum();
        check(self.can_share(at, size), INVALID_MEMORY_REGION)?;
        self.expect(range(at, size), |b| b.state == state)?;
        let same = pieces.iter().try_fold(at, |at, &(page, part)| {
            (self.space.translate(at) == Some(page)).then(|| at.add(part))
        });
        check(same.is_some(), INVALID_CURRENT_MEMORY)?;
        self.space.unmap(at, size).expect("memory that is mapped");
        self.blocks.update(range(at, size), |b| *b = Block::FREE);
        Ok(())
    }

    /// `SetProcessMemoryPermission`: sets NONE, R, RW, or RX on mapped code/normal memory.
    pub fn set_process_permission(&mut self, at: VAddr, size: u64, permission: u32) -> Result<()> {
        aligned(at, size)?;
        check(Self::contains(at, size), INVALID_CURRENT_MEMORY)?;
        let permission = match permission {
            0 => Permission::NONE,
            1 => Permission::R,
            3 => Permission::RW,
            5 => Permission::RX,
            _ => return Err(INVALID_NEW_PERMISSION),
        };
        self.expect(range(at, size), |b| {
            b.state != State::FREE && b.state != State::INACCESSIBLE && b.attribute == 0
        })?;
        self.space.protect(at, size, permission).expect("memory that is mapped");
        self.blocks.update(range(at, size), |b| {
            b.permission = permission;
            if b.state == State::ALIAS_CODE || b.state == State::ALIAS_CODE_DATA {
                b.state = if permission.write { State::ALIAS_CODE_DATA } else { State::ALIAS_CODE };
            }
        });
        Ok(())
    }

    /// `MapProcessCodeMemory`: maps `src..src+size` (normal RW heap) into `dst` as alias code.
    pub fn map_process_code(&mut self, dst: VAddr, src: VAddr, size: u64) -> Result<()> {
        aligned(dst, size)?;
        aligned(src, size)?;
        check(Self::contains(src, size) && Self::contains(dst, size), INVALID_CURRENT_MEMORY)?;
        check(self.can_share(dst, size), INVALID_MEMORY_REGION)?;
        self.expect(range(src, size), |b| {
            b.state == State::NORMAL && b.permission == Permission::RW && b.attribute == 0
        })?;
        self.expect(range(dst, size), |b| b.state == State::FREE)?;
        let pieces = self.pieces(range(src, size));
        let mut to = dst;
        for &(page, part) in &pieces {
            self.space.map(to, page, part, Permission::RW).expect("a free place");
            to = to.add(part);
        }
        self.space.protect(src, size, Permission::NONE).expect("memory that is mapped");
        self.blocks.update(range(src, size), |b| {
            b.permission = Permission::NONE;
            b.attribute = attribute::LOCKED;
        });
        self.blocks
            .update(range(dst, size), |b| *b = Block::new(State::ALIAS_CODE_DATA, Permission::RW));
        Ok(())
    }

    /// `UnmapProcessCodeMemory`: reverses [`Memory::map_process_code`].
    pub fn unmap_process_code(&mut self, dst: VAddr, src: VAddr, size: u64) -> Result<()> {
        aligned(dst, size)?;
        aligned(src, size)?;
        check(Self::contains(src, size) && Self::contains(dst, size), INVALID_CURRENT_MEMORY)?;
        check(self.can_share(dst, size), INVALID_MEMORY_REGION)?;
        self.expect(range(src, size), |b| {
            b.state == State::NORMAL
                && b.permission == Permission::NONE
                && b.attribute == attribute::LOCKED
        })?;
        self.expect(range(dst, size), |b| {
            matches!(b.state, State::ALIAS_CODE | State::ALIAS_CODE_DATA)
        })?;
        let same = self.pieces(range(src, size)) == self.pieces(range(dst, size));
        check(same, INVALID_MEMORY_REGION)?;
        self.space.unmap(dst, size).expect("memory that is mapped");
        self.space.protect(src, size, Permission::RW).expect("memory that is mapped");
        self.blocks.update(range(src, size), |b| {
            b.permission = Permission::RW;
            b.attribute = 0;
        });
        self.blocks.update(range(dst, size), |b| *b = Block::FREE);
        Ok(())
    }

    /// Finds a free ASLR range outside heap, alias, stack, and kernel regions with guard pages.
    pub fn place_aslr(&self, size: u64) -> Result<VAddr> {
        let start = self.regions.kernel.end + GIB;
        let region = start..self.regions.aslr.end;
        self.place(&region, size)
    }

    fn check_alias(&self, to: VAddr, from: VAddr, size: u64) -> Result<()> {
        check(to.is_aligned(PAGE_SIZE), INVALID_ADDRESS)?;
        check(from.is_aligned(PAGE_SIZE), INVALID_SIZE)?;
        check(size > 0 && size.is_multiple_of(PAGE_SIZE), INVALID_SIZE)?;
        check(Self::contains(from, size), INVALID_CURRENT_MEMORY)?;
        check(to.0.checked_add(size).is_some(), INVALID_CURRENT_MEMORY)?;
        let stack = &self.regions.stack;
        check(stack.start <= to.0 && to.0 + size <= stack.end, INVALID_MEMORY_REGION)
    }

    /// `MapPhysicalMemory` and `UnmapPhysicalMemory`: memory where the program wants it, in the alias region.
    pub fn set_physical(&mut self, at: VAddr, size: u64, mapped: bool) -> Result<()> {
        aligned(at, size)?;
        check(self.usage.system_resource != 0, INVALID_STATE)?;
        let alias = &self.regions.alias;
        let inside = Self::contains(at, size) && alias.start <= at.0 && at.0 + size <= alias.end;
        check(inside, INVALID_MEMORY_REGION)?;
        let all: Vec<_> = self.blocks.within(range(at, size)).collect();
        let sum =
            |parts: &[Range<u64>]| parts.iter().map(|part| part.end - part.start).sum::<u64>();
        if mapped {
            // What is mapped already stays.
            let free = |(part, block): (_, Block)| (block.state == State::FREE).then_some(part);
            let parts: Vec<_> = all.into_iter().filter_map(free).collect();
            check(sum(&parts) <= self.left(), LIMIT_REACHED)?;
            check(sum(&parts) <= self.pool.free(), OUT_OF_MEMORY)?;
            for part in &parts {
                let block = Block::new(State::NORMAL, Permission::RW);
                self.map_new(VAddr(part.start), part.end - part.start, block)?;
            }
            self.usage.physical += sum(&parts);
        } else {
            let normal = |b: &Block| b.state == State::NORMAL && b.attribute == 0;
            let good = all.iter().all(|(_, b)| b.state == State::FREE || normal(b));
            check(good, INVALID_CURRENT_MEMORY)?;
            let mapped = |(part, block): (_, Block)| normal(&block).then_some(part);
            let parts: Vec<_> = all.into_iter().filter_map(mapped).collect();
            self.usage.physical -= sum(&parts);
            parts.into_iter().for_each(|part| self.unmap(part));
        }
        Ok(())
    }

    /// `QueryMemory`: the block that an address is in, as the program gets it.
    pub fn query(&self, at: VAddr) -> [u32; 10] {
        let end = 1u64 << BITS;
        let outside = || (end..0, Block::new(State::INACCESSIBLE, Permission::NONE));
        let (whole, block) = self.blocks.find(at).unwrap_or_else(outside);
        let size = whole.end.wrapping_sub(whole.start);
        let p = block.permission;
        let permission = u32::from(p.read) | u32::from(p.write) << 1 | u32::from(p.execute) << 2;
        let [start, size] = [whole.start, size].map(|value| [value as u32, (value >> 32) as u32]);
        let number = block.state.number();
        [start[0], start[1], size[0], size[1], number, block.attribute, permission, 0, 0, 0]
    }
}

pub fn aligned(at: VAddr, size: u64) -> Result<()> {
    check(at.is_aligned(PAGE_SIZE), INVALID_ADDRESS)?;
    check(size > 0 && size.is_multiple_of(PAGE_SIZE), INVALID_SIZE)
}
