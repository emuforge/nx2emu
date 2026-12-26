//! Mach VM bindings for guest main memory and view mirroring on macOS Apple Silicon.

use std::ffi::c_int;

pub type KernReturn = c_int;
pub type MachPort = u32;
pub type VmMap = MachPort;
pub type VmProt = c_int;
pub type VmInherit = u32;
pub type Boolean = c_int;

pub const KERN_SUCCESS: KernReturn = 0;
pub const MACH_PORT_NULL: MachPort = 0;

pub const VM_PROT_NONE: VmProt = 0x00;
pub const VM_PROT_READ: VmProt = 0x01;
pub const VM_PROT_WRITE: VmProt = 0x02;

pub const VM_INHERIT_NONE: VmInherit = 2;

pub const VM_FLAGS_FIXED: c_int = 0x0000_0000;
pub const VM_FLAGS_ANYWHERE: c_int = 0x0000_0001;
pub const VM_FLAGS_OVERWRITE: c_int = 0x0000_4000;

pub const MAP_MEM_NAMED_CREATE: VmProt = 0x0002_0000;

/// Host page size on Apple Silicon macOS (16 KiB).
pub const HOST_PAGE_SIZE: u64 = 16_384;

unsafe extern "C" {
    static mach_task_self_: MachPort;

    pub fn mach_make_memory_entry_64(
        target_task: VmMap,
        size: *mut u64,
        offset: u64,
        permission: VmProt,
        object_handle: *mut MachPort,
        parent_entry: MachPort,
    ) -> KernReturn;

    pub fn mach_vm_map(
        target_task: VmMap,
        address: *mut u64,
        size: u64,
        mask: u64,
        flags: c_int,
        object: MachPort,
        offset: u64,
        copy: Boolean,
        cur_protection: VmProt,
        max_protection: VmProt,
        inheritance: VmInherit,
    ) -> KernReturn;

    pub fn mach_vm_protect(
        target_task: VmMap,
        address: u64,
        size: u64,
        set_maximum: Boolean,
        new_protection: VmProt,
    ) -> KernReturn;

    pub fn mach_vm_deallocate(target: VmMap, address: u64, size: u64) -> KernReturn;

    pub fn mach_port_deallocate(task: MachPort, name: MachPort) -> KernReturn;
}

/// Returns the current task's Mach port (`mach_task_self()`).
#[inline(always)]
pub fn task_self() -> VmMap {
    // SAFETY: `mach_task_self_` is initialized by libSystem before `main` and stays valid for the
    // lifetime of the process.
    unsafe { mach_task_self_ }
}
