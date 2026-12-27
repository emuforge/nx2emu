//! Loading a title: its modules, its memory and its first thread.

use nx2_formats::{AddressSpaceSize, MODULES, Npdm, Nso, Title};
use nx2_mem::{Permission, PhysicalMemory};
use nx2_types::{PAGE_SIZE, ResultCode, VAddr};

use crate::CORES;
use crate::capabilities::Capabilities;
use crate::memory::{CODE_START, Memory};
use crate::process::{Module, Process};
use crate::threads::Threads;

/// Loads a title. `seed` is where its random numbers begin.
pub fn load(
    title: &Title,
    memory: PhysicalMemory,
    threads: &mut Threads,
    seed: u64,
) -> Result<Process, String> {
    let npdm = title.exefs.read("main.npdm").map_err(|why| format!("main.npdm: {why}"))?;
    let npdm = Npdm::read(&npdm).map_err(|why| format!("main.npdm: {why}"))?;
    let mut modules = Vec::new();
    for &name in &MODULES {
        if let Some(file) = title.exefs.get(name) {
            modules.push((name, Nso::read(&**file).map_err(|why| format!("{name}: {why}"))?));
        }
    }
    if !npdm.is_64_bit
        || !matches!(npdm.address_space, AddressSpaceSize::Bits39 | AddressSpaceSize::Bits36)
    {
        return Err("it is a program of 32 bits or with an unsupported address space".into());
    }
    if memory.size() < crate::memory::TOTAL_APPLICATION_POOL {
        return Err("there is not enough main memory for an application".into());
    }
    let capabilities = Capabilities::parse(&npdm.capabilities)?;
    let core = match usize::from(npdm.main_thread_core) {
        c @ 0..CORES => c,
        c @ (6 | 7) => c - CORES,
        c => return Err(format!("its first thread wants core {c}")),
    };

    let size = |module: &Nso| {
        let data = &module.data;
        let end = u64::from(data.offset) + u64::from(data.size) + u64::from(module.bss_size);
        end.next_multiple_of(PAGE_SIZE)
    };
    let code = modules.iter().map(|(_, module)| size(module)).sum();
    let failed = |what: &'static str| {
        move |why: ResultCode| format!("no memory for its {what} (result {:#x})", why.0)
    };
    let resource = u64::from(npdm.system_resource_size);
    let memory = Memory::new(memory, code, resource).map_err(failed("modules"))?;
    let mut process = Process::new(title.program_id, memory, capabilities, core, seed)
        .map_err(failed("process"))?;
    let mut start = CODE_START;
    for (name, module) in &modules {
        process.memory.write_code(VAddr(start), &module.image);
        let pages = |size: u32| u64::from(size).next_multiple_of(PAGE_SIZE);
        let data = u64::from(module.data.offset);
        for (offset, size, permission) in [
            (module.text.offset.into(), pages(module.text.size), Permission::RX),
            (module.rodata.offset.into(), pages(module.rodata.size), Permission::R),
            (data, size(module) - data, Permission::RW),
        ] {
            process.memory.protect_code(VAddr(start + offset), size, permission);
        }
        let end = start + size(module);
        process.modules.push(Module { name, start, end });
        start = end;
    }

    let stack = u64::from(npdm.main_thread_stack_size).next_multiple_of(PAGE_SIZE);
    let bottom = process.memory.map_stack(stack).map_err(failed("stack"))?;
    let priority = i32::from(npdm.main_thread_priority);
    let (id, handle) = process
        .create_thread(threads, CODE_START, 0, bottom.0 + stack, priority, core)
        .map_err(failed("first thread"))?;
    // How a program starts: X0 is 0 and X1 its first thread (upstream `KProcess::Run`).
    threads.get_mut(id).context.as_mut().expect("it does not run").x[1] = handle.into();
    threads.make_ready(id, false);
    Ok(process)
}
