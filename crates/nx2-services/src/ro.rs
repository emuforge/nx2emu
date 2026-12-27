//! `ldr:ro` and `ro:1`: dynamic NRO module loader (after the reference `hle/service/ro/ro.cpp`).
//!
//! Supports both Switch 1 NRRs (hash list at offset 0x340) and Switch 2 NRRs with 3072-bit keys
//! and signatures (hash list at offset 0x4c0).

use std::sync::{Arc, Mutex};

use nx2_kernel::ipc::{KernelCalls, Object};
use nx2_types::{PAGE_SIZE, ResultCode, VAddr};

use crate::framework::{Answer, Call, Command, Interface, Out, done, real};
use crate::saves::lock;

/// RO module error codes (module 22, the upstream reference `ro_results.h`).
mod codes {
    use nx2_types::ResultCode;

    pub const OUT_OF_ADDRESS_SPACE: ResultCode = ResultCode::new(22, 2);
    pub const ALREADY_LOADED: ResultCode = ResultCode::new(22, 3);
    pub const INVALID_NRO: ResultCode = ResultCode::new(22, 4);
    pub const INVALID_NRR: ResultCode = ResultCode::new(22, 6);
    pub const TOO_MANY_NRO: ResultCode = ResultCode::new(22, 7);
    pub const TOO_MANY_NRR: ResultCode = ResultCode::new(22, 8);
    pub const NOT_AUTHORIZED: ResultCode = ResultCode::new(22, 9);
    pub const INVALID_ADDRESS: ResultCode = ResultCode::new(22, 1025);
    pub const INVALID_SIZE: ResultCode = ResultCode::new(22, 1026);
    pub const NOT_LOADED: ResultCode = ResultCode::new(22, 1028);
    pub const NOT_REGISTERED: ResultCode = ResultCode::new(22, 1029);
    pub const INVALID_SESSION: ResultCode = ResultCode::new(22, 1030);
    pub const INVALID_PROCESS: ResultCode = ResultCode::new(22, 1031);
}

const MAX_NRR: usize = 0x100;
const MAX_NRO: usize = 0x100;
const NRR_MAGIC: [u8; 4] = *b"NRR0";
const NRO_MAGIC: [u8; 4] = *b"NRO0";
const MAX_NRO_SIZE: u64 = 256 << 20;

struct NrrInfo {
    address: u64,
    hashes: Vec<[u8; 32]>,
}

struct NroInfo {
    base: u64,
    nro_address: u64,
    nro_size: u64,
    bss_address: u64,
    bss_size: u64,
    module_id: [u8; 32],
}

/// Shared dynamic module state for the running process.
#[derive(Default)]
pub(crate) struct RoState {
    registered_pid: Option<u64>,
    nrrs: Vec<NrrInfo>,
    nros: Vec<NroInfo>,
}

impl RoState {
    pub(crate) fn new() -> Arc<Mutex<Self>> {
        Arc::default()
    }
}

fn validate_addr_nonzero(addr: u64, size: u64) -> Result<(), ResultCode> {
    if !addr.is_multiple_of(PAGE_SIZE) {
        return Err(codes::INVALID_ADDRESS);
    }
    if size == 0 || !size.is_multiple_of(PAGE_SIZE) || addr.checked_add(size).is_none() {
        return Err(codes::INVALID_SIZE);
    }
    Ok(())
}

fn validate_addr_maybe_zero(addr: u64, size: u64) -> Result<(), ResultCode> {
    if !addr.is_multiple_of(PAGE_SIZE) {
        return Err(codes::INVALID_ADDRESS);
    }
    if !size.is_multiple_of(PAGE_SIZE) || (size != 0 && addr.checked_add(size).is_none()) {
        return Err(codes::INVALID_SIZE);
    }
    Ok(())
}

fn read_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().expect("4 bytes"))
}

/// `ldr:ro` or `ro:1` interface session.
pub struct RoService {
    name: &'static str,
    state: Arc<Mutex<RoState>>,
    registered: bool,
}

impl RoService {
    pub(crate) fn new(name: &'static str, state: Arc<Mutex<RoState>>) -> Self {
        Self { name, state, registered: false }
    }

    fn check_pid(&self, call: &Call<'_>) -> Result<(), ResultCode> {
        let state = lock(&self.state);
        if !self.registered
            || state.registered_pid.is_none()
            || state.registered_pid != call.request.pid
        {
            return Err(codes::INVALID_PROCESS);
        }
        Ok(())
    }

    fn register_process(&mut self, call: &mut Call<'_>) -> Answer {
        let Some(pid) = call.request.pid else {
            return Err(codes::INVALID_PROCESS.into());
        };
        if !call.request.copied.contains(&Object::Process) {
            return Err(codes::INVALID_PROCESS.into());
        }
        let mut state = lock(&self.state);
        if state.registered_pid.is_some() && !self.registered {
            return Err(codes::INVALID_SESSION.into());
        }
        state.registered_pid = Some(pid);
        self.registered = true;
        done()
    }

    fn register_nrr_inner(&mut self, call: &Call<'_>, nrr_addr: u64, nrr_size: u64) -> Answer {
        self.check_pid(call)?;
        validate_addr_nonzero(nrr_addr, nrr_size)?;
        let mut state = lock(&self.state);
        if state.nrrs.len() >= MAX_NRR {
            return Err(codes::TOO_MANY_NRR.into());
        }
        if nrr_size < 0x350 {
            return Err(codes::INVALID_NRR.into());
        }
        let mut header = [0u8; 0x350];
        call.memory().copy_out(VAddr(nrr_addr), &mut header).map_err(|_| codes::INVALID_NRR)?;
        if header[..4] != NRR_MAGIC {
            return Err(codes::INVALID_NRR.into());
        }
        // Switch 2 NRRs use 3072-bit keys/signatures, shifting hashes_offset/num_hashes to 0x4c0
        // (upstream `ro.cpp:361-368`). Try Switch 2 offset first when it fits, then fall back to 0x340.
        let mut parsed = None;
        if nrr_size >= 0x4c8 {
            let mut fields = [0u8; 8];
            if call.memory().copy_out(VAddr(nrr_addr + 0x4c0), &mut fields).is_ok() {
                let off = u64::from(read_u32(&fields, 0));
                let count = u64::from(read_u32(&fields, 4));
                if off >= 0x4c8 && off <= nrr_size && count <= (nrr_size - off) / 32 {
                    parsed = Some((off, count));
                }
            }
        }
        let (hashes_offset, num_hashes) = match parsed {
            Some(pair) => pair,
            None => {
                let off = u64::from(read_u32(&header, 0x340));
                let count = u64::from(read_u32(&header, 0x344));
                if off > nrr_size || count > (nrr_size - off) / 32 {
                    return Err(codes::INVALID_NRR.into());
                }
                (off, count)
            }
        };
        let mut raw_hashes = vec![0u8; (num_hashes * 32) as usize];
        if !raw_hashes.is_empty() {
            call.memory()
                .copy_out(VAddr(nrr_addr + hashes_offset), &mut raw_hashes)
                .map_err(|_| codes::INVALID_NRR)?;
        }
        let hashes: Vec<[u8; 32]> = raw_hashes.as_chunks::<32>().0.to_vec();
        state.nrrs.push(NrrInfo { address: nrr_addr, hashes });
        done()
    }

    fn register_module_info(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let _pid_pad = params.u64()?;
        let nrr_addr = params.u64()?;
        let nrr_size = params.u64()?;
        self.register_nrr_inner(call, nrr_addr, nrr_size)
    }

    fn unregister_module_info(&mut self, call: &mut Call<'_>) -> Answer {
        self.check_pid(call)?;
        let mut params = call.params();
        let _pid_pad = params.u64()?;
        let nrr_addr = params.u64()?;
        if !nrr_addr.is_multiple_of(PAGE_SIZE) {
            return Err(codes::INVALID_ADDRESS.into());
        }
        let mut state = lock(&self.state);
        let pos =
            state.nrrs.iter().position(|n| n.address == nrr_addr).ok_or(codes::NOT_REGISTERED)?;
        state.nrrs.remove(pos);
        done()
    }

    fn map_module(&mut self, call: &mut Call<'_>) -> Answer {
        self.check_pid(call)?;
        let mut params = call.params();
        let _pid_pad = params.u64()?;
        let nro_addr = params.u64()?;
        let nro_size = params.u64()?;
        let bss_addr = params.u64()?;
        let bss_size = params.u64()?;
        validate_addr_nonzero(nro_addr, nro_size)?;
        validate_addr_maybe_zero(bss_addr, bss_size)?;
        if nro_size > MAX_NRO_SIZE || nro_size.checked_add(bss_size).is_none() {
            return Err(codes::INVALID_SIZE.into());
        }
        if lock(&self.state).nros.len() >= MAX_NRO {
            return Err(codes::TOO_MANY_NRO.into());
        }

        let bss = (bss_size > 0).then_some((VAddr(bss_addr), bss_size));
        let base = call
            .kernel
            .map_code_memory(VAddr(nro_addr), nro_size, bss)
            .map_err(|_| codes::OUT_OF_ADDRESS_SPACE)?;

        let validate = (|| -> Result<([u8; 32], u64, u64, u64), ResultCode> {
            let mut header = [0u8; 0x80];
            call.memory().copy_out(base, &mut header).map_err(|_| codes::INVALID_NRO)?;
            if header[0x10..0x14] != NRO_MAGIC {
                return Err(codes::INVALID_NRO);
            }
            let size = u64::from(read_u32(&header, 0x18));
            let text_off = u64::from(read_u32(&header, 0x20));
            let text_size = u64::from(read_u32(&header, 0x24));
            let ro_off = u64::from(read_u32(&header, 0x28));
            let ro_size = u64::from(read_u32(&header, 0x2c));
            let rw_off = u64::from(read_u32(&header, 0x30));
            let rw_size = u64::from(read_u32(&header, 0x34));
            let hdr_bss = u64::from(read_u32(&header, 0x38));
            if size != nro_size
                || hdr_bss != bss_size
                || !text_size.is_multiple_of(PAGE_SIZE)
                || !ro_size.is_multiple_of(PAGE_SIZE)
                || !rw_size.is_multiple_of(PAGE_SIZE)
                || !hdr_bss.is_multiple_of(PAGE_SIZE)
                || text_off != 0
                || text_off + text_size != ro_off
                || ro_off + ro_size != rw_off
                || rw_off + rw_size != size
            {
                return Err(codes::INVALID_NRO);
            }
            let mut nro_bytes = vec![0u8; size as usize];
            call.memory().copy_out(base, &mut nro_bytes).map_err(|_| codes::INVALID_NRO)?;
            let hash = nx2_formats::sha256(&nro_bytes);
            let module_id: [u8; 32] = header[0x40..0x60].try_into().expect("32 bytes");
            let state = lock(&self.state);
            if !state.nrrs.iter().any(|nrr| nrr.hashes.contains(&hash)) {
                return Err(codes::NOT_AUTHORIZED);
            }
            if state.nros.iter().any(|nro| nro.module_id == module_id) {
                return Err(codes::ALREADY_LOADED);
            }
            Ok((module_id, text_size, ro_size, rw_size))
        })();

        let (module_id, rx_size, ro_size, rw_size) = match validate {
            Ok(info) => info,
            Err(err) => {
                let _ = call.kernel.unmap_code_memory(base, VAddr(nro_addr), nro_size, bss);
                return Err(err.into());
            }
        };
        if let Err(err) =
            call.kernel.protect_code_memory(base, rx_size, ro_size, rw_size + bss_size)
        {
            let _ = call.kernel.unmap_code_memory(base, VAddr(nro_addr), nro_size, bss);
            return Err(err.into());
        }
        lock(&self.state).nros.push(NroInfo {
            base: base.0,
            nro_address: nro_addr,
            nro_size,
            bss_address: bss_addr,
            bss_size,
            module_id,
        });
        Out::new().u64(base.0).reply()
    }

    fn unmap_module(&mut self, call: &mut Call<'_>) -> Answer {
        self.check_pid(call)?;
        let mut params = call.params();
        let _pid_pad = params.u64()?;
        let nro_base = params.u64()?;
        if !nro_base.is_multiple_of(PAGE_SIZE) {
            return Err(codes::INVALID_ADDRESS.into());
        }
        let info = {
            let mut state = lock(&self.state);
            let pos =
                state.nros.iter().position(|n| n.base == nro_base).ok_or(codes::NOT_LOADED)?;
            state.nros.remove(pos)
        };
        let bss = (info.bss_size > 0).then_some((VAddr(info.bss_address), info.bss_size));
        call.kernel.unmap_code_memory(
            VAddr(info.base),
            VAddr(info.nro_address),
            info.nro_size,
            bss,
        )?;
        done()
    }
}

impl Interface for RoService {
    const NAME: &'static str = "ldr:ro";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "MapManualLoadModuleMemory", 40, 8, Self::map_module),
        real(1, "UnmapManualLoadModuleMemory", 16, 0, Self::unmap_module),
        real(2, "RegisterModuleInfo", 24, 0, Self::register_module_info),
        real(3, "UnregisterModuleInfo", 16, 0, Self::unregister_module_info),
        real(4, "RegisterProcessHandle", 8, 0, Self::register_process),
        real(10, "RegisterProcessModuleInfo", 24, 0, Self::register_module_info),
    ];
    fn close(&mut self, _: &mut dyn KernelCalls) {
        if self.registered {
            let mut state = lock(&self.state);
            state.registered_pid = None;
            state.nrrs.clear();
            state.nros.clear();
            self.registered = false;
        }
        let _ = self.name;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{AT, FakeKernel, Probe};

    #[test]
    fn nrr_registration_and_switch2_header_offset_work() {
        let kernel = &mut FakeKernel::new();
        let mut ro = Probe::new(RoService::new("ro:1", RoState::new()));
        // Must register process handle first.
        ro.fails(
            kernel,
            2,
            &Out::new().u64(0).u64(AT).u64(0x1000).into_bytes(),
            codes::INVALID_PROCESS,
        );
        let reply = ro.full(kernel, 4, &[0; 8], &[], &[Object::Process]);
        assert_eq!(reply.result, ResultCode::SUCCESS);

        // Build a Switch 2 NRR with hash list at offset 0x500 (described at 0x4c0).
        let mut nrr = vec![0u8; 0x1000];
        nrr[..4].copy_from_slice(&NRR_MAGIC);
        nrr[0x4c0..0x4c4].copy_from_slice(&0x500u32.to_le_bytes());
        nrr[0x4c4..0x4c8].copy_from_slice(&1u32.to_le_bytes());
        let expected_hash = [0xab; 32];
        nrr[0x500..0x520].copy_from_slice(&expected_hash);
        kernel.space.copy_in(VAddr(AT), &nrr).unwrap();

        let reg = Out::new().u64(0).u64(AT).u64(0x1000).into_bytes();
        ro.gives(kernel, 2, &reg, &[]);
        ro.gives(kernel, 10, &reg, &[]);
        let unreg = Out::new().u64(0).u64(AT).into_bytes();
        ro.gives(kernel, 3, &unreg, &[]);
        ro.gives(kernel, 3, &unreg, &[]);
        ro.fails(kernel, 3, &unreg, codes::NOT_REGISTERED);
        // Unmap on unknown base fails with NOT_LOADED; map on FakeKernel (without code-map impl) fails cleanly.
        ro.fails(kernel, 1, &Out::new().u64(0).u64(AT).into_bytes(), codes::NOT_LOADED);
        ro.fails(
            kernel,
            0,
            &Out::new().u64(0).u64(AT).u64(0x1000).u64(0).u64(0).into_bytes(),
            codes::OUT_OF_ADDRESS_SPACE,
        );
        ro.session.close(kernel);
        ro.all_tried(kernel);
    }
}
