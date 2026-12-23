//! The graphics server's session for the graphics processor: 497 of the server gives it.
//!
//! Its numbers and meanings are Lichii's, mostly guesses.

use std::sync::{Arc, Mutex};

use nx2_kernel::ipc::KernelCalls;
use nx2_types::ResultCode;

use crate::framework::{
    Answer, Call, Command, Events, Interface, Out, done, event, guess, named, real, results,
};
use crate::graphics::handle;
use crate::saves::lock;

/// Jobs that can run at a time. Each has an event.
const JOBS: u32 = 32;
/// Graphics addresses that a game may use. Number 0 of a device is not valid.
const FIRST: u64 = 0x800_0000;
const END: u64 = 0xc0_0000_0000;
const DEVICES: usize = 256;
const NO_ROOM: ResultCode = ResultCode::new(1, 103);
const NOT_THERE: ResultCode = ResultCode::new(1, 121);

#[derive(Default)]
struct Shared {
    /// Signalled when the job of its number is done.
    jobs: Events<u32>,
    devices: Vec<bool>,
}

/// The session. A second one, from command 22, is for the same jobs.
#[derive(Default)]
pub struct GpuSession(Arc<Mutex<Shared>>);

impl GpuSession {
    fn handshake(&mut self, call: &mut Call<'_>) -> Answer {
        Out::new().bytes(8, &call.params().bytes::<8>(8)?).reply()
    }
    /// The first and the last job.
    fn jobs(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).u32(JOBS - 1).reply()
    }
    fn job(call: &Call<'_>) -> Result<u32, ResultCode> {
        let job = call.params().u32()?;
        if job < JOBS { Ok(job) } else { Err(results::UNKNOWN) }
    }
    fn job_event(&mut self, call: &mut Call<'_>) -> Answer {
        event(lock(&self.0).jobs.get(Self::job(call)?, call.kernel).0)
    }
    /// What it starts is not known. It is done at once.
    fn start(&mut self, call: &mut Call<'_>) -> Answer {
        let event = lock(&self.0).jobs.get(Self::job(call)?, call.kernel).0;
        call.kernel.signal(event);
        done()
    }
    fn second(&mut self, call: &mut Call<'_>) -> Answer {
        handle(Self(self.0.clone()), call)
    }
    /// The game gives it to the server's 434 as the number of its address space.
    fn space(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(1).reply()
    }
    fn create_device(&mut self, _: &mut Call<'_>) -> Answer {
        let devices = &mut lock(&self.0).devices;
        devices.resize(DEVICES, false);
        let free = devices.iter().skip(1).position(|used| !used).ok_or(NO_ROOM)? + 1;
        devices[free] = true;
        Out::new().u32(free as u32).reply()
    }
    fn destroy_device(&mut self, call: &mut Call<'_>) -> Answer {
        let device = call.params().u32()? as usize;
        match lock(&self.0).devices.get_mut(device) {
            Some(used) if *used => *used = false,
            _ => return Err(NOT_THERE.into()),
        }
        done()
    }
    /// The first address, and how many there are.
    fn user_part(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(FIRST).u64(END - FIRST).reply()
    }
    /// The server's own part is empty: its first address is over its last. Two zeros would be a part of one byte.
    fn server_part(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(u64::MAX).u64(0).reply()
    }
    /// The same as 201 with a kind before it, for older drivers.
    fn addresses(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(1).u64(FIRST).u64(END - FIRST).reply()
    }
}

impl Interface for GpuSession {
    const NAME: &'static str = "graphics processor session";
    const TIPC: &'static [Command<Self>] = &[
        real(0, "Handshake", 8, 8, Self::handshake),
        guess(11, "GetIdRange", 0, 8, Self::jobs),
        guess(12, "GetIdEvent", 4, 0, Self::job_event),
        guess(21, "Start", 4, 0, Self::start),
        guess(22, "OpenSubSession", 0, 0, Self::second),
        named(23, "Unknown23"),
        named(24, "Unknown24"),
        named(25, "Unknown25"),
        guess(33, "Unknown33", 0, 4, Self::space),
        named(34, "Unknown34"),
        real(41, "CreateGraphicsDevice", 24, 4, Self::create_device),
        real(42, "DestroyGraphicsDevice", 4, 0, Self::destroy_device),
        named(51, "Unknown51"),
        named(101, "CreateGpuAccessibleMemory"),
        named(102, "DestroyGpuAccessibleMemory (guessed)"),
        guess(201, "GetUserPartition", 0, 16, Self::user_part),
        guess(202, "GetGsvPartition", 0, 16, Self::server_part),
        guess(203, "GetVaRange", 0, 24, Self::addresses),
        named(211, "NormalMapGpuMemory4K"),
        named(212, "NormalModifyMemoryKind4K"),
        named(213, "NormalUnmapGpuMemory4K"),
        named(214, "CreateSparseRegion"),
        named(215, "DestroySparseRegion"),
        named(216, "ExecuteSparseMapRequests"),
        named(8001, "Unknown8001"),
        named(8002, "Unknown8002"),
        named(8003, "Unknown8003"),
        named(8004, "Unknown8004"),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        if Arc::strong_count(&self.0) == 1 {
            lock(&self.0).jobs.close(kernel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{FakeKernel, Probe};

    #[test]
    fn answers() {
        let kernel = &mut FakeKernel::new();
        let mut gpu = Probe::new(GpuSession::default()).tipc();
        gpu.gives(kernel, 0, b"a token!", b"a token!");
        gpu.gives(kernel, 11, &[], &[0, 0, 0, 0, 31, 0, 0, 0]);
        let mut second: Probe<GpuSession> = gpu.hands(kernel, 22, &[]).tipc();
        let event = gpu.event(kernel, 12, &[3, 0, 0, 0]);
        assert!(!kernel.is_signalled(event));
        second.gives(kernel, 21, &[3, 0, 0, 0], &[]);
        assert!(kernel.is_signalled(event));
        for command in [12, 21] {
            gpu.fails(kernel, command, &[32, 0, 0, 0], results::UNKNOWN);
        }
        gpu.gives(kernel, 33, &[], &[1, 0, 0, 0]);

        for id in 1..=255 {
            gpu.gives(kernel, 41, &[0; 24], &[id, 0, 0, 0]);
        }
        gpu.fails(kernel, 41, &[0; 24], NO_ROOM);
        second.gives(kernel, 42, &[7, 0, 0, 0], &[]);
        for id in [[7, 0, 0, 0], [0; 4], [0, 1, 0, 0], [0xff; 4]] {
            gpu.fails(kernel, 42, &id, NOT_THERE);
        }
        gpu.gives(kernel, 41, &[0; 24], &[7, 0, 0, 0]);

        let user = [0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0xf8, 0xbf, 0, 0, 0];
        gpu.gives(kernel, 201, &[], &user);
        gpu.gives(kernel, 202, &[], &u128::from(u64::MAX).to_le_bytes());
        gpu.gives(kernel, 203, &[], &[&[1, 0, 0, 0, 0, 0, 0, 0], &user[..]].concat());

        // The events stay until the last session closes.
        gpu.session.close(kernel);
        assert_eq!(kernel.events(), 1);
        gpu.all_tried(kernel);
        second.session.close(kernel);
        assert_eq!(kernel.events(), 0);
    }
}
