//! `stpl:u`: Switch 2 StreamPlay user service (after the reference `nx2_streamplay.h` and `ngc/guest_hid.h`).

use nx2_kernel::ipc::{Give, KernelCalls, MemoryId, Reply};

use crate::framework::{Answer, Call, Command, Interface, Out, fixed, real};

/// Size of the guest HID shared memory region (`0x9b000` bytes in the upstream reference `ngc/guest_hid.h`).
const GUEST_HID_MEMORY_SIZE: u64 = 0x9_b000;

/// `stpl:u`.
pub struct StreamPlay;

impl StreamPlay {
    fn open_user(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(StreamPlayUser { guest_hid_memory: None })
    }
}

impl Interface for StreamPlay {
    const NAME: &'static str = "stpl:u";
    const CMIF: &'static [Command<Self>] = &[real(0, "OpenUserService", 0, 0, Self::open_user)];
}

/// `nx2:stpl:user`: user session returned by `stpl:u` cmd 0.
pub struct StreamPlayUser {
    guest_hid_memory: Option<MemoryId>,
}

impl StreamPlayUser {
    fn guest_hid_shared_memory(&mut self, call: &mut Call<'_>) -> Answer {
        let memory = match self.guest_hid_memory {
            Some(memory) => memory,
            None => {
                let memory = call.kernel.create_shared_memory(GUEST_HID_MEMORY_SIZE, false)?;
                self.guest_hid_memory = Some(memory);
                memory
            }
        };
        let data = Out::new().u64(GUEST_HID_MEMORY_SIZE).u64(0).into_bytes();
        Ok(Reply { copies: vec![Give::Memory(memory)], ..Reply::with(data) })
    }

    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        crate::framework::done()
    }
}

impl Interface for StreamPlayUser {
    const NAME: &'static str = "nx2:stpl:user";
    const CMIF: &'static [Command<Self>] = &[
        fixed(0, "Initialize", 0, 0, Self::nothing),
        real(300, "GetGuestHidSharedMemory", 0, 16, Self::guest_hid_shared_memory),
    ];

    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        if let Some(memory) = self.guest_hid_memory.take() {
            kernel.release_memory(memory);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{FakeKernel, Probe};

    #[test]
    fn guest_hid_shared_memory_is_created_and_released() {
        let kernel = &mut FakeKernel::new();
        let mut service = Probe::new(StreamPlay);
        let mut user: Probe<StreamPlayUser> = service.opens(kernel, 0, &[]);
        let reply = user.call(kernel, 300, &[]);
        assert_eq!(reply.result, nx2_types::ResultCode::SUCCESS);
        assert_eq!(reply.copies.len(), 1);
        let expected = Out::new().u64(GUEST_HID_MEMORY_SIZE).u64(0).into_bytes();
        assert_eq!(reply.data, expected);
        // Second call reuses the same shared memory handle.
        let again = user.call(kernel, 300, &[]);
        let [Give::Memory(first)] = reply.copies.as_slice() else { panic!("expected memory") };
        let [Give::Memory(second)] = again.copies.as_slice() else { panic!("expected memory") };
        assert_eq!(first, second);
        user.session.close(kernel);
    }
}
