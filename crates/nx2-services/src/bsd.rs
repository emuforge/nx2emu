//! `bsd:u`: minimal offline sockets and eventfd service (after Lichii `service/sockets/bsd.cpp`).

use std::collections::BTreeMap;

use crate::framework::{Answer, Call, Command, Interface, Out, done, fixed, guess, real};

/// BSD errno `ENETDOWN` (50) for offline network socket operations.
const ENETDOWN: u32 = 50;
/// BSD errno `EBADF` (9).
const EBADF: u32 = 9;
/// BSD errno `EAGAIN` (11).
const EAGAIN: u32 = 11;
/// BSD errno `EINVAL` (22).
const EINVAL: u32 = 22;

const POLLIN: i16 = 0x0001;
const POLLOUT: i16 = 0x0004;
const POLLNVAL: i16 = 0x0020;

struct EventFd {
    counter: u64,
    nonblock: bool,
}

/// `bsd:u`.
pub struct Sockets {
    next_fd: i32,
    eventfds: BTreeMap<i32, EventFd>,
}

impl Default for Sockets {
    fn default() -> Self {
        Self { next_fd: 1, eventfds: BTreeMap::new() }
    }
}

impl Sockets {
    fn register_client(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn zero(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
    fn offline_fd(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().i32(-1).u32(ENETDOWN).reply()
    }
    fn event_fd(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let flags = params.u32()?;
        let initval = params.u64()?;
        let fd = self.next_fd;
        self.next_fd += 1;
        // EFD_NONBLOCK is 0x800 in Linux/BSD headers.
        self.eventfds.insert(fd, EventFd { counter: initval, nonblock: (flags & 0x800) != 0 });
        Out::new().i32(fd).u32(0).reply()
    }
    fn close_fd(&mut self, call: &mut Call<'_>) -> Answer {
        let fd = call.params().u32()? as i32;
        if self.eventfds.remove(&fd).is_some() {
            Out::new().i32(0).u32(0).reply()
        } else {
            Out::new().i32(-1).u32(EBADF).reply()
        }
    }
    fn read_fd(&mut self, call: &mut Call<'_>) -> Answer {
        let fd = call.params().u32()? as i32;
        let Some(efd) = self.eventfds.get_mut(&fd) else {
            return Out::new().i32(-1).u32(EBADF).reply();
        };
        if call.output_size(0) < 8 {
            return Out::new().i32(-1).u32(EINVAL).reply();
        }
        if efd.counter == 0 {
            return Out::new().i32(-1).u32(EAGAIN).reply();
        }
        let val = efd.counter;
        efd.counter = 0;
        call.write(0, &val.to_le_bytes())?;
        Out::new().i32(8).u32(0).reply()
    }
    fn write_fd(&mut self, call: &mut Call<'_>) -> Answer {
        let fd = call.params().u32()? as i32;
        let Some(efd) = self.eventfds.get_mut(&fd) else {
            return Out::new().i32(-1).u32(EBADF).reply();
        };
        let bytes = call.read(0)?;
        if bytes.len() < 8 {
            return Out::new().i32(-1).u32(EINVAL).reply();
        }
        let add = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
        efd.counter = efd.counter.saturating_add(add);
        Out::new().i32(8).u32(0).reply()
    }
    fn fcntl(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let fd = params.u32()? as i32;
        let cmd = params.u32()?;
        let arg = params.u32()?;
        let Some(efd) = self.eventfds.get_mut(&fd) else {
            return Out::new().i32(-1).u32(EBADF).reply();
        };
        match cmd {
            // F_GETFL (3)
            3 => Out::new().i32(if efd.nonblock { 0x800 } else { 0 }).u32(0).reply(),
            // F_SETFL (4)
            4 => {
                efd.nonblock = (arg & 0x800) != 0;
                Out::new().i32(0).u32(0).reply()
            }
            _ => Out::new().i32(0).u32(0).reply(),
        }
    }
    fn poll(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let nfds = params.u32()? as usize;
        let _timeout = params.u32()?;
        let mut raw = call.read(0)?;
        let count = nfds.min(raw.len() / 8);
        let mut ready = 0i32;
        for i in 0..count {
            let off = i * 8;
            let fd = i32::from_le_bytes(raw[off..off + 4].try_into().expect("4 bytes"));
            let events = i16::from_le_bytes(raw[off + 4..off + 6].try_into().expect("2 bytes"));
            let mut revents = 0i16;
            if let Some(efd) = self.eventfds.get(&fd) {
                if (events & POLLIN) != 0 && efd.counter > 0 {
                    revents |= POLLIN;
                }
                if (events & POLLOUT) != 0 {
                    revents |= POLLOUT;
                }
            } else if fd >= 0 {
                revents |= POLLNVAL;
            }
            if revents != 0 {
                ready += 1;
            }
            raw[off + 6..off + 8].copy_from_slice(&revents.to_le_bytes());
        }
        if call.output_size(0) >= raw.len() {
            call.write(0, &raw)?;
        }
        Out::new().i32(ready).u32(0).reply()
    }
}

impl Interface for Sockets {
    const NAME: &'static str = "bsd:u";
    const CMIF: &'static [Command<Self>] = &[
        fixed(0, "RegisterClient", 0, 4, Self::register_client),
        fixed(1, "StartMonitoring", 0, 0, Self::nothing),
        fixed(2, "Socket", 12, 8, Self::offline_fd),
        fixed(3, "SocketExempt", 12, 8, Self::offline_fd),
        real(6, "Poll", 8, 8, Self::poll),
        real(20, "Fcntl", 12, 8, Self::fcntl),
        fixed(23, "ShutdownAllSockets", 0, 0, Self::nothing),
        real(24, "Write", 4, 8, Self::write_fd),
        real(25, "Read", 4, 8, Self::read_fd),
        real(26, "Close", 4, 8, Self::close_fd),
        real(31, "EventFd", 16, 8, Self::event_fd),
        fixed(33, "RegisterClientShared", 0, 4, Self::register_client),
        real(36, "RegisterClientSwitch2", 16, 4, Self::register_client),
        guess(37, "SetSocketBufferAttribute", 0, 0, Self::nothing),
        fixed(40, "ShutdownAllSockets2", 0, 0, Self::nothing),
        fixed(200, "SetThreadCoreMask", 0, 4, Self::zero),
        fixed(201, "GetThreadCoreMask", 0, 4, Self::zero),
    ];
}
