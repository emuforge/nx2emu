//! `bsd:u`: offline sockets, eventfds with blocking `Poll`, and Switch 2 `CreateNoSfEventFdPair`
//! (after the reference `service/sockets/bsd.cpp`).

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use nx2_kernel::ipc::{EventId, Give, KernelCalls, Reply};
use nx2_types::{ResultCode, VAddr};

use crate::framework::{Answer, Call, Command, Interface, Out, done, fixed, guess, real};
use crate::saves::lock;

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

const NO_SF_PAIR_COUNT: usize = 3;
const NO_SF_TOTAL_COUNT: usize = 6;

struct EventFd {
    counter: u64,
    nonblock: bool,
}

#[derive(Default)]
struct BsdInner {
    next_fd: i32,
    eventfds: BTreeMap<i32, EventFd>,
    /// Links Switch 2 NoSfEventFd entry index (0..6) to an eventfd descriptor once opened.
    no_sf_links: BTreeMap<i32, i32>,
    closed: bool,
}

struct BsdShared {
    inner: Mutex<BsdInner>,
    changed: Condvar,
}

impl BsdShared {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(BsdInner { next_fd: 1, ..BsdInner::default() }),
            changed: Condvar::new(),
        })
    }

    fn evaluate_poll(inner: &BsdInner, raw: &mut [u8], count: usize) -> i32 {
        let mut ready = 0i32;
        for i in 0..count {
            let off = i * 8;
            let fd = i32::from_le_bytes(raw[off..off + 4].try_into().expect("4 bytes"));
            let events = i16::from_le_bytes(raw[off + 4..off + 6].try_into().expect("2 bytes"));
            let mut revents = 0i16;
            if let Some(efd) = inner.eventfds.get(&fd) {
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
        ready
    }
}

/// `bsd:u`.
pub struct Sockets {
    shared: Arc<BsdShared>,
    no_sf_events: BTreeMap<i32, EventId>,
}

impl Default for Sockets {
    fn default() -> Self {
        Self { shared: BsdShared::new(), no_sf_events: BTreeMap::new() }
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
    fn bad_fd(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().i32(-1).u32(EBADF).reply()
    }
    fn event_fd(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let flags = params.u32()?;
        let initval = params.u64()?;
        let fd = {
            let mut inner = lock(&self.shared.inner);
            let fd = inner.next_fd;
            inner.next_fd += 1;
            // EFD_NONBLOCK is 0x800 in Linux/BSD headers.
            inner.eventfds.insert(fd, EventFd { counter: initval, nonblock: (flags & 0x800) != 0 });
            fd
        };
        self.shared.changed.notify_all();
        Out::new().i32(fd).u32(0).reply()
    }
    fn no_sf_event_fd(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let flags = params.u32()?;
        let index = params.u32()? as i32;
        let initval = params.u64()?;
        if !(0..NO_SF_TOTAL_COUNT as i32).contains(&index) {
            return Out::new().i32(-1).u32(EINVAL).reply();
        }
        let fd = {
            let mut inner = lock(&self.shared.inner);
            let fd = inner.next_fd;
            inner.next_fd += 1;
            inner.eventfds.insert(fd, EventFd { counter: initval, nonblock: (flags & 0x800) != 0 });
            inner.no_sf_links.insert(index, fd);
            fd
        };
        self.shared.changed.notify_all();
        Out::new().i32(fd).u32(0).reply()
    }
    fn create_no_sf_event_fd_pair(&mut self, call: &mut Call<'_>) -> Answer {
        let pair_index = call.params().u32()? as i32;
        if !(0..(NO_SF_TOTAL_COUNT / NO_SF_PAIR_COUNT) as i32).contains(&pair_index) {
            return Out::new().i32(-1).u32(EINVAL).reply();
        }
        let mut copies = Vec::with_capacity(NO_SF_PAIR_COUNT * 2);
        for i in 0..NO_SF_PAIR_COUNT as i32 {
            let index = pair_index * NO_SF_PAIR_COUNT as i32 + i;
            if let Some(old) = self.no_sf_events.remove(&index) {
                call.kernel.close_event(old);
            }
            let ev = call.kernel.create_event();
            let shared = self.shared.clone();
            call.kernel.on_signalled(
                ev,
                Box::new(move || {
                    let mut inner = lock(&shared.inner);
                    if let Some(&fd) = inner.no_sf_links.get(&index)
                        && let Some(efd) = inner.eventfds.get_mut(&fd)
                    {
                        efd.counter = efd.counter.saturating_add(1);
                        shared.changed.notify_all();
                    }
                }),
            );
            self.no_sf_events.insert(index, ev);
            copies.push(Give::WritableEvent(ev));
            copies.push(Give::Event(ev));
        }
        Ok(Reply { copies, data: Out::new().i32(0).u32(0).into_bytes(), ..Reply::ok() })
    }
    fn close_fd(&mut self, call: &mut Call<'_>) -> Answer {
        let fd = call.params().u32()? as i32;
        let removed = {
            let mut inner = lock(&self.shared.inner);
            inner.no_sf_links.retain(|_, v| *v != fd);
            inner.eventfds.remove(&fd).is_some()
        };
        if removed {
            self.shared.changed.notify_all();
            Out::new().i32(0).u32(0).reply()
        } else {
            Out::new().i32(-1).u32(EBADF).reply()
        }
    }
    fn read_fd(&mut self, call: &mut Call<'_>) -> Answer {
        let fd = call.params().u32()? as i32;
        if call.output_size(0) < 8 {
            return Out::new().i32(-1).u32(EINVAL).reply();
        }
        let val = {
            let mut inner = lock(&self.shared.inner);
            let Some(efd) = inner.eventfds.get_mut(&fd) else {
                return Out::new().i32(-1).u32(EBADF).reply();
            };
            if efd.counter == 0 {
                return Out::new().i32(-1).u32(EAGAIN).reply();
            }
            let val = efd.counter;
            efd.counter = 0;
            val
        };
        call.write(0, &val.to_le_bytes())?;
        Out::new().i32(8).u32(0).reply()
    }
    fn write_fd(&mut self, call: &mut Call<'_>) -> Answer {
        let fd = call.params().u32()? as i32;
        let bytes = call.read(0)?;
        if bytes.len() < 8 {
            return Out::new().i32(-1).u32(EINVAL).reply();
        }
        let add = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
        {
            let mut inner = lock(&self.shared.inner);
            let Some(efd) = inner.eventfds.get_mut(&fd) else {
                return Out::new().i32(-1).u32(EBADF).reply();
            };
            efd.counter = efd.counter.saturating_add(add);
        }
        self.shared.changed.notify_all();
        Out::new().i32(8).u32(0).reply()
    }
    fn fcntl(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let fd = params.u32()? as i32;
        let cmd = params.u32()?;
        let arg = params.u32()?;
        let mut inner = lock(&self.shared.inner);
        let Some(efd) = inner.eventfds.get_mut(&fd) else {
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
        let timeout_ms = params.u32()? as i32;
        let mut raw = call.read(0)?;
        let count = nfds.min(raw.len() / 8);

        let ready = {
            let inner = lock(&self.shared.inner);
            BsdShared::evaluate_poll(&inner, &mut raw, count)
        };
        if ready > 0 || timeout_ms == 0 {
            if call.output_size(0) >= raw.len() {
                call.write(0, &raw)?;
            }
            return Out::new().i32(ready).u32(0).reply();
        }

        // Blocking wait off the kernel lock so another guest thread can Write/Close/signal to wake us.
        let out_buf = call
            .request
            .buffers
            .iter()
            .find(|b| {
                !b.pointer
                    && b.direction != nx2_kernel::ipc::Direction::In
                    && b.size >= raw.len() as u64
            })
            .or_else(|| {
                call.request.buffers.iter().find(|b| {
                    b.pointer
                        && b.direction != nx2_kernel::ipc::Direction::In
                        && b.size >= raw.len() as u64
                })
            })
            .map(|b| b.address);
        let shared = self.shared.clone();
        let memory = call.memory().clone();
        call.reply_later(move || {
            let deadline =
                (timeout_ms > 0).then(|| Instant::now() + Duration::from_millis(timeout_ms as u64));
            let mut inner = lock(&shared.inner);
            let ready = loop {
                let r = BsdShared::evaluate_poll(&inner, &mut raw, count);
                if r > 0 || inner.closed {
                    break r;
                }
                let step = match deadline {
                    Some(end) => {
                        let Some(left) = end.checked_duration_since(Instant::now()) else {
                            break 0;
                        };
                        left.min(Duration::from_millis(50))
                    }
                    None => Duration::from_millis(50),
                };
                let (guard, _) = shared
                    .changed
                    .wait_timeout(inner, step)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                inner = guard;
            };
            drop(inner);
            if let Some(addr) = out_buf
                && memory.copy_in(VAddr(addr.0), &raw).is_err()
            {
                return Reply::error(ResultCode::new(1, 106));
            }
            Reply::with(Out::new().i32(ready).u32(0).into_bytes())
        });
        Out::new().i32(0).u32(0).reply()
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
        fixed(8, "Recv", 0, 8, Self::bad_fd),
        fixed(9, "RecvFrom", 0, 8, Self::bad_fd),
        fixed(10, "Send", 0, 8, Self::bad_fd),
        fixed(11, "SendTo", 0, 8, Self::bad_fd),
        fixed(12, "Accept", 0, 8, Self::bad_fd),
        fixed(13, "Bind", 0, 8, Self::bad_fd),
        fixed(14, "Connect", 0, 8, Self::bad_fd),
        fixed(15, "GetPeerName", 0, 8, Self::bad_fd),
        fixed(16, "GetSockName", 0, 8, Self::bad_fd),
        fixed(17, "GetSockOpt", 0, 8, Self::bad_fd),
        fixed(18, "Listen", 0, 8, Self::bad_fd),
        real(20, "Fcntl", 12, 8, Self::fcntl),
        fixed(21, "SetSockOpt", 0, 8, Self::bad_fd),
        fixed(22, "Shutdown", 0, 8, Self::bad_fd),
        fixed(23, "ShutdownAllSockets", 0, 0, Self::nothing),
        real(24, "Write", 4, 8, Self::write_fd),
        real(25, "Read", 4, 8, Self::read_fd),
        real(26, "Close", 4, 8, Self::close_fd),
        real(31, "EventFd", 16, 8, Self::event_fd),
        fixed(33, "RegisterClientShared", 0, 4, Self::register_client),
        real(36, "RegisterClientSwitch2", 16, 4, Self::register_client),
        guess(37, "SetSocketBufferAttribute", 0, 0, Self::nothing),
        real(39, "NoSfEventFd", 16, 8, Self::no_sf_event_fd),
        fixed(40, "ShutdownAllSockets2", 0, 0, Self::nothing),
        real(41, "CreateNoSfEventFdPair", 4, 8, Self::create_no_sf_event_fd_pair),
        fixed(200, "SetThreadCoreMask", 0, 4, Self::zero),
        fixed(201, "GetThreadCoreMask", 0, 4, Self::zero),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        lock(&self.shared.inner).closed = true;
        self.shared.changed.notify_all();
        for (_, ev) in std::mem::take(&mut self.no_sf_events) {
            kernel.close_event(ev);
        }
    }
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::{In, Out as Write};

    use super::*;
    use crate::testing::{AT, FakeKernel, Probe, buffer, memory};

    #[test]
    fn poll_blocks_for_timeout_and_wakes_on_no_sf_event_fd() {
        let kernel = &mut FakeKernel::new();
        let mut bsd = Probe::new(Sockets::default());
        // CreateNoSfEventFdPair(0) -> 3 pairs (6 event copy handles).
        let pair_reply = bsd.call(kernel, 41, &0i32.to_le_bytes());
        assert_eq!(pair_reply.result, ResultCode::SUCCESS);
        assert_eq!(pair_reply.copies.len(), 6);
        let Give::WritableEvent(ev0) = pair_reply.copies[0] else { panic!("writable event") };

        // Bind NoSfEventFd(index=0, initval=0).
        let fd_reply = bsd.call(kernel, 39, &Out::new().u32(0).u32(0).u64(0).into_bytes());
        let fd = i32::from_le_bytes(fd_reply.data[..4].try_into().unwrap());
        assert!(fd > 0);

        // Poll with 25ms timeout while counter == 0 waits for the timeout and returns 0.
        let mut pollfd = [0u8; 8];
        pollfd[..4].copy_from_slice(&fd.to_le_bytes());
        pollfd[4..6].copy_from_slice(&POLLIN.to_le_bytes());
        kernel.space.copy_in(VAddr(AT), &pollfd).unwrap();
        let bufs = [buffer(0, 8, In, false), buffer(0x100, 8, Write, false)];
        let start = Instant::now();
        let r = bsd.full(kernel, 6, &Out::new().u32(1).u32(25).into_bytes(), &bufs, &[]);
        assert!(start.elapsed() >= Duration::from_millis(15));
        assert_eq!(r.data, Out::new().i32(0).u32(0).into_bytes());

        // Signalling the writable NoSfEventFd event increments the counter so Poll returns POLLIN immediately.
        kernel.game_signals(ev0);
        let r = bsd.full(kernel, 6, &Out::new().u32(1).u32(0).into_bytes(), &bufs, &[]);
        assert_eq!(r.data, Out::new().i32(1).u32(0).into_bytes());
        let out_poll = memory(kernel, 0x100, 8);
        assert_eq!(i16::from_le_bytes([out_poll[6], out_poll[7]]), POLLIN);

        bsd.session.close(kernel);
        assert_eq!(kernel.events(), 0);
    }
}
