//! `video_core/engines/puller` (.h,.cpp) (upstream reference): the channel's own methods, which bind classes, and wait for and write
//! semaphores and syncpoints.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// What the front of the split graphics thread does instead is in split/front.rs (puller.cpp:50-330: `CheckWithoutDrain`,
// `NoteRelease`). Left out:
// - the acquires and releases of the first Switch (the last branch of `ProcessSemaphoreTriggerMethod`,
//   `ProcessSemaphoreRelease`, `ProcessSemaphoreAcquire`: 677-745);
// - the traces.

use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::cache_types::CacheType;
use crate::classes::Class;
use crate::gpu::{Context, Hold};
use crate::log;
use crate::memory_manager::GPUVAddr;
use crate::nx2::{ACQUIRE_EQUAL, ACQUIRE_GEQUAL, ACQUIRE_MASK, MAX_WAITERS, WRITE_LONG, matches};
use crate::nx2_fast_draw::{self, Reason};
use crate::query_cache::types::{QueryPropertiesFlags, QueryType};
use crate::split::AcquireCheck;

/// `Gf100BindClassMask`.
const GF100_BIND_CLASS_MASK: u32 = 0xffff;
/// `Gf100BindValidMask`: the class, and the engine in bits 16 to 20.
const GF100_BIND_VALID_MASK: u32 = 0x1f_ffff;

/// `BufferMethods`.
pub(crate) mod method {
    pub const BIND_OBJECT: usize = 0x0;
    pub const NOP: usize = 0x2;
    pub const SEMAPHORE_ADDRESS_HIGH: usize = 0x4;
    pub const SEMAPHORE_ADDRESS_LOW: usize = 0x5;
    pub const SEMAPHORE_SEQUENCE_PAYLOAD: usize = 0x6;
    pub const SEMAPHORE_OPERATION: usize = 0x7;
    pub const NON_STALL_INTERRUPT: usize = 0x8;
    pub const WRCACHE_FLUSH: usize = 0x9;
    pub const MEM_OP_A: usize = 0xa;
    pub const MEM_OP_B: usize = 0xb;
    pub const MEM_OP_C: usize = 0xc;
    pub const MEM_OP_D: usize = 0xd;
    pub const REF_CNT: usize = 0x14;
    pub const SEMAPHORE_ADDR_LO: usize = 0x17;
    pub const SEMAPHORE_ADDR_HI: usize = 0x18;
    pub const SEMAPHORE_PAYLOAD_LO: usize = 0x19;
    /// `SemaphoreAcquire`, which is the upper half of a payload here.
    pub const SEMAPHORE_ACQUIRE: usize = 0x1a;
    /// `SemaphoreRelease`, which is `SEM_EXECUTE` here.
    pub const SEMAPHORE_RELEASE: usize = 0x1b;
    pub const SYNCPOINT_PAYLOAD: usize = 0x1c;
    pub const SYNCPOINT_OPERATION: usize = 0x1d;
    pub const WAIT_FOR_IDLE: usize = 0x1e;
    pub const YIELD: usize = 0x20;
}

/// `Puller::PendingAcquire`: a semaphore acquire this channel is suspended on.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PendingAcquire {
    pub address: GPUVAddr,
    pub value: u32,
    pub operation: u32,
    since: Instant,
    /// When it last released fences.
    last_fences: Instant,
    /// When it last drained the split back (`CanResumeAcquire` 1 ms safety valve).
    last_drain: Instant,
    /// The 2 s warning was logged.
    reported: bool,
}

impl PendingAcquire {
    const fn matches(&self, current: u32) -> bool {
        matches(self.operation, self.value, current)
    }
}

/// `Puller`. Its registers are in [`super::Engines::puller`], and what each subchannel is bound to is in the
/// [`crate::dma_pusher::DmaPusher`].
#[derive(Debug, Default)]
pub(crate) struct Puller {
    pub pending_acquire: Option<PendingAcquire>,
}

impl Puller {
    /// `HasPendingAcquire`.
    pub const fn has_pending_acquire(&self) -> bool {
        self.pending_acquire.is_some()
    }
}

/// What a subchannel is bound to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Subchannel {
    #[default]
    Unbound,
    Engine(Class),
    /// `Nv01Timer`, which does nothing.
    Nv01Timer,
}

impl Subchannel {
    /// What a class number means. The numbers of the first Switch are those that the reference's own recordings have.
    pub fn of(engine: u32) -> Option<Self> {
        Some(match engine {
            0xc797 | 0xb197 => Self::Engine(Class::Threed),
            0xc7c0 | 0xb1c0 => Self::Engine(Class::Compute),
            0xc7b5 | 0xb0b5 => Self::Engine(Class::Copy),
            0x902d => Self::Engine(Class::Twod),
            0xa140 => Self::Engine(Class::Upload),
            0x0004 => Self::Nv01Timer,
            _ => return None,
        })
    }
}

impl Context<'_> {
    /// `ReadSemaphoreWord`: what an acquire sees at `address`.
    pub(crate) fn read_semaphore_word(&mut self, address: GPUVAddr) -> u32 {
        if self.is_front() {
            return self.front_semaphore_word(address);
        }
        let mut word = [0; 4];
        if !self.shared.renderer.is_rasterizer() {
            if !self.shared.read(self.channel.space, address, &mut word) {
                self.shared.unknown("a channel waits where nothing is mapped".into());
            }
            return u32::from_le_bytes(word);
        }
        let which = CacheType::BUFFER_CACHE;
        let device = self.gpu_memory().gpu_to_cpu_address(address);
        if let Some(device) = device
            && self.shared.renderer.must_flush_region(device, 4, which)
        {
            self.shared.renderer.flush_region(device, 4, which);
        }
        if !self.read_block_unsafe(address, &mut word) {
            self.shared.unknown("a channel waits where nothing is mapped".into());
        }
        let guest = u32::from_le_bytes(word);
        device.and_then(|device| self.shared.semaphores.read(device, guest)).unwrap_or(guest)
    }

    /// `acquire.Matches(ReadSemaphoreWord(..))`.
    fn is_acquired(&mut self, acquire: &PendingAcquire) -> bool {
        // A renderer that is not written after the reference may have to finish its work for the word. A value that only goes up
        // and is there already stays reached without that.
        if !self.shared.renderer.is_rasterizer() && acquire.operation == ACQUIRE_GEQUAL {
            let mut word = [0; 4];
            if self.read_block_unsafe(acquire.address, &mut word)
                && acquire.matches(u32::from_le_bytes(word))
            {
                return true;
            }
        }
        let word = self.read_semaphore_word(acquire.address);
        acquire.matches(word)
    }

    /// `Puller::CanResumeAcquire`.
    pub(crate) fn can_resume_acquire(&mut self) -> bool {
        let Some(acquire) = self.channel.puller.pending_acquire else { return true };
        let owner = self.channel.id;
        if self.shared.semaphores.latched(owner) {
            return true;
        }
        if self.is_front() {
            let drain_why = match self.front_check_acquire(
                acquire.address,
                acquire.operation,
                acquire.value,
                true,
            ) {
                AcquireCheck::MetByQueued(release) => {
                    // The upstream reference `puller.cpp:358`: sync only up to the release position itself.
                    if let Some(split) = &mut self.shared.split {
                        split.writes.note_sync(release);
                    }
                    return true;
                }
                AcquireCheck::Met => return true,
                AcquireCheck::NotMet => {
                    if self.shared.semaphores.latched(owner) {
                        return true;
                    }
                    if acquire.last_drain.elapsed() < Duration::from_millis(1) {
                        return false;
                    }
                    // The word is not GPU-cached and nothing queued meets it yet: kick deferred
                    // work and pending fences asynchronously on GPURender/GPUBack without stalling
                    // the front thread or forcing `release_fences(true)`.
                    let now = Instant::now();
                    if let Some(pending) = &mut self.channel.puller.pending_acquire {
                        pending.last_drain = now;
                        pending.last_fences = now;
                    }
                    self.front_kick_async();
                    if self.shared.semaphores.latched(owner) {
                        return true;
                    }
                    if !acquire.reported && acquire.since.elapsed() > Duration::from_secs(2) {
                        let (current, met) = self.front_drain_and_check_semaphore(
                            acquire.address,
                            acquire.operation,
                            acquire.value,
                            Some(true),
                            "a semaphore drain (timeout_2s)",
                        );
                        if self.shared.semaphores.latched(owner) || met {
                            return true;
                        }
                        if let Some(pending) = &mut self.channel.puller.pending_acquire {
                            pending.reported = true;
                        }
                        let PendingAcquire { address, value, operation, .. } = acquire;
                        log::error(format_args!(
                            "Channel {owner} waits on semaphore {address:#x} (op {operation}, {value:#x}, now {current:#x}) for 2 s"
                        ));
                    }
                    return false;
                }
                AcquireCheck::Drain(why) => {
                    if self.shared.semaphores.latched(owner) {
                        return true;
                    }
                    // Respect the 1 ms safety valve for GPU-written / unsettled acquires so a
                    // suspended channel never drains 50x/ms during 20 us front polling.
                    if acquire.last_drain.elapsed() < Duration::from_millis(1) {
                        return false;
                    }
                    why
                }
            };
            let now = Instant::now();
            let kick = now - acquire.last_fences >= Duration::from_millis(1);
            if kick && let Some(pending) = &mut self.channel.puller.pending_acquire {
                pending.last_fences = now;
            }
            // The upstream reference `puller.cpp:414-422`: at Normal GPU accuracy, kick pending fences without
            // forcing a full GPU fence wait (`kick_pending_fences`, not `release_fences(true)`).
            let (current, met) = self.front_drain_and_check_semaphore(
                acquire.address,
                acquire.operation,
                acquire.value,
                kick.then_some(false),
                drain_why,
            );
            // Reset the 1 ms valve from the end of the drain (upstream `puller.cpp:447`).
            if let Some(pending) = &mut self.channel.puller.pending_acquire {
                pending.last_drain = Instant::now();
            }
            if self.shared.semaphores.latched(owner) || met {
                return true;
            }
            if !acquire.reported && acquire.since.elapsed() > Duration::from_secs(2) {
                if let Some(pending) = &mut self.channel.puller.pending_acquire {
                    pending.reported = true;
                }
                let PendingAcquire { address, value, operation, .. } = acquire;
                log::error(format_args!(
                    "Channel {owner} waits on semaphore {address:#x} (op {operation}, {value:#x}, now {current:#x}) for 2 s"
                ));
            }
            return false;
        }
        let is_met = self.is_acquired(&acquire);
        if self.shared.semaphores.latched(owner) || is_met {
            return true;
        }
        // With delayed fence operations (Balanced or Accurate fences, accurate GPU), a release
        // queued after the acquire released the fences waits in the caches for the next fence. With
        // every channel waiting none comes: release them again now and then while waiting.
        let now = Instant::now();
        if now - acquire.last_fences >= Duration::from_millis(1) {
            if let Some(pending) = &mut self.channel.puller.pending_acquire {
                pending.last_fences = now;
            }
            self.release_fences(true);
            if self.shared.semaphores.latched(owner) || self.is_acquired(&acquire) {
                return true;
            }
        }
        if !acquire.reported && acquire.since.elapsed() > Duration::from_secs(2) {
            if let Some(pending) = &mut self.channel.puller.pending_acquire {
                pending.reported = true;
            }
            let current = self.read_semaphore_word(acquire.address);
            let PendingAcquire { address, value, operation, .. } = acquire;
            log::error(format_args!(
                "Channel {owner} waits on semaphore {address:#x} (op {operation}, {value:#x}, now {current:#x}) for 2 s"
            ));
        }
        false
    }

    /// `Puller::ResumeAcquire`: clears the pending acquire once it is met; false while the channel has to keep waiting.
    pub(crate) fn resume_acquire(&mut self) -> bool {
        if !self.can_resume_acquire() {
            return false;
        }
        // Only a resume from a suspension counts: DmaPusher::Step calls this before every entry, and
        // counting those made the count odd ("suspended") at random, so submit-time snapshots were
        // thrown away for about half of all entries (CommandList::snapshot_suspensions).
        if self.channel.puller.pending_acquire.take().is_some() {
            self.channel.hold = None;
            self.channel.dma_pusher.suspensions.fetch_add(1, Ordering::Release);
            self.shared.semaphores.remove(self.channel.id);
        }
        true
    }

    /// `Puller::ProcessBindMethod`.
    fn process_bind_method(&mut self, subchannel: usize, argument: u32) {
        let mut engine = argument;
        if engine & !GF100_BIND_CLASS_MASK != 0 && engine & !GF100_BIND_VALID_MASK == 0 {
            engine &= GF100_BIND_CLASS_MASK;
        }
        // Switch 2 binds Ampere classes. Class 0 unbinds the subchannel, and the upstream reference leaves it as it is.
        if engine & 0xffff == 0 {
            return;
        }
        // For the Ampere classes only the lower half is compared.
        let engine = match engine & 0xffff {
            class @ (0xc797 | 0xc7c0 | 0xc7b5) => class,
            _ => engine,
        };
        match Subchannel::of(engine) {
            Some(bound) => self.channel.dma_pusher.subchannels[subchannel] = bound,
            None => self.shared.unknown(format!("the class {engine:#x}")),
        }
    }

    /// `Puller::ProcessFenceActionMethod`.
    fn process_fence_action_method(&mut self, fence_action: u32) {
        nx2_fast_draw::break_unsplit(Reason::Call);
        match fence_action & 1 {
            // `Acquire`. the upstream reference does not wait here.
            0 => {
                self.release_fences(true);
                nx2_fast_draw::note_sync();
            }
            // `Increment`.
            _ => self.signal_sync_point(fence_action >> 8),
        }
    }

    /// `Puller::ProcessSemaphoreTriggerMethod`.
    fn process_semaphore_trigger_method(&mut self, semaphore_trigger: u32) {
        let regs = &self.channel.engines.puller;
        let address = u64::from(regs[method::SEMAPHORE_ADDRESS_HIGH]) << 32
            | u64::from(regs[method::SEMAPHORE_ADDRESS_LOW]);
        let payload = regs[method::SEMAPHORE_SEQUENCE_PAYLOAD];
        let operation = semaphore_trigger & 0xf;
        if operation == WRITE_LONG {
            // RELEASE_SIZE (bit 24) set means a 4-byte release without the timestamp; writing 16
            // bytes there clobbers the words next to it (Switch 2 packs semaphores tightly).
            let properties = match semaphore_trigger & 1 << 24 != 0 {
                true => QueryPropertiesFlags::IsAFence,
                false => QueryPropertiesFlags::HasTimeout,
            };
            let mirror = self
                .shared
                .semaphores
                .semaphore_mirror(address)
                .filter(|&m| !self.shared.semaphores.is_direct_release_word(m));
            if properties.has(QueryPropertiesFlags::IsAFence) {
                nx2_fast_draw::break_unsplit(Reason::Call);
            }
            self.query(Class::Channel, address, QueryType::Payload, properties, payload, 0);
            if let Some(mirror) = mirror {
                let properties = properties | QueryPropertiesFlags::Nx2Mirror;
                self.query(Class::Channel, mirror, QueryType::Payload, properties, payload, 0);
            }
            return;
        }
        // Switch 2 waits on semaphores the CPU (or another channel) releases, e.g. once it has
        // written the commands this channel runs next: suspend the channel until the value is
        // met instead of reading ahead (approach from changes.patch).
        // The draws before it already ran: this ends their uniform keeps.
        self.shared.note_fast_draw_sync();
        if !matches!(operation, ACQUIRE_EQUAL | ACQUIRE_GEQUAL | ACQUIRE_MASK) {
            return self.shared.unknown(format!("Invalid semaphore operation {operation}"));
        }
        self.shared.counts.acquires += 1;
        if self.is_front() {
            let owner = self.channel.id;
            // For non-monotonic acquires (ACQUIRE_EQUAL / ACQUIRE_MASK), register the waiter
            // BEFORE checking guest memory so a concurrent release on the back thread (even if
            // immediately overwritten by a newer release) latches this channel.
            let mut registered = false;
            if operation != ACQUIRE_GEQUAL
                && let Some(device) = self.gpu_memory().gpu_to_cpu_address(address)
            {
                registered = true;
                let seen = self.front_semaphore_word(address);
                if !self.shared.semaphores.add_with_seen(
                    owner,
                    device,
                    payload,
                    operation,
                    Some(seen),
                ) {
                    log::error(format_args!(
                        "Channel {owner} waits on semaphore {address:#x} unlatched: {MAX_WAITERS} channels wait"
                    ));
                }
            }
            let check = self.front_check_acquire(address, operation, payload, false);
            match check {
                AcquireCheck::MetByQueued(release) => {
                    if registered {
                        self.shared.semaphores.remove(owner);
                    }
                    if let Some(split) = &mut self.shared.split {
                        split.writes.note_sync(release);
                    }
                    self.shared.note_fast_draw_sync();
                    return;
                }
                AcquireCheck::Met => {
                    if registered {
                        self.shared.semaphores.remove(owner);
                    }
                    self.shared.note_fast_draw_sync();
                    return;
                }
                AcquireCheck::NotMet | AcquireCheck::Drain(_) => {}
            }
            if !registered && let Some(device) = self.gpu_memory().gpu_to_cpu_address(address) {
                let seen = self.front_semaphore_word(address);
                if !self.shared.semaphores.add_with_seen(
                    owner,
                    device,
                    payload,
                    operation,
                    Some(seen),
                ) {
                    log::error(format_args!(
                        "Channel {owner} waits on semaphore {address:#x} unlatched: {MAX_WAITERS} channels wait"
                    ));
                }
            }
            if let AcquireCheck::Drain(why) = check {
                let (_, met) = self.front_drain_and_check_semaphore(
                    address,
                    operation,
                    payload,
                    Some(false),
                    why,
                );
                if self.shared.semaphores.latched(owner) || met {
                    self.shared.note_fast_draw_sync();
                    return self.shared.semaphores.remove(owner);
                }
            } else {
                if self.shared.semaphores.latched(owner) {
                    self.shared.note_fast_draw_sync();
                    return self.shared.semaphores.remove(owner);
                }
                // Re-check after registering the waiter (closes the window between the first
                // check and `semaphores.add` for monotonic acquires as well).
                match self.front_check_acquire(address, operation, payload, false) {
                    AcquireCheck::MetByQueued(release) => {
                        if let Some(split) = &mut self.shared.split {
                            split.writes.note_sync(release);
                        }
                        self.shared.note_fast_draw_sync();
                        return self.shared.semaphores.remove(owner);
                    }
                    AcquireCheck::Met => {
                        self.shared.note_fast_draw_sync();
                        return self.shared.semaphores.remove(owner);
                    }
                    AcquireCheck::NotMet | AcquireCheck::Drain(_) => {}
                }
            }
            let now = Instant::now();
            let acquire = PendingAcquire {
                address,
                value: payload,
                operation,
                since: now,
                last_fences: now,
                last_drain: now,
                reported: false,
            };
            self.shared.counts.holds += 1;
            self.channel.puller.pending_acquire = Some(acquire);
            self.channel.hold = Some(Hold::Memory { at: address, how: operation, payload });
            self.channel.dma_pusher.suspensions.fetch_add(1, Ordering::Release);
            return;
        }
        let now = Instant::now();
        let acquire = PendingAcquire {
            address,
            value: payload,
            operation,
            since: now,
            last_fences: now,
            last_drain: now,
            reported: false,
        };
        if self.is_acquired(&acquire) {
            // Found met: the CPU may have rewritten what the next draws read before it released.
            self.shared.note_fast_draw_sync();
            return;
        }
        // Registered before the fences run, so a release among them that meets the value counts
        // even if a later one overwrites it.
        let owner = self.channel.id;
        if let Some(device) = self.gpu_memory().gpu_to_cpu_address(address)
            && !self.shared.semaphores.add(owner, device, payload, operation)
        {
            log::error(format_args!(
                "Channel {owner} waits on semaphore {address:#x} unlatched: {MAX_WAITERS} channels wait"
            ));
        }
        self.release_fences(true);
        if self.shared.semaphores.latched(owner) || self.is_acquired(&acquire) {
            return self.shared.semaphores.remove(owner);
        }
        self.shared.counts.holds += 1;
        self.channel.puller.pending_acquire = Some(acquire);
        self.channel.hold = Some(Hold::Memory { at: address, how: operation, payload });
        self.channel.dma_pusher.suspensions.fetch_add(1, Ordering::Release);
    }

    /// `Puller::ProcessSemaphoreExecute`: Ampere `SEM_EXECUTE` (method 0x1B): operation in bits 2:0 on the semaphore at
    /// `SEM_ADDR_HI:SEM_ADDR_LO` (methods 0x18/0x17) with payload `SEM_PAYLOAD_LO` (0x19).
    ///
    /// As in the upstream reference a release writes one word whatever the other bits say, and an acquire that is not met goes on.
    fn process_semaphore_execute(&mut self, argument: u32) {
        let regs = &self.channel.engines.puller;
        let address = u64::from(regs[method::SEMAPHORE_ADDR_HI] & 0x1ff_ffff) << 32
            | u64::from(regs[method::SEMAPHORE_ADDR_LO] & !3);
        let payload = regs[method::SEMAPHORE_PAYLOAD_LO];
        let operation = argument & 7;
        if operation == 1 {
            nx2_fast_draw::break_unsplit(Reason::Call);
            let properties = QueryPropertiesFlags::IsAFence;
            return self.query(Class::Channel, address, QueryType::Payload, properties, payload, 0);
        }
        self.shared.counts.acquires += 1;
        let is_ready = move |word: u32| match operation {
            0 => word == payload,
            2 => word >= payload,
            3 => word.wrapping_sub(payload).cast_signed() >= 0,
            4 => word & payload != 0,
            5 => word & payload == 0,
            _ => true,
        };
        if self.is_front() {
            // The upstream reference `puller.cpp:761-795`: SEM_EXECUTE acquire drains the split, reads the word
            // on the back, and releases fences if not met yet.
            self.shared.break_fast_draw();
            self.shared.note_fast_draw_sync();
            let after = self.shared.split.as_deref().map_or(0, |s| s.ring.position());
            if let Some(split) = self.shared.split.as_deref_mut() {
                split.writes.note_sync(after);
            }
            let word = self
                .on_back("a SEM_EXECUTE acquire", after, move |ctx| {
                    let w = ctx.read_semaphore_word(address);
                    if is_ready(w) {
                        return w;
                    }
                    ctx.release_fences(true);
                    ctx.read_semaphore_word(address)
                })
                .unwrap_or_else(|| self.front_semaphore_word(address));
            if !is_ready(word) {
                log::error(format_args!(
                    "SEM_EXECUTE op {operation} at {address:#x}: {word:#x} vs {payload:#x} not met, continuing"
                ));
            }
            return;
        }
        nx2_fast_draw::break_(Reason::Fence, 0);
        if is_ready(self.read_semaphore_word(address)) {
            return;
        }
        self.release_fences(true);
        let word = self.read_semaphore_word(address);
        if !is_ready(word) {
            log::error(format_args!(
                "SEM_EXECUTE op {operation} at {address:#x}: {word:#x} vs {payload:#x} not met, continuing"
            ));
        }
    }

    /// `Puller::CallPullerMethod`.
    pub(crate) fn call_puller_method(&mut self, method: usize, argument: u32, subchannel: usize) {
        self.channel.engines.puller[method] = argument;
        if self.is_front() && self.front_puller(method, argument) {
            return;
        }
        match method {
            method::BIND_OBJECT => self.process_bind_method(subchannel, argument),
            method::NOP
            | method::SEMAPHORE_ADDRESS_HIGH
            | method::SEMAPHORE_ADDRESS_LOW
            | method::SEMAPHORE_SEQUENCE_PAYLOAD
            | method::SYNCPOINT_PAYLOAD
            | method::WRCACHE_FLUSH
            | method::MEM_OP_A
            | method::MEM_OP_C
            | method::MEM_OP_D
            | method::SEMAPHORE_ADDR_LO..=method::SEMAPHORE_ACQUIRE => {}
            method::REF_CNT => {
                nx2_fast_draw::break_unsplit(Reason::Call);
                self.shared.renderer.signal_reference();
            }
            method::SYNCPOINT_OPERATION => self.process_fence_action_method(argument),
            method::WAIT_FOR_IDLE => {
                nx2_fast_draw::break_unsplit(Reason::Call);
                self.wait_for_idle();
            }
            method::SEMAPHORE_OPERATION => self.process_semaphore_trigger_method(argument),
            method::MEM_OP_B => {
                nx2_fast_draw::break_unsplit(Reason::Call);
                self.shared.renderer.invalidate_gpu_cache();
            }
            method::SEMAPHORE_RELEASE => self.process_semaphore_execute(argument),
            method::NON_STALL_INTERRUPT => self
                .shared
                .missing("Special puller engine method NonStallInterrupt not implemented"),
            method::YIELD => {
                self.shared.missing("Special puller engine method Yield not implemented");
            }
            other => {
                let name = Class::Channel.names().get(other as u16).unwrap_or("without a name");
                self.shared.unknown(format!("the channel's method {other:#x} {name}"));
            }
        }
    }
}
