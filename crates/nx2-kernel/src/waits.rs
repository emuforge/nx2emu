//! The system calls that wait and that end a wait: locks, condition variables, addresses and objects.
//!
//! What each does is the reference (`k_condition_variable.cpp`, `k_address_arbiter.cpp`, `k_synchronization_object.cpp`).
//! All of it is done under the kernel's lock, so nothing comes between a look at a value and the wait for it.

use std::sync::atomic::Ordering;

use nx2_mem::Atomic;
use nx2_types::VAddr;

use crate::handles::Target;
use crate::machine::Machine;
use crate::results::*;
use crate::svc::ReturnValues;
use crate::threads::{List, On, State, ThreadId, Waitable};

/// In a lock's word: others wait for it. The other bits are the owner's handle.
const HAS_WAITERS: u32 = 1 << 30;
/// How many objects a thread can wait for.
const MOST_OBJECTS: u32 = 64;

/// The thread that calls: its core, itself, and the time.
#[derive(Clone, Copy)]
pub struct Caller {
    pub core: usize,
    pub id: ThreadId,
    pub now: u64,
}

/// What came of a call that can wait: nothing yet when the thread waits.
type Waited = Result<Option<ReturnValues>>;

/// When a wait of so many nanoseconds ends. A negative time never does.
fn until(now: u64, time: i64) -> Option<u64> {
    let ticks = u64::try_from(time).ok()?.div_ceil(32);
    Some(now.saturating_add(ticks + 2))
}

impl Machine {
    /// Changes a value in the program's memory as one step. `new` gives nothing to leave it. Gives the old one.
    fn change<T: Atomic>(&self, at: VAddr, new: impl Fn(T) -> Option<T>) -> Result<T> {
        let space = &self.process.memory.space;
        let mut old = space.read(at).map_err(|_| INVALID_CURRENT_MEMORY)?;
        while let Some(value) = new(old) {
            let found =
                space.compare_exchange(at, old, value).map_err(|_| INVALID_CURRENT_MEMORY)?;
            if found == old {
                break;
            }
            old = found;
        }
        Ok(old)
    }

    /// The thread of a handle that is not one of the special ones.
    fn owner(&self, handle: u32) -> Option<ThreadId> {
        match self.process.handles.get(handle) {
            Some(Target::Thread(id)) => Some(id),
            _ => None,
        }
    }

    /// `ArbitrateLock`: waits for a lock that the thread of `handle` has.
    pub fn arbitrate_lock(
        &mut self,
        caller: Caller,
        handle: u32,
        address: VAddr,
        tag: u32,
    ) -> Waited {
        check(address.is_aligned(4), INVALID_ADDRESS)?;
        let word = self.process.memory.space.read::<u32>(address);
        // The owner can have let go of it meanwhile.
        if word.map_err(|_| INVALID_CURRENT_MEMORY)? != handle | HAS_WAITERS {
            return Ok(Some(ReturnValues::one(0)));
        }
        let owner = self.owner(handle).ok_or(INVALID_HANDLE)?;
        let on = On::Lock { owner, address: address.0, tag };
        self.threads.wait(caller.core, caller.now, on, None);
        Ok(None)
    }

    /// `ArbitrateUnlock`: gives the caller's lock to the next thread.
    pub fn arbitrate_unlock(&mut self, id: ThreadId, address: VAddr) -> Result<()> {
        check(address.is_aligned(4), INVALID_ADDRESS)?;
        let next = self.threads.pass_lock(id, address.0);
        let result = self.write_lock(address, next);
        if let Some((next, ..)) = next {
            self.threads.finish(next, &[result.err().map_or(0, |error| error.0.into())]);
        }
        result
    }

    /// Writes a lock's new owner, or that it is free.
    fn write_lock(&self, address: VAddr, next: Option<(ThreadId, u32, bool)>) -> Result<()> {
        let word = next.map_or(0, |(_, tag, more)| tag | if more { HAS_WAITERS } else { 0 });
        self.process.memory.space.write(address, word).map_err(|_| INVALID_CURRENT_MEMORY)
    }

    /// `WaitProcessWideKeyAtomic`: lets go of a lock and waits for a condition variable.
    pub fn wait_for_key(
        &mut self,
        caller: Caller,
        (address, key, tag): (VAddr, VAddr, u32),
        time: i64,
    ) -> Waited {
        check(address.is_aligned(4), INVALID_ADDRESS)?;
        let key = VAddr(key.0 & !3);
        let next = self.threads.pass_lock(caller.id, address.0);
        if let Some((next, ..)) = next {
            self.threads.finish(next, &[0]);
        }
        // The program looks here whether anybody waits. When it cannot be written, the wait goes on without it.
        let _ = self.process.memory.space.write(key, 1u32);
        self.write_lock(address, next)?;
        check(time != 0, TIMED_OUT)?;
        let on = On::Key { key: key.0, address: address.0, tag };
        self.threads.wait(caller.core, caller.now, on, until(caller.now, time));
        Ok(None)
    }

    /// `SignalProcessWideKey`: lets up to `count` threads go on once they have their locks. 0 or less is all.
    pub fn signal_key(&mut self, key: VAddr, count: i32) {
        let key = VAddr(key.0 & !3);
        if !self.threads.has_listed(List::Key, key.0) {
            let _ = self.process.memory.space.write(key, 0u32);
            return;
        }
        let waiters = self.threads.listed(List::Key, key.0);
        let count = usize::try_from(count).ok().filter(|&count| count > 0).unwrap_or(usize::MAX);
        for &id in waiters.iter().take(count) {
            let Some(On::Key { address, tag, .. }) = self.threads.get(id).on else { continue };
            let taken = self.change::<u32>(VAddr(address), |old| {
                Some(if old == 0 { tag } else { old | HAS_WAITERS })
            });
            match taken {
                Err(error) => self.threads.finish(id, &[error.0.into()]),
                Ok(0) => self.threads.finish(id, &[0]),
                Ok(old) => match self.owner(old & !HAS_WAITERS) {
                    Some(owner) => self.threads.wait_for_lock(id, owner, address, tag),
                    None => self.threads.finish(id, &[INVALID_STATE.0.into()]),
                },
            }
        }
        if waiters.len() <= count {
            let _ = self.process.memory.space.write(key, 0u32);
        }
    }

    /// `WaitForAddress`: waits when the value at an address is as asked.
    pub fn wait_for_address(
        &mut self,
        caller: Caller,
        (address, kind, value): (VAddr, u32, u64),
        time: i64,
    ) -> Waited {
        check(kind <= 3, INVALID_ENUM_VALUE)?;
        check(address.is_aligned(if kind == 3 { 8 } else { 4 }), INVALID_ADDRESS)?;
        // Publish our pending wait before reading guest memory so a concurrent lock-free
        // SignalToAddress(kind=0) sees a non-zero bucket and takes the kernel lock.
        self.threads.fast.addr_bucket(address.0).fetch_add(1, Ordering::SeqCst);
        let result = (|| {
            let word = value as i32;
            let waits = match kind {
                0 => self.change::<u32>(address, |_| None)?.cast_signed() < word,
                1 => {
                    let less = |old: u32| old.cast_signed() < word;
                    let one_less = |old: u32| less(old).then(|| old.wrapping_sub(1));
                    less(self.change(address, one_less)?)
                }
                2 => self.change::<u32>(address, |_| None)?.cast_signed() == word,
                // Switch 2.
                _ => self.change::<u64>(address, |_| None)? == value,
            };
            check(waits, INVALID_STATE)?;
            check(time != 0, TIMED_OUT)?;
            let on = On::Address(address.0);
            self.threads.wait(caller.core, caller.now, on, until(caller.now, time));
            Ok(None)
        })();
        self.threads.fast.addr_bucket(address.0).fetch_sub(1, Ordering::Release);
        result
    }

    /// `SignalToAddress`: changes the value there when asked, and lets up to `count` threads go on. 0 or less is all.
    pub fn signal_address(
        &mut self,
        address: VAddr,
        kind: u32,
        value: i32,
        count: i32,
    ) -> Result<()> {
        check(kind <= 2, INVALID_ENUM_VALUE)?;
        check(address.is_aligned(4), INVALID_ADDRESS)?;
        if !self.threads.has_listed(List::Address, address.0) {
            if kind != 0 {
                let new = value.wrapping_add(1);
                let same = |old: u32| old.cast_signed() == value;
                let found = self.change(address, |old| {
                    (same(old) && new != value).then_some(new.cast_unsigned())
                })?;
                check(same(found), INVALID_STATE)?;
            }
            return Ok(());
        }
        let waiters = self.threads.listed(List::Address, address.0);
        let limit = usize::try_from(count).ok().filter(|&count| count > 0);
        let new = match (kind, limit) {
            (0, _) => None,
            (1, _) => Some(value.wrapping_add(1)),
            _ if waiters.is_empty() => Some(value.wrapping_add(1)),
            (_, None) => Some(value.wrapping_sub(2)),
            // One less when all of them go on, and the same when some stay.
            (_, Some(limit)) if waiters.len() <= limit => Some(value.wrapping_sub(1)),
            _ => Some(value),
        };
        if let Some(new) = new {
            let same = |old: u32| old.cast_signed() == value;
            let found = self.change(address, |old| {
                (same(old) && new != value).then_some(new.cast_unsigned())
            })?;
            check(same(found), INVALID_STATE)?;
        }
        for &id in waiters.iter().take(limit.unwrap_or(usize::MAX)) {
            self.threads.finish(id, &[0]);
        }
        Ok(())
    }

    /// What a handle is for `WaitSynchronization`.
    fn waitable(&self, handle: u32) -> Result<Waitable> {
        match self.process.handles.get(handle) {
            Some(Target::Event { event, writable: false }) => Ok(Waitable::Event(event)),
            Some(Target::Thread(id)) => Ok(Waitable::Thread(id)),
            Some(Target::Process) => Ok(Waitable::Process),
            _ => Err(INVALID_HANDLE),
        }
    }

    fn is_ready(&self, object: Waitable) -> bool {
        match object {
            Waitable::Event(event) => self.events.is_signalled(event),
            Waitable::Thread(id) => {
                self.threads.all.get(id).is_none_or(|thread| thread.state == State::Exited)
            }
            Waitable::Process => self.process.signalled,
        }
    }

    /// `WaitSynchronization`: waits for the first of some objects, and gives its place.
    pub fn wait_for_objects(
        &mut self,
        caller: Caller,
        handles: VAddr,
        count: u32,
        time: i64,
    ) -> Waited {
        check(count <= MOST_OBJECTS, OUT_OF_RANGE)?;
        let objects: Result<Vec<_>> = (0..u64::from(count))
            .map(|n| self.process.memory.space.read::<u32>(handles.add(n * 4)))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|_| INVALID_POINTER)?
            .into_iter()
            .map(|handle| self.waitable(handle))
            .collect();
        let objects = objects?;
        if let Some(place) = objects.iter().position(|&object| self.is_ready(object)) {
            return Ok(Some(ReturnValues::two(0, place as u64)));
        }
        check(time != 0, TIMED_OUT)?;
        let cancelled = std::mem::take(&mut self.threads.get_mut(caller.id).cancelled);
        check(!cancelled, CANCELLED)?;
        self.threads.wait(caller.core, caller.now, On::Objects(objects), until(caller.now, time));
        Ok(None)
    }

    /// Lets those go on that wait for an object.
    pub fn object_is_ready(&mut self, object: Waitable) {
        for (id, place) in self.threads.waiting_for(object) {
            match place {
                Some(place) => self.threads.finish(id, &[0, place as u64]),
                None => self.threads.finish(id, &[]),
            }
        }
    }

    /// `CancelSynchronization`: ends a thread's wait for objects, or its next one.
    pub fn cancel_wait(&mut self, handle: u32, current: ThreadId) -> Result<()> {
        let id = self.process.thread(handle, current)?;
        if matches!(self.threads.get(id).on, Some(On::Objects(_))) {
            self.threads.finish(id, &[CANCELLED.0.into(), crate::threads::NO_INDEX]);
        } else {
            self.threads.get_mut(id).cancelled = true;
        }
        Ok(())
    }
}
