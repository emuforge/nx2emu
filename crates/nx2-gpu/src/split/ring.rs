//! The queue between the two halves of the graphics thread (`GpuSplit` in `video_core/gpu_split.h` and `.cpp` of Lichii): what
//! the front reads from command lists, for the back to do in this order.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Different from the C++: entries go over in batches, and no side spins. A side without work sleeps until the other wakes it.
// Besides the entries in their order there are urgent calls, which the back takes between two batches.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use crate::classes::Class;

/// `PublishEvery`: entries that go over together while the back has something to do.
const TOGETHER: usize = 256;
/// `PublishAfterWait`: the same for a back that waits for work.
const AFTER_WAIT: usize = 8;
/// Batches there are. The front waits when the back has them all.
const BATCHES: usize = 64;

/// Something the back does with its state `T`.
pub(crate) type Call<T> = Box<dyn FnOnce(&mut T) + Send>;

/// What the back does.
pub(crate) enum Entry<T> {
    /// The entries behind it are for this channel.
    Channel(i32),
    /// A method of a class.
    Method {
        class: Class,
        method: u16,
        argument: u32,
        is_last_call: bool,
    },
    /// Words for one method. They are the next `count` of [`Batch::words`].
    Multi {
        class: Class,
        method: u16,
        count: u32,
        pending: u32,
    },
    /// `FinishFrontMacro`: a macro of the 3D class that sent draws has ended.
    EndOfMacro,
    Call(Call<T>),
}

pub(crate) struct Batch<T> {
    pub entries: Vec<Entry<T>>,
    pub words: Vec<u32>,
    /// The position behind its last entry.
    end: u64,
}

impl<T> Default for Batch<T> {
    fn default() -> Self {
        Self { entries: Vec::with_capacity(TOGETHER), words: Vec::new(), end: 0 }
    }
}

/// What both sides see.
struct Common<T> {
    /// Calls with the position that each comes behind, at the earliest.
    urgent: Mutex<Vec<(u64, Call<T>)>>,
    has_urgent: AtomicBool,
    /// The position up to which the back did everything.
    consumed: AtomicU64,
    /// The back has nothing to do.
    is_idle: AtomicBool,
    /// The front sleeps until there is something to do.
    front_sleeps: AtomicBool,
    /// The back's thread has ended.
    is_gone: AtomicBool,
    /// The position that the front sleeps for, or `u64::MAX`.
    target: AtomicU64,
    lock: Mutex<()>,
    reached: Condvar,
}

impl<T> Default for Common<T> {
    fn default() -> Self {
        Self {
            urgent: Mutex::default(),
            has_urgent: AtomicBool::new(false),
            consumed: AtomicU64::new(0),
            is_idle: AtomicBool::new(false),
            front_sleeps: AtomicBool::new(false),
            is_gone: AtomicBool::new(false),
            target: AtomicU64::new(u64::MAX),
            lock: Mutex::new(()),
            reached: Condvar::new(),
        }
    }
}

impl<T> Common<T> {
    fn wake(&self) {
        drop(self.lock.lock().unwrap_or_else(PoisonError::into_inner));
        self.reached.notify_all();
    }
}

/// The front's end. Positions count entries.
pub(crate) struct Front<T> {
    batch: Batch<T>,
    /// Behind the last entry sent, handed over or not.
    position: u64,
    channel: Option<i32>,
    batches: Sender<Batch<T>>,
    free: Receiver<Batch<T>>,
    common: Arc<Common<T>>,
}

/// The back's end.
pub(crate) struct Back<T> {
    batches: Receiver<Batch<T>>,
    free: Sender<Batch<T>>,
    common: Arc<Common<T>>,
}

/// Both ends of a new queue.
pub(crate) fn ring<T>() -> (Front<T>, Back<T>) {
    let ((batches, work), (free, returned)) = (channel(), channel());
    for _ in 1..BATCHES {
        // The other end is in this function.
        let _ = free.send(Batch::default());
    }
    let common = Arc::<Common<T>>::default();
    let front = Front {
        batch: Batch::default(),
        position: 0,
        channel: None,
        batches,
        free: returned,
        common: common.clone(),
    };
    (front, Back { batches: work, free, common })
}

impl<T> Front<T> {
    /// `Position`: once the back [ran](Self::ran) this, it did all that was sent so far.
    pub const fn position(&self) -> u64 {
        self.position
    }

    pub fn set_sleeping(&self, is_asleep: bool) {
        self.common.front_sleeps.store(is_asleep, Ordering::Relaxed);
    }

    /// How far the back is.
    pub fn last_run(&self) -> u64 {
        self.common.consumed.load(Ordering::Acquire)
    }

    /// `Ran`: whether the back did everything before a position.
    pub fn ran(&self, position: u64) -> bool {
        self.last_run() >= position
    }

    /// `FinishFrontMacro`.
    pub fn end_of_macro(&mut self) {
        self.push(Entry::EndOfMacro);
    }

    fn push(&mut self, entry: Entry<T>) {
        self.batch.entries.push(entry);
        self.position += 1;
        let count = self.batch.entries.len();
        if count >= TOGETHER || count >= AFTER_WAIT && self.common.is_idle.load(Ordering::Relaxed) {
            self.publish();
        }
    }

    /// What is sent after this is for a channel.
    pub fn select(&mut self, channel: i32) {
        if self.channel != Some(channel) {
            self.channel = Some(channel);
            self.push(Entry::Channel(channel));
        }
    }

    /// `Method`.
    pub fn method(&mut self, class: Class, method: usize, argument: u32, is_last_call: bool) {
        self.push(Entry::Method { class, method: method as u16, argument, is_last_call });
    }

    /// `MultiMethod`.
    pub fn multi_method(&mut self, class: Class, method: usize, words: &[u32], pending: usize) {
        self.batch.words.extend_from_slice(words);
        let (count, pending) = (words.len() as u32, pending as u32);
        self.push(Entry::Multi { class, method: method as u16, count, pending });
    }

    /// `Defer`: the back calls `f` after everything that was sent before.
    pub fn defer(&mut self, f: impl FnOnce(&mut T) + Send + 'static) {
        self.push(Entry::Call(Box::new(f)));
    }

    /// `Publish`: hands over what was sent.
    pub fn publish(&mut self) {
        if !self.batch.entries.is_empty() {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        self.batch.end = self.position;
        // Without the back there is no batch to wait for either.
        let next = self.free.recv().unwrap_or_default();
        let _ = self.batches.send(std::mem::replace(&mut self.batch, next));
    }

    /// `WaitUntil`: sleeps until the back did everything before a position. Whether something was left to do.
    pub fn wait_until(&mut self, position: u64) -> bool {
        let position = position.min(self.position);
        if self.ran(position) {
            return false;
        }
        self.publish();
        let common = &self.common;
        // Brief user-space spin before parking avoids kernel futex sleep/wake latency (~15-30 us)
        // when the back is just microseconds behind.
        let spin_deadline = std::time::Instant::now() + Duration::from_micros(30);
        loop {
            for _ in 0..16 {
                if common.consumed.load(Ordering::Acquire) >= position
                    || common.is_gone.load(Ordering::Acquire)
                {
                    return true;
                }
                std::hint::spin_loop();
            }
            if std::time::Instant::now() >= spin_deadline {
                break;
            }
        }
        let mut guard = common.lock.lock().unwrap_or_else(PoisonError::into_inner);
        common.target.store(position, Ordering::SeqCst);
        while common.consumed.load(Ordering::SeqCst) < position
            && !common.is_gone.load(Ordering::SeqCst)
        {
            guard = common.reached.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
        common.target.store(u64::MAX, Ordering::SeqCst);
        true
    }

    /// `Run`: the back calls `f`, and its answer is waited for. `None` when the back has ended.
    pub fn run<R: Send + 'static>(
        &mut self,
        f: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Option<R> {
        let (send, answer) = channel();
        self.defer(move |state| _ = send.send(f(state)));
        self.publish();
        answer.recv().ok()
    }

    /// The back calls `f` between two batches, as soon as it did everything before a position.
    pub fn urge(&mut self, after: u64, f: impl FnOnce(&mut T) + Send + 'static) {
        let after = after.min(self.position);
        let mut urgent = self.common.urgent.lock().unwrap_or_else(PoisonError::into_inner);
        if self.common.is_gone.load(Ordering::SeqCst) {
            return;
        }
        urgent.push((after, Box::new(f)));
        drop(urgent);
        self.common.has_urgent.store(true, Ordering::SeqCst);
        // Also without entries: a back that sleeps looks at the calls then.
        self.hand_over();
    }

    /// [`Self::urge`], and its answer is waited for. `None` when the back has ended.
    pub fn ask<R: Send + 'static>(
        &mut self,
        after: u64,
        f: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Option<R> {
        let (send, answer) = channel();
        self.urge(after, move |state| _ = send.send(f(state)));
        answer.recv().ok()
    }
}

/// What [`Back::next`] found.
pub(crate) enum Next<T> {
    Batch(Batch<T>),
    /// None came in the time.
    Nothing,
    /// The front has ended.
    End,
}

impl<T> Back<T> {
    pub fn front_sleeps(&self) -> bool {
        self.common.front_sleeps.load(Ordering::Relaxed)
    }

    /// Returns a queued batch immediately without sleeping, or `None` if the channel is empty.
    pub fn try_next(&mut self) -> Option<Next<T>> {
        match self.batches.try_recv() {
            Ok(batch) => Some(Next::Batch(batch)),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(Next::End),
        }
    }

    /// The next batch. `wait` is how long this sleeps for one, or `None` for as long as it takes.
    pub fn next(&mut self, wait: Option<Duration>) -> Next<T> {
        if let Ok(batch) = self.batches.try_recv() {
            return Next::Batch(batch);
        }
        self.common.is_idle.store(true, Ordering::Relaxed);
        // Spin briefly before parking in the kernel: when the front is actively producing batches,
        // a 30 us spin avoids hundreds of thousands of futex sleep/wake syscalls per minute.
        let spin_budget = match wait {
            Some(limit) => limit.min(Duration::from_micros(30)),
            None => Duration::from_micros(30),
        };
        let spin_start = std::time::Instant::now();
        let spin_deadline = spin_start + spin_budget;
        loop {
            for _ in 0..16 {
                match self.batches.try_recv() {
                    Ok(batch) => {
                        self.common.is_idle.store(false, Ordering::Relaxed);
                        return Next::Batch(batch);
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        self.common.is_idle.store(false, Ordering::Relaxed);
                        return Next::End;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => std::hint::spin_loop(),
                }
            }
            if std::time::Instant::now() >= spin_deadline {
                break;
            }
        }
        let batch = match wait {
            Some(time) => match time.checked_sub(spin_start.elapsed()) {
                Some(remaining) if !remaining.is_zero() => self.batches.recv_timeout(remaining),
                _ => Err(RecvTimeoutError::Timeout),
            },
            None => self.batches.recv().map_err(|_| RecvTimeoutError::Disconnected),
        };
        self.common.is_idle.store(false, Ordering::Relaxed);
        match batch {
            Ok(batch) => Next::Batch(batch),
            Err(RecvTimeoutError::Timeout) => Next::Nothing,
            Err(RecvTimeoutError::Disconnected) => Next::End,
        }
    }

    /// The urgent calls whose position is reached.
    pub fn urgent(&mut self) -> Vec<Call<T>> {
        if !self.common.has_urgent.load(Ordering::SeqCst) {
            return Vec::new();
        }
        let consumed = self.common.consumed.load(Ordering::Relaxed);
        let mut urgent = self.common.urgent.lock().unwrap_or_else(PoisonError::into_inner);
        let ready = urgent.extract_if(.., |(after, _)| *after <= consumed);
        let ready = ready.map(|(_, call)| call).collect();
        self.common.has_urgent.store(!urgent.is_empty(), Ordering::SeqCst);
        ready
    }

    /// Gives a batch back whose entries are all done.
    pub fn done(&mut self, mut batch: Batch<T>) {
        self.common.consumed.store(batch.end, Ordering::SeqCst);
        if self.common.target.load(Ordering::SeqCst) <= batch.end {
            self.common.wake();
        }
        batch.entries.clear();
        batch.words.clear();
        let _ = self.free.send(batch);
    }
}

impl<T> Drop for Back<T> {
    fn drop(&mut self) {
        // Whoever waits for the answer of a call hears that it goes.
        let mut urgent = self.common.urgent.lock().unwrap_or_else(PoisonError::into_inner);
        self.common.is_gone.store(true, Ordering::SeqCst);
        let calls = std::mem::take(&mut *urgent);
        drop(urgent);
        drop(calls);
        self.common.wake();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A back that notes what it is given.
    fn start() -> (Front<Vec<u32>>, std::thread::JoinHandle<Vec<u32>>) {
        let (front, mut back) = ring::<Vec<u32>>();
        let thread = std::thread::spawn(move || {
            let mut seen = Vec::new();
            loop {
                let mut batch = match back.next(None) {
                    Next::Batch(batch) => batch,
                    Next::Nothing => continue,
                    Next::End => break,
                };
                let mut at = 0;
                for entry in batch.entries.drain(..) {
                    match entry {
                        Entry::Channel(id) => seen.push(id.cast_unsigned()),
                        Entry::Method { argument, .. } => seen.push(argument),
                        Entry::Multi { count, .. } => {
                            seen.extend(&batch.words[at..at + count as usize]);
                            at += count as usize;
                        }
                        Entry::EndOfMacro => {}
                        Entry::Call(f) => f(&mut seen),
                    }
                }
                back.done(batch);
                back.urgent().into_iter().for_each(|f| f(&mut seen));
            }
            seen
        });
        (front, thread)
    }

    #[test]
    fn the_back_does_all_of_it_in_order_and_the_front_can_wait_for_any_of_it() {
        let (mut front, thread) = start();
        front.select(7);
        front.select(7);
        let mut expected = vec![7];
        for n in 0..100_000 {
            match n % 3 {
                0 => front.method(Class::Threed, 1, n, true),
                1 => front.multi_method(Class::Threed, 1, &[n, n + 1], 2),
                _ => front.defer(move |seen| seen.push(n)),
            }
            expected.extend(if n % 3 == 1 { vec![n, n + 1] } else { vec![n] });
            if n % 9_973 == 0 {
                let position = front.position();
                front.wait_until(position);
                assert!(front.ran(position));
                assert_eq!(front.run(|seen| seen.len()), Some(expected.len()));
            }
        }
        front.publish();
        drop(front);
        assert_eq!(thread.join().unwrap(), expected);
    }

    #[test]
    fn an_urgent_call_comes_behind_its_position_and_not_behind_all_of_it() {
        let (mut front, thread) = start();
        let (go, wait) = channel();
        front.method(Class::Threed, 1, 1, true);
        let after = front.position();
        front.publish();
        front.defer(move |_| wait.recv().unwrap());
        // The back sleeps at the end of the first batch or in the second.
        let (send, heard) = channel();
        front.urge(after, move |seen| send.send(seen.clone()).unwrap());
        go.send(()).unwrap();
        assert_eq!(heard.recv().unwrap()[0], 1);
        let last = front.position() + 1;
        front.method(Class::Threed, 1, 2, true);
        assert_eq!(front.ask(last, |seen| seen.clone()).unwrap(), [1, 2]);
        drop(front);
        assert_eq!(thread.join().unwrap(), [1, 2]);
    }

    #[test]
    fn a_front_without_a_back_waits_for_nothing() {
        let (mut front, back) = ring::<()>();
        drop(back);
        (0..100_000).for_each(|n| front.method(Class::Threed, 1, n, true));
        front.wait_until(front.position());
        assert_eq!(front.run(|()| 1), None);
        assert_eq!(front.ask(0, |()| 1), None);
    }
}
