//! Guest memory on the card: one set of buffers, by physical address.
//!
//! A buffer holds a stretch of main memory. Two never overlap: when a range touches several, they become one. For each
//! page a buffer knows whether it has the guest's bytes. `on_card` has the bytes that only the card has, and an upload
//! leaves those alone.
//!
//! What the card wrote gets to guest memory when somebody reads it there. The guest's threads mostly read the same pages in
//! each picture. For those the card makes a copy with each fence, so that the threads wait for what they need only.
//!
//! The order in [`Buffers::sync`] matters: a page is watched first and copied then, so that a write of the guest during
//! the copy is seen the next time.

use std::ops::Range;

use ash::vk;
use nx2_mem::PhysicalMemory;
use nx2_types::{PAGE_SIZE, PAddr, QuickMap};

use crate::gpu::Error;
use crate::memory::Purpose;
use crate::ranges::{Paged, Ranges};
use crate::record::{Buffer, Garbage, Kept, Recorder, Write, Writes};
use crate::sent::Sent;

/// Buffers start and end at multiples of this, so that neighbours do not make many small ones.
const STEP: u64 = 64 << 10;

struct Entry {
    /// The address of its first byte.
    start: u64,
    buffer: Buffer,
    /// Whether a page has the guest's bytes, but for those in `on_card`.
    current: Vec<bool>,
    /// The number of the last commands ([`Recorder::number`]) that use a page.
    used: Vec<u64>,
}

impl Entry {
    fn end(&self) -> u64 {
        self.start + self.buffer.size
    }
}

/// Buffers that do not overlap. Each has all of the steps of [`STEP`] bytes that it touches, but for the end of memory.
struct Entries {
    list: Vec<Entry>,
    /// For each step one more than its buffer's place in the list, or 0.
    steps: Vec<u32>,
}

impl Entries {
    fn new(size: u64) -> Self {
        Self { list: Vec::new(), steps: vec![0; size.div_ceil(STEP) as usize] }
    }

    /// The place of the first buffer that has a part of `range`.
    fn first(&self, range: &Range<u64>) -> Option<usize> {
        let steps = range.start / STEP..range.end.div_ceil(STEP).min(self.steps.len() as u64);
        let mut steps = self.steps.get(steps.start as usize..steps.end as usize)?.iter();
        steps.find(|&&step| step != 0).map(|&step| step as usize - 1)
    }

    /// The starts of all that have a part of `range`.
    fn touching(&self, range: &Range<u64>) -> Vec<u64> {
        let mut found = Vec::new();
        let mut at = range.start;
        while let Some(entry) = self.first(&(at..range.end)).map(|place| &self.list[place]) {
            found.push(entry.start);
            at = entry.end();
        }
        found
    }

    /// Lets the steps of a buffer say `value`.
    fn point(&mut self, place: usize, value: u32) {
        let entry = &self.list[place];
        let steps = entry.start / STEP..entry.end().div_ceil(STEP);
        self.steps[steps.start as usize..steps.end as usize].fill(value);
    }

    fn insert(&mut self, entry: Entry) {
        self.list.push(entry);
        self.point(self.list.len() - 1, self.list.len() as u32);
    }

    fn remove(&mut self, place: usize) -> Entry {
        self.point(place, 0);
        let entry = self.list.swap_remove(place);
        if place < self.list.len() {
            self.point(place, place as u32 + 1);
        }
        entry
    }

    /// The buffer that has the byte at an address, where one was found before.
    fn at(&mut self, address: u64) -> &mut Entry {
        let place = self.first(&(address..address + 1)).expect("it was found before");
        &mut self.list[place]
    }
}

/// All buffers.
pub struct Buffers {
    guest: PhysicalMemory,
    entries: Entries,
    /// Bytes that are newer on the card than in guest memory.
    on_card: Paged,
    /// Which pages the tracker watches. A page is only watched anew after its writes were taken, as watching forgets them.
    watched: Vec<bool>,
    /// What was written since the last [`Buffers::changes`], by whomever, for those who keep something made from memory.
    changes: Vec<Range<u64>>,
    /// What images have that memory does not, in order and apart. Whoever reads it gets [`Error::Drawn`].
    drawn: Vec<Range<u64>>,
    /// The same, also while [`Buffers::swap_drawn`] lets it not count. The guest's threads cannot come to these pages without
    /// asking for them.
    shut: Vec<Range<u64>>,
    /// For each page a number that grows when somebody writes there.
    stamps: Vec<u64>,
    clock: u64,
    /// What [`Buffers::words`] read, with the page's stamp.
    words: QuickMap<u64, (u64, [u32; 8])>,
    /// Pages that the guest's threads read after the card wrote them. They most likely do so again.
    hot: Vec<bool>,
    /// What the card wrote to such pages since the last [`Buffers::send_back`].
    to_send: Vec<Range<u64>>,
    /// Copies of that, each with the submission that makes it.
    sent: Sent<(Buffer, u64)>,
    /// How often [`Buffers::read_back`] found all that it needed in them, and how often it did not.
    pub found: [u64; 2],
    /// How often buffers became one. What was given out before is out of date then.
    pub merges: u64,
}

/// How far from a page that somebody reads the rest is brought back with it.
const NEAR: u64 = 128 << 10;

fn pages(range: &Range<u64>) -> Range<u64> {
    range.start & !(PAGE_SIZE - 1)..range.end.next_multiple_of(PAGE_SIZE)
}

/// The bytes of a write that are in `range`.
fn common(write: &Write, range: &Range<u64>) -> Range<u64> {
    let start = write.at.0.max(range.start);
    start..(write.at.0 + write.data.len() as u64).min(range.end).max(start)
}

/// Whether one of these, which are in order and apart, has bytes of `range`.
fn meets(all: &[Range<u64>], range: &Range<u64>) -> bool {
    let first = all.partition_point(|other| other.end <= range.start);
    all.get(first).is_some_and(|other| other.start < range.end)
}

/// The bytes of `all` that `gone` does not have. Both are in order and apart.
fn without(all: &[Range<u64>], gone: &[Range<u64>]) -> Vec<Range<u64>> {
    let mut left = Vec::new();
    let mut gone = gone.iter().peekable();
    for range in all {
        let mut at = range.start;
        while at < range.end {
            match gone.peek() {
                Some(other) if other.end <= at => _ = gone.next(),
                Some(other) if other.start < range.end => {
                    if at < other.start {
                        left.push(at..other.start);
                    }
                    at = other.end;
                }
                _ => {
                    left.push(at..range.end);
                    break;
                }
            }
        }
    }
    left
}

fn addresses(range: &Range<u64>) -> Range<PAddr> {
    PAddr(range.start)..PAddr(range.end)
}

impl Buffers {
    pub fn new(guest: PhysicalMemory) -> Self {
        let watched = vec![false; guest.size().div_ceil(PAGE_SIZE) as usize];
        let (entries, on_card) = (Entries::new(guest.size()), Paged::new(guest.size()));
        let stamps = vec![0; watched.len()];
        let hot = vec![false; watched.len()];
        Self {
            guest,
            entries,
            on_card,
            watched,
            changes: Vec::new(),
            drawn: Vec::new(),
            shut: Vec::new(),
            stamps,
            clock: 0,
            words: QuickMap::default(),
            hot,
            to_send: Vec::new(),
            sent: Sent::default(),
            found: [0; 2],
            merges: 0,
        }
    }

    /// What was written since the last call, as far as [`Buffers::look`] was asked about it.
    pub fn changes(&mut self) -> Vec<Range<u64>> {
        std::mem::take(&mut self.changes)
    }

    /// Whether memory has everything of the range that was drawn.
    fn is_back(&self, range: &Range<u64>) -> Result<(), Error> {
        if self.is_drawn(range) { Err(Error::Drawn(range.start, range.end)) } else { Ok(()) }
    }

    /// Whether images have something of the range that memory does not.
    pub fn is_drawn(&self, range: &Range<u64>) -> bool {
        meets(&self.drawn, range)
    }

    /// Lets nothing count as drawn, or what did before. An image is written back this way when another one has something newer
    /// in the same blocks: it writes only its pixels, and leaves the bytes between them as they are.
    pub fn swap_drawn(&mut self, drawn: &mut Vec<Range<u64>>) {
        std::mem::swap(&mut self.drawn, drawn);
    }

    /// What images have that memory does not, from now on.
    pub fn set_drawn(&mut self, mut all: Vec<Range<u64>>) {
        all.sort_unstable_by_key(|range| range.start);
        self.drawn.clear();
        for range in all {
            match self.drawn.last_mut() {
                Some(last) if range.start <= last.end => last.end = last.end.max(range.end),
                _ => self.drawn.push(range),
            }
        }
        let old = std::mem::replace(&mut self.shut, self.drawn.clone());
        for range in without(&self.shut, &old) {
            self.guest.tracker().mark_gpu_written(addresses(&range));
        }
        for range in without(&old, &self.shut) {
            self.unmark(&range);
        }
    }

    /// A number that is another one after each write to a page of the range, as far as [`Buffers::look`] knows of it.
    pub fn stamp(&self, range: &Range<u64>) -> u64 {
        let pages = range.start / PAGE_SIZE..range.end.div_ceil(PAGE_SIZE);
        let stamps = &self.stamps[pages.start as usize..pages.end as usize];
        stamps.iter().copied().max().unwrap_or(0)
    }

    /// Notes that bytes changed.
    fn change(&mut self, range: Range<u64>) {
        self.clock += 1;
        let pages = range.start / PAGE_SIZE..range.end.div_ceil(PAGE_SIZE);
        self.stamps[pages.start as usize..pages.end as usize].fill(self.clock);
        match self.changes.last_mut() {
            Some(last) if last.start <= range.start && range.start <= last.end => {
                last.end = last.end.max(range.end);
            }
            _ => self.changes.push(range),
        }
    }

    /// Watches pages for the guest's writes. What is copied after this is what [`Buffers::look`] speaks of.
    pub fn watch(&mut self, range: &Range<u64>) {
        let mut new: Option<Range<u64>> = None;
        for page in pages(range).step_by(PAGE_SIZE as usize) {
            let watched = &mut self.watched[(page / PAGE_SIZE) as usize];
            if std::mem::replace(watched, true) {
                continue;
            }
            match &mut new {
                Some(run) if run.end == page => run.end += PAGE_SIZE,
                _ => {
                    if let Some(run) = new.replace(page..page + PAGE_SIZE) {
                        self.guest.tracker().watch(addresses(&run));
                    }
                }
            }
        }
        if let Some(run) = new {
            self.guest.tracker().watch(addresses(&run));
        }
    }

    /// Copies guest memory, with the payloads that are still to be written there.
    fn copy_out(guest: &PhysicalMemory, writes: &Writes, part: &Range<u64>, out: &mut [u8]) {
        // The lock keeps writes from being done between the copy and the look at the list.
        let writes = writes.lock();
        guest.copy_out(PAddr(part.start), out);
        for write in &*writes {
            let both = common(write, part);
            let from = |base: u64| {
                both.start.wrapping_sub(base) as usize..both.end.wrapping_sub(base) as usize
            };
            if !both.is_empty() {
                out[from(part.start)].copy_from_slice(&write.data[from(write.at.0)]);
            }
        }
    }

    /// The bytes from `at` on as the next commands would see them, without waiting. Whether some of them are reports that the
    /// card has not made yet, or `None` when nobody knows the bytes before the card is done.
    pub fn latest(&self, recorder: &Recorder, at: PAddr, out: &mut [u8]) -> Option<bool> {
        let range = at.0..at.0 + out.len() as u64;
        if self.is_drawn(&range) || self.on_card.any(range.clone()) {
            return None;
        }
        let is_pending = {
            let writes = recorder.writes.lock();
            let mut pending = writes.iter().filter(|write| !common(write, &range).is_empty());
            let first = pending.next();
            if first.into_iter().chain(pending).any(Write::has_time) {
                return None;
            }
            first.is_some()
        };
        Self::copy_out(&self.guest, &recorder.writes, &range, out);
        Some(is_pending)
    }

    /// Where [`Buffers::latest`] would not find the bytes in guest memory.
    pub fn newer(&self, recorder: &Recorder) -> Vec<Range<u64>> {
        let mut all = self.on_card.set().clone();
        self.drawn.iter().for_each(|range| all.add(range.clone()));
        for write in &*recorder.writes.lock() {
            all.add(write.at.0..write.at.0 + write.data.len() as u64);
        }
        all.all().collect()
    }

    /// What guest memory has now, whatever the card may have, for telling about a step.
    pub fn peek(&self, at: PAddr, out: &mut [u8]) {
        self.guest.copy_out(at, out);
    }

    /// The bytes from `at` on, for the processor's side of the renderer. It waits for the card where only that has them.
    #[track_caller]
    pub fn read(
        &mut self,
        recorder: &mut Recorder,
        at: PAddr,
        out: &mut [u8],
    ) -> Result<(), Error> {
        let range = at.0..at.0 + out.len() as u64;
        self.bring(recorder, &range)?;
        self.watch(&range);
        Self::copy_out(&self.guest, &recorder.writes, &range, out);
        Ok(())
    }

    /// The same for bytes that nobody keeps: later writes of the guest to them are not noted.
    pub fn read_once(
        &mut self,
        recorder: &mut Recorder,
        at: PAddr,
        out: &mut [u8],
    ) -> Result<(), Error> {
        let range = at.0..at.0 + out.len() as u64;
        self.bring(recorder, &range)?;
        Self::copy_out(&self.guest, &recorder.writes, &range, out);
        Ok(())
    }

    /// Guest memory has everything of the range but the payloads that are still to be written.
    fn bring(&mut self, recorder: &mut Recorder, range: &Range<u64>) -> Result<(), Error> {
        self.is_back(range)?;
        self.look();
        if self.on_card.any(range.clone()) {
            self.download(recorder, range.clone())?;
            self.unmark(range);
        }
        Ok(())
    }

    /// The 32 bytes at an address, as [`Buffers::read`] gives them. They are kept until somebody writes to their page.
    pub fn words(&mut self, recorder: &mut Recorder, at: PAddr) -> Result<[u32; 8], Error> {
        /// More than these are not kept.
        const MOST: usize = 1 << 16;
        self.look();
        let range = at.0..at.0 + 32;
        self.is_back(&range)?;
        if let Some(&(stamp, words)) = self.words.get(&at.0)
            && stamp == self.stamp(&range)
        {
            return Ok(words);
        }
        let mut bytes = [0; 32];
        self.read(recorder, at, &mut bytes)?;
        let mut words = [0; 8];
        for (word, bytes) in words.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *word = u32::from_le_bytes(*bytes);
        }
        if self.words.len() >= MOST {
            self.words.clear();
        }
        self.words.insert(at.0, (self.stamp(&range), words));
        Ok(words)
    }

    /// Whether the 32 bytes at an address are still those that [`Buffers::words`] gave, by the page's stamp first. A new stamp
    /// of a page with the same words is noted.
    pub fn is_still(
        &mut self,
        recorder: &mut Recorder,
        (at, stamp, words): &mut (PAddr, u64, [u32; 8]),
    ) -> Result<bool, Error> {
        let range = at.0..at.0 + 32;
        self.is_back(&range)?;
        let now = self.stamp(&range);
        if now == *stamp {
            return Ok(true);
        }
        let is_same = self.words(recorder, *at)? == *words;
        if is_same {
            *stamp = now;
        }
        Ok(is_same)
    }

    /// A copy of `bound` bytes from `at` on, with zeros behind them up to `size`, from [`Recorder::keep`]. Later writes do not
    /// change it. It comes with whether it has a time that the card did not write yet, and is only for the commands that are
    /// recorded now. `None` when only the card has some of the bytes.
    pub fn copy(
        &mut self,
        recorder: &mut Recorder,
        at: PAddr,
        bound: u64,
        size: u64,
    ) -> Result<Option<(Kept, bool)>, Error> {
        let range = at.0..at.0 + bound.min(size);
        self.is_back(&range)?;
        self.look();
        if self.on_card.any(range.clone()) {
            return Ok(None);
        }
        self.watch(&range);
        let (guest, writes) = (&self.guest, recorder.writes.clone());
        let is_open =
            writes.lock().iter().any(|it| it.has_time() && !common(it, &range).is_empty());
        let found = recorder.keep(size, |out| {
            let (bytes, rest) = out.split_at_mut((range.end - range.start) as usize);
            Self::copy_out(guest, &writes, &range, bytes);
            rest.fill(0);
        })?;
        Ok(Some((found, is_open)))
    }

    /// Whether `size` bytes from `at` on are main memory. The other methods rely on it.
    pub fn has(&self, at: PAddr, size: u64) -> bool {
        self.guest.contains(at, size)
    }

    /// The buffer that has all of `range`, and where the range is in it. Its content is not looked at.
    fn find(
        &mut self,
        recorder: &mut Recorder,
        range: &Range<u64>,
    ) -> Result<(vk::Buffer, u64), Error> {
        let first = self.entries.first(&(range.start..range.start + 1));
        if let Some(entry) = first.map(|place| &self.entries.list[place])
            && entry.end() >= range.end
        {
            return Ok((entry.buffer.handle, range.start - entry.start));
        }
        let mut start = range.start & !(STEP - 1);
        let mut end = range.end.next_multiple_of(STEP).min(self.guest.size());
        // The wider range can touch more of them.
        let touching = self.entries.touching(&(start..end));
        for &other in &touching {
            start = start.min(other);
            end = end.max(self.entries.at(other).end());
        }
        if end - start > recorder.gpu.max_buffer {
            return Err(Error::NoMemoryType("a buffer that is this large"));
        }
        let usage = vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::INDIRECT_BUFFER;
        let buffer = recorder.buffer(end - start, usage, Purpose::Card)?;
        let mut current = vec![false; ((end - start) / PAGE_SIZE) as usize];
        let mut used = vec![0; current.len()];
        if !touching.is_empty() {
            self.merges += 1;
            recorder.full_barrier()?;
            let commands = recorder.commands()?;
            for other in touching {
                let place = self.entries.first(&(other..other + 1)).expect("it was found above");
                let old = self.entries.remove(place);
                let copy =
                    [vk::BufferCopy::default().dst_offset(other - start).size(old.buffer.size)];
                // SAFETY: both are alive until the commands are done, and the old one is inside of the new one.
                unsafe {
                    recorder.gpu.device.cmd_copy_buffer(
                        commands,
                        old.buffer.handle,
                        buffer.handle,
                        &copy,
                    );
                }
                let first = ((other - start) / PAGE_SIZE) as usize;
                current[first..first + old.current.len()].copy_from_slice(&old.current);
                // The copy above writes them.
                used[first..first + old.current.len()].fill(recorder.number());
                recorder.retire(Garbage::Buffer(old.buffer));
            }
            recorder.full_barrier()?;
        }
        let handle = buffer.handle;
        self.entries.insert(Entry { start, buffer, current, used });
        Ok((handle, range.start - start))
    }

    /// Marks pages of one buffer.
    fn set_current(&mut self, range: &Range<u64>, value: bool) {
        let mut at = range.start;
        while let Some(place) = self.entries.first(&(at..range.end)) {
            let entry = &mut self.entries.list[place];
            let from = at.max(entry.start) - entry.start;
            let to = range.end.min(entry.end()) - entry.start;
            entry.current[(from / PAGE_SIZE) as usize..to.div_ceil(PAGE_SIZE) as usize].fill(value);
            at = entry.end();
        }
    }

    /// Notes which pages the guest wrote since the last look.
    pub fn look(&mut self) {
        let mut written = Vec::new();
        self.guest.tracker().take_all_written(|page| written.push(page.0));
        written.sort_unstable();
        let mut written = written.into_iter().peekable();
        while let Some(start) = written.next() {
            let mut end = start + PAGE_SIZE;
            while written.next_if_eq(&end).is_some() {
                end += PAGE_SIZE;
            }
            self.watched[(start / PAGE_SIZE) as usize..(end / PAGE_SIZE) as usize].fill(false);
            self.change(start..end);
            self.set_current(&(start..end), false);
        }
    }

    /// The buffer with `size` bytes from `at` on, with what the guest and the card wrote there so far, for the commands
    /// that are recorded next.
    pub fn sync(
        &mut self,
        recorder: &mut Recorder,
        at: PAddr,
        size: u64,
    ) -> Result<(vk::Buffer, u64), Error> {
        let range = at.0..at.0 + size;
        // An upload takes whole pages. What an image has of their other bytes is old there until it is written back, which
        // changes the page again.
        self.is_back(&range)?;
        let found = self.find(recorder, &range)?;
        let whole = pages(&range);
        self.look();
        let start = range.start - found.1;
        let first = ((whole.start - start) / PAGE_SIZE) as usize;
        let these = first..first + ((whole.end - whole.start) / PAGE_SIZE) as usize;
        let number = recorder.number();
        let entry = self.entries.at(start);
        // Whether the commands that are recorded now use a page that is out of date.
        let mut is_used = false;
        let mut is_current = true;
        for (current, used) in entry.current[these.clone()].iter().zip(&mut entry.used[these]) {
            is_used |= !current && *used == number;
            is_current &= current;
            *used = number;
        }
        if is_current {
            return Ok(found);
        }
        let current = &self.entries.at(start).current;
        let mut old: Vec<Range<u64>> = Vec::new();
        for page in whole.step_by(PAGE_SIZE as usize) {
            if !current[((page - start) / PAGE_SIZE) as usize] {
                match old.last_mut() {
                    Some(last) if last.end == page => last.end += PAGE_SIZE,
                    _ => old.push(page..page + PAGE_SIZE),
                }
            }
        }
        let writes = recorder.writes.clone();
        let mut copies: Vec<(vk::Buffer, vk::BufferCopy)> = Vec::new();
        for run in &old {
            self.watch(run);
            for part in self.on_card.missing(run.clone()) {
                let guest = &self.guest;
                // Payloads that are not in guest memory yet are older than what the commands do next.
                let (from, offset) = recorder.upload(part.end - part.start, |out| {
                    Self::copy_out(guest, &writes, &part, out);
                })?;
                let copy = vk::BufferCopy {
                    src_offset: offset,
                    dst_offset: part.start - start,
                    size: part.end - part.start,
                };
                copies.push((from, copy));
            }
        }
        // Commands that did not use these pages yet can have them from the start, and need no barrier for it.
        let commands = if copies.is_empty() {
            None
        } else if is_used {
            recorder.full_barrier()?;
            Some(recorder.commands()?)
        } else {
            Some(recorder.early()?)
        };
        for (from, copy) in copies {
            let Some(commands) = commands else { break };
            // SAFETY: both buffers live until the commands are done, and both ranges are inside of them.
            unsafe { recorder.gpu.device.cmd_copy_buffer(commands, from, found.0, &[copy]) };
        }
        if is_used {
            recorder.full_barrier()?;
        }
        for run in &old {
            self.set_current(run, true);
        }
        Ok(found)
    }

    /// The buffer for commands that write all `size` bytes from `at` on. Call [`Buffers::written`] once they are recorded.
    pub fn sync_for_write(
        &mut self,
        recorder: &mut Recorder,
        at: PAddr,
        size: u64,
    ) -> Result<(vk::Buffer, u64), Error> {
        let range = at.0..at.0 + size;
        let whole = pages(&range);
        // Only the pages at the ends keep some of the guest's bytes.
        let inner = range.start.next_multiple_of(PAGE_SIZE)..range.end & !(PAGE_SIZE - 1);
        let found = self.find(recorder, &range)?;
        if inner.start < inner.end {
            self.look();
            self.watch(&inner);
            self.set_current(&inner, true);
            let start = range.start - found.1;
            let of = (inner.start - start) / PAGE_SIZE..(inner.end - start) / PAGE_SIZE;
            let entry = self.entries.at(start);
            entry.used[of.start as usize..of.end as usize].fill(recorder.number());
            for end in [whole.start..inner.start, inner.end..whole.end] {
                if !end.is_empty() {
                    self.sync(recorder, PAddr(end.start), end.end - end.start)?;
                }
            }
        } else {
            self.sync(recorder, PAddr(whole.start), whole.end - whole.start)?;
        }
        Ok(found)
    }

    /// Whether the card has something of the range that guest memory does not.
    pub fn is_on_card(&self, range: &Range<u64>) -> bool {
        self.on_card.any(range.clone())
    }

    /// The commands recorded so far wrote these bytes, and guest memory does not have them.
    pub fn written(&mut self, at: PAddr, size: u64) {
        let range = at.0..at.0 + size;
        self.sent.cut(&range);
        let whole = pages(&range);
        if self.hot[(whole.start / PAGE_SIZE) as usize..(whole.end / PAGE_SIZE) as usize]
            .contains(&true)
        {
            self.to_send.push(range.clone());
        }
        self.on_card.add(range.clone());
        self.change(range.clone());
        self.guest.tracker().mark_gpu_written(addresses(&range));
    }

    /// Takes the mark from the pages where guest memory has everything.
    fn unmark(&self, range: &Range<u64>) {
        for page in pages(range).step_by(PAGE_SIZE as usize) {
            let page = page..page + PAGE_SIZE;
            if !self.on_card.any(page.clone()) && !meets(&self.shut, &page) {
                self.guest.tracker().clear_gpu_written(addresses(&page));
            }
        }
    }

    /// Writes `data` to guest memory, in order with the commands.
    pub fn write(&mut self, recorder: &mut Recorder, at: PAddr, data: &[u8]) -> Result<(), Error> {
        if data.is_empty() {
            return Ok(());
        }
        let range = at.0..at.0 + data.len() as u64;
        // The card's copy gets it with its next upload.
        self.set_current(&range, false);
        self.change(range.clone());
        // A payload that is still to come would undo it, so then it waits in the same line.
        let waits = recorder.writes.lock().iter().any(|write| !common(write, &range).is_empty());
        if waits {
            recorder.write_after(at, data.to_vec(), None)?;
        } else {
            self.guest.copy_in(at, data);
        }
        self.on_card.remove(range.clone());
        self.unmark(&range);
        Ok(())
    }

    /// Writes `data` to the card's copy, where there is one. A page that is out of date gets it with its next upload.
    fn write_copy(&mut self, recorder: &mut Recorder, at: PAddr, data: &[u8]) -> Result<(), Error> {
        let range = at.0..at.0 + data.len() as u64;
        let touching = self.entries.touching(&range);
        if touching.is_empty() {
            return Ok(());
        }
        let (from, offset) = recorder.upload(data.len() as u64, |out| out.copy_from_slice(data))?;
        recorder.full_barrier()?;
        let commands = recorder.commands()?;
        let number = recorder.number();
        for start in touching {
            let entry = self.entries.at(start);
            let part = range.start.max(start)..range.end.min(entry.end());
            let of = pages(&(part.start - start..part.end - start));
            entry.used[(of.start / PAGE_SIZE) as usize..(of.end / PAGE_SIZE) as usize].fill(number);
            let copy = [vk::BufferCopy {
                src_offset: offset + part.start - range.start,
                dst_offset: part.start - start,
                size: part.end - part.start,
            }];
            // SAFETY: both buffers live until the commands are done, and both ranges are inside of them.
            unsafe {
                recorder.gpu.device.cmd_copy_buffer(commands, from, entry.buffer.handle, &copy);
            }
        }
        recorder.full_barrier()
    }

    /// Writes `data` to guest memory once all work so far is done. The commands after it see it at once, but for the time,
    /// which goes to the 8 bytes from `time` on.
    pub fn write_later(
        &mut self,
        recorder: &mut Recorder,
        at: PAddr,
        data: Vec<u8>,
        time: Option<usize>,
    ) -> Result<(), Error> {
        self.write_copy(recorder, at, &data)?;
        let range = at.0..at.0 + data.len() as u64;
        self.change(range.clone());
        self.on_card.remove(range.clone());
        self.unmark(&range);
        recorder.write_after(at, data, time)
    }

    /// Copies of these parts, which the card has, to one buffer, each with the address of its first byte, and their size.
    fn copies_of(&self, parts: &[Range<u64>]) -> (Vec<(vk::Buffer, vk::BufferCopy, u64)>, u64) {
        let mut copies = Vec::new();
        let mut size = 0;
        for part in parts {
            let mut at = part.start;
            while let Some(entry) =
                self.entries.first(&(at..part.end)).map(|place| &self.entries.list[place])
            {
                let start = entry.start;
                let part = at.max(start)..part.end.min(entry.end());
                at = entry.end();
                let length = part.end - part.start;
                let copy = vk::BufferCopy {
                    src_offset: part.start - start,
                    dst_offset: size,
                    size: length,
                };
                copies.push((entry.buffer.handle, copy, part.start));
                size += length;
            }
        }
        (copies, size)
    }

    /// Has the card copy what it wrote to pages that the guest reads, for when that comes. Call it where the guest gets to
    /// know that the work so far is done.
    pub fn send_back(&mut self, recorder: &mut Recorder) -> Result<(), Error> {
        /// More bytes than these are not copied at once, and more copies are not kept.
        const MOST: u64 = 16 << 20;
        const COPIES: usize = 64;
        for (buffer, _) in self.sent.done.drain(..) {
            recorder.retire(Garbage::Buffer(buffer));
        }
        let mut all = Ranges::default();
        for range in std::mem::take(&mut self.to_send) {
            for page in pages(&range).step_by(PAGE_SIZE as usize) {
                if self.hot[(page / PAGE_SIZE) as usize] {
                    all.add(page.max(range.start)..(page + PAGE_SIZE).min(range.end));
                }
            }
        }
        let parts: Vec<_> = all.all().flat_map(|range| self.on_card.within(range)).collect();
        let (copies, size) = self.copies_of(&parts);
        if size == 0 || size > MOST {
            return Ok(());
        }
        let buffer =
            recorder.buffer(size, vk::BufferUsageFlags::TRANSFER_DST, Purpose::ReadBack)?;
        recorder.full_barrier()?;
        let commands = recorder.commands()?;
        for (from, copy, _) in &copies {
            // SAFETY: the buffers live until the commands are done, and the ranges are inside of them.
            unsafe {
                recorder.gpu.device.cmd_copy_buffer(commands, *from, buffer.handle, &[*copy]);
            }
        }
        recorder.barrier(
            (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE),
            (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ),
        )?;
        let number = recorder.number();
        for part in &parts {
            self.set_used(part, number);
        }
        let of = copies.iter().map(|(_, copy, at)| *at..at + copy.size);
        self.sent.add((buffer, number), of);
        while self.sent.len() > COPIES {
            self.sent.drop_oldest();
        }
        Ok(())
    }

    /// Commands that are recorded now use the pages of a range.
    fn set_used(&mut self, range: &Range<u64>, number: u64) {
        for start in self.entries.touching(range) {
            let entry = self.entries.at(start);
            let from = range.start.max(start) - start;
            let to = range.end.min(entry.end()) - start;
            entry.used[(from / PAGE_SIZE) as usize..to.div_ceil(PAGE_SIZE) as usize].fill(number);
        }
    }

    /// Puts what [`Buffers::send_back`] copied of a range in guest memory. It waits for that copy only.
    #[track_caller]
    fn take(&mut self, recorder: &mut Recorder, range: &Range<u64>) -> Result<(), Error> {
        for (part, number, offset) in self.sent.within(range) {
            for new in self.on_card.within(part.clone()) {
                let Some((buffer, count)) = self.sent.copy(number) else { continue };
                recorder.wait_for(*count)?;
                let from = offset + new.start - part.start;
                let bytes = buffer.part.bytes(from..from + new.end - new.start);
                self.guest.copy_in(PAddr(new.start), bytes);
                self.on_card.remove(new);
            }
            self.sent.cut(&part);
        }
        Ok(())
    }

    /// Brings a page that the guest is about to read to guest memory, with what is near.
    #[track_caller]
    pub fn read_back(&mut self, recorder: &mut Recorder, page: &Range<u64>) -> Result<(), Error> {
        let near = page.start.saturating_sub(NEAR)..(page.end + NEAR).min(self.guest.size());
        for part in self.on_card.within(near.clone()) {
            let pages = part.start / PAGE_SIZE..part.end.div_ceil(PAGE_SIZE);
            self.hot[pages.start as usize..pages.end as usize].fill(true);
        }
        let was = self.on_card.any(page.clone());
        self.take(recorder, &near)?;
        let is_found = !self.on_card.any(page.clone());
        if was {
            self.found[usize::from(!is_found)] += 1;
        }
        if !is_found {
            self.download_all(recorder, std::slice::from_ref(&near))?;
        }
        self.unmark(&near);
        Ok(())
    }

    /// Brings what only the card has of `range` to guest memory, and waits for it. The marks stay as they are.
    #[track_caller]
    pub fn download(&mut self, recorder: &mut Recorder, range: Range<u64>) -> Result<(), Error> {
        self.download_all(recorder, &[range])
    }

    /// The same for several ranges, with one wait.
    #[track_caller]
    pub fn download_all(
        &mut self,
        recorder: &mut Recorder,
        ranges: &[Range<u64>],
    ) -> Result<(), Error> {
        for range in ranges {
            self.take(recorder, range)?;
        }
        let mut parts: Vec<_> =
            ranges.iter().flat_map(|range| self.on_card.within(range.clone())).collect();
        parts.sort_unstable_by_key(|part| part.start);
        parts.dedup();
        if parts.is_empty() {
            return Ok(());
        }
        let (copies, size) = self.copies_of(&parts);
        recorder.full_barrier()?;
        let bytes = recorder.read_back(size, |device, commands, to| {
            for (from, copy, _) in &copies {
                // SAFETY: the buffers live until the commands are done, and the ranges are inside of them.
                unsafe { device.cmd_copy_buffer(commands, *from, to, &[*copy]) };
            }
        })?;
        for (_, copy, at) in copies {
            let from = copy.dst_offset as usize;
            self.guest.copy_in(PAddr(at), &bytes[from..from + copy.size as usize]);
        }
        parts.into_iter().for_each(|part| self.on_card.remove(part));
        Ok(())
    }

    /// Brings back what only the card has of `range`, and with the same wait what it wrote near it, as that is mostly read next:
    /// the numbers for one draw after another, or one page after another.
    #[track_caller]
    pub fn download_near(
        &mut self,
        recorder: &mut Recorder,
        range: &Range<u64>,
    ) -> Result<(), Error> {
        if !self.on_card.any(range.clone()) {
            return Ok(());
        }
        let near = range.start.saturating_sub(NEAR)..(range.end + NEAR).min(self.guest.size());
        self.download_all(recorder, std::slice::from_ref(&near))?;
        self.unmark(&near);
        Ok(())
    }

    /// Guest memory of the range has everything, payloads included, when it returns.
    #[track_caller]
    pub fn flush(&mut self, recorder: &mut Recorder, at: PAddr, size: u64) -> Result<(), Error> {
        let range = at.0..at.0 + size;
        let waits = recorder.writes.lock().iter().any(|write| !common(write, &range).is_empty());
        if waits {
            recorder.finish()?;
        }
        if self.on_card.any(range.clone()) {
            self.download_near(recorder, &range)?;
        }
        Ok(())
    }

    /// Guest memory of the range is newer than the card's copy.
    pub fn invalidate(&mut self, at: PAddr, size: u64) {
        let range = at.0..at.0 + size;
        self.on_card.remove(range.clone());
        self.unmark(&range);
        self.set_current(&range, false);
        self.change(range);
    }

    /// Everything, to be destroyed.
    pub fn close(&mut self) -> Vec<Garbage> {
        while self.sent.len() != 0 {
            self.sent.drop_oldest();
        }
        let sent = std::mem::take(&mut self.sent.done).into_iter().map(|(buffer, _)| buffer);
        self.entries.steps.fill(0);
        let entries = std::mem::take(&mut self.entries.list).into_iter().map(|entry| entry.buffer);
        entries.chain(sent).map(Garbage::Buffer).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_left_of_ranges_is_right_for_each_byte() {
        let mut random = 1u32;
        let mut next = |limit: u64| {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            u64::from(random >> 8) % limit
        };
        for step in 0..5000 {
            let mut some = || {
                let mut at = 0;
                let mut all = Vec::new();
                for _ in 0..next(6) {
                    let start = at + 1 + next(12);
                    at = start + 1 + next(12);
                    all.push(start..at);
                }
                all
            };
            let (all, gone) = (some(), some());
            let left = without(&all, &gone);
            let has = |all: &[Range<u64>], at: u64| all.iter().any(|range| range.contains(&at));
            for at in 0..200 {
                let wanted = has(&all, at) && !has(&gone, at);
                assert_eq!(has(&left, at), wanted, "step {step}, byte {at}: {all:?} {gone:?}");
                assert_eq!(meets(&all, &(at..at + 1)), has(&all, at), "step {step}, byte {at}");
            }
        }
    }
}
