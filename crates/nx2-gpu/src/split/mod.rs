//! The graphics thread in two halves (`GpuSplit` (upstream reference)). The front reads the command lists, runs macros and waits for
//! semaphores, on the thread that has the channels. The back has the engines as they are for a draw and the renderer, on a
//! thread of its own.
//!
//! Each half has a [`Gpu`] with all channels. The front's engines have the registers as the back's will be when it comes to the
//! same place in the lists, and its renderer is [`Elsewhere`]. What only a renderer can do is sent to the back.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Left out: the third thread (`NX2EMU_RENDER_THREAD`), macros that the back runs (`FrontRunOnBack`), and the values that the
// front knows of releases of compute launches: the back says them with [`crate::nx2::Semaphores::promise`].

mod back;
mod elsewhere;
mod front;
mod launches;
mod list_words;
mod ring;
pub(crate) mod tagged_run;
mod writes;

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

pub(crate) use back::{BackState, ListSlot};
use back::{LIST_PAGE, ListPages};
pub(crate) use elsewhere::Elsewhere;
pub(crate) use front::{AcquireCheck, ChannelFront, FrontList, front_threed_flags_table};

use crate::gpu::{Context, Counts, Gpu};
use crate::memory_manager::{DAddr, GPUVAddr, MemoryManager};
use crate::native_qmd::Descriptor;
use crate::nx2::Semaphores;
use crate::port::Syncpoints;
use crate::queued::Queue;
use crate::renderer::View;
use crate::space::Memory;
use launches::{Eye, Launches, SignalResult, Signalled};
use ring::Front;
pub(crate) use writes::Landing;
use writes::{SemaphoreWrite, Writes};

/// What the back counted, and what it did not understand or does not do yet, with how often.
#[derive(Default)]
pub(crate) struct Notes {
    pub counts: Counts,
    pub unknown: BTreeMap<String, u64>,
    pub missing: BTreeMap<String, u64>,
    /// The back's.
    pub waits: Waits,
}

/// How often a thread slept, and how long, by what it waited for.
#[derive(Clone, Default)]
pub(crate) struct Waits(BTreeMap<&'static str, (u64, Duration)>);

impl Waits {
    pub fn add(&mut self, what: &'static str, time: Duration) {
        let (count, sum) = self.0.entry(what).or_default();
        *count += 1;
        *sum += time;
    }
}

impl fmt::Display for Waits {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|(what, (count, time))| {
            write!(f, "\n{:.1} ms in {count} waits: {what}", time.as_secs_f64() * 1e3)
        })
    }
}

/// Waits for a thread when it goes.
struct Joined(Option<JoinHandle<()>>);

impl Drop for Joined {
    fn drop(&mut self) {
        // A panic there was printed.
        let _ = self.0.take().map(JoinHandle::join);
    }
}

/// What an entry that was just sent writes to memory (`GpuSplit::Writes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wrote {
    /// A place, and how many bytes.
    At(GPUVAddr, u64),
    /// A release: where, its size (4 or 16), its payload when known, its landing mode, whether
    /// it is a lower-bound (`at_least`), and whether it is a mirror release.
    Semaphore {
        at: GPUVAddr,
        size: u64,
        payload: Option<u32>,
        landing: Landing,
        at_least: bool,
        mirror: bool,
    },
    /// Anywhere through the caches, as a draw does.
    Caches,
    /// Anywhere in memory.
    Anywhere,
    /// Anywhere, command lists included: copies.
    Lists,
}

/// The front's side of the split.
pub(crate) struct Split {
    // The queue goes first, which ends the thread.
    pub ring: Front<BackState>,
    _thread: Joined,
    pub writes: Writes,
    launches: Launches,
    /// What the front may ask of the renderer's caches itself.
    pub view: Arc<dyn View>,
    pages: ListPages,
    notes: Arc<Mutex<Notes>>,
    /// The front's.
    pub waits: Waits,
    pub back_waits: Waits,
}

impl Drop for Split {
    fn drop(&mut self) {
        self.ring.publish();
    }
}

impl Split {
    /// Starts the back.
    ///
    /// # Errors
    /// Gives the renderer back when it has no [`View`].
    pub fn start(
        renderer: Queue,
        memory: Memory,
        syncpoints: Arc<dyn Syncpoints>,
        semaphores: Arc<Semaphores>,
        ending: Arc<AtomicBool>,
    ) -> Result<Self, Queue> {
        let Some(view) = renderer.view() else { return Err(renderer) };
        let notes = Arc::<Mutex<Notes>>::default();
        let gpu = Gpu::back(memory, syncpoints, renderer, semaphores);
        let pages = ListPages::default();
        let state = BackState::new(gpu, view.clone(), pages.clone(), notes.clone(), ending);
        let (ring, back) = ring::ring();
        let thread = std::thread::Builder::new()
            .name("draws".to_owned())
            .spawn(move || state.run(back))
            .expect("the system can start a thread");
        let mut launches = Launches::default();
        launches.take_over(crate::native_qmd::NativeQmdScheduler::default());
        Ok(Self {
            ring,
            _thread: Joined(Some(thread)),
            writes: Writes::default(),
            launches,
            view,
            pages,
            notes,
            waits: Waits::default(),
            back_waits: Waits::default(),
        })
    }

    /// The back does `f` with the channel that the entries before were for.
    pub fn defer(&mut self, f: impl FnOnce(&mut Context<'_>) + Send + 'static) {
        self.ring.defer(move |back| _ = back.context(f));
    }

    /// `count` words at `place` in a page that the card wrote, as the back read it. `None` when it did not, or when the page was
    /// written again.
    fn kept_list(&self, place: DAddr, count: usize) -> Option<Vec<u32>> {
        let bytes = count * 4;
        let page = place & !(LIST_PAGE - 1);
        let offset = (place - page) as usize;
        let pages = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
        if offset + bytes <= LIST_PAGE as usize {
            let kept =
                pages.get(&page).filter(|kept| kept.writes == self.view.list_page_writes(page))?;
            let from = offset.checked_sub(kept.begin as usize)?;
            return Some(crate::trace::words(kept.bytes.get(from..from + bytes)?));
        }
        let mut out = vec![0u8; bytes];
        let mut written = 0usize;
        let mut cur = place;
        while written < bytes {
            let p = cur & !(LIST_PAGE - 1);
            let off = (cur - p) as usize;
            let step = (bytes - written).min(LIST_PAGE as usize - off);
            let kept = pages.get(&p).filter(|kept| kept.writes == self.view.list_page_writes(p))?;
            let from = off.checked_sub(kept.begin as usize)?;
            out[written..written + step].copy_from_slice(kept.bytes.get(from..from + step)?);
            written += step;
            cur += step as u64;
        }
        Some(crate::trace::words(&out))
    }

    /// Multi-run version of [`Self::kept_list`] for lists crossing non-contiguous device pages.
    fn kept_list_runs(&self, runs: &crate::memory_manager::Runs, count: usize) -> Option<Vec<u32>> {
        let bytes = count * 4;
        if let Some(place) = runs.whole(bytes) {
            return self.kept_list(place, count);
        }
        let pages = self.pages.lock().unwrap_or_else(PoisonError::into_inner);
        let mut out = vec![0u8; bytes];
        let mut covered = 0usize;
        for (place, part) in runs.iter() {
            let mut cur = place;
            let mut dst_off = part.start;
            let mut rem = part.len();
            while rem > 0 {
                let p = cur & !(LIST_PAGE - 1);
                let off = (cur - p) as usize;
                let step = rem.min(LIST_PAGE as usize - off);
                let kept =
                    pages.get(&p).filter(|kept| kept.writes == self.view.list_page_writes(p))?;
                let from = off.checked_sub(kept.begin as usize)?;
                out[dst_off..dst_off + step].copy_from_slice(kept.bytes.get(from..from + step)?);
                cur += step as u64;
                dst_off += step;
                rem -= step;
                covered += step;
            }
        }
        (covered == bytes).then(|| crate::trace::words(&out))
    }

    fn eye<'a>(&'a self, memory: MemoryManager<'a>, space: u32) -> Eye<'a> {
        let ran = self.ring.last_run();
        Eye { memory, space, writes: &self.writes, view: &*self.view, ran }
    }

    /// The back's table of launches was changed.
    pub fn lose_launches(&mut self) {
        self.launches.lose();
    }

    /// `FrontQmdView::MaybeTakeOver` (`gpu_thread.cpp:122, 187`): if the front lost or has waiting
    /// QMD signals and the back has finished everything queued, take over the back's QMD table
    /// immediately before new work is queued.
    pub(crate) fn maybe_take_over(&mut self) {
        if !self.launches.is_current()
            && self.ring.ran(self.ring.position())
            && let Some(table) = self.ring.run(|back| back.gpu.shared.native_qmd.clone())
        {
            self.launches.take_over(table);
        }
    }

    /// What the back will do for a method that was just sent, and signals the QMD at `address`.
    fn signal(
        &mut self,
        memory: MemoryManager<'_>,
        space: u32,
        address: GPUVAddr,
        argument: u32,
        inline: Option<&Descriptor>,
    ) -> SignalResult {
        let position = self.ring.position();
        let mut launches = std::mem::take(&mut self.launches);
        let result = launches.signal(&self.eye(memory, space), position, address, argument, inline);
        for (at, size, late_pos) in launches.take_late_writes() {
            let writes = &mut self.writes;
            memory.for_each_submapped_device_range(at, size as usize, |place, len| {
                writes.note(place, len as u64, late_pos);
            });
        }
        self.launches = launches;
        result
    }

    /// Notes what it does, which was sent.
    fn note_signalled(
        &mut self,
        memory: MemoryManager<'_>,
        semaphores: &Semaphores,
        signalled: SignalResult,
    ) {
        self.note(memory, Wrote::Caches);
        let (position, ran, fenced_landed) =
            (self.ring.position(), self.ring.last_run(), self.ring.fenced_landed());
        match signalled {
            SignalResult::Valued(Signalled { releases, places }) => {
                let mut ctx = launches::ReleaseContext {
                    writes: &mut self.writes,
                    launches: &mut self.launches,
                    semaphores,
                    view: &*self.view,
                    memory,
                    position,
                    ran,
                    fenced_landed,
                };
                for release in releases {
                    launches::note_release(&mut ctx, release);
                }
                match places {
                    Some(places) => places.into_iter().for_each(|(place, size)| {
                        self.writes.note_place(place, size, position, ran);
                    }),
                    None => self.writes.note_writer(position),
                }
            }
            SignalResult::Waiting | SignalResult::Lost => {
                self.writes.note_unnoted_releases(position);
                self.writes.note_writer(position);
            }
        }
    }

    /// `NotePlacedWriter(memory, address, size)` (`gpu_split.cpp:1248`): notes a compute/copy
    /// write range for exact command-list hazard tracking.
    pub fn note_placed_writer(&mut self, memory: MemoryManager<'_>, at: GPUVAddr, size: u64) {
        if size == 0 {
            return;
        }
        let position = self.ring.position();
        if at.checked_add(size).is_none() {
            return self.writes.note_writer(position);
        }
        let ran = self.ring.last_run();
        let writes = &mut self.writes;
        memory.for_each_submapped_device_range(at, size as usize, |place, len| {
            writes.note_place(place, len as u64, position, ran);
        });
    }

    /// Notes what the entry before writes. The mappings are those of its channel.
    pub fn note(&mut self, memory: MemoryManager<'_>, wrote: Wrote) {
        let position = self.ring.position();
        match wrote {
            Wrote::Anywhere => self.writes.note_anywhere(position),
            Wrote::Caches => self.writes.note_caches(position),
            Wrote::Lists => {
                self.writes.note_anywhere(position);
                self.writes.note_writer(position);
            }
            Wrote::At(at, size) => {
                let writes = &mut self.writes;
                memory.for_each_submapped_device_range(at, size as usize, |place, size| {
                    writes.note(place, size as u64, position);
                });
            }
            Wrote::Semaphore { at, size, payload, landing, at_least, mirror } => {
                let ran = self.ring.last_run();
                let fenced_landed = self.ring.fenced_landed();
                let single_page = at.is_multiple_of(4) && (at & 0xfff) + size <= 0x1000;
                if single_page && let Some(device) = memory.gpu_to_cpu_address(at) {
                    if !mirror
                        && size == 16
                        && payload.is_none()
                        && landing == Landing::Fenced
                        && device.is_multiple_of(16)
                    {
                        self.writes.note_wide_unknown_fenced(device, position, fenced_landed);
                    } else {
                        let write = SemaphoreWrite {
                            position,
                            payload: payload.unwrap_or(0),
                            known: payload.is_some(),
                            at_least,
                            fenced: landing == Landing::Fenced,
                        };
                        if mirror {
                            self.writes.note_mirror_semaphore(device, write, ran, fenced_landed);
                        } else {
                            self.writes.note_semaphore(device, write, ran, fenced_landed);
                        }
                        if size >= 16 {
                            // 16-byte report: +4 is upper 32-bit payload (0 when payload known),
                            // +8..+16 is the 64-bit GPU timestamp (unknown).
                            let hi = SemaphoreWrite {
                                position,
                                payload: 0,
                                known: payload.is_some(),
                                at_least: false,
                                fenced: landing == Landing::Fenced,
                            };
                            if mirror {
                                self.writes.note_mirror_semaphore(
                                    device + 4,
                                    hi,
                                    ran,
                                    fenced_landed,
                                );
                            } else {
                                self.writes.note_semaphore(device + 4, hi, ran, fenced_landed);
                            }
                            self.writes.note_unknown_writes(
                                device + 8,
                                8,
                                position,
                                landing,
                                mirror,
                                (ran, fenced_landed),
                            );
                        }
                    }
                } else {
                    // Unaligned, page-crossing, or unmapped semaphore release falls back to
                    // `NoteWrite` so `other_target` sees it too (upstream `gpu_split.cpp:1105-1127`).
                    let writes = &mut self.writes;
                    memory.for_each_submapped_device_range(at, size as usize, |place, len| {
                        writes.note(place, len as u64, position);
                    });
                }
            }
        }
    }

    pub fn take_notes(&mut self) -> Notes {
        let mut notes = self.notes.lock().unwrap_or_else(PoisonError::into_inner);
        self.back_waits.clone_from(&notes.waits);
        let waits = std::mem::take(&mut notes.waits);
        let taken = std::mem::take(&mut *notes);
        notes.waits = waits;
        taken
    }
}

/// `NX2EMU_SPLIT=0`: one thread does all of the work. For comparing the two.
pub(crate) fn is_wanted() -> bool {
    !std::env::var("NX2EMU_SPLIT").is_ok_and(|value| value == "0")
}
