//! Which pages the guest wrote, and which only the graphics card has.
//!
//! Generated code asks nobody: the host's protection of the views stops it where the state needs that. A change of the
//! protection is a call to the host for each place where the page is mapped, so they are made as rarely as possible:
//!
//! - **It gets tighter at once.** When [`Tracker::watch`] or [`Tracker::mark_gpu_written`] return, no view allows more than
//!   the state does. Without that a write after `watch` would not be seen, or the guest would read old bytes.
//! - **It gets looser only when the guest comes.** A page that the card and the guest's memory take turns with stays shut
//!   until then, and shutting it again costs nothing.
//!
//! The state of a page says what the views allow, in the same byte. That is a promise in one direction: a view may allow
//! less for a moment, and never more. So the promise is made after the views are tighter, and taken back before they are
//! looser, both under one lock. Who tightens changes the state first. If the promise is there in that same step, there is
//! nothing to do, and whoever takes it back later sees the new state.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};

use nx2_types::{PAGE_BITS, PAGE_SIZE, PAddr};

use super::host::{Access, Table};
use super::space::Inner as Space;
use crate::types::{Permission, ReadBack};

/// The renderer watches the page.
const WATCHED: u8 = 1;
/// The guest wrote it since.
const WRITTEN: u8 = 2;
/// Only the graphics card has the content.
const ON_CARD: u8 = 4;
/// The content is being brought back.
const COMING: u8 = 8;
/// No view allows writes.
const NO_WRITES: u8 = 16;
/// No view allows anything.
const SHUT: u8 = 32;

/// When the guest comes to a page, its neighbours in the same block of this many pages are opened, too, if they can be.
const BLOCK: usize = 16;

/// What the state needs of the views.
fn needed(state: u8) -> u8 {
    if state & (ON_CARD | COMING) != 0 {
        NO_WRITES | SHUT
    } else if state & (WATCHED | WRITTEN) == WATCHED {
        NO_WRITES
    } else {
        0
    }
}

/// What the views allow with these promises.
fn access(promises: u8) -> Access {
    if promises & SHUT != 0 {
        Access::None
    } else if promises & NO_WRITES != 0 {
        Access::Read
    } else {
        Access::ReadWrite
    }
}

/// Tells the renderer about the guest's accesses, a page at a time. Ranges are physical addresses.
///
/// - The renderer calls [`Tracker::watch`] when it uploads a range, and [`Tracker::take_written`] before it uses
///   it again, which names the pages to upload again.
/// - It calls [`Tracker::mark_gpu_written`] for what a draw or dispatch wrote. The guest's next access there first
///   calls [`ReadBack::read_back`].
///
/// Accesses through [`crate::PhysicalMemory`] are the graphics side's own, and are not seen here.
pub struct Tracker {
    /// The state of each page of main memory.
    pages: Table<AtomicU8>,
    read_back: Mutex<Option<Arc<dyn ReadBack>>>,
    /// Coordinates per-page `COMING` transitions without serializing independent pages during GPU waits.
    coming: Mutex<()>,
    coming_cv: Condvar,
    /// The address spaces with a view for generated code. Whoever changes a view's protection has the lock.
    views: Mutex<Vec<Weak<Space>>>,
    has_views: AtomicBool,
    /// The watched pages that were written since [`Tracker::take_all_written`], and whether there are any.
    journal: Mutex<Vec<usize>>,
    has_written: AtomicBool,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Tracker {
    pub(super) fn new(pages: u64) -> Self {
        Self {
            pages: Table::new(usize::try_from(pages).expect("a size of the host")),
            read_back: Mutex::default(),
            coming: Mutex::default(),
            coming_cv: Condvar::new(),
            views: Mutex::default(),
            has_views: AtomicBool::new(false),
            journal: Mutex::default(),
            has_written: AtomicBool::new(false),
        }
    }

    /// Who brings back what the card wrote.
    pub fn set_read_back(&self, read_back: Option<Arc<dyn ReadBack>>) {
        *lock(&self.read_back) = read_back;
    }

    /// Watches the pages of `range` for the guest's writes from now on. **Call it before copying the content:**
    /// a write during the copy is then seen.
    pub fn watch(&self, range: Range<PAddr>) {
        // Written and watched change together, or a write between the two would be lost.
        self.tighten(self.pages_of(&range), |old| old & !WRITTEN | WATCHED);
        // With the fence in after_guest_write: that thread sees the mark, or the caller's copy sees its write.
        fence(Ordering::SeqCst);
    }

    /// Calls `f` with each watched page of `range` that the guest wrote. Those are not watched any more.
    pub fn take_written(&self, range: Range<PAddr>, mut f: impl FnMut(PAddr)) {
        for page in self.pages_of(&range) {
            let both = WATCHED | WRITTEN;
            if self.pages[page].load(Ordering::Acquire) & both == both {
                self.pages[page].fetch_and(!both, Ordering::SeqCst);
                f(PAddr((page as u64) << PAGE_BITS));
            }
        }
    }

    /// [`Tracker::take_written`] for all of memory, in no order. It costs almost nothing when there is no such page.
    pub fn take_all_written(&self, mut f: impl FnMut(PAddr)) {
        if !self.has_written.load(Ordering::Acquire) {
            return;
        }
        let pages = {
            let mut journal = lock(&self.journal);
            self.has_written.store(false, Ordering::SeqCst);
            std::mem::take(&mut *journal)
        };
        for page in pages {
            // Some were taken or watched anew since.
            let both = WATCHED | WRITTEN;
            if self.pages[page].load(Ordering::Acquire) & both == both {
                self.pages[page].fetch_and(!both, Ordering::SeqCst);
                f(PAddr((page as u64) << PAGE_BITS));
            }
        }
    }

    /// The card has newer content of `range` than guest memory.
    pub fn mark_gpu_written(&self, range: Range<PAddr>) {
        self.tighten(self.pages_of(&range), |old| old | ON_CARD);
    }

    /// Guest memory of `range` is up to date, or its content does not matter any more.
    pub fn clear_gpu_written(&self, range: Range<PAddr>) {
        for page in &self.pages[self.pages_of(&range)] {
            page.fetch_and(!ON_CARD, Ordering::SeqCst);
        }
    }

    /// The pages of a range, as far as there is memory.
    fn pages_of(&self, range: &Range<PAddr>) -> Range<usize> {
        let count = self.pages.len() as u64;
        let end = range.end.0.div_ceil(PAGE_SIZE).min(count);
        let start = range.start.page_index().min(end);
        start as usize..end as usize
    }

    #[inline(always)]
    pub(super) fn before_guest_access(&self, address: PAddr) {
        let page = address.page_index() as usize;
        if self.pages[page].load(Ordering::Acquire) & (ON_CARD | COMING | SHUT) != 0 {
            self.bring_back(page);
            self.open(page);
        }
    }

    #[cold]
    fn bring_back(&self, page: usize) {
        let state = &self.pages[page];
        if state.load(Ordering::Acquire) & (ON_CARD | COMING) == 0 {
            return;
        }
        {
            let mut guard = lock(&self.coming);
            loop {
                let cur = state.load(Ordering::Acquire);
                if cur & COMING != 0 {
                    guard = self.coming_cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
                    continue;
                }
                if cur & ON_CARD == 0 {
                    return;
                }
                state.fetch_or(COMING, Ordering::SeqCst);
                state.fetch_and(!ON_CARD, Ordering::SeqCst);
                break;
            }
        }
        let read_back = lock(&self.read_back).clone();
        if let Some(read_back) = read_back {
            read_back.read_back(PAddr((page as u64) << PAGE_BITS));
        }
        let _guard = lock(&self.coming);
        state.fetch_and(!COMING, Ordering::SeqCst);
        self.coming_cv.notify_all();
    }

    /// After the guest's write is in memory.
    #[inline(always)]
    pub(super) fn after_guest_write(&self, address: PAddr) {
        // The write has to be seen by others before the state is read here.
        fence(Ordering::SeqCst);
        let page = address.page_index() as usize;
        let state = self.pages[page].load(Ordering::Relaxed);
        if state & (WATCHED | WRITTEN) == WATCHED || state & NO_WRITES != 0 {
            self.written(page);
        }
    }

    #[cold]
    fn written(&self, page: usize) {
        let old = self.pages[page].fetch_or(WRITTEN, Ordering::SeqCst);
        if old & (WATCHED | WRITTEN) == WATCHED {
            let mut journal = lock(&self.journal);
            journal.push(page);
            self.has_written.store(true, Ordering::Release);
        }
        self.open(page);
    }

    /// What generated code may do in a page without asking here. The caller has the lock of [`Tracker::protection`].
    pub(super) fn access(&self, page: u64, permission: Permission) -> Access {
        let state = self.pages[page as usize].load(Ordering::SeqCst);
        access(needed(state) | state).within(permission)
    }

    /// The right to change the protection of views, and to make new ones.
    pub(super) fn protection(&self) -> Protection<'_> {
        Protection(lock(&self.views))
    }

    /// The address space has a view from now on, which the caller fills under the same lock.
    pub(super) fn add_view(&self, protection: &mut Protection<'_>, space: Weak<Space>) {
        protection.0.retain(|space| space.strong_count() != 0);
        protection.0.push(space);
        self.has_views.store(true, Ordering::SeqCst);
    }

    /// Changes the state of pages so that it needs more of the views, or the same. When it returns, they do it.
    fn tighten(&self, pages: Range<usize>, change: impl Fn(u8) -> u8) {
        const MAX_TIGHT_BRIDGE: usize = 16;
        let mut open: Option<Range<usize>> = None;
        for page in pages {
            let cur = self.pages[page].load(Ordering::SeqCst);
            let next_state = change(cur);
            let final_state = if next_state == cur {
                cur
            } else {
                let update = |old| Some(change(old));
                match self.pages[page].try_update(Ordering::SeqCst, Ordering::SeqCst, update) {
                    Ok(old) | Err(old) => change(old),
                }
            };
            if needed(final_state) & !final_state != 0 {
                open = Some(open.map_or(page, |open| open.start)..page + 1);
            }
        }
        // With the store in add_view: a view that is made now is filled by the new state.
        let Some(pages) = open.filter(|_| self.has_views.load(Ordering::SeqCst)) else { return };
        let protection = self.protection();
        let mut next = pages.start;
        while next < pages.end {
            let state = self.pages[next].load(Ordering::SeqCst);
            let wanted = needed(state) | state & (NO_WRITES | SHUT);
            if state & wanted == wanted {
                next += 1;
                continue;
            }
            let first = next;
            let mut last_open = next + 1;
            next += 1;
            while next < pages.end {
                let s = self.pages[next].load(Ordering::SeqCst);
                let w = needed(s) | s & (NO_WRITES | SHUT);
                if w != wanted {
                    break;
                }
                if s & w != w {
                    last_open = next + 1;
                    next += 1;
                } else if next - last_open < MAX_TIGHT_BRIDGE {
                    next += 1;
                } else {
                    break;
                }
            }
            protection.protect(first..last_open, access(wanted), true);
            for page in &self.pages[first..last_open] {
                if page.load(Ordering::SeqCst) & wanted != wanted {
                    page.fetch_or(wanted, Ordering::SeqCst);
                }
            }
        }
    }

    /// The guest is at this page. Its views allow what the state does when this returns, and those of pages near it do, too.
    fn open(&self, page: usize) {
        if !self.has_views.load(Ordering::SeqCst) {
            return;
        }
        let protection = self.protection();
        let state = self.pages[page].load(Ordering::SeqCst);
        let (promises, needs) = (state & (NO_WRITES | SHUT), needed(state));
        // Takes the promises back, if it is a page like the first one.
        let give_up = |page: &usize| {
            let update = |old| {
                let is_alike = old & (NO_WRITES | SHUT) == promises && needed(old) == needs;
                is_alike.then_some(old & !(NO_WRITES | SHUT) | needs)
            };
            self.pages[*page].try_update(Ordering::SeqCst, Ordering::SeqCst, update).is_ok()
        };
        if promises & !needs == 0 || !give_up(&page) {
            return;
        }
        let block = page / BLOCK * BLOCK..((page / BLOCK + 1) * BLOCK).min(self.pages.len());
        let before = (block.start..page).rev().take_while(give_up).count();
        let after = (page + 1..block.end).take_while(give_up).count();
        protection.protect(page - before..page + 1 + after, access(needs), false);
    }
}

/// See [`Tracker::protection`].
pub(super) struct Protection<'a>(MutexGuard<'a, Vec<Weak<Space>>>);

impl Protection<'_> {
    fn protect(&self, pages: Range<usize>, access: Access, tightening: bool) {
        for space in self.0.iter().filter_map(Weak::upgrade) {
            space.protect_view(pages.start as u64..pages.end as u64, access, tightening);
        }
    }
}
