//! Which pages the guest wrote, and which only the graphics card has.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering, fence};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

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
    /// Held while something is brought back: another thread that needs the page waits here.
    coming: Mutex<()>,
    /// The address spaces with a view for generated code, whose protection follows the state.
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
        let pages = self.pages_of(&range);
        for page in &self.pages[pages.clone()] {
            // Written and watched change together, or a write between the two would be lost.
            let _ = page.try_update(Ordering::SeqCst, Ordering::SeqCst, |old| {
                Some(old & !WRITTEN | WATCHED)
            });
        }
        // With the fence in after_guest_write: that thread sees the mark, or the caller's copy sees its write.
        fence(Ordering::SeqCst);
        self.refresh(pages);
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
        let pages = self.pages_of(&range);
        for page in &self.pages[pages.clone()] {
            page.fetch_or(ON_CARD, Ordering::SeqCst);
        }
        self.refresh(pages);
    }

    /// Guest memory of `range` is up to date, or its content does not matter any more.
    pub fn clear_gpu_written(&self, range: Range<PAddr>) {
        let pages = self.pages_of(&range);
        for page in &self.pages[pages.clone()] {
            page.fetch_and(!ON_CARD, Ordering::SeqCst);
        }
        self.refresh(pages);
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
        if self.pages[page].load(Ordering::Acquire) & (ON_CARD | COMING) != 0 {
            self.bring_back(page);
        }
    }

    #[cold]
    fn bring_back(&self, page: usize) {
        let _one_at_a_time = lock(&self.coming);
        let state = &self.pages[page];
        if state.load(Ordering::Acquire) & ON_CARD == 0 {
            return;
        }
        state.fetch_or(COMING, Ordering::SeqCst);
        state.fetch_and(!ON_CARD, Ordering::SeqCst);
        let read_back = lock(&self.read_back).clone();
        if let Some(read_back) = read_back {
            read_back.read_back(PAddr((page as u64) << PAGE_BITS));
        }
        state.fetch_and(!COMING, Ordering::SeqCst);
        self.refresh(page..page + 1);
    }

    /// After the guest's write is in memory.
    #[inline(always)]
    pub(super) fn after_guest_write(&self, address: PAddr) {
        // The write has to be seen by others before the state is read here.
        fence(Ordering::SeqCst);
        let page = address.page_index() as usize;
        if self.pages[page].load(Ordering::Relaxed) & (WATCHED | WRITTEN) == WATCHED {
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
        self.refresh(page..page + 1);
    }

    /// What generated code may do in a page without asking here.
    pub(super) fn access(&self, page: u64, permission: Permission) -> Access {
        let state = self.pages[page as usize].load(Ordering::SeqCst);
        if state & (ON_CARD | COMING) != 0 || !permission.read {
            Access::None
        } else if state & (WATCHED | WRITTEN) == WATCHED || !permission.write {
            Access::Read
        } else {
            Access::ReadWrite
        }
    }

    pub(super) fn add_view(&self, space: Weak<Space>) {
        let mut views = lock(&self.views);
        views.retain(|space| space.strong_count() != 0);
        views.push(space);
        self.has_views.store(true, Ordering::SeqCst);
    }

    /// Brings the views' protection in line with the state, which has changed before.
    fn refresh(&self, pages: Range<usize>) {
        if !self.has_views.load(Ordering::SeqCst) {
            return;
        }
        let views: Vec<_> = lock(&self.views).iter().filter_map(Weak::upgrade).collect();
        for space in views {
            space.refresh(pages.start as u64..pages.end as u64);
        }
    }
}
