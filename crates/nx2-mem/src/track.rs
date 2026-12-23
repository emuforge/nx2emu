//! Which pages the guest wrote, and which only the graphics card has.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, Mutex, PoisonError};

use nx2_types::{PAGE_BITS, PAGE_SIZE, PAddr};

/// Brings back what the graphics card wrote. The renderer implements it.
pub trait ReadBack: Send + Sync {
    /// The guest is about to touch `page`, which was marked with [`Tracker::mark_gpu_written`]. When this returns,
    /// guest memory holds what the card wrote there. It is called on the guest's thread, outside of the tracker's lock.
    fn read_back(&self, page: PAddr);
}

#[derive(Default)]
struct State {
    /// Pages the renderer watches: whether the guest wrote them since.
    watched: HashMap<u64, bool>,
    /// Pages whose content only the graphics card has.
    on_card: HashSet<u64>,
    read_back: Option<Arc<dyn ReadBack>>,
}

/// Tells the renderer about the guest's accesses, a page at a time. Ranges are physical addresses.
///
/// - The renderer calls [`Tracker::watch`] when it uploads a range, and [`Tracker::take_written`] before it uses
///   it again, which names the pages to upload again.
/// - It calls [`Tracker::mark_gpu_written`] for what a draw or dispatch wrote. The guest's next access there first
///   calls [`ReadBack::read_back`].
///
/// Accesses through [`crate::PhysicalMemory`] are the graphics side's own, and are not seen here.
#[derive(Default)]
pub struct Tracker(Mutex<State>);

fn pages(range: &Range<PAddr>) -> Range<u64> {
    range.start.page_index()..range.end.0.div_ceil(PAGE_SIZE)
}

impl Tracker {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Who brings back what the card wrote.
    pub fn set_read_back(&self, read_back: Option<Arc<dyn ReadBack>>) {
        self.state().read_back = read_back;
    }

    /// Watches the pages of `range` for the guest's writes from now on. **Call it before copying the content:**
    /// a write during the copy is then seen.
    pub fn watch(&self, range: Range<PAddr>) {
        let mut state = self.state();
        for page in pages(&range) {
            state.watched.insert(page, false);
        }
    }

    /// Calls `f` with each watched page of `range` that the guest wrote. Those are not watched any more.
    pub fn take_written(&self, range: Range<PAddr>, mut f: impl FnMut(PAddr)) {
        let mut state = self.state();
        for page in pages(&range) {
            if state.watched.get(&page) == Some(&true) {
                state.watched.remove(&page);
                f(PAddr(page << PAGE_BITS));
            }
        }
    }

    /// The card has newer content of `range` than guest memory.
    pub fn mark_gpu_written(&self, range: Range<PAddr>) {
        self.state().on_card.extend(pages(&range));
    }

    /// Guest memory of `range` is up to date, or its content does not matter any more.
    pub fn clear_gpu_written(&self, range: Range<PAddr>) {
        let mut state = self.state();
        for page in pages(&range) {
            state.on_card.remove(&page);
        }
    }

    pub(crate) fn before_guest_read(&self, address: PAddr) {
        let read_back = {
            let mut state = self.state();
            if !state.on_card.remove(&address.page_index()) {
                return;
            }
            state.read_back.clone()
        };
        if let Some(read_back) = read_back {
            read_back.read_back(address.page());
        }
    }

    pub(crate) fn after_guest_write(&self, address: PAddr) {
        if let Some(written) = self.state().watched.get_mut(&address.page_index()) {
            *written = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AddressSpace, Permission, PhysicalMemory};
    use nx2_types::VAddr;

    #[test]
    fn a_guest_write_to_a_watched_page_is_told_once() {
        let memory = PhysicalMemory::new(1 << 16);
        let space = AddressSpace::new(memory.clone(), 39);
        space.map(VAddr(0x1000), PAddr(0x4000), 0x2000, Permission::RW).unwrap();
        memory.tracker().watch(PAddr(0x4000)..PAddr(0x6000));
        space.write(VAddr(0x2008), 1u32).unwrap();
        memory.write(PAddr(0x4000), 1u32); // the graphics side's own write
        let mut told = Vec::new();
        memory.tracker().take_written(PAddr(0)..PAddr(0x10000), |page| told.push(page));
        memory.tracker().take_written(PAddr(0)..PAddr(0x10000), |page| told.push(page));
        assert_eq!(told, [PAddr(0x5000)]);
    }

    #[test]
    fn a_guest_read_first_brings_back_what_the_card_wrote() {
        struct Card(PhysicalMemory);
        impl ReadBack for Card {
            fn read_back(&self, page: PAddr) {
                self.0.write(page, 0x55u32);
            }
        }
        let memory = PhysicalMemory::new(1 << 16);
        let space = AddressSpace::new(memory.clone(), 39);
        space.map(VAddr(0x1000), PAddr(0x4000), 0x1000, Permission::RW).unwrap();
        memory.tracker().set_read_back(Some(Arc::new(Card(memory.clone()))));
        memory.tracker().mark_gpu_written(PAddr(0x4000)..PAddr(0x4004));
        assert_eq!(space.read::<u32>(VAddr(0x1000)), Ok(0x55));
        memory.write(PAddr(0x4000), 1u32);
        assert_eq!(space.read::<u32>(VAddr(0x1000)), Ok(1));
        memory.tracker().set_read_back(None); // Card holds the memory that holds it
    }
}
