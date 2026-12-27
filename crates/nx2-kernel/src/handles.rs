//! The process's handles.

use crate::ipc::{EventId, MemoryId};
use crate::results::*;
use crate::sessions::ClientId;
use crate::threads::ThreadId;

/// What a handle is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Process,
    Thread(ThreadId),
    /// One end of an event.
    Event {
        event: EventId,
        writable: bool,
    },
    /// Shared or transfer memory.
    Memory(MemoryId),
    /// A session with a service.
    Session(ClientId),
    /// The process's limits. Nothing reads them through it yet.
    Limits,
}

/// The handle that always means the thread that uses it.
pub const CURRENT_THREAD: u32 = 0xffff_8000;
/// The handle that always means the process.
pub const CURRENT_PROCESS: u32 = 0xffff_8001;

const INDEX_BITS: u32 = 15;

/// The table. A handle is a place in it, and a number that changes with each use (upstream `k_handle_table.h`).
pub struct Handles {
    places: Vec<Option<(u32, Target)>>,
    next: u32,
}

impl Handles {
    pub fn new(size: usize) -> Self {
        Self { places: vec![None; size], next: 1 }
    }

    pub fn add(&mut self, target: Target) -> Result<u32> {
        let place = self.places.iter().position(Option::is_none).ok_or(OUT_OF_HANDLES)?;
        let handle = self.next << INDEX_BITS | place as u32;
        self.places[place] = Some((handle, target));
        self.next = if self.next == (1 << INDEX_BITS) - 1 { 1 } else { self.next + 1 };
        Ok(handle)
    }

    pub fn get(&self, handle: u32) -> Option<Target> {
        let place = (handle & ((1 << INDEX_BITS) - 1)) as usize;
        (*self.places.get(place)?).filter(|(its, _)| *its == handle).map(|(_, target)| target)
    }

    /// Closes a handle and gives what it was for.
    pub fn close(&mut self, handle: u32) -> Option<Target> {
        let target = self.get(handle)?;
        self.places[(handle & ((1 << INDEX_BITS) - 1)) as usize] = None;
        Some(target)
    }

    /// Whether something still has a handle.
    pub fn any(&self, target: Target) -> bool {
        self.places.iter().flatten().any(|(_, its)| *its == target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_closed_handle_is_not_valid_again() {
        let mut handles = Handles::new(2);
        let old = handles.add(Target::Process).unwrap();
        assert_eq!(handles.close(old), Some(Target::Process));
        let new = handles.add(Target::Limits).unwrap();
        assert_ne!(old, new);
        assert_eq!((handles.get(old), handles.get(new)), (None, Some(Target::Limits)));
        assert_eq!(handles.close(old), None);
        handles.add(Target::Process).unwrap();
        assert_eq!(handles.add(Target::Process), Err(OUT_OF_HANDLES));
    }
}
