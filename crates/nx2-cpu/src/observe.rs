//! For development tools that count or record what a program does.
//!
//! It is a feature of its own, as a check for each instruction costs the interpreter 8% of its time.

use std::sync::OnceLock;

use nx2_mem::AddressSpace;

use crate::ThreadContext;

/// Sees each instruction before it is done.
pub type Observer = Box<dyn Fn(&AddressSpace, &ThreadContext, u32) + Send + Sync>;

static OBSERVER: OnceLock<Observer> = OnceLock::new();

/// From now on, every interpreter of this process calls `observer`. It can be set once.
pub fn observe(observer: Observer) {
    assert!(OBSERVER.set(observer).is_ok(), "there is an observer already");
}

pub(crate) fn call(space: &AddressSpace, thread: &ThreadContext, word: u32) {
    if let Some(observer) = OBSERVER.get() {
        observer(space, thread, word);
    }
}
