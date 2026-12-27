//! What the upstream reference writes to its log. Each text is said once.

use std::collections::HashSet;
use std::fmt::Arguments;
use std::sync::{Mutex, PoisonError};

/// So many texts are kept apart. What comes after them is not said any more.
const TEXTS: usize = 4096;

static SAID: Mutex<Option<HashSet<String>>> = Mutex::new(None);

fn once(text: String) {
    let mut said = SAID.lock().unwrap_or_else(PoisonError::into_inner);
    let said = said.get_or_insert_default();
    if said.len() < TEXTS && !said.contains(&text) {
        eprintln!("{text}");
        said.insert(text);
    }
}

/// `LOG_ERROR`, `LOG_WARNING`, and `ASSERT` where C++ goes on after it.
pub(crate) fn error(text: Arguments<'_>) {
    once(format!("graphics: {text}"));
}

/// For what a renderer does not have: the default bodies of [`crate::Renderer`] and [`crate::EngineState`].
pub(crate) fn missing(what: &str) {
    once(format!("graphics, MISSING in this renderer: {what}"));
}
