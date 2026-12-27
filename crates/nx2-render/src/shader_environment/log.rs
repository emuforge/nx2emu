//! `common/logging.h` as far as the pipelines use it: a line on the standard error stream. `log_debug!` prints only with
//! debug assertions, as the reference default filter leaves these lines out.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

macro_rules! log_critical {
    ($($argument:tt)*) => { eprintln!("critical: {}", format_args!($($argument)*)) };
}
macro_rules! log_error {
    ($($argument:tt)*) => { eprintln!("error: {}", format_args!($($argument)*)) };
}
macro_rules! log_warning {
    ($($argument:tt)*) => { eprintln!("warning: {}", format_args!($($argument)*)) };
}
macro_rules! log_info {
    ($($argument:tt)*) => { eprintln!("{}", format_args!($($argument)*)) };
}
macro_rules! log_debug {
    ($($argument:tt)*) => { if cfg!(debug_assertions) { eprintln!("debug: {}", format_args!($($argument)*)) } };
}
pub(crate) use {log_critical, log_debug, log_error, log_info, log_warning};

/// The number that an environment variable has, as `std::strtoull` reads it.
pub(crate) fn environment_number(name: &str, fallback: u64) -> u64 {
    std::env::var(name).map_or(fallback, |value| value.trim().parse().unwrap_or(0))
}

/// Whether an environment variable is set, and neither empty nor starting with 0.
pub(crate) fn environment_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| !value.is_empty() && !value.starts_with('0'))
}
