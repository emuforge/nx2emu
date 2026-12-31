//! `video_core/query_cache/samples_query_resolve` (.h) (upstream reference).
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::ops::Range;

use crate::query_cache::query_base::HostQueryBase;

/// `resolve` gets the index range into `reports`, the query with the longest prefix, its packed
/// offset, whether it takes the carry, and whether it has to be scanned. Queries are given by
/// value, as `resolve` changes others of the same streamer.
pub fn resolve_samples_query_index_ranges(
    reports: &[usize],
    resets: &[usize],
    live_query: Option<HostQueryBase>,
    mut has_carry: bool,
    get_report: impl Fn(usize) -> HostQueryBase,
    mut resolve: impl FnMut(Range<usize>, &HostQueryBase, usize, bool, bool),
) {
    let mut packed_offset = 0;
    let mut resolve_range = |range: Range<usize>, live: Option<&HostQueryBase>, has_carry: bool| {
        if range.is_empty() && live.is_none() {
            return;
        }
        let longest_prefix = match live {
            Some(live) => *live,
            None => get_report(reports[range.end - 1]),
        };
        let scan = live.is_some() || has_carry || longest_prefix.size_slots > 1;
        resolve(range, &longest_prefix, packed_offset, has_carry, scan);
        packed_offset += longest_prefix.size_slots;
    };

    let mut first_report = 0;
    for &reset in resets {
        resolve_range(first_report..reset, None, has_carry);
        first_report = reset;
        has_carry = false;
    }
    resolve_range(first_report..reports.len(), live_query.as_ref(), has_carry);
}

/// `resolve` gets the reports of a range, the query with the longest prefix, its packed offset, whether it takes the carry,
/// and whether it has to be scanned. Queries are given by value, as `resolve` changes others of the same streamer.
pub fn resolve_samples_query_ranges(
    reports: &[usize],
    resets: &[usize],
    live_query: Option<HostQueryBase>,
    has_carry: bool,
    get_report: impl Fn(usize) -> HostQueryBase,
    mut resolve: impl FnMut(&[usize], &HostQueryBase, usize, bool, bool),
) {
    resolve_samples_query_index_ranges(
        reports,
        resets,
        live_query,
        has_carry,
        get_report,
        |range, longest_prefix, packed_offset, read_carry, scan| {
            resolve(&reports[range], longest_prefix, packed_offset, read_carry, scan);
        },
    );
}
