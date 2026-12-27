//! `video_core/query_cache/query_stream` (.h) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use crate::cache_types::VAddr;
use crate::query_cache::query_base::{IsQuery, QueryBase};
use crate::query_cache::stable_slots::StableSlots;
use crate::renderer_vulkan::vk_query_cache::{QueryContext, ValueSync};

/// The data of `StreamerInterface`.
#[derive(Clone, Debug)]
pub struct StreamerState {
    pub id: usize,
    pub dependence_mask: u64,
    pub dependent_mask: u64,
    pub amend_value: u64,
    pub accumulation_value: u64,
    pub tracks_counter_state: bool,
    pub counter_started: bool,
}

impl StreamerState {
    pub fn new(id: usize) -> Self {
        Self {
            id,
            dependence_mask: 0,
            dependent_mask: 0,
            amend_value: 0,
            accumulation_value: 0,
            tracks_counter_state: false,
            counter_started: false,
        }
    }

    pub fn make_dependent(&mut self, depend_on: &mut Self) {
        self.dependence_mask |= 1 << depend_on.id;
        depend_on.dependent_mask |= 1 << self.id;
    }
}

/// What C++ streamers reach through references that they store comes in a [`QueryContext`], and in a [`ValueSync`] what
/// `QueryCacheRuntime::SyncValues` keeps.
pub trait StreamerInterface {
    fn state(&self) -> &StreamerState;
    fn state_mut(&mut self) -> &mut StreamerState;

    fn get_query(&mut self, id: usize) -> Option<&mut QueryBase>;

    fn start_counter(&mut self, _context: &mut QueryContext<'_>) {
        /* Do Nothing */
    }

    fn pause_counter(&mut self, _context: &mut QueryContext<'_>) {
        /* Do Nothing */
    }

    fn reset_counter(&mut self, _context: &mut QueryContext<'_>) {
        /* Do Nothing */
    }

    fn close_counter(&mut self, _context: &mut QueryContext<'_>) {
        /* Do Nothing */
    }

    fn has_pending_sync(&self) -> bool {
        false
    }

    fn presync_writes(&mut self, _context: &mut QueryContext<'_>) {
        /* Do Nothing */
    }

    fn sync_writes(&mut self, _context: &mut QueryContext<'_>, _runtime: &mut ValueSync) {
        /* Do Nothing */
    }

    /// A value to sync as is at the next `sync_writes`, with no query behind it.
    fn add_sync_value(&mut self, _address: VAddr, _value: u64, _size: u64) {}

    /// The query `write_counter` just built is synced by its caller.
    fn forget_pending_sync(&mut self, _query_id: usize) {}

    fn write_counter(
        &mut self,
        context: &mut QueryContext<'_>,
        address: VAddr,
        has_timestamp: bool,
        value: u32,
        subreport: Option<u32>,
    ) -> usize;

    fn has_unsynced_queries(&self) -> bool {
        false
    }

    fn push_unsynced_queries(&mut self, _context: &mut QueryContext<'_>) {
        /* Do Nothing */
    }

    fn pop_unsynced_queries(&mut self, _context: &mut QueryContext<'_>) {
        /* Do Nothing */
    }

    fn free(&mut self, query_id: usize);

    /// `free` for each id, as one batch.
    fn free_many(&mut self, query_ids: &[usize]) {
        for &query_id in query_ids {
            self.free(query_id);
        }
    }

    fn get_id(&self) -> usize {
        self.state().id
    }

    fn get_dependence_mask(&self) -> u64 {
        self.state().dependence_mask
    }

    fn get_dependent_mask(&self) -> u64 {
        self.state().dependent_mask
    }

    fn get_amend_value(&self) -> u64 {
        self.state().amend_value
    }

    fn set_accumulation_value(&mut self, new_value: u64) {
        self.state_mut().accumulation_value = new_value;
    }

    fn counter_matches(&self, enabled: bool) -> bool {
        self.state().tracks_counter_state && self.state().counter_started == enabled
    }
}

/// What the streamers in C++ derive from.
pub struct SimpleStreamer<QueryType> {
    pub state: StreamerState,
    pub slot_queries: StableSlots<QueryType>,
    /// Free ids, oldest first, until `build_query` takes them all.
    old_queries: Vec<usize>,
    /// Free ids `build_query` took from `old_queries`, used from `reusable_head`.
    reusable: Vec<usize>,
    reusable_head: usize,
}

impl<QueryType: IsQuery> SimpleStreamer<QueryType> {
    pub fn new(id: usize) -> Self {
        Self {
            state: StreamerState::new(id),
            slot_queries: StableSlots::default(),
            old_queries: Vec::new(),
            reusable: Vec::new(),
            reusable_head: 0,
        }
    }

    pub fn get_query(&mut self, query_id: usize) -> Option<&mut QueryType> {
        if query_id < self.slot_queries.size() {
            return Some(&mut self.slot_queries[query_id]);
        }
        None
    }

    pub fn free(&mut self, query_id: usize) {
        self.release_query(query_id);
    }

    pub fn free_many(&mut self, query_ids: &[usize]) {
        for &query_id in query_ids {
            self.release_query(query_id);
        }
    }

    pub fn build_query(&mut self, query: QueryType) -> usize {
        if self.reusable_head == self.reusable.len() {
            self.reusable.clear();
            self.reusable_head = 0;
            if self.old_queries.is_empty() {
                let new_id = self.slot_queries.size();
                self.slot_queries.emplace_back(query);
                return new_id;
            }
            // Oldest first, as they were freed.
            std::mem::swap(&mut self.reusable, &mut self.old_queries);
        }
        let new_id = self.reusable[self.reusable_head];
        self.reusable_head += 1;
        self.slot_queries[new_id] = query;
        new_id
    }

    pub fn release_query(&mut self, query_id: usize) {
        if query_id < self.slot_queries.size() {
            self.old_queries.push(query_id);
            return;
        }
        unreachable!("query_stream.h: a query that was never built is released");
    }
}
