//! `video_core/query_cache/query_base` (.h) (upstream reference).
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::ops::{Deref, DerefMut};

use crate::cache_types::{DAddr, VAddr};
use crate::enum_flags;

enum_flags! {
    pub struct QueryFlagBits: u32 {
        /// Indicates if this query has a timestamp.
        const HAS_TIMESTAMP = 1 << 0;
        /// Indicates if the query has been synced in the host
        const IS_FINAL_VALUE_SYNCED = 1 << 1;
        /// Indicates if the query has been synced in the host
        const IS_HOST_SYNCED = 1 << 2;
        /// Indicates if the query has been synced with the guest.
        const IS_GUEST_SYNCED = 1 << 3;
        /// Indicates if this query points to a host query
        const IS_HOST_MANAGED = 1 << 4;
        /// Indicates if this query was rewritten by another query
        const IS_REWRITTEN = 1 << 5;
        /// Indicates the value of th query has been nullified.
        const IS_INVALIDATED = 1 << 6;
        /// Indicates the query has not been set by a guest query.
        const IS_ORPHAN = 1 << 7;
        /// Indicates the query is a fence.
        const IS_FENCE = 1 << 8;
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct QueryBase {
    pub guest_address: DAddr,
    pub flags: QueryFlagBits,
    pub value: u64,
}

impl QueryBase {
    pub(crate) fn new(guest_address: DAddr, flags: QueryFlagBits, value: u64) -> Self {
        Self { guest_address, flags, value }
    }
}

/// What a `SimpleStreamer` keeps: a type that C++ derives from `QueryBase`.
pub trait IsQuery: DerefMut<Target = QueryBase> {}

#[derive(Clone, Copy, Debug)]
pub struct GuestQuery {
    base: QueryBase,
}

impl GuestQuery {
    pub fn new(is_long: bool, address: VAddr, query_value: u64) -> Self {
        let mut base = QueryBase::new(address, QueryFlagBits::IS_FINAL_VALUE_SYNCED, query_value);
        if is_long {
            base.flags |= QueryFlagBits::HAS_TIMESTAMP;
        }
        Self { base }
    }
}

impl Deref for GuestQuery {
    type Target = QueryBase;
    fn deref(&self) -> &QueryBase {
        &self.base
    }
}
impl DerefMut for GuestQuery {
    fn deref_mut(&mut self) -> &mut QueryBase {
        &mut self.base
    }
}
impl IsQuery for GuestQuery {}

#[derive(Clone, Copy, Debug)]
pub struct HostQueryBase {
    base: QueryBase,
    pub start_bank_id: u32,
    pub size_banks: u32,
    pub start_slot: usize,
    pub size_slots: usize,
}

impl Default for HostQueryBase {
    fn default() -> Self {
        let flags = QueryFlagBits::IS_HOST_MANAGED | QueryFlagBits::IS_ORPHAN;
        Self {
            base: QueryBase::new(0, flags, 0),
            start_bank_id: 0,
            size_banks: 0,
            start_slot: 0,
            size_slots: 0,
        }
    }
}

impl HostQueryBase {
    pub fn new(has_timestamp: bool, address: VAddr) -> Self {
        let mut base = QueryBase::new(address, QueryFlagBits::IS_HOST_MANAGED, 0);
        if has_timestamp {
            base.flags |= QueryFlagBits::HAS_TIMESTAMP;
        }
        Self { base, start_bank_id: 0, size_banks: 0, start_slot: 0, size_slots: 0 }
    }
}

impl Deref for HostQueryBase {
    type Target = QueryBase;
    fn deref(&self) -> &QueryBase {
        &self.base
    }
}
impl DerefMut for HostQueryBase {
    fn deref_mut(&mut self) -> &mut QueryBase {
        &mut self.base
    }
}
impl IsQuery for HostQueryBase {}
