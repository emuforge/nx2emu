//! `common/slot_vector.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! The values lie in a `Vec<Option<T>>` beside the bitset, in place of a union of raw storage.

use std::ops::{Index, IndexMut};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SlotId {
    pub index: u32,
}

impl SlotId {
    pub const TAGGED_MASK: u32 = 0x7fff_ffff;
    pub const TAGGED_VALUE: u32 = 0x8000_0000;
    pub const INVALID_INDEX: u32 = u32::MAX;

    pub const fn new(index: u32) -> Self {
        Self { index }
    }
    pub const fn value(self) -> u32 {
        self.index & !Self::TAGGED_VALUE
    }
    /// `operator bool`
    pub const fn is_valid(self) -> bool {
        self.index != Self::INVALID_INDEX
    }
}

impl Default for SlotId {
    fn default() -> Self {
        Self { index: Self::INVALID_INDEX }
    }
}

impl From<u32> for SlotId {
    fn from(index: u32) -> Self {
        Self { index }
    }
}

pub struct SlotVector<T> {
    values: Vec<Option<T>>,
    stored_bitset: Vec<u64>,
    free_list: Vec<u32>,
}

impl<T> Default for SlotVector<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Index<SlotId> for SlotVector<T> {
    type Output = T;
    #[inline]
    fn index(&self, id: SlotId) -> &T {
        self.values[id.value() as usize].as_ref().expect("a stored slot")
    }
}

impl<T> IndexMut<SlotId> for SlotVector<T> {
    #[inline]
    fn index_mut(&mut self, id: SlotId) -> &mut T {
        self.values[id.value() as usize].as_mut().expect("a stored slot")
    }
}

impl<T> SlotVector<T> {
    pub const fn new() -> Self {
        Self { values: Vec::new(), stored_bitset: Vec::new(), free_list: Vec::new() }
    }

    pub fn insert(&mut self, value: T) -> SlotId {
        let index = self.free_value_index();
        self.values[index as usize] = Some(value);
        self.set_storage_bit(index);
        SlotId { index }
    }

    pub fn erase(&mut self, id: SlotId) {
        drop(self.take(id));
    }

    /// Erases the slot and gives its value, for what C++ does with `std::move(slots[id])` before `erase(id)`.
    pub fn take(&mut self, id: SlotId) -> T {
        let value = self.values[id.value() as usize].take().expect("a stored slot");
        self.free_list.push(id.value());
        self.reset_storage_bit(id.value());
        value
    }

    #[inline]
    pub fn contains(&self, id: SlotId) -> bool {
        id.is_valid()
            && (id.value() as usize) < self.values.len()
            && (self.stored_bitset[id.value() as usize / 64] >> (id.value() % 64)) & 1 != 0
    }

    /// Two different slots at once, which C++ has with two references.
    pub fn get_two_mut(&mut self, a: SlotId, b: SlotId) -> (&mut T, &mut T) {
        let (a, b) = (a.value() as usize, b.value() as usize);
        let [a, b] = self.values.get_disjoint_mut([a, b]).expect("two different slots");
        (a.as_mut().expect("a stored slot"), b.as_mut().expect("a stored slot"))
    }

    pub fn iter(&self) -> impl Iterator<Item = (SlotId, &T)> {
        self.values
            .iter()
            .enumerate()
            .filter_map(|(index, value)| Some((SlotId { index: index as u32 }, value.as_ref()?)))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (SlotId, &mut T)> {
        self.values
            .iter_mut()
            .enumerate()
            .filter_map(|(index, value)| Some((SlotId { index: index as u32 }, value.as_mut()?)))
    }

    pub fn size(&self) -> usize {
        self.values.len() - self.free_list.len()
    }

    fn set_storage_bit(&mut self, index: u32) {
        self.stored_bitset[index as usize / 64] |= 1 << (index % 64);
    }

    fn reset_storage_bit(&mut self, index: u32) {
        self.stored_bitset[index as usize / 64] &= !(1 << (index % 64));
    }

    fn free_value_index(&mut self) -> u32 {
        if self.free_list.is_empty() {
            let capacity = self.values.len();
            self.reserve(if capacity != 0 { capacity << 1 } else { 1 });
        }
        self.free_list.pop().expect("a free slot")
    }

    fn reserve(&mut self, new_capacity: usize) {
        let values_capacity = self.values.len();
        self.stored_bitset.resize(new_capacity.div_ceil(64), 0);
        self.free_list.extend(values_capacity as u32..new_capacity as u32);
        self.values.resize_with(new_capacity, || None);
    }
}
