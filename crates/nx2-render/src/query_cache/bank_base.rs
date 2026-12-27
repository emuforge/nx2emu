//! `video_core/query_cache/bank_base` (.h) (upstream reference).
//
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::VecDeque;
use std::ops::DerefMut;

use crate::query_cache::query_base::HostQueryBase;
use crate::query_cache::stable_slots::StableSlots;

/// In C++ the references are two counters, one for each of two threads. Here both threads have the rasterizer's lock.
#[derive(Clone, Debug, Default)]
pub struct BankBase {
    base_bank_size: usize,
    bank_size: usize,
    current_slot: usize,
    added: usize,
    dropped: usize,
}

impl BankBase {
    pub fn new(bank_size: usize) -> Self {
        Self { base_bank_size: bank_size, bank_size, ..Self::default() }
    }

    pub fn reserve(&mut self) -> (bool, usize) {
        if self.is_closed() {
            return (false, self.bank_size);
        }
        let result = self.current_slot;
        self.current_slot += 1;
        (true, result)
    }

    pub fn reset(&mut self) {
        self.current_slot = 0;
        self.added = 0;
        self.dropped = 0;
        self.bank_size = self.base_bank_size;
    }

    pub fn size(&self) -> usize {
        self.bank_size
    }

    pub fn add_reference(&mut self, how_many: usize) {
        self.added += how_many;
    }

    pub fn close_reference(&mut self, how_many: usize) {
        self.dropped += how_many;
    }

    /// The references taken and not dropped yet: more dropped than taken is a double free.
    pub fn references(&self) -> usize {
        assert!(self.dropped <= self.added);
        self.added - self.dropped
    }

    pub fn close(&mut self) {
        if self.bank_size != self.current_slot {
            self.bank_size = self.current_slot;
        }
    }

    pub fn is_closed(&self) -> bool {
        self.current_slot >= self.bank_size
    }

    pub fn is_dead(&self) -> bool {
        self.is_closed() && self.references() == 0
    }
}

/// A bank whose queries can go on in another one: `next_bank` is that one's index plus one.
pub trait ChainedBank: DerefMut<Target = BankBase> {
    fn next_bank(&self) -> usize;
}

pub struct BankPool<BankType> {
    bank_pool: StableSlots<BankType>,
    bank_indices: VecDeque<usize>,
}

impl<BankType> Default for BankPool<BankType> {
    fn default() -> Self {
        Self { bank_pool: StableSlots::default(), bank_indices: VecDeque::new() }
    }
}

impl<BankType> BankPool<BankType> {
    /// Reserve a bank from the pool and return its index. A bank's `IsDead` and `Reset` need the scheduler, so they are
    /// arguments.
    pub fn reserve_bank<Context>(
        &mut self,
        context: &mut Context,
        is_dead: impl FnOnce(&BankType, &mut Context) -> bool,
        reset: impl FnOnce(&mut BankType, &mut Context),
        builder: impl FnOnce(&mut Context, usize) -> BankType,
    ) -> usize {
        if let Some(&new_index) = self.bank_indices.front()
            && is_dead(&self.bank_pool[new_index], context)
        {
            self.bank_indices.pop_front();
            reset(&mut self.bank_pool[new_index], context);
            self.bank_indices.push_back(new_index);
            return new_index;
        }
        let new_index = self.bank_pool.size();
        self.bank_pool.emplace_back(builder(context, new_index));
        self.bank_indices.push_back(new_index);
        new_index
    }

    /// Get a reference to a bank using its index
    pub fn get_bank(&mut self, index: usize) -> &mut BankType {
        &mut self.bank_pool[index]
    }

    /// Get the total number of banks in the pool
    pub fn bank_count(&self) -> usize {
        self.bank_pool.size()
    }
}

impl<BankType: ChainedBank> BankPool<BankType> {
    /// Calls func(bank, first slot, slots) for each bank a query's slots are in, from its first bank along the banks'
    /// next_bank. A bank's next_bank is read before func runs, and only when the query continues.
    pub fn for_each_bank_of(
        &mut self,
        query: &HostQueryBase,
        mut func: impl FnMut(&mut BankType, usize, usize),
    ) {
        let mut size_slots = query.size_slots;
        if size_slots == 0 {
            return;
        }
        let mut bank_id = query.start_bank_id as usize;
        let banks_set = query.size_banks as usize;
        let mut start_slot = query.start_slot;
        for i in 0..banks_set {
            let the_bank = self.get_bank(bank_id);
            let amount = (the_bank.size() - start_slot).min(size_slots);
            let next_id = if i + 1 < banks_set { the_bank.next_bank() - 1 } else { 0 };
            func(the_bank, start_slot, amount);
            bank_id = next_id;
            start_slot = 0;
            size_slots -= amount;
        }
    }
}
