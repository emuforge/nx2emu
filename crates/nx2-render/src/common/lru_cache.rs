//! `common/lru_cache.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! The links between items are numbers in the pool, in place of pointers.

use std::collections::VecDeque;

struct Item<ObjectType> {
    obj: ObjectType,
    tick: u64,
    next: Option<usize>,
    prev: Option<usize>,
}

pub struct LeastRecentlyUsedCache<ObjectType> {
    item_pool: Vec<Item<ObjectType>>,
    free_items: VecDeque<usize>,
    first_item: Option<usize>,
    last_item: Option<usize>,
}

impl<ObjectType> Default for LeastRecentlyUsedCache<ObjectType> {
    fn default() -> Self {
        Self {
            item_pool: Vec::new(),
            free_items: VecDeque::new(),
            first_item: None,
            last_item: None,
        }
    }
}

impl<ObjectType: Copy> LeastRecentlyUsedCache<ObjectType> {
    pub fn insert(&mut self, obj: ObjectType, tick: u64) -> usize {
        let new_id = self.build(obj, tick);
        self.attach(new_id);
        new_id
    }

    pub fn touch(&mut self, id: usize, tick: u64) {
        let item = &mut self.item_pool[id];
        if item.tick >= tick {
            return;
        }
        item.tick = tick;
        if Some(id) == self.last_item {
            return;
        }
        self.detach(id);
        self.attach(id);
    }

    pub fn free(&mut self, id: usize) {
        self.detach(id);
        let item = &mut self.item_pool[id];
        item.prev = None;
        item.next = None;
        self.free_items.push_back(id);
    }

    /// `func` ends the walk by returning true.
    pub fn for_each_item_below(&self, tick: u64, mut func: impl FnMut(ObjectType) -> bool) {
        let mut iterator = self.first_item;
        while let Some(id) = iterator {
            let item = &self.item_pool[id];
            if (tick as i64).wrapping_sub(item.tick as i64) < 0 {
                return;
            }
            let next = item.next;
            if func(item.obj) {
                return;
            }
            iterator = next;
        }
    }

    fn build(&mut self, obj: ObjectType, tick: u64) -> usize {
        let item = Item { obj, tick, next: None, prev: None };
        match self.free_items.pop_front() {
            None => {
                self.item_pool.push(item);
                self.item_pool.len() - 1
            }
            Some(item_id) => {
                self.item_pool[item_id] = item;
                item_id
            }
        }
    }

    fn attach(&mut self, id: usize) {
        if self.first_item.is_none() {
            self.first_item = Some(id);
        }
        match self.last_item {
            None => self.last_item = Some(id),
            Some(last) => {
                self.item_pool[id].prev = Some(last);
                self.item_pool[last].next = Some(id);
                self.item_pool[id].next = None;
                self.last_item = Some(id);
            }
        }
    }

    fn detach(&mut self, id: usize) {
        let (prev, next) = (self.item_pool[id].prev, self.item_pool[id].next);
        if let Some(prev) = prev {
            self.item_pool[prev].next = next;
        }
        if let Some(next) = next {
            self.item_pool[next].prev = prev;
        }
        if Some(id) == self.first_item {
            self.first_item = next;
            if let Some(first) = self.first_item {
                self.item_pool[first].prev = None;
            }
        }
        if Some(id) == self.last_item {
            self.last_item = prev;
            if let Some(last) = self.last_item {
                self.item_pool[last].next = None;
            }
        }
    }
}
