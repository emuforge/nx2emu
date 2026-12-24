//! How long the card takes for what, for the developer tool. Off, it costs a comparison for each kind of work.
//!
//! A time stamp is written each time the work becomes one of another kind, when all commands before it are done. What
//! runs at the same time as the end of the work before counts there, so a kind can have a little less than it takes alone.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use ash::vk;

/// Stamps for one submission. What comes after them counts as the last kind.
const STAMPS: u32 = 4096;

/// The commands of one submission.
struct Stamped {
    pool: vk::QueryPool,
    /// What began at each stamp but the last.
    kinds: Vec<String>,
}

/// How often there was some work of a kind, and how long all of it took.
pub type Sums = BTreeMap<String, (u64, Duration)>;

/// See the module.
#[derive(Default)]
pub struct Times {
    /// Nanoseconds of one step of the card's clock, and the bits that it has.
    clock: Option<(f64, u64)>,
    kind: String,
    current: Option<Stamped>,
    flying: VecDeque<(u64, Stamped)>,
    idle: Vec<vk::QueryPool>,
    all: Arc<Mutex<Sums>>,
}

impl Times {
    pub fn new(all: Arc<Mutex<Sums>>) -> Self {
        Self { all, ..Self::default() }
    }

    /// With the time of one step of the card's clock in nanoseconds, and how many bits of it count. `None` turns it off.
    pub fn turn_on(&mut self, clock: Option<(f32, u32)>) {
        let clock = clock.filter(|(_, bits)| *bits != 0);
        self.clock = clock.map(|(step, bits)| (f64::from(step), u64::MAX >> (64 - bits.min(64))));
    }

    pub fn is_on(&self) -> bool {
        self.clock.is_some()
    }

    fn stamp(device: &ash::Device, commands: vk::CommandBuffer, pool: vk::QueryPool, at: usize) {
        let all = vk::PipelineStageFlags2::ALL_COMMANDS;
        // SAFETY: the pool has a place for it, which these commands have reset before.
        unsafe { device.cmd_write_timestamp2(commands, all, pool, at as u32) };
    }

    /// The first commands of a submission.
    pub fn begin(&mut self, device: &ash::Device, commands: vk::CommandBuffer) {
        if !self.is_on() {
            return;
        }
        let pool = self.idle.pop().or_else(|| {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(STAMPS);
            // SAFETY: a plain call.
            unsafe { device.create_query_pool(&info, None) }.ok()
        });
        let Some(pool) = pool else { return };
        // SAFETY: the card is done with the pool, and no rendering is open yet.
        unsafe { device.cmd_reset_query_pool(commands, pool, 0, STAMPS) };
        Self::stamp(device, commands, pool, 0);
        self.current = Some(Stamped { pool, kinds: vec![self.kind.clone()] });
    }

    /// The commands from here on are of this kind. No rendering is open.
    pub fn mark(&mut self, device: &ash::Device, commands: vk::CommandBuffer, kind: String) {
        self.kind = kind;
        if let Some(current) = &mut self.current
            && current.kinds.last() != Some(&self.kind)
            && current.kinds.len() + 1 < STAMPS as usize
        {
            Self::stamp(device, commands, current.pool, current.kinds.len());
            current.kinds.push(self.kind.clone());
        }
    }

    /// The last command of a submission.
    pub fn end(&mut self, device: &ash::Device, commands: vk::CommandBuffer, count: u64) {
        if let Some(current) = self.current.take() {
            Self::stamp(device, commands, current.pool, current.kinds.len());
            self.flying.push_back((count, current));
        }
    }

    /// Adds up the submissions up to `done`.
    pub fn collect(&mut self, device: &ash::Device, done: u64) {
        let Some((step, bits)) = self.clock else { return };
        while let Some((_, stamped)) = self.flying.pop_front_if(|(count, _)| *count <= done) {
            let mut stamps = vec![0u64; stamped.kinds.len() + 1];
            let flags = vk::QueryResultFlags::TYPE_64;
            // SAFETY: these were written by commands that are done.
            let found =
                unsafe { device.get_query_pool_results(stamped.pool, 0, &mut stamps, flags) };
            self.idle.push(stamped.pool);
            if found.is_err() {
                continue;
            }
            for (kind, ends) in stamped.kinds.into_iter().zip(stamps.windows(2)) {
                let time = (ends[1].wrapping_sub(ends[0]) & bits) as f64 * step;
                let mut all = self.all.lock().unwrap_or_else(PoisonError::into_inner);
                let sum = all.entry(kind).or_default();
                *sum = (sum.0 + 1, sum.1 + Duration::from_nanos(time as u64));
            }
        }
    }

    /// The card is done with everything.
    pub fn close(&mut self, device: &ash::Device) {
        let rest = self.flying.drain(..).map(|(_, stamped)| stamped.pool);
        let current = self.current.take().map(|current| current.pool);
        for pool in rest.chain(self.idle.drain(..)).chain(current) {
            // SAFETY: nothing uses it any more.
            unsafe { device.destroy_query_pool(pool, None) };
        }
    }
}
