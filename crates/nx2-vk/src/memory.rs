//! Memory of the card. Images and buffers get parts of larger blocks.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use ash::vk;

use crate::gpu::{Error, Gpu, MemoryUse, Named};

const BLOCK: u64 = 64 << 20;

/// What memory is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Purpose {
    /// Only the card uses it.
    Card,
    /// The processor writes it, and the card reads it.
    Upload,
    /// The card writes it, and the processor reads it.
    ReadBack,
}

/// A part of a block. It is given back with [`Memory::free`].
#[derive(Debug)]
pub struct Part {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
    block: u32,
    /// Where the processor sees it.
    mapped: Option<*mut u8>,
}

// SAFETY: `mapped` is memory of the driver that any thread may use, and each part is seen by one `Part` only.
unsafe impl Send for Part {}

impl Part {
    /// The bytes, as the processor sees them. Whoever calls this knows that the card does not use `range` meanwhile.
    pub fn bytes(&mut self, range: Range<u64>) -> &mut [u8] {
        assert!(range.start <= range.end && range.end <= self.size, "outside of the part");
        let mapped = self.mapped.expect("memory that the processor sees");
        // SAFETY: the block stays mapped until it is freed, which takes the `Part`. The range was checked, no other
        // `Part` has these bytes, and the callers (`Staging` and `Recorder::read_back`) hand out a range only when the
        // work that uses it is done or not handed in yet. The memory is coherent, which `find_type` asks for.
        unsafe {
            std::slice::from_raw_parts_mut(
                mapped.add(range.start as usize),
                (range.end - range.start) as usize,
            )
        }
    }
}

struct Block {
    memory: vk::DeviceMemory,
    size: u64,
    kind: u32,
    /// For images with the driver's own layout. They and buffers do not share a block, so that the distance that some
    /// cards need between the two never matters.
    image: bool,
    mapped: Option<*mut u8>,
    /// Free parts: start and size.
    free: BTreeMap<u64, u64>,
}

// SAFETY: as for `Part`.
unsafe impl Send for Block {}

impl Block {
    fn take(&mut self, size: u64, align: u64) -> Option<u64> {
        let (start, free, at) = self.free.iter().find_map(|(&start, &free)| {
            let at = start.next_multiple_of(align);
            (at + size <= start + free).then_some((start, free, at))
        })?;
        self.free.remove(&start);
        if at > start {
            self.free.insert(start, at - start);
        }
        if at + size < start + free {
            self.free.insert(at + size, start + free - at - size);
        }
        Some(at)
    }

    fn give(&mut self, mut start: u64, mut size: u64) {
        if let Some((&before, &length)) = self.free.range(..start).next_back()
            && before + length == start
        {
            self.free.remove(&before);
            start = before;
            size += length;
        }
        if let Some(length) = self.free.remove(&(start + size)) {
            size += length;
        }
        self.free.insert(start, size);
    }

    fn is_empty(&self) -> bool {
        self.free.get(&0) == Some(&self.size)
    }
}

/// All blocks.
pub struct Memory {
    gpu: Arc<Gpu>,
    blocks: BTreeMap<u32, Block>,
    next: u32,
    /// Bytes that images and buffers of the card have.
    pub taken: u64,
    /// The most of them that there is, for the tests.
    #[cfg(test)]
    pub most: u64,
}

impl Memory {
    pub fn new(gpu: Arc<Gpu>) -> Self {
        Self {
            gpu,
            blocks: BTreeMap::new(),
            next: 0,
            taken: 0,
            #[cfg(test)]
            most: u64::MAX,
        }
    }

    fn find_type(&self, bits: u32, purpose: Purpose) -> Result<u32, Error> {
        use vk::MemoryPropertyFlags as P;
        let seen = P::HOST_VISIBLE | P::HOST_COHERENT;
        let (wishes, name) = match purpose {
            Purpose::Card => ([P::DEVICE_LOCAL, P::empty()], "images and buffers"),
            Purpose::Upload => ([seen, seen], "uploads"),
            Purpose::ReadBack => ([seen | P::HOST_CACHED, seen], "reading back"),
        };
        let types = self.gpu.memory.memory_types_as_slice();
        let find = |wish: &P| {
            (0..types.len())
                .find(|&i| bits >> i & 1 != 0 && types[i].property_flags.contains(*wish))
        };
        wishes.iter().find_map(find).map(|i| i as u32).ok_or(Error::NoMemoryType(name))
    }

    /// Takes memory for `needs`.
    pub fn take(
        &mut self,
        needs: vk::MemoryRequirements,
        purpose: Purpose,
        image: bool,
    ) -> Result<Part, Error> {
        let kind = self.find_type(needs.memory_type_bits, purpose)?;
        let mapped = purpose != Purpose::Card;
        #[cfg(test)]
        if !mapped && self.taken + needs.size > self.most {
            return Err(Error::Call("a test", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY));
        }
        let part = |id: u32, block: &Block, offset| Part {
            memory: block.memory,
            offset,
            size: needs.size,
            block: id,
            // SAFETY: `offset` is inside of the block, all of which is mapped.
            mapped: block.mapped.map(|mapped| unsafe { mapped.add(offset as usize) }),
        };
        for (&id, block) in &mut self.blocks {
            // On a card with one kind of memory for everything, only some of its blocks are mapped.
            if block.kind == kind
                && block.image == image
                && block.mapped.is_some() == mapped
                && let Some(offset) = block.take(needs.size, needs.alignment)
            {
                self.taken += if mapped { 0 } else { needs.size };
                return Ok(part(id, block, offset));
            }
        }
        // Something large gets a block of its own, which goes when it does.
        let size = if needs.size > BLOCK / 2 { needs.size } else { BLOCK };
        let heap = self.gpu.memory.memory_types[kind as usize].heap_index as usize;
        if size > self.gpu.memory.memory_heaps[heap].size {
            return Err(Error::NoMemoryType("something larger than all of its memory"));
        }
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut info =
            vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(kind);
        if self.gpu.has_addresses() && !image {
            info = info.push_next(&mut flags);
        }
        // SAFETY: `kind` is a memory type of this card.
        let memory =
            unsafe { self.gpu.device.allocate_memory(&info, None) }.named("vkAllocateMemory")?;
        let mapped = if mapped {
            // SAFETY: the type can be mapped, and the block is mapped this one time.
            let mapped = unsafe {
                self.gpu.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            };
            match mapped.named("vkMapMemory") {
                Ok(mapped) => Some(mapped.cast()),
                Err(error) => {
                    // SAFETY: nothing uses it yet.
                    unsafe { self.gpu.device.free_memory(memory, None) };
                    return Err(error);
                }
            }
        } else {
            None
        };
        let mut block =
            Block { memory, size, kind, image, mapped, free: BTreeMap::from([(0, size)]) };
        let offset = block.take(needs.size, needs.alignment).expect("the block is large enough");
        let id = self.next;
        self.next += 1;
        let part = part(id, &block, offset);
        self.blocks.insert(id, block);
        self.taken += if part.mapped.is_some() { 0 } else { part.size };
        Ok(part)
    }

    /// Gives a part back. The card is done with it, and what was bound to it is destroyed.
    #[expect(clippy::needless_pass_by_value, reason = "nobody may use the part any more")]
    pub fn free(&mut self, part: Part) {
        self.taken -= if part.mapped.is_some() { 0 } else { part.size };
        let block = self.blocks.get_mut(&part.block).expect("a part of one of the blocks");
        block.give(part.offset, part.size);
        let (kind, image, mapped) = (block.kind, block.image, block.mapped.is_some());
        // One empty block of a kind stays for the next one.
        let alike = |other: &&Block| {
            (other.kind, other.image, other.mapped.is_some()) == (kind, image, mapped)
                && other.is_empty()
                && other.size == BLOCK
        };
        if block.is_empty()
            && (block.size != BLOCK || self.blocks.values().filter(alike).count() > 1)
        {
            let block = self.blocks.remove(&part.block).expect("it was found above");
            // SAFETY: no part of it is in use.
            unsafe { self.gpu.device.free_memory(block.memory, None) };
        }
    }

    /// What is held and used, with the driver's numbers.
    pub fn report(&self) -> MemoryUse {
        let types = self.gpu.memory.memory_types_as_slice();
        let on_card = |block: &&Block| {
            let flags = types[block.kind as usize].property_flags;
            flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) && block.mapped.is_none()
        };
        let mut out = self.gpu.memory_use();
        for block in self.blocks.values().filter(on_card) {
            out.held += block.size;
            let used = block.size - block.free.values().sum::<u64>();
            out.used += used;
            out.buffers += if block.image { 0 } else { used };
        }
        let staging = self.blocks.values().filter(|block| block.mapped.is_some());
        out.staging = staging.map(|block| block.size).sum();
        out
    }

    /// Frees all blocks. Nothing is bound to them any more.
    pub fn close(&mut self) {
        for (_, block) in std::mem::take(&mut self.blocks) {
            // SAFETY: the caller has destroyed all images and buffers.
            unsafe { self.gpu.device.free_memory(block.memory, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_of_a_block_never_overlap_and_all_of_it_comes_back() {
        let mut block = Block {
            memory: vk::DeviceMemory::null(),
            size: 10_000,
            kind: 0,
            image: false,
            mapped: None,
            free: BTreeMap::from([(0, 10_000)]),
        };
        let mut parts: Vec<(u64, u64)> = Vec::new();
        let mut random = 7u32;
        for _ in 0..5000 {
            random = random.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let value = u64::from(random >> 8);
            if value % 3 == 0 && !parts.is_empty() {
                let (at, size) = parts.swap_remove(value as usize / 3 % parts.len());
                block.give(at, size);
            } else {
                let (size, align) = (value % 900 + 1, 1 << (value % 7));
                if let Some(at) = block.take(size, align) {
                    assert_eq!(at % align, 0);
                    assert!(at + size <= 10_000);
                    assert!(parts.iter().all(|&(a, s)| at + size <= a || a + s <= at));
                    parts.push((at, size));
                }
            }
        }
        for (at, size) in parts {
            block.give(at, size);
        }
        assert!(block.is_empty());
    }
}
