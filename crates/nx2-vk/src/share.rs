//! The picture for a window that draws with OpenGL, without a copy through the processor's memory: it goes to buffers
//! of the card that the window imports once. Ported from xbemu's `xb-gpu` (`share.rs`), whose protocol this is.
//!
//! What the window does with a picture in buffer B: it waits on `ready(B)` once before it first reads it. When it shows
//! something else after it, it signals `released(B)` once. When it gets new buffers, it drops all it had and signals nothing.
//! The renderer writes only to a buffer that is not the one handed out last, and waits on `released` first when it handed
//! that buffer out before.

#[cfg(unix)]
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::{Mutex, MutexGuard, TryLockError, Weak};
use std::time::{Duration, Instant};

#[cfg(unix)]
use ash::khr;
use ash::vk;

#[cfg(unix)]
use crate::gpu::Named;
use crate::gpu::{Error, Gpu};
use crate::{Inner, SHOWN};

/// One buffer of the card, for whoever shows pictures. Whoever imports a descriptor owns it then.
#[derive(Debug)]
pub struct SharedBuffer {
    /// Its number. None is used twice.
    pub id: u32,
    /// The memory, an allocation of its own, as an opaque file descriptor.
    #[cfg(unix)]
    pub memory: OwnedFd,
    /// The size of the allocation.
    pub allocation: u64,
    /// The size of the buffer, which starts at the start of the memory.
    pub size: u64,
    /// Signalled by the card when a picture is in the buffer.
    #[cfg(unix)]
    pub ready: OwnedFd,
    /// Signalled by the window when it does not read the buffer any more.
    #[cfg(unix)]
    pub released: OwnedFd,
}

/// A picture in a [`SharedBuffer`]: red, green, blue and alpha, a byte each, from the top left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedPicture {
    /// [`SharedBuffer::id`].
    pub id: u32,
    /// Width and height in pixels.
    pub size: [u32; 2],
    /// Bytes from one row to the next.
    pub stride: u32,
}

/// What [`Pictures::shared`] gives.
#[derive(Debug, Default)]
pub struct Shared {
    /// New buffers in place of all before, when there are any.
    pub buffers: Vec<SharedBuffer>,
    /// The new picture, or `None` when it is still the same.
    pub picture: Option<SharedPicture>,
    /// The new picture's pixels, when they were asked for.
    pub pixels: Option<nx2_gpu::Frame>,
}

const BUFFERS: usize = 3;

pub const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::TRANSFER_DST.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw(),
);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Turn {
    /// Never handed out.
    #[cfg_attr(not(unix), allow(dead_code))]
    Fresh,
    /// Handed out last.
    Shown,
    /// Handed out before that: `released` is signalled.
    Released,
}

struct Slot {
    id: u32,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    ready: vk::Semaphore,
    released: vk::Semaphore,
    turn: Turn,
    /// When it was handed out last.
    handed: u64,
}

impl Slot {
    /// The card is done with it, and nobody else uses it.
    fn destroy(self, gpu: &Gpu) {
        // SAFETY: what the callers see to, and it is destroyed once, as it is moved here.
        unsafe {
            gpu.device.destroy_buffer(self.buffer, None);
            gpu.device.free_memory(self.memory, None);
            gpu.device.destroy_semaphore(self.ready, None);
            gpu.device.destroy_semaphore(self.released, None);
        }
    }
}

/// The buffers.
#[derive(Default)]
pub struct Shares {
    slots: Vec<Slot>,
    /// Earlier ones, with how many more pictures they are kept: the window shows one of them until it has the new ones.
    retired: Vec<(Slot, u32)>,
    unsent: Vec<SharedBuffer>,
    last_id: u32,
    handed: u64,
    /// The number of the picture that was handed out last.
    last: u64,
}

impl Shares {
    pub fn close(self, gpu: &Gpu) {
        let old = self.retired.into_iter().map(|(slot, _)| slot);
        self.slots.into_iter().chain(old).for_each(|slot| slot.destroy(gpu));
    }

    /// The buffer with a number, its `ready` and its `released`.
    #[cfg(test)]
    pub fn of(&self, id: u32) -> (vk::Buffer, vk::Semaphore, vk::Semaphore) {
        let slot = self.slots.iter().find(|slot| slot.id == id).expect("one of the buffers");
        (slot.buffer, slot.ready, slot.released)
    }

    /// Buffers of at least `size` bytes.
    fn fit(&mut self, gpu: &Gpu, size: u64) -> Result<(), Error> {
        if self.slots.first().is_some_and(|slot| slot.size >= size) {
            return Ok(());
        }
        let mut slots = Vec::new();
        let mut buffers = Vec::new();
        for _ in 0..BUFFERS {
            self.last_id += 1;
            match slot(gpu, self.last_id, size) {
                Ok((slot, buffer)) => {
                    slots.push(slot);
                    buffers.push(buffer);
                }
                Err(why) => {
                    slots.into_iter().for_each(|slot| slot.destroy(gpu));
                    return Err(why);
                }
            }
        }
        let old = std::mem::replace(&mut self.slots, slots);
        self.retired.extend(old.into_iter().map(|slot| (slot, 2)));
        self.unsent = buffers;
        Ok(())
    }

    /// One that was never handed out, or the one that is back the longest.
    fn pick(&self) -> Option<usize> {
        let free = |index: &usize| self.slots[*index].turn != Turn::Shown;
        (0..self.slots.len()).filter(free).min_by_key(|&index| self.slots[index].handed)
    }

    fn hand_out(&mut self, index: usize) {
        self.handed += 1;
        for slot in self.slots.iter_mut().filter(|slot| slot.turn == Turn::Shown) {
            slot.turn = Turn::Released;
        }
        self.slots[index].turn = Turn::Shown;
        self.slots[index].handed = self.handed;
    }
}

/// Runs its functions in reverse order unless it is told that all went well.
#[cfg(unix)]
struct Undo<'a>(Vec<Box<dyn FnOnce() + 'a>>);

#[cfg(unix)]
impl Drop for Undo<'_> {
    fn drop(&mut self) {
        while let Some(f) = self.0.pop() {
            f();
        }
    }
}

#[cfg(not(unix))]
fn slot(_gpu: &Gpu, _id: u32, _size: u64) -> Result<(Slot, SharedBuffer), Error> {
    Err(Error::NoMemoryType("other programs"))
}

#[cfg(unix)]
fn slot(gpu: &Gpu, id: u32, size: u64) -> Result<(Slot, SharedBuffer), Error> {
    let Some(outside) = &gpu.outside else { return Err(Error::NoMemoryType("other programs")) };
    let device = &gpu.device;
    let mut undo = Undo(Vec::new());
    let opaque = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(opaque);
    let info = vk::BufferCreateInfo::default().size(size).usage(USAGE).push_next(&mut external);
    // SAFETY: the structures are complete and live until the call returns. So for all calls below. What is made is
    // destroyed by `undo`, or belongs to the result.
    let buffer = unsafe { device.create_buffer(&info, None) }.named("vkCreateBuffer")?;
    // SAFETY: nothing uses it yet. So for the others in `undo`.
    undo.0.push(Box::new(move || unsafe { device.destroy_buffer(buffer, None) }));
    // SAFETY: the buffer was just made.
    let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let types = &gpu.memory.memory_types[..gpu.memory.memory_type_count as usize];
    let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    let fits = |(index, kind): (usize, &vk::MemoryType)| {
        needs.memory_type_bits >> index & 1 == 1 && kind.property_flags.contains(local)
    };
    let kind =
        types.iter().enumerate().position(fits).ok_or(Error::NoMemoryType("other programs"))?;
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
    let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(opaque);
    let info = vk::MemoryAllocateInfo::default()
        .allocation_size(needs.size)
        .memory_type_index(kind as u32)
        .push_next(&mut dedicated)
        .push_next(&mut export);
    // SAFETY: as above.
    let memory = unsafe { device.allocate_memory(&info, None) }.named("vkAllocateMemory")?;
    // SAFETY: as above.
    undo.0.push(Box::new(move || unsafe { device.free_memory(memory, None) }));
    // SAFETY: the memory was made for this buffer.
    unsafe { device.bind_buffer_memory(buffer, memory, 0) }.named("vkBindBufferMemory")?;
    let info = vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(opaque);
    // SAFETY: the memory can be exported so, and the descriptor is a new one that is ours.
    let shared = unsafe {
        OwnedFd::from_raw_fd(outside.memory.get_memory_fd(&info).named("vkGetMemoryFdKHR")?)
    };
    let mut semaphore = || {
        let opaque = vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;
        let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(opaque);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut export);
        // SAFETY: as above.
        let made = unsafe { device.create_semaphore(&info, None) }.named("vkCreateSemaphore")?;
        // SAFETY: as above.
        undo.0.push(Box::new(move || unsafe { device.destroy_semaphore(made, None) }));
        let info = vk::SemaphoreGetFdInfoKHR::default().semaphore(made).handle_type(opaque);
        // SAFETY: as for the memory.
        let fd = unsafe {
            let fd = outside.semaphore.get_semaphore_fd(&info).named("vkGetSemaphoreFdKHR")?;
            OwnedFd::from_raw_fd(fd)
        };
        Ok::<_, Error>((made, fd))
    };
    let ((ready, ready_fd), (released, released_fd)) = (semaphore()?, semaphore()?);
    std::mem::take(&mut undo.0);
    let allocation = needs.size;
    Ok((
        Slot { id, buffer, memory, size, ready, released, turn: Turn::Fresh, handed: 0 },
        SharedBuffer {
            id,
            memory: shared,
            allocation,
            size,
            ready: ready_fd,
            released: released_fd,
        },
    ))
}

/// What Vulkan needs to share with others.
pub struct Outside {
    #[cfg(unix)]
    pub memory: khr::external_memory_fd::Device,
    #[cfg(unix)]
    pub semaphore: khr::external_semaphore_fd::Device,
    /// The device's and the driver's, for others to find the same.
    pub uuids: [[u8; 16]; 2],
}

/// For how long a window's thread waits for the renderer. The driver compiles large programs for many seconds, with the
/// renderer's lock held, and a window has to answer all that time.
const SOON: Duration = Duration::from_millis(4);

fn lock_soon(inner: &Mutex<Inner>) -> Option<MutexGuard<'_, Inner>> {
    let start = Instant::now();
    loop {
        match inner.try_lock() {
            Ok(inner) => return Some(inner),
            Err(TryLockError::Poisoned(inner)) => return Some(inner.into_inner()),
            Err(TryLockError::WouldBlock) if start.elapsed() > SOON => return None,
            Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_micros(50)),
        }
    }
}

/// The pictures of a renderer, for the thread of a window. It can outlive the renderer. Nothing here waits long.
#[derive(Clone)]
pub struct Pictures {
    pub(crate) inner: Weak<Mutex<Inner>>,
    pub(crate) gpu: Weak<Gpu>,
}

impl Pictures {
    /// The UUIDs of the device and of its driver, when it can share pictures.
    #[must_use]
    pub fn uuids(&self) -> Option<[[u8; 16]; 2]> {
        self.gpu.upgrade()?.outside.as_ref().map(|outside| outside.uuids)
    }

    /// How many programs were made for the card, and for how long the one that is made now is in work.
    #[must_use]
    pub fn making(&self) -> (u64, Option<Duration>) {
        self.gpu.upgrade().map(|gpu| gpu.making.now()).unwrap_or_default()
    }

    /// Why nothing is drawn any more, once that is so.
    #[must_use]
    pub fn failure(&self) -> Option<Error> {
        self.gpu.upgrade()?.failure().cloned()
    }

    /// The newest picture in a buffer, with the buffers when they are new. The window does what the module says. While the
    /// renderer is busy there is nothing new. `pixels` asks for the new picture's pixels too, which waits for the card. After
    /// this call the renderer can be busy again, for longer than anyone waits for [`Pictures::read`].
    pub fn shared(&self, pixels: bool) -> Result<Shared, Error> {
        let Some(inner) = self.inner.upgrade() else { return Ok(Shared::default()) };
        let Some(mut inner) = lock_soon(&inner) else { return Ok(Shared::default()) };
        let mut shared = inner.share()?;
        if pixels && shared.picture.is_some() {
            inner.run("reading the picture back", |inner| {
                shared.pixels = inner.read_frame()?;
                Ok(())
            });
        }
        Ok(shared)
    }

    /// The newest picture through the processor's memory. `None` without one, or while the renderer is busy.
    pub fn read(&self) -> Option<nx2_gpu::Frame> {
        let inner = self.inner.upgrade()?;
        let mut frame = None;
        lock_soon(&inner)?.run("reading the picture back", |inner| {
            frame = inner.read_frame()?;
            Ok(())
        });
        frame
    }
}

impl Inner {
    fn share(&mut self) -> Result<Shared, Error> {
        let Some(shown) = &self.shown else { return Ok(Shared::default()) };
        if self.shares.last == self.pictures {
            return Ok(Shared::default());
        }
        let (image, size) = (shown.image, [shown.width, shown.height]);
        // Where every driver can start a row.
        let stride = (size[0] * 4).next_multiple_of(256);
        let shares = &mut self.shares;
        shares.fit(&self.gpu, u64::from(stride) * u64::from(size[1]))?;
        let index = shares.pick().expect("only one of them is shown");
        let slot = &shares.slots[index];
        let (id, buffer) = (slot.id, slot.buffer);
        let copy = [vk::BufferImageCopy::default()
            .buffer_row_length(stride / 4)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D { width: size[0], height: size[1], depth: 1 })];
        debug_assert_eq!(SHOWN, vk::Format::R8G8B8A8_UNORM);
        let barrier = move |from, to, before, after| {
            [vk::BufferMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(before)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(after)
                .src_queue_family_index(from)
                .dst_queue_family_index(to)
                .buffer(buffer)
                .size(vk::WHOLE_SIZE)]
        };
        let (ours, outside) = (self.gpu.family, vk::QUEUE_FAMILY_EXTERNAL);
        let (none, written) = (vk::AccessFlags2::NONE, vk::AccessFlags2::TRANSFER_WRITE);
        let is_back = slot.turn == Turn::Released;
        // SAFETY: the image was made for copies from it and is in that layout since its blit, whose barrier was for all
        // commands after it. The buffer has room for all rows, and the window does not use it: the submission waits
        // for that below. Both live until the work is done.
        self.recorder.push(move |on| unsafe {
            let (device, commands) = (&on.gpu.device, on.commands);
            if is_back {
                let take = barrier(outside, ours, none, written);
                let info = vk::DependencyInfo::default().buffer_memory_barriers(&take);
                device.cmd_pipeline_barrier2(commands, &info);
            }
            let layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            device.cmd_copy_image_to_buffer(commands, image, layout, buffer, &copy);
            let give = barrier(ours, outside, written, none);
            let info = vk::DependencyInfo::default().buffer_memory_barriers(&give);
            device.cmd_pipeline_barrier2(commands, &info);
        })?;
        let released = (slot.turn == Turn::Released).then_some(slot.released);
        self.recorder.submit_with(released, Some(slot.ready))?;
        shares.hand_out(index);
        shares.last = self.pictures;
        shares.retired.iter_mut().for_each(|(_, left)| *left -= 1);
        if shares.retired.iter().any(|(_, left)| *left == 0) {
            self.recorder.finish()?;
            for (slot, _) in shares.retired.extract_if(.., |(_, left)| *left == 0) {
                slot.destroy(&self.gpu);
            }
        }
        let buffers = std::mem::take(&mut shares.unsent);
        Ok(Shared { buffers, picture: Some(SharedPicture { id, size, stride }), pixels: None })
    }
}
