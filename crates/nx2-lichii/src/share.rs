//! The picture for a window that draws with OpenGL, without a copy through the processor's memory: it goes to buffers
//! of the card that the window imports once. Ported from nx2-vk's `share.rs`, which is from xbemu's `xb-gpu`, whose protocol
//! this is. It takes the place of the swapchain that Lichii's present manager copies a frame to.
//!
//! What the window does with a picture in buffer B: it waits on `ready(B)` once before it first reads it. When it shows
//! something else after it, it signals `released(B)` once. When it gets new buffers, it drops all it had and signals nothing.
//! The renderer writes only to a buffer that is not the one handed out last, and waits on `released` first when it handed
//! that buffer out before.
//
// SPDX-License-Identifier: GPL-3.0-or-later

#[cfg(unix)]
use std::ffi::CStr;
#[cfg(unix)]
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError, Weak};
use std::time::{Duration, Instant};

#[cfg(unix)]
use ash::khr;
use ash::vk;
use nx2_gpu::Frame;

#[cfg(unix)]
use crate::renderer::Named;
use crate::renderer::{Error, Inner};
use crate::renderer_vulkan::present::util::download_color_image;
use crate::renderer_vulkan::vk_scheduler::SubmitWatch;
use crate::vulkan_common::vulkan_device::Device;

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
    pub pixels: Option<Frame>,
}

const BUFFERS: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Turn {
    /// Never handed out.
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
    fn destroy(self, device: &Device) {
        // SAFETY: what the callers see to, and it is destroyed once, as it is moved here.
        unsafe {
            let device = &device.get_dispatch_loader().device;
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
            device.destroy_semaphore(self.ready, None);
            device.destroy_semaphore(self.released, None);
        }
    }
}

/// The buffers.
#[derive(Default)]
pub(crate) struct Shares {
    slots: Vec<Slot>,
    /// Earlier ones, with how many more pictures they are kept and the last GPU tick that used
    /// them: destroyed once the window has moved on and the GPU tick has completed (no finish stall).
    retired: Vec<(Slot, u32, u64)>,
    unsent: Vec<SharedBuffer>,
    last_id: u32,
    handed: u64,
    /// The number of the picture that was staged or handed out last.
    last: u64,
    /// Slot index currently staged in `Side::mailbox` awaiting window pickup.
    pending_slot: Option<usize>,
    /// Last GPU tick that wrote into each current slot (for async retirement on resize).
    last_tick: u64,
}

impl Shares {
    pub(crate) fn close(self, device: &Device) {
        let old = self.retired.into_iter().map(|(slot, _, _)| slot);
        self.slots.into_iter().chain(old).for_each(|slot| slot.destroy(device));
    }

    /// Applies any window slot pickup that happened outside the `Inner` lock.
    fn sync_taken(&mut self, taken_slot: Option<usize>) {
        if let Some(index) = taken_slot {
            if index < self.slots.len() {
                self.hand_out(index);
            }
            if self.pending_slot == Some(index) {
                self.pending_slot = None;
            }
        }
    }

    /// Buffers of at least `size` bytes.
    fn fit(&mut self, device: &Device, outside: &Outside, size: u64) -> Result<(), Error> {
        if self.slots.first().is_some_and(|slot| slot.size >= size) {
            return Ok(());
        }
        let mut slots = Vec::new();
        let mut buffers = Vec::new();
        for _ in 0..BUFFERS {
            self.last_id += 1;
            match slot(device, outside, self.last_id, size) {
                Ok((slot, buffer)) => {
                    slots.push(slot);
                    buffers.push(buffer);
                }
                Err(why) => {
                    slots.into_iter().for_each(|slot| slot.destroy(device));
                    return Err(why);
                }
            }
        }
        let old = std::mem::replace(&mut self.slots, slots);
        let retire_tick = self.last_tick;
        self.retired.extend(old.into_iter().map(|slot| (slot, 2, retire_tick)));
        self.pending_slot = None;
        self.unsent = buffers;
        Ok(())
    }

    /// One that was never handed out, or the one that is back the longest.
    fn pick(&self) -> Option<usize> {
        let free = |index: &usize| {
            self.slots[*index].turn != Turn::Shown && self.pending_slot != Some(*index)
        };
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
fn slot(
    _device: &Device,
    _outside: &Outside,
    _id: u32,
    _size: u64,
) -> Result<(Slot, SharedBuffer), Error> {
    Err(Error::NoMemoryType("other programs"))
}

#[cfg(unix)]
fn slot(
    device: &Device,
    outside: &Outside,
    id: u32,
    size: u64,
) -> Result<(Slot, SharedBuffer), Error> {
    let physical = device.get_physical();
    // SAFETY: the physical device is one of this instance, which is alive.
    let memory =
        unsafe { physical.dispatch().instance.get_physical_device_memory_properties(*physical) };
    let device = &device.get_dispatch_loader().device;
    let mut undo = Undo(Vec::new());
    let opaque = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(opaque);
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC)
        .push_next(&mut external);
    // SAFETY: the structures are complete and live until the call returns. So for all calls below. What is made is
    // destroyed by `undo`, or belongs to the result.
    let buffer = unsafe { device.create_buffer(&info, None) }.named("vkCreateBuffer")?;
    // SAFETY: nothing uses it yet. So for the others in `undo`.
    undo.0.push(Box::new(move || unsafe { device.destroy_buffer(buffer, None) }));
    // SAFETY: the buffer was just made.
    let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let types = memory.memory_types_as_slice();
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
pub(crate) struct Outside {
    #[cfg(unix)]
    memory: khr::external_memory_fd::Device,
    #[cfg(unix)]
    semaphore: khr::external_semaphore_fd::Device,
    /// The device's and the driver's, for others to find the same.
    uuids: [[u8; 16]; 2],
}

impl Outside {
    /// `None` when the device was not made with the extensions for this.
    #[cfg(unix)]
    fn new(device: &Device) -> Option<Self> {
        let dld = device.get_dispatch_loader();
        let instance = &dld.instance.instance;
        // SAFETY: the device is of this instance, and the name ends in 0. A device gives no function of an extension that it
        // was not made with.
        let has = |name: &CStr| unsafe {
            instance.get_device_proc_addr(dld.device.handle(), name.as_ptr()).is_some()
        };
        if !has(c"vkGetMemoryFdKHR") || !has(c"vkGetSemaphoreFdKHR") {
            return None;
        }
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        device.get_physical().get_properties2(&mut properties);
        Some(Self {
            memory: khr::external_memory_fd::Device::new(instance, &dld.device),
            semaphore: khr::external_semaphore_fd::Device::new(instance, &dld.device),
            uuids: [id.device_uuid, id.driver_uuid],
        })
    }

    #[cfg(not(unix))]
    fn new(_device: &Device) -> Option<Self> {
        None
    }
}

struct ReadyShare {
    buffers: Vec<SharedBuffer>,
    picture: SharedPicture,
    submit_tick: u64,
    slot_index: usize,
    picture_serial: u64,
}

#[derive(Default)]
struct PresentMailbox {
    ready: Option<ReadyShare>,
    last_taken: u64,
    taken_slot: Option<usize>,
}

/// What can be asked while the renderer is busy, without touching the global `Inner` mutex.
/// Holds zero owning Vulkan handles so `Pictures` outliving `VulkanRenderer` never keeps
/// `VkDevice` alive past `vkDestroyInstance`.
pub(crate) struct Side {
    outside: Option<Outside>,
    submit_watch: Arc<SubmitWatch>,
    window_active: AtomicBool,
    pictures_count: AtomicU64,
    mailbox: Mutex<PresentMailbox>,
}

impl Side {
    pub(crate) fn new(device: &Device, submit_watch: Arc<SubmitWatch>) -> Self {
        Self {
            outside: Outside::new(device),
            submit_watch,
            window_active: AtomicBool::new(false),
            pictures_count: AtomicU64::new(0),
            mailbox: Mutex::new(PresentMailbox::default()),
        }
    }

    pub(crate) fn close(&self) {
        self.submit_watch.close();
        let mut mailbox = self.mailbox.lock().unwrap_or_else(PoisonError::into_inner);
        mailbox.ready = None;
    }

    pub(crate) fn note_presented(&self, picture_serial: u64) {
        self.pictures_count.store(picture_serial, Ordering::Release);
    }

    pub(crate) fn is_window_active(&self) -> bool {
        self.outside.is_some() && self.window_active.load(Ordering::Acquire)
    }

    fn take_ready(&self) -> Option<ReadyShare> {
        let mut mailbox = self.mailbox.lock().unwrap_or_else(PoisonError::into_inner);
        let ready = mailbox.ready.take()?;
        mailbox.last_taken = ready.picture_serial;
        mailbox.taken_slot = Some(ready.slot_index);
        Some(ready)
    }
}

/// For how long a window's thread waits for the renderer on the cold fallback path.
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
    pub(crate) side: Arc<Side>,
}

impl Pictures {
    /// The UUIDs of the device and of its driver, when it can share pictures.
    #[must_use]
    pub fn uuids(&self) -> Option<[[u8; 16]; 2]> {
        self.side.outside.as_ref().map(|outside| outside.uuids)
    }

    /// How many programs were made for the card, and for how long the one that is made now is in work. Lichii's pipeline cache
    /// does not say, so this is nothing.
    #[must_use]
    pub fn making(&self) -> (u64, Option<Duration>) {
        (0, None)
    }

    /// Why nothing is drawn any more. Never: see [`VulkanRenderer::failure`](crate::VulkanRenderer::failure).
    #[must_use]
    pub fn failure(&self) -> Option<Error> {
        None
    }

    /// The newest picture in a buffer, with the buffers when they are new. Steady-state frames
    /// pop directly from `Side::mailbox` without ever locking the global `Inner` mutex, and wait
    /// for queue submission outside the lock so the GPU thread never stalls on `wait_worker()`.
    pub fn shared(&self, pixels: bool) -> Result<Shared, Error> {
        if self.side.outside.is_none() {
            return Err(Error::NoMemoryType("other programs"));
        }
        self.side.window_active.store(true, Ordering::Release);
        if let Some(ready) = self.side.take_ready() {
            self.side.submit_watch.wait_queue_submitted(ready.submit_tick);
            let read_pixels = if pixels {
                self.inner.upgrade().and_then(|inner| lock_soon(&inner)?.read_frame())
            } else {
                None
            };
            return Ok(Shared {
                buffers: ready.buffers,
                picture: Some(ready.picture),
                pixels: read_pixels,
            });
        }
        // Fast exit when no new picture was presented since the last one taken.
        let last_taken =
            self.side.mailbox.lock().unwrap_or_else(PoisonError::into_inner).last_taken;
        if self.side.pictures_count.load(Ordering::Acquire) == last_taken {
            return Ok(Shared::default());
        }
        // Cold path (first frame bootstrap or a static frame produced while previous was unconsumed).
        let Some(inner) = self.inner.upgrade() else { return Ok(Shared::default()) };
        let Some(mut inner) = lock_soon(&inner) else { return Ok(Shared::default()) };
        inner.stage_share_into_mailbox()?;
        let read_pixels = if pixels { inner.read_frame() } else { None };
        drop(inner);
        let Some(ready) = self.side.take_ready() else {
            return Ok(Shared::default());
        };
        self.side.submit_watch.wait_queue_submitted(ready.submit_tick);
        Ok(Shared { buffers: ready.buffers, picture: Some(ready.picture), pixels: read_pixels })
    }

    /// The newest picture through the processor's memory. `None` without one, or while the renderer is busy.
    pub fn read(&self) -> Option<Frame> {
        let inner = self.inner.upgrade()?;
        let mut inner = lock_soon(&inner)?;
        inner.read_frame()
    }
}

impl Inner {
    /// Stages the newest presented frame into `Side::mailbox` without blocking on `wait_worker()`
    /// or `scheduler.finish()`. Called from `VulkanRenderer::present()` on the GPU thread whenever
    /// a window is actively consuming frames, and from `Pictures::shared()` on cold bootstrap.
    pub(crate) fn stage_share_into_mailbox(&mut self) -> Result<(), Error> {
        let Self { renderer, shares, side, pictures, .. } = self;
        let device = &renderer.device;
        let rasterizer = &mut renderer.rasterizer;
        {
            let mut mailbox = side.mailbox.lock().unwrap_or_else(PoisonError::into_inner);
            let taken = mailbox.taken_slot.take();
            shares.sync_taken(taken);
            if mailbox.ready.is_some() {
                return Ok(());
            }
        }
        // Destroy any retired resize slots whose GPU tick has finished (zero `finish()` stall).
        shares.retired.retain_mut(|(_, left, _)| {
            *left = left.saturating_sub(1);
            true
        });
        let mut ready_to_destroy = Vec::new();
        let mut idx = 0;
        while idx < shares.retired.len() {
            if shares.retired[idx].1 == 0 && rasterizer.scheduler.is_free(shares.retired[idx].2) {
                ready_to_destroy.push(shares.retired.swap_remove(idx).0);
            } else {
                idx += 1;
            }
        }
        for old_slot in ready_to_destroy {
            old_slot.destroy(device);
        }

        let Some(frame) = renderer.present_manager.shown_frame() else {
            return Ok(());
        };
        if shares.last == *pictures {
            return Ok(());
        }
        let Some(outside) = &side.outside else {
            return Err(Error::NoMemoryType("other programs"));
        };
        let (image, size) = (*frame.image, [frame.width, frame.height]);
        // Where every driver can start a row.
        let stride = (size[0] * 4).next_multiple_of(256);
        shares.fit(device, outside, u64::from(stride) * u64::from(size[1]))?;
        let Some(index) = shares.pick() else {
            return Ok(());
        };
        let slot = &shares.slots[index];
        let (id, buffer) = (slot.id, slot.buffer);
        let barrier = move |from, to, before, after| {
            vk::BufferMemoryBarrier::default()
                .src_access_mask(before)
                .dst_access_mask(after)
                .src_queue_family_index(from)
                .dst_queue_family_index(to)
                .buffer(buffer)
                .size(vk::WHOLE_SIZE)
        };
        let (ours, others) = (device.get_graphics_family(), vk::QUEUE_FAMILY_EXTERNAL);
        let (none, written) = (vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE);
        let is_back = slot.turn == Turn::Released;
        let released = if is_back { slot.released } else { vk::Semaphore::null() };
        let ready = slot.ready;

        rasterizer.scheduler.request_outside_render_pass_operation_context();
        rasterizer.scheduler.record(move |cmdbuf| {
            let transfer = vk::PipelineStageFlags::TRANSFER;
            let no_flags = vk::DependencyFlags::empty();
            if is_back {
                // Behind the stages of the submission that wait for `released`.
                cmdbuf.pipeline_barrier_buffer(
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    transfer,
                    no_flags,
                    &barrier(others, ours, none, written),
                );
            }
            let extent = vk::Extent3D { width: size[0], height: size[1], depth: 1 };
            download_color_image(cmdbuf, image, buffer, extent, stride / 4);
            cmdbuf.pipeline_barrier_buffer(
                transfer,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                no_flags,
                &barrier(ours, others, written, none),
            );
        });
        let tick =
            rasterizer.scheduler.flush_semaphores(&mut rasterizer.state_tracker, ready, released);
        frame.present_done = tick;
        shares.last_tick = tick;
        shares.pending_slot = Some(index);
        shares.last = *pictures;
        let buffers = std::mem::take(&mut shares.unsent);
        let mut mailbox = side.mailbox.lock().unwrap_or_else(PoisonError::into_inner);
        mailbox.ready = Some(ReadyShare {
            buffers,
            picture: SharedPicture { id, size, stride },
            submit_tick: tick,
            slot_index: index,
            picture_serial: *pictures,
        });
        Ok(())
    }
}
