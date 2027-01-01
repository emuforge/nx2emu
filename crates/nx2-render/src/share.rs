//! The picture for a window that draws with OpenGL, without a copy through the processor's memory: it goes to buffers
//! of the card that the window imports once. Ported from nx2-vk's `share.rs`, which is from xbemu's `xb-gpu`, whose protocol
//! this is. It takes the place of the swapchain that the reference present manager copies a frame to.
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
#[cfg(unix)]
use crate::renderer_vulkan::vk_master_semaphore::MasterSemaphore;
use crate::renderer_vulkan::vk_scheduler::SubmitWatch;
use crate::shader_cache::shader_notify::ShaderNotify;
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

/// Linear RGBA8 picture exported as a Linux DRM PRIME DMA-BUF (`DRM_FORMAT_ABGR8888`,
/// `DRM_FORMAT_MOD_LINEAR`) for zero-copy streaming hosts.
#[cfg(unix)]
#[derive(Clone, Debug)]
pub struct DmabufFrame {
    /// Non-zero slot identifier unique across ring reallocations, used with `dmabuf_push` /
    /// `dmabuf_wait` and [`Pictures::mark_dmabuf_released`].
    pub id: u32,
    /// Shared handle keeping the exported Linux DMA-BUF file descriptor open while in flight.
    pub fd: Arc<OwnedFd>,
    /// Width and height in pixels.
    pub size: [u32; 2],
    /// Byte offset of the first row inside the DMA-BUF (always 0).
    pub offset: u64,
    /// Bytes from one row to the next (4 bytes per pixel, rounded up to a multiple of 256).
    pub stride: u32,
}

/// What [`Pictures::dmabuf`] gives.
#[cfg(unix)]
#[derive(Debug, Default)]
pub struct DmabufResult {
    /// The new DMA-BUF picture, or `None` when it is still the same.
    pub frame: Option<DmabufFrame>,
    /// The new picture's pixels, when they were asked for.
    pub pixels: Option<Frame>,
}

const BUFFERS: usize = 3;

/// Four slots in the DMA-BUF ring: up to two in flight in an ABI 0.5 streaming encoder, one
/// staged in `Side::dmabuf_mailbox`, and one free for the next GPU frame.
#[cfg(unix)]
const DMABUF_BUFFERS: usize = 4;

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
    let semaphore_ext = outside.semaphore.as_ref().ok_or(Error::NoMemoryType("other programs"))?;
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
            let fd = semaphore_ext.get_semaphore_fd(&info).named("vkGetSemaphoreFdKHR")?;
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

#[cfg(unix)]
struct DmabufSlot {
    id: u32,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    fd: Arc<OwnedFd>,
    in_use: bool,
    handed: u64,
    last_tick: u64,
}

#[cfg(unix)]
impl DmabufSlot {
    /// Destroys the Vulkan buffer and memory once the GPU and host are both done with it.
    fn destroy(self, device: &Device) {
        // SAFETY: callers ensure neither the GPU nor the host still accesses this slot, and it is
        // moved here so it is destroyed once.
        unsafe {
            let device = &device.get_dispatch_loader().device;
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// Linear DMA-BUF export ring with explicit host-release tracking and deferred GPU retirement on
/// resolution growth.
#[cfg(unix)]
#[derive(Default)]
pub(crate) struct Dmabufs {
    slots: Vec<DmabufSlot>,
    /// Earlier slots kept alive until both the host has released them and their last GPU tick has
    /// completed (no `finish()` stall on resize).
    retired: Vec<DmabufSlot>,
    last_id: u32,
    handed: u64,
    /// The serial of the picture staged last.
    last: u64,
}

#[cfg(unix)]
impl Dmabufs {
    pub(crate) fn close(self, device: &Device) {
        self.slots.into_iter().chain(self.retired).for_each(|slot| slot.destroy(device));
    }

    fn next_id(&mut self) -> u32 {
        self.last_id = self.last_id.wrapping_add(1).max(1);
        self.last_id
    }

    /// Marks `id` as released by the host (in either active or retired slots). Ignores stale IDs.
    fn mark_released(&mut self, id: u32) {
        if let Some(slot) = self.slots.iter_mut().find(|slot| slot.id == id) {
            slot.in_use = false;
            return;
        }
        if let Some(slot) = self.retired.iter_mut().find(|slot| slot.id == id) {
            slot.in_use = false;
        }
    }

    /// Destroys retired slots whose host consumer has released them and whose GPU copy finished.
    fn drain_retired(&mut self, device: &Device, is_free: impl Fn(u64) -> bool) {
        let mut idx = 0;
        while idx < self.retired.len() {
            if !self.retired[idx].in_use && is_free(self.retired[idx].last_tick) {
                let old_slot = self.retired.swap_remove(idx);
                old_slot.destroy(device);
            } else {
                idx += 1;
            }
        }
    }

    /// Ensures the ring holds `DMABUF_BUFFERS` linear DMA-BUF buffers of at least `size` bytes.
    fn fit(&mut self, device: &Device, outside: &Outside, size: u64) -> Result<(), Error> {
        let aligned = size.max(256).next_multiple_of(4096);
        if self.slots.first().is_some_and(|slot| slot.size >= aligned) {
            return Ok(());
        }
        let mut slots = Vec::with_capacity(DMABUF_BUFFERS);
        for _ in 0..DMABUF_BUFFERS {
            let id = self.next_id();
            match dmabuf_slot(device, outside, id, aligned) {
                Ok(slot) => slots.push(slot),
                Err(why) => {
                    slots.into_iter().for_each(|slot| slot.destroy(device));
                    return Err(why);
                }
            }
        }
        let old = std::mem::replace(&mut self.slots, slots);
        self.retired.extend(old);
        Ok(())
    }

    /// Picks the least recently used free slot, preferring one whose previous GPU tick is free.
    fn pick(&self, is_free: impl Fn(u64) -> bool) -> Option<usize> {
        (0..self.slots.len())
            .filter(|&i| !self.slots[i].in_use && is_free(self.slots[i].last_tick))
            .min_by_key(|&i| self.slots[i].handed)
            .or_else(|| {
                (0..self.slots.len())
                    .filter(|&i| !self.slots[i].in_use)
                    .min_by_key(|&i| self.slots[i].handed)
            })
    }
}

#[cfg(unix)]
fn dmabuf_slot(
    device: &Device,
    outside: &Outside,
    id: u32,
    size: u64,
) -> Result<DmabufSlot, Error> {
    if !outside.dmabuf {
        return Err(Error::NoMemoryType("DMA-BUF export"));
    }
    let physical = device.get_physical();
    // SAFETY: the physical device is one of this instance, which is alive.
    let memory_props =
        unsafe { physical.dispatch().instance.get_physical_device_memory_properties(*physical) };
    let device = &device.get_dispatch_loader().device;
    let mut undo = Undo(Vec::new());
    let dmabuf_ty = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(dmabuf_ty);
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .push_next(&mut external);
    // SAFETY: the structures are complete and live until the call returns. What is created is
    // cleaned up by `undo` on error or transferred into `DmabufSlot`.
    let buffer = unsafe { device.create_buffer(&info, None) }.named("vkCreateBuffer")?;
    // SAFETY: nothing uses `buffer` yet if `undo` runs.
    undo.0.push(Box::new(move || unsafe { device.destroy_buffer(buffer, None) }));
    // SAFETY: `buffer` belongs to `device`.
    let needs = unsafe { device.get_buffer_memory_requirements(buffer) };
    let types = memory_props.memory_types_as_slice();
    let compatible = |index: usize| (needs.memory_type_bits >> index) & 1 == 1;
    let kind = types
        .iter()
        .enumerate()
        .position(|(i, t)| {
            compatible(i) && t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        })
        .or_else(|| {
            types.iter().enumerate().position(|(i, t)| {
                compatible(i) && t.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            })
        })
        .or_else(|| types.iter().enumerate().position(|(i, _)| compatible(i)))
        .ok_or(Error::NoMemoryType("DMA-BUF export"))?;
    let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
    let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(dmabuf_ty);
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(needs.size)
        .memory_type_index(kind as u32)
        .push_next(&mut dedicated)
        .push_next(&mut export);
    // SAFETY: `alloc_info` and its chained structs remain live for the call.
    let memory = unsafe { device.allocate_memory(&alloc_info, None) }.named("vkAllocateMemory")?;
    // SAFETY: nothing uses `memory` yet if `undo` runs.
    undo.0.push(Box::new(move || unsafe { device.free_memory(memory, None) }));
    // SAFETY: `memory` satisfies `needs` and is unbound.
    unsafe { device.bind_buffer_memory(buffer, memory, 0) }.named("vkBindBufferMemory")?;
    let fd_info = vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(dmabuf_ty);
    // SAFETY: `memory` was allocated with `DMA_BUF_EXT` export support; Vulkan transfers FD ownership.
    let fd = unsafe {
        OwnedFd::from_raw_fd(outside.memory.get_memory_fd(&fd_info).named("vkGetMemoryFdKHR")?)
    };
    std::mem::take(&mut undo.0);
    Ok(DmabufSlot {
        id,
        buffer,
        memory,
        size,
        fd: Arc::new(fd),
        in_use: false,
        handed: 0,
        last_tick: 0,
    })
}

/// What Vulkan needs to share with others.
pub(crate) struct Outside {
    #[cfg(unix)]
    memory: khr::external_memory_fd::Device,
    #[cfg(unix)]
    semaphore: Option<khr::external_semaphore_fd::Device>,
    #[cfg(unix)]
    dmabuf: bool,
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
        if !has(c"vkGetMemoryFdKHR") {
            return None;
        }
        let semaphore = has(c"vkGetSemaphoreFdKHR")
            .then(|| khr::external_semaphore_fd::Device::new(instance, &dld.device));
        let dmabuf = if device.is_ext_external_memory_dma_buf_supported() {
            let dmabuf_info = vk::PhysicalDeviceExternalBufferInfo::default()
                .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC)
                .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
            let mut dmabuf_props = vk::ExternalBufferProperties::default();
            // SAFETY: the physical device belongs to this live Vulkan 1.1+ instance.
            unsafe {
                instance.get_physical_device_external_buffer_properties(
                    *device.get_physical(),
                    &dmabuf_info,
                    &mut dmabuf_props,
                );
            }
            dmabuf_props
                .external_memory_properties
                .external_memory_features
                .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
        } else {
            false
        };
        if semaphore.is_none() && !dmabuf {
            return None;
        }
        let mut id = vk::PhysicalDeviceIDProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
        device.get_physical().get_properties2(&mut properties);
        Some(Self {
            memory: khr::external_memory_fd::Device::new(instance, &dld.device),
            semaphore,
            dmabuf,
            uuids: [id.device_uuid, id.driver_uuid],
        })
    }

    #[cfg(not(unix))]
    fn new(_device: &Device) -> Option<Self> {
        None
    }

    fn can_share_gl(&self) -> bool {
        #[cfg(unix)]
        {
            self.semaphore.is_some()
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    #[cfg(unix)]
    fn can_export_dmabuf(&self) -> bool {
        self.dmabuf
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

#[cfg(unix)]
struct ReadyDmabuf {
    frame: DmabufFrame,
    copy_tick: u64,
    picture_serial: u64,
}

#[cfg(unix)]
#[derive(Default)]
struct DmabufMailbox {
    ready: Option<ReadyDmabuf>,
    last_taken: u64,
    released_ids: Vec<u32>,
}

/// What can be asked while the renderer is busy, without touching the global `Inner` mutex.
/// Holds zero owning Vulkan handles so `Pictures` outliving `VulkanRenderer` never keeps
/// `VkDevice` alive past `vkDestroyInstance`.
pub(crate) struct Side {
    outside: Option<Outside>,
    submit_watch: Arc<SubmitWatch>,
    shader_notify: Arc<ShaderNotify>,
    #[cfg(unix)]
    master_semaphore: Weak<MasterSemaphore>,
    window_active: AtomicBool,
    #[cfg(unix)]
    dmabuf_active: AtomicBool,
    pictures_count: AtomicU64,
    mailbox: Mutex<PresentMailbox>,
    #[cfg(unix)]
    dmabuf_mailbox: Mutex<DmabufMailbox>,
}

impl Side {
    pub(crate) fn new(
        device: &Device,
        submit_watch: Arc<SubmitWatch>,
        shader_notify: Arc<ShaderNotify>,
        #[cfg(unix)] master_semaphore: Weak<MasterSemaphore>,
    ) -> Self {
        Self {
            outside: Outside::new(device),
            submit_watch,
            shader_notify,
            #[cfg(unix)]
            master_semaphore,
            window_active: AtomicBool::new(false),
            #[cfg(unix)]
            dmabuf_active: AtomicBool::new(false),
            pictures_count: AtomicU64::new(0),
            mailbox: Mutex::new(PresentMailbox::default()),
            #[cfg(unix)]
            dmabuf_mailbox: Mutex::new(DmabufMailbox::default()),
        }
    }

    pub(crate) fn close(&self) {
        self.submit_watch.close();
        let mut mailbox = self.mailbox.lock().unwrap_or_else(PoisonError::into_inner);
        mailbox.ready = None;
        #[cfg(unix)]
        self.disable_dmabuf();
    }

    pub(crate) fn note_presented(&self, picture_serial: u64) {
        self.pictures_count.store(picture_serial, Ordering::Release);
    }

    pub(crate) fn is_window_active(&self) -> bool {
        self.outside.as_ref().is_some_and(Outside::can_share_gl)
            && self.window_active.load(Ordering::Acquire)
    }

    #[cfg(unix)]
    pub(crate) fn is_dmabuf_active(&self) -> bool {
        self.outside.as_ref().is_some_and(Outside::can_export_dmabuf)
            && self.dmabuf_active.load(Ordering::Acquire)
    }

    #[cfg(unix)]
    pub(crate) fn disable_dmabuf(&self) {
        self.dmabuf_active.store(false, Ordering::Release);
        let mut mailbox = self.dmabuf_mailbox.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(ready) = mailbox.ready.take() {
            mailbox.released_ids.push(ready.frame.id);
        }
    }

    #[cfg(unix)]
    fn mark_dmabuf_released(&self, id: u32) {
        let mut mailbox = self.dmabuf_mailbox.lock().unwrap_or_else(PoisonError::into_inner);
        mailbox.released_ids.push(id);
    }

    #[cfg(unix)]
    fn take_ready_dmabuf(&self) -> Option<ReadyDmabuf> {
        let mut mailbox = self.dmabuf_mailbox.lock().unwrap_or_else(PoisonError::into_inner);
        let ready = mailbox.ready.take()?;
        mailbox.last_taken = ready.picture_serial;
        Some(ready)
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
        self.side.outside.as_ref().filter(|o| o.can_share_gl()).map(|outside| outside.uuids)
    }

    /// Whether the Vulkan device can export linear Linux DRM PRIME DMA-BUF frames for zero-copy
    /// streaming hosts.
    #[must_use]
    pub fn supports_dmabuf(&self) -> bool {
        #[cfg(unix)]
        {
            self.side.outside.as_ref().is_some_and(Outside::can_export_dmabuf)
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    /// Marks DMA-BUF ring slot `id` as released by the host so the GPU thread can reuse or retire
    /// its backing buffer.
    #[cfg(unix)]
    pub fn mark_dmabuf_released(&self, id: u32) {
        self.side.mark_dmabuf_released(id);
    }

    /// Stops background DMA-BUF staging on the GPU thread and releases any unstaged mailbox frame.
    #[cfg(unix)]
    pub fn disable_dmabuf(&self) {
        self.side.disable_dmabuf();
    }

    /// The newest picture in a linear Linux DRM PRIME DMA-BUF. Steady-state frames pop directly
    /// from `Side::dmabuf_mailbox` without locking the global `Inner` mutex and wait for the GPU
    /// copy tick to complete outside the lock before returning `fd` to the host encoder.
    #[cfg(unix)]
    pub fn dmabuf(&self, wants_pixels: bool) -> Result<DmabufResult, Error> {
        if !self.supports_dmabuf() {
            return Err(Error::NoMemoryType("DMA-BUF export"));
        }
        self.side.dmabuf_active.store(true, Ordering::Release);
        if let Some(ready) = self.side.take_ready_dmabuf() {
            // Keep `Inner` alive while waiting on `MasterSemaphore` so `VkInstance` cannot drop
            // before `MasterSemaphore` finishes.
            let Some(inner) = self.inner.upgrade() else {
                self.side.mark_dmabuf_released(ready.frame.id);
                return Ok(DmabufResult::default());
            };
            self.side.submit_watch.wait_queue_submitted(ready.copy_tick);
            if let Some(master) = self.side.master_semaphore.upgrade() {
                master.wait(ready.copy_tick);
            }
            let read_pixels = if wants_pixels {
                lock_soon(&inner).and_then(|mut guard| guard.read_frame())
            } else {
                None
            };
            drop(inner);
            return Ok(DmabufResult { frame: Some(ready.frame), pixels: read_pixels });
        }
        // Fast exit when no new picture was presented since the last one taken.
        let last_taken =
            self.side.dmabuf_mailbox.lock().unwrap_or_else(PoisonError::into_inner).last_taken;
        if self.side.pictures_count.load(Ordering::Acquire) == last_taken {
            return Ok(DmabufResult::default());
        }
        // Cold path (first frame bootstrap or static frame after re-enabling DMA-BUF).
        let Some(inner) = self.inner.upgrade() else { return Ok(DmabufResult::default()) };
        let Some(mut guard) = lock_soon(&inner) else { return Ok(DmabufResult::default()) };
        let _ = guard.stage_dmabuf_into_mailbox()?;
        let read_pixels = if wants_pixels { guard.read_frame() } else { None };
        drop(guard);
        let Some(ready) = self.side.take_ready_dmabuf() else {
            return Ok(DmabufResult::default());
        };
        self.side.submit_watch.wait_queue_submitted(ready.copy_tick);
        if let Some(master) = self.side.master_semaphore.upgrade() {
            master.wait(ready.copy_tick);
        }
        drop(inner);
        Ok(DmabufResult { frame: Some(ready.frame), pixels: read_pixels })
    }

    /// How many programs were made for the card so far, and whether one is actively compiling.
    #[must_use]
    pub fn making(&self) -> (u64, Option<Duration>) {
        let completed = self.side.shader_notify.completed();
        let active =
            (self.side.shader_notify.shaders_left() > 0).then_some(Duration::from_millis(1));
        (completed, active)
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
        if !self.side.outside.as_ref().is_some_and(Outside::can_share_gl) {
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
        let _ = inner.stage_share_into_mailbox()?;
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
    /// or `scheduler.finish()`. Returns `Ok(true)` when it flushed the command buffer.
    pub(crate) fn stage_share_into_mailbox(&mut self) -> Result<bool, Error> {
        let Self { renderer, shares, side, pictures, .. } = self;
        let device = &renderer.device;
        let rasterizer = &mut renderer.rasterizer;
        // When called from the window thread (`Pictures::shared` cold path), `GPURender` may own
        // `scheduler` for in-flight unlent draws; drain before recording on `scheduler`.
        rasterizer.drain_render_follower();
        {
            let mut mailbox = side.mailbox.lock().unwrap_or_else(PoisonError::into_inner);
            let taken = mailbox.taken_slot.take();
            shares.sync_taken(taken);
            if mailbox.ready.is_some() {
                return Ok(false);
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
            return Ok(false);
        };
        if shares.last == *pictures {
            return Ok(false);
        }
        let Some(outside) = &side.outside else {
            return Err(Error::NoMemoryType("other programs"));
        };
        let (image, size) = (*frame.image, [frame.width, frame.height]);
        // Where every driver can start a row.
        let stride = (size[0] * 4).next_multiple_of(256);
        shares.fit(device, outside, u64::from(stride) * u64::from(size[1]))?;
        let Some(index) = shares.pick() else {
            return Ok(false);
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
        Ok(true)
    }

    /// Stages the newest presented frame into `Side::dmabuf_mailbox` using an asynchronous GPU
    /// copy into a free linear DMA-BUF ring slot. Returns `Ok(true)` when it flushed the command
    /// buffer.
    #[cfg(unix)]
    pub(crate) fn stage_dmabuf_into_mailbox(&mut self) -> Result<bool, Error> {
        let Self { renderer, dmabufs, side, pictures, .. } = self;
        let device = &renderer.device;
        let rasterizer = &mut renderer.rasterizer;
        // When called from the host thread (`Pictures::dmabuf` cold path), `GPURender` may own
        // `scheduler` for in-flight unlent draws; drain before recording on `scheduler`.
        rasterizer.drain_render_follower();
        let last_taken = {
            let mut mailbox = side.dmabuf_mailbox.lock().unwrap_or_else(PoisonError::into_inner);
            for id in mailbox.released_ids.drain(..) {
                dmabufs.mark_released(id);
            }
            if mailbox.ready.is_some() {
                return Ok(false);
            }
            mailbox.last_taken
        };
        dmabufs.drain_retired(device, |tick| rasterizer.scheduler.is_free(tick));

        let Some(frame) = renderer.present_manager.shown_frame() else {
            return Ok(false);
        };
        if dmabufs.last == *pictures && last_taken == *pictures {
            return Ok(false);
        }
        let Some(outside) = side.outside.as_ref().filter(|o| o.can_export_dmabuf()) else {
            return Err(Error::NoMemoryType("DMA-BUF export"));
        };
        let (image, size) = (*frame.image, [frame.width, frame.height]);
        let stride = (size[0] * 4).next_multiple_of(256);
        let needed = u64::from(stride) * u64::from(size[1]);
        dmabufs.fit(device, outside, needed)?;
        let Some(index) = dmabufs.pick(|tick| rasterizer.scheduler.is_free(tick)) else {
            return Ok(false);
        };
        dmabufs.handed += 1;
        let slot = &mut dmabufs.slots[index];
        slot.in_use = true;
        slot.handed = dmabufs.handed;
        let (id, buffer, fd) = (slot.id, slot.buffer, Arc::clone(&slot.fd));

        rasterizer.scheduler.request_outside_render_pass_operation_context();
        rasterizer.scheduler.record(move |cmdbuf| {
            let extent = vk::Extent3D { width: size[0], height: size[1], depth: 1 };
            download_color_image(cmdbuf, image, buffer, extent, stride / 4);
            let barrier = vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(buffer)
                .size(vk::WHOLE_SIZE);
            cmdbuf.pipeline_barrier_buffer(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &barrier,
            );
        });
        let tick = rasterizer.scheduler.flush(&mut rasterizer.state_tracker);
        frame.present_done = tick;
        dmabufs.slots[index].last_tick = tick;
        dmabufs.last = *pictures;

        let mut mailbox = side.dmabuf_mailbox.lock().unwrap_or_else(PoisonError::into_inner);
        mailbox.ready = Some(ReadyDmabuf {
            frame: DmabufFrame { id, fd, size, offset: 0, stride },
            copy_tick: tick,
            picture_serial: *pictures,
        });
        Ok(true)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::fs::File;

    use super::*;

    fn dummy_slot(id: u32, size: u64) -> DmabufSlot {
        let fd = OwnedFd::from(File::open("/dev/null").expect("open /dev/null"));
        DmabufSlot {
            id,
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            size,
            fd: Arc::new(fd),
            in_use: false,
            handed: 0,
            last_tick: 0,
        }
    }

    #[test]
    fn dmabuf_ring_tracks_slots_release_and_retirement() {
        let mut ring = Dmabufs::default();
        for _ in 0..DMABUF_BUFFERS {
            let id = ring.next_id();
            assert_ne!(id, 0, "DMA-BUF slot ids must be non-zero");
            ring.slots.push(dummy_slot(id, 4096));
        }

        // Acquire all 4 slots in LRU order.
        let mut acquired = Vec::new();
        for tick in 1..=DMABUF_BUFFERS as u64 {
            let idx = ring.pick(|_| true).expect("free slot");
            ring.handed += 1;
            ring.slots[idx].in_use = true;
            ring.slots[idx].handed = ring.handed;
            ring.slots[idx].last_tick = tick;
            acquired.push(ring.slots[idx].id);
        }
        assert_eq!(acquired, vec![1, 2, 3, 4]);
        assert!(ring.pick(|_| true).is_none(), "full ring returns None");

        // Release slot 2 and verify it is picked next.
        ring.mark_released(2);
        let reused = ring.pick(|_| true).expect("reused slot");
        assert_eq!(ring.slots[reused].id, 2);

        // Move active slots to retired (simulating resize) while slot 1 is still in flight.
        ring.retired = std::mem::take(&mut ring.slots);
        assert!(ring.retired.iter().find(|s| s.id == 1).expect("slot 1").in_use);
        ring.mark_released(1);
        assert!(!ring.retired.iter().find(|s| s.id == 1).expect("slot 1").in_use);

        // Clean up without touching a real VkDevice (dummy null handles).
        ring.retired.clear();
    }

    #[test]
    fn vulkan_dmabuf_ring_exports_and_recycles_slots_on_gpu() {
        use std::collections::BTreeSet;
        use std::os::fd::AsRawFd;

        use nx2_gpu::{DeviceRanges, Renderer, SparseRegions};
        use nx2_mem::PhysicalMemory;
        use nx2_types::Clock;

        struct ZeroClock;
        impl Clock for ZeroClock {
            fn ticks(&self) -> u64 {
                0
            }
            fn unix_seconds(&self) -> i64 {
                0
            }
        }

        let guest = PhysicalMemory::new(0x10000);
        let sparse = Arc::<SparseRegions>::default();
        let ranges = Arc::new(DeviceRanges::new(guest.size()));
        let Ok(mut renderer) = crate::VulkanRenderer::new(
            guest,
            &crate::Options::default(),
            Arc::new(ZeroClock),
            Arc::new(|_| {}),
            sparse,
            ranges,
        ) else {
            return;
        };
        let pictures = renderer.pictures();
        if !pictures.supports_dmabuf() {
            return;
        }
        // Exercise ABI 0.5 pipelining: keep up to 2 DMA-BUF frames in flight across 8 presents,
        // verifying that no in-flight slot is ever overwritten and all 8 frames recycle the 4-slot
        // ring.
        let mut in_flight: std::collections::VecDeque<(u32, Arc<OwnedFd>)> =
            std::collections::VecDeque::new();
        let mut seen_ids = Vec::new();
        for _ in 0..8 {
            renderer.present(&[], &[], &|_| None);
            let res = pictures.dmabuf(false).expect("dmabuf export succeeds");
            let frame = res.frame.expect("presented frame exported as DMA-BUF");
            assert_ne!(frame.id, 0);
            assert!(frame.fd.as_raw_fd() >= 0);
            assert!(frame.size[0] > 0 && frame.size[1] > 0);
            assert_eq!(frame.offset, 0);
            assert_eq!(frame.stride, (frame.size[0] * 4).next_multiple_of(256));
            assert!(
                !in_flight.iter().any(|(id, _)| *id == frame.id),
                "slot {} reused while still in flight",
                frame.id
            );
            seen_ids.push(frame.id);
            in_flight.push_back((frame.id, frame.fd));
            while in_flight.len() > 2 {
                if let Some((done_id, _done_fd)) = in_flight.pop_front() {
                    pictures.mark_dmabuf_released(done_id);
                }
            }
        }
        for (done_id, _done_fd) in in_flight.drain(..) {
            pictures.mark_dmabuf_released(done_id);
        }
        let unique: BTreeSet<u32> = seen_ids.into_iter().collect();
        assert!(
            (3..=DMABUF_BUFFERS).contains(&unique.len()),
            "expected 3..={DMABUF_BUFFERS} recycled slots with 2 in flight, got {unique:?}"
        );
        pictures.disable_dmabuf();
        drop(renderer);
        assert!(pictures.dmabuf(false).expect("post-drop dmabuf is empty").frame.is_none());
    }
}
