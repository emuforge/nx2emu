//! The Switch 2's graphics server, as far as its syncpoints. `ISelfController` 2000 gives a session with it.
//!
//! All of it rests on the upstream reference, whose own notes call most names and meanings guesses.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nx2_gpu::{Display, GpuPort, SYNCPOINTS, Syncpoints};
use nx2_kernel::ipc::{EventId, Give, KernelCalls, MemoryId, Object, Reply, Signal};
use nx2_mem::PhysicalMemory;
use nx2_types::{Fence, PAddr, ResultCode};

use crate::applet::Applet;
use crate::display::DisplaySession;
use crate::framework::{
    Answer, Call, Command, Events, Halt, Interface, Out, done, event, fixed, guess, open, real,
    results,
};
use crate::gpu_session::GpuSession;
use crate::images::{Images, Shape, Wish, long, words};
use crate::nvdrv::DriverSession;
use crate::saves::lock;
use crate::spaces::{Spaces, codes};
use crate::video::{Decoders, VideoServer};

/// Bytes of an answer that is all zeros.
pub(crate) const ZEROS: usize = 128;
/// Slots of a syncpoint session. The driver's own limit for command 1 is the same.
const SLOTS: u32 = 0x400;

/// A session of its own, with a copied handle.
pub(crate) fn handle<T: Interface>(object: T, call: &Call<'_>) -> Answer {
    Ok(Reply { copies: vec![Give::Session(open(object, call.journal))], ..Reply::ok() })
}

/// What all sessions of the graphics server share. A handle that is cheap to clone.
#[derive(Clone)]
pub(crate) struct Graphics {
    pub refresh: Arc<Refresh>,
    pub display: Arc<Display>,
    /// Total frames presented across display sessions (used by `nx2:vdecsvc` movie clock pacing).
    pub presents: Arc<AtomicU64>,
    /// Whether the console is in its dock.
    pub applet: Applet,
    pub spaces: Arc<Spaces>,
    syncpoints: Arc<dyn Syncpoints>,
    pages: Arc<Pages>,
    pub decoders: Decoders,
}

impl Graphics {
    pub fn new(gpu: Arc<dyn GpuPort>, applet: Applet) -> Self {
        let syncpoints = gpu.syncpoints();
        let pages = Arc::new(Pages::default());
        let watched = pages.clone();
        syncpoints.watch(Some(Arc::new(move |id, value| watched.raise(id, value))));
        let refresh = Arc::new(Refresh::default());
        let events = refresh.clone();
        gpu.on_refresh(Some(Arc::new(move |_| events.signal())));
        let decoders: Decoders = Arc::new(nx2_video::decoder_for);
        let display = gpu.display();
        let presents = Arc::default();
        let spaces = Arc::new(Spaces::new(gpu));
        Self { spaces, refresh, display, presents, applet, syncpoints, pages, decoders }
    }

    #[cfg(test)]
    pub fn in_dock(gpu: Arc<dyn GpuPort>) -> Self {
        Self::new(gpu, Applet::new(true, Vec::new()))
    }
}

/// The events that are signalled at each refresh of the display, by who has them.
#[derive(Default)]
pub(crate) struct Refresh(Mutex<Vec<(Owner, Arc<dyn Signal>)>>);

/// A session's number, and that of its event.
type Owner = (u64, u32);

impl Refresh {
    pub fn add(&self, owner: Owner, signal: Arc<dyn Signal>) {
        let mut all = lock(&self.0);
        if all.iter().all(|(o, _)| *o != owner) {
            all.push((owner, signal));
        }
    }
    pub fn remove(&self, owner: Owner) {
        lock(&self.0).retain(|(o, _)| *o != owner);
    }
    #[cfg(test)]
    pub fn count(&self) -> usize {
        lock(&self.0).len()
    }
    pub fn signal(&self) {
        let all: Vec<_> = lock(&self.0).iter().map(|(_, signal)| signal.clone()).collect();
        all.iter().for_each(|signal| signal.signal());
    }
}

/// The memory of every game that reads syncpoints without asking.
#[derive(Default)]
struct Pages {
    all: Mutex<Vec<Page>>,
    next: AtomicU64,
}

impl Pages {
    /// Answers the waits of one page. Its client asks for this after it began one, as no increment comes when the
    /// syncpoint had its last value already.
    fn look(&self, number: u64) {
        let pages = lock(&self.all);
        let page = pages.iter().find(|page| page.number == number);
        let heard = page.filter(|page| page.answer(None)).map(|page| page.answered.clone());
        drop(pages);
        if let Some(signal) = heard {
            signal.signal();
        }
    }

    /// Writes a new value, then answers the waits of the page. Runs before anybody else hears of the value.
    fn raise(&self, id: u32, value: u32) {
        let mut heard = Vec::new();
        for page in &mut *lock(&self.all) {
            page.set(id, value);
            if page.answer(Some(id)) {
                heard.push(page.answered.clone());
            }
        }
        // Without the lock, as whoever wakes may call here again.
        for signal in heard {
            signal.signal();
        }
    }
}

/// Memory with a handle, whose pieces need not lie side by side.
pub(crate) struct Pieces(pub PhysicalMemory, pub Vec<(PAddr, u64)>);

impl Pieces {
    /// Where `N` bytes are. No value here goes over the end of a page.
    fn at(&self, mut offset: u64, size: u64) -> Option<PAddr> {
        for (address, length) in &self.1 {
            if offset < *length {
                return (length - offset >= size).then(|| PAddr(address.0 + offset));
            }
            offset -= length;
        }
        None
    }
    pub fn size(&self) -> u64 {
        self.1.iter().map(|(_, length)| length).sum()
    }
    pub fn read(&self, offset: u64) -> u64 {
        self.at(offset, 8).map_or(0, |at| self.0.read(at))
    }
    pub fn write(&self, offset: u64, value: u64) {
        if let Some(at) = self.at(offset, 8) {
            self.0.write(at, value);
        }
    }
}

/// The two pieces of memory that the client shares: one that it writes, and one that only the server does.
///
/// To wait, the client makes its bit of a syncpoint differ from the server's, and waits for an event until the two are
/// equal again. Then it reads the value, and starts over when that is too low.
struct Page {
    number: u64,
    client: Pieces,
    server: Pieces,
    count: u32,
    /// Values that the page has.
    values: BTreeMap<u32, u32>,
    answered: Arc<dyn Signal>,
}

const VALUES: u64 = 0x40;
const CLIENT_SUMMARY: u64 = 0;
const CLIENT_BITS: u64 = 0x100;
const SERVER_SUMMARY: u64 = 0x1040;
const SERVER_BITS: u64 = 0x1100;
/// Values that fit between the head and the server's bits.
const MOST_VALUES: u32 = (0x1000 - 0x40) / 8;

impl Page {
    fn head(&self) {
        // The version, the first syncpoint (a guess), their number, and where the parts are.
        let parts = [VALUES, CLIENT_SUMMARY, SERVER_SUMMARY, CLIENT_BITS, SERVER_BITS];
        let words = [1, 0, u64::from(self.count)].into_iter().chain(parts).collect::<Vec<_>>();
        for (i, pair) in words.as_chunks::<2>().0.iter().enumerate() {
            self.server.write(i as u64 * 8, pair[0] | pair[1] << 32);
        }
    }

    /// Writes a value, unless the page has a later one.
    fn set(&mut self, id: u32, value: u32) {
        if id >= self.count {
            return;
        }
        let there = self.values.get(&id);
        if there.is_none_or(|there| Fence { id, value: *there }.reached(value)) {
            self.values.insert(id, value);
            self.server.write(VALUES + u64::from(id) * 8, value.into());
        }
    }

    /// Makes the server's bits the client's. Whether somebody waits who has to look again: one whose bit was different, or
    /// one that waits for the syncpoint that changed.
    fn answer(&self, changed: Option<u32>) -> bool {
        let mut heard = false;
        for word in 0..u64::from(self.count.div_ceil(64)) {
            let armed = self.client.read(CLIENT_BITS + word * 8);
            if self.server.read(SERVER_BITS + word * 8) != armed {
                self.server.write(SERVER_BITS + word * 8, armed);
                heard = true;
            }
            let bit =
                changed.filter(|id| u64::from(id / 64) == word).map_or(0, |id| 1 << (id % 64));
            heard |= armed & bit != 0;
        }
        self.server.write(SERVER_SUMMARY, self.client.read(CLIENT_SUMMARY));
        heard
    }
}

/// The graphics server.
pub struct GraphicsServer {
    graphics: Graphics,
    images: Arc<Images>,
    attached: Option<Attached>,
    registered: bool,
}

struct Attached {
    number: u64,
    memory: [MemoryId; 2],
    /// The one that the client signals when it begins a wait, and the one that it waits for.
    events: [EventId; 2],
}

impl GraphicsServer {
    pub(crate) fn new(graphics: Graphics) -> Self {
        Self { graphics, images: Arc::default(), attached: None, registered: false }
    }

    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    /// Firmware commands without a known meaning: logged once and answered with zeros (upstream `StubReplyZeroed`).
    fn unknown(&mut self, call: &mut Call<'_>) -> Answer {
        let command = call.request.command;
        call.journal.once(format!("graphics server {command}: not known, answered with zeros"));
        Out::new().bytes(8, &[0; ZEROS]).reply()
    }
    /// It takes a handle once. What the handle is for is not known.
    fn register(&mut self, _: &mut Call<'_>) -> Answer {
        if std::mem::replace(&mut self.registered, true) {
            return Err(results::UNKNOWN.into());
        }
        done()
    }
    /// Of the features that the game asks for, all are granted.
    fn features(&mut self, call: &mut Call<'_>) -> Answer {
        Out::new().bytes(8, &call.params().bytes::<8>(8)?).reply()
    }
    /// One bit of session state, clear (after the reference `nx2_gsv.h`).
    fn session_flag(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
    fn driver(&mut self, call: &mut Call<'_>) -> Answer {
        handle(DriverSession::new(self.graphics.spaces.clone()), call)
    }
    fn display(&mut self, call: &mut Call<'_>) -> Answer {
        handle(DisplaySession::new(self.graphics.clone(), self.images.clone()), call)
    }
    fn processor(&mut self, call: &mut Call<'_>) -> Answer {
        handle(GpuSession::new(self.graphics.spaces.clone()), call)
    }
    fn syncpoints(&mut self, call: &mut Call<'_>) -> Answer {
        let session = SyncpointSession {
            syncpoints: self.graphics.syncpoints.clone(),
            slots: BTreeMap::new(),
        };
        handle(session, call)
    }
    fn gpu_time(&mut self, call: &mut Call<'_>) -> Answer {
        handle(GpuTimeSession, call)
    }
    fn camera(&mut self, call: &mut Call<'_>) -> Answer {
        handle(CameraSession::default(), call)
    }
    fn chat(&mut self, call: &mut Call<'_>) -> Answer {
        handle(ChatGsvSession::default(), call)
    }

    fn create_memory(&mut self, call: &mut Call<'_>) -> Answer {
        // What the first word is for is not known.
        let words = words::<3>(call)?;
        Out::new().u32(self.images.add_memory(long(&words, 1))?).reply()
    }
    fn destroy_memory(&mut self, call: &mut Call<'_>) -> Answer {
        self.images.remove_memory(call.params().u32()?)?;
        done()
    }
    /// The memory's number, then an address of the caller and a size.
    fn bind_memory(&mut self, call: &mut Call<'_>) -> Answer {
        let words = words::<5>(call)?;
        self.images.bind_own(words[0], call.memory(), (long(&words, 1), long(&words, 3)))?;
        done()
    }
    /// The same, and then a handle of the processor session's 101 and the offset in it, which say it all.
    fn bind_graphics_memory(&mut self, call: &mut Call<'_>) -> Answer {
        let words = words::<8>(call)?;
        let part = (words[5], long(&words, 6), long(&words, 3));
        let place = (call.memory(), long(&words, 1));
        self.images.bind_part(words[0], &self.graphics.spaces, part, place)?;
        done()
    }

    /// The description of an image, how many there are, and what comes after that.
    fn wish<const N: usize>(call: &Call<'_>) -> Result<(Wish, [u32; N]), ResultCode> {
        let mut params = call.params();
        let mut wish = Wish::default();
        let mut rest = [0; N];
        for word in wish.iter_mut().chain(&mut rest) {
            *word = params.u32()?;
        }
        Ok((wish, rest))
    }
    fn image_size(&mut self, call: &mut Call<'_>) -> Answer {
        let (wish, [count]) = Self::wish(call)?;
        Out::new().u64(Shape::new(&wish).bytes(count)?).reply()
    }
    fn requirements(&mut self, call: &mut Call<'_>) -> Answer {
        let (wish, [count]) = Self::wish(call)?;
        let shape = Shape::new(&wish);
        Out::new().u64(shape.bytes(count)?).u64(shape.alignment).reply()
    }
    fn create_image(&mut self, call: &mut Call<'_>) -> Answer {
        let (wish, [count, memory]) = Self::wish(call)?;
        Out::new().u32(self.images.add_pool(wish, count, memory)?).reply()
    }
    fn destroy_image(&mut self, call: &mut Call<'_>) -> Answer {
        self.images.remove_pool(call.params().u32()?)?;
        done()
    }
    fn video(&mut self, call: &mut Call<'_>) -> Answer {
        let server = VideoServer {
            images: self.images.clone(),
            syncpoints: self.graphics.syncpoints.clone(),
            presents: self.graphics.presents.clone(),
            decoders: self.graphics.decoders.clone(),
        };
        handle(server, call)
    }
    fn video_image_size(&mut self, call: &mut Call<'_>) -> Answer {
        let (wish, [count]) = Self::wish(call)?;
        let Some(shape) = Shape::video(&wish, count) else {
            call.journal.missing(format!(
                "images for a movie: {count} of kind {} with {:#x}",
                wish[1], wish[2]
            ))?;
            return Err(codes::BAD_SIZE.into());
        };
        Out::new().u64(shape.bytes(count)?).u64(shape.alignment).reply()
    }
    fn create_video_image(&mut self, call: &mut Call<'_>) -> Answer {
        let (wish, [count, memory]) = Self::wish(call)?;
        Out::new().u32(self.images.add_video(wish, count, memory)?).reply()
    }
    /// How the game's processor reads a decoder image (961): kind 0xa NV12 (two planes), 0x9 BGRA8,
    /// or 0x8 RGBA8 (single plane), matching upstream `GetCpuUserImageDescriptor`.
    fn video_descriptor_words(image: &crate::images::VideoImage) -> [u32; 32] {
        let pitch = image.shape.pitch as u32;
        let mut words = [0u32; 32];
        words[0] = image.format.descriptor_kind();
        words[2] = image.offset as u32;
        words[4] = pitch;
        if image.format == crate::images::VideoFormat::Nv12 {
            words[6] = image.color() as u32;
            words[8] = pitch;
        }
        words
    }
    fn describe_video_image(&mut self, call: &mut Call<'_>) -> Answer {
        let image = self.images.video(call.params().u32()?)?;
        Self::video_descriptor_words(&image).into_iter().fold(Out::new(), Out::u32).reply()
    }
    /// Feature CPU image descriptor (361, 861): decoder descriptor if video image, else 32 zeroed words (upstream `GetCpuImageDescriptor`).
    fn describe_feature_image(&mut self, call: &mut Call<'_>) -> Answer {
        let id = call.params().u32()?;
        let words = self
            .images
            .video(id)
            .map(|image| Self::video_descriptor_words(&image))
            .unwrap_or([0u32; 32]);
        words.into_iter().fold(Out::new(), Out::u32).reply()
    }
    /// It marks an image as one of a window, which changes nothing here.
    fn window_image(&mut self, call: &mut Call<'_>) -> Answer {
        let id = call.params().u32()?;
        if self.images.image(id).is_err() {
            self.images.video(id)?;
        }
        done()
    }

    /// `UnmapNativeImage` (427): validates the image (display or decoder) and releases any alias
    /// GPU mapping created by `MapNativeImage` (426) for a decoder image.
    fn unmap_image(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let id = params.u32()?;
        let is_video = self.images.image(id).is_err();
        if is_video {
            self.images.video(id)?;
        }
        if call.request.data.len() >= 16 {
            let space = params.u32()?;
            let va_lo = params.u32()?;
            let va_hi = params.u32()?;
            let va = u64::from(va_lo) | (u64::from(va_hi) << 32);
            if va != 0 {
                let _ = self.graphics.spaces.unmap_alias(space, va);
            }
        }
        done()
    }

    /// Where the image is mapped, its place in its memory, and its description. The game maps the memory itself.
    fn describe(&self, id: u32, address: u64) -> Answer {
        let image = self.images.image(id)?;
        let mut words = [0; 32];
        words[0] = 1;
        words[1..3].copy_from_slice(&image.wish[1..3]);
        words[4] = image.shape.block_height_log2;
        words[5] = (image.shape.pitch / 64) as u32;
        words[8..10].fill(1);
        words[11] = u32::try_from(image.shape.size).map_err(|_| codes::BAD_SIZE)?;
        let out = Out::new().u64(address).u64(image.offset);
        words.into_iter().fold(out, Out::u32).u32(0).reply()
    }

    /// Descriptor reply for a decoder image (911) in `MapNativeImage` (426) and `QueryNativeImage`
    /// (428), matching upstream `Nx2NativeObjects::QueryMappedImage`.
    fn describe_video_mapped(
        image: &crate::images::VideoImage,
        address: u64,
        mapped: bool,
    ) -> Answer {
        let size = u32::try_from(image.shape.size).map_err(|_| codes::BAD_SIZE)?;
        let second = if mapped {
            address.saturating_add(image.shape.size.saturating_sub(1))
        } else {
            image.offset
        };
        let mut words = [0u32; 32];
        words[0] = 1;
        words[1] = if image.format == crate::images::VideoFormat::Nv12 { 1 } else { 2 };
        words[2] = image.wish[2];
        words[4] = if image.format == crate::images::VideoFormat::Nv12 { 0 } else { 4 };
        words[5] = (image.shape.pitch / 64) as u32;
        words[8] = 0x0100_0001;
        words[9] = 1;
        words[10] = if mapped { 0 } else { image.offset as u32 };
        words[11] = size;
        let out = Out::new().u64(address).u64(second);
        words.into_iter().fold(out, Out::u32).u32(0).reply()
    }

    fn query_image(&mut self, call: &mut Call<'_>) -> Answer {
        let id = call.params().u32()?;
        if let Ok(video) = self.images.video(id) {
            return Self::describe_video_mapped(&video, 0, false);
        }
        self.describe(id, 0)
    }
    /// The image, a word that is not known, and the number of an address space.
    fn map_image(&mut self, call: &mut Call<'_>) -> Answer {
        let [id, _, space] = words(call)?;
        if let Ok((video, became_gpu_read)) = self.images.mark_video_gpu_read(id) {
            if became_gpu_read {
                video.relayout_to_block_linear();
            }
            let at = if let Some((_, va, _)) = video.address(&self.graphics.spaces, Some(space)) {
                va.0
            } else {
                let kind = if video.format == crate::images::VideoFormat::Nv12 { 0 } else { 6 };
                self.graphics
                    .spaces
                    .map_alias(space, &video.pieces, video.offset, video.shape.size, kind)?
                    .0
            };
            return Self::describe_video_mapped(&video, at, true);
        }
        let image = self.images.image(id)?;
        let at = image.address(&self.graphics.spaces, Some(space)).ok_or(codes::NOT_MAPPED)?.1;
        self.describe(id, at.0)
    }

    fn attach(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (version, most) = (params.u32()?, params.u32()?);
        let [Object::Memory(client), Object::Memory(server)] = *call.request.copied else {
            return Err(results::BAD_MEMORY.into());
        };
        if version != 1 {
            call.journal
                .say(format!("graphics server 204: version {version} of the shared memory"));
        }
        self.detach(call.kernel);
        let memory = [client, server];
        memory.iter().for_each(|m| call.kernel.keep_memory(*m));
        let pieces =
            memory.map(|m| Pieces(call.memory().memory().clone(), call.kernel.memory_pieces(m)));
        let [client, server] = pieces;
        if client.size() < 0x1000 || server.size() < 0x2000 {
            memory.iter().for_each(|m| call.kernel.release_memory(*m));
            return Err(results::BAD_MEMORY.into());
        }
        let events = [call.kernel.create_event(), call.kernel.create_event()];
        let number = self.graphics.pages.next.fetch_add(1, Ordering::Relaxed);
        let count = most.min(MOST_VALUES);
        let answered = call.kernel.signaller(events[1]);
        let page = Page { number, client, server, count, values: BTreeMap::new(), answered };
        page.head();
        // From here on it hears of new values. An older one that is read below does not replace them.
        lock(&self.graphics.pages.all).push(page);
        for id in 0..count.min(SYNCPOINTS) {
            let value = self.graphics.syncpoints.value(id);
            let mut pages = lock(&self.graphics.pages.all);
            if let Some(page) = pages.iter_mut().find(|p| p.number == number) {
                page.set(id, value);
            }
        }
        let pages = self.graphics.pages.clone();
        call.kernel.on_signalled(events[0], Box::new(move || pages.look(number)));
        self.attached = Some(Attached { number, memory, events });
        let copies = vec![Give::WritableEvent(events[0]), Give::Event(events[1])];
        Ok(Reply { copies, ..Reply::ok() })
    }

    fn detach(&mut self, kernel: &mut dyn KernelCalls) {
        let Some(attached) = self.attached.take() else { return };
        lock(&self.graphics.pages.all).retain(|page| page.number != attached.number);
        attached.memory.into_iter().for_each(|m| kernel.release_memory(m));
        attached.events.into_iter().for_each(|e| kernel.close_event(e));
    }
}

impl Interface for GraphicsServer {
    const NAME: &'static str = "graphics server";
    const TIPC: &'static [Command<Self>] = &[
        guess(4, "Boot (Switch 2)", 0, 0, Self::nothing),
        guess(5, "Unknown5", 0, 0, Self::nothing),
        fixed(11, "RegisterClientHandle", 0, 0, Self::register),
        guess(101, "Unknown101", 0, 0, Self::nothing),
        real(111, "CreateNativeMemory", 12, 4, Self::create_memory),
        real(112, "DestroyNativeMemory", 4, 0, Self::destroy_memory),
        guess(113, "Unknown113", 0, ZEROS, Self::unknown),
        real(114, "BindNativeMemory", 20, 0, Self::bind_memory),
        fixed(115, "QueryGrantedFeatures", 8, 8, Self::features),
        guess(120, "Unknown120", 0, ZEROS, Self::unknown),
        guess(121, "Unknown121", 0, ZEROS, Self::unknown),
        guess(122, "Unknown122", 0, ZEROS, Self::unknown),
        guess(123, "Unknown123", 0, ZEROS, Self::unknown),
        guess(124, "Unknown124", 0, ZEROS, Self::unknown),
        guess(125, "Unknown125", 0, ZEROS, Self::unknown),
        guess(126, "GetSessionFlag (guessed)", 0, 4, Self::session_flag),
        guess(131, "Unknown131", 0, ZEROS, Self::unknown),
        guess(133, "Unknown133", 0, ZEROS, Self::unknown),
        guess(187, "Unknown187", 0, ZEROS, Self::unknown),
        fixed(201, "CheckPermission201", 0, 0, Self::nothing),
        guess(202, "OpenSyncptSession", 0, 0, Self::syncpoints),
        guess(204, "AttachSyncptMemory", 8, 0, Self::attach),
        guess(211, "Unknown211", 0, ZEROS, Self::unknown),
        guess(212, "Unknown212", 0, ZEROS, Self::unknown),
        guess(213, "Unknown213", 0, ZEROS, Self::unknown),
        guess(214, "Unknown214", 0, ZEROS, Self::unknown),
        guess(215, "Unknown215", 0, ZEROS, Self::unknown),
        fixed(301, "CheckPermission301", 0, 0, Self::nothing),
        guess(303, "Unknown303", 0, ZEROS, Self::unknown),
        guess(305, "OpenViSession", 8, 0, Self::display),
        real(311, "CreateFeatureImagePool311", 72, 4, Self::create_image),
        real(312, "DestroyFeatureImagePool312", 4, 0, Self::destroy_image),
        fixed(314, "DestroyNativeWindowAliasImagePool", 4, 0, Self::window_image),
        fixed(315, "CreateNativeWindowAliasImagePool", 4, 0, Self::window_image),
        real(321, "CreateFeatureImagePool321", 72, 4, Self::create_image),
        real(361, "GetFeatureCpuImageDescriptor361", 4, 128, Self::describe_feature_image),
        real(391, "CalculateFeatureImagePoolSize391", 68, 16, Self::requirements),
        fixed(401, "CheckPermission401", 0, 0, Self::nothing),
        fixed(402, "CheckPermission402", 0, 0, Self::nothing),
        fixed(403, "CheckPermission403", 0, 0, Self::nothing),
        real(423, "BindNativeGpuMemory", 32, 0, Self::bind_graphics_memory),
        guess(424, "Unknown424", 0, ZEROS, Self::unknown),
        guess(425, "Unknown425", 0, ZEROS, Self::unknown),
        guess(426, "MapNativeImage", 12, 148, Self::map_image),
        real(427, "UnmapNativeImage", 4, 0, Self::unmap_image),
        guess(428, "QueryNativeImage", 4, 148, Self::query_image),
        real(429, "CreateNativeImage", 72, 4, Self::create_image),
        real(430, "DestroyNativeImage", 4, 0, Self::destroy_image),
        fixed(434, "AttachGpuAddressSpace", 4, 0, Self::nothing),
        real(435, "CalculateNativeImageSize", 68, 8, Self::image_size),
        guess(436, "Unknown436", 0, ZEROS, Self::unknown),
        guess(461, "Unknown461", 0, ZEROS, Self::unknown),
        guess(462, "Unknown462", 0, ZEROS, Self::unknown),
        guess(463, "Unknown463", 0, ZEROS, Self::unknown),
        guess(464, "Unknown464", 0, ZEROS, Self::unknown),
        guess(465, "Unknown465", 0, ZEROS, Self::unknown),
        guess(466, "Unknown466", 0, ZEROS, Self::unknown),
        guess(467, "Unknown467", 0, ZEROS, Self::unknown),
        guess(468, "Unknown468", 0, ZEROS, Self::unknown),
        guess(493, "Unknown493", 0, ZEROS, Self::unknown),
        fixed(494, "CheckPermission494", 0, 0, Self::nothing),
        guess(497, "OpenGpuSession", 8, 0, Self::processor),
        guess(601, "CameraInitialize (guessed)", 0, 0, Self::nothing),
        guess(602, "OpenCameraContext (guessed)", 0, 0, Self::camera),
        guess(603, "Unknown603", 0, ZEROS, Self::unknown),
        real(612, "DestroyFeatureImagePool612", 4, 0, Self::destroy_image),
        guess(613, "Unknown613", 0, ZEROS, Self::unknown),
        guess(614, "Unknown614", 0, ZEROS, Self::unknown),
        real(615, "CreateFeatureImagePool615", 72, 4, Self::create_image),
        real(691, "CalculateFeatureImagePoolSize691", 68, 16, Self::requirements),
        fixed(801, "CheckPermission801", 0, 0, Self::nothing),
        guess(802, "Unknown802", 0, ZEROS, Self::unknown),
        guess(803, "Unknown803", 0, ZEROS, Self::unknown),
        real(811, "CreateFeatureImagePool811", 72, 4, Self::create_image),
        real(812, "DestroyFeatureImagePool812", 4, 0, Self::destroy_image),
        guess(813, "Unknown813", 0, ZEROS, Self::unknown),
        guess(814, "Unknown814", 0, ZEROS, Self::unknown),
        real(861, "GetFeatureCpuImageDescriptor861", 4, 128, Self::describe_feature_image),
        real(891, "CalculateFeatureImagePoolSize891", 68, 16, Self::requirements),
        guess(901, "VideoInitialize (guessed)", 0, 0, Self::nothing),
        guess(902, "OpenVideoDecoderSession (guessed)", 0, 0, Self::video),
        guess(903, "VideoFinalize (guessed)", 0, 0, Self::nothing),
        guess(905, "OpenVideoDecoderSessionWithFlag (guessed)", 0, 0, Self::video),
        guess(906, "OpenVideoDecoderSessionWithVersion", 0, 0, Self::video),
        real(911, "CreateDecoderImage", 72, 4, Self::create_video_image),
        real(912, "DestroyDecoderImage", 4, 0, Self::destroy_image),
        real(961, "GetCpuUserImageDescriptor", 4, 128, Self::describe_video_image),
        real(991, "CalculateDecoderImagePoolBuffer", 68, 16, Self::video_image_size),
        guess(1001, "VideoInitialize2 (guessed)", 0, 0, Self::nothing),
        guess(1002, "OpenVideoDecoderSession2 (guessed)", 0, 0, Self::video),
        guess(1003, "Unknown1003", 0, ZEROS, Self::unknown),
        guess(1011, "Unknown1011", 0, ZEROS, Self::unknown),
        guess(1012, "Unknown1012", 0, ZEROS, Self::unknown),
        guess(1091, "Unknown1091", 0, ZEROS, Self::unknown),
        fixed(1101, "CheckPermission1101", 0, 0, Self::nothing),
        fixed(1102, "CheckPermission1102", 0, 0, Self::nothing),
        fixed(1111, "SetFeatureVersion", 4, 0, Self::nothing),
        guess(1112, "Unknown1112", 0, ZEROS, Self::unknown),
        guess(1113, "Unknown1113", 0, ZEROS, Self::unknown),
        real(1121, "OpenGpuTimeSession", 0, 0, Self::gpu_time),
        guess(1201, "ChatInitialize (guessed)", 0, 0, Self::nothing),
        guess(1202, "OpenChatSession (guessed)", 0, 0, Self::chat),
        guess(1203, "Unknown1203", 0, ZEROS, Self::unknown),
        real(1211, "CreateChatImagePool (guessed)", 72, 4, Self::create_image),
        real(1212, "DestroyFeatureImagePool1212", 4, 0, Self::destroy_image),
        real(1291, "CalculateChatImagePoolSize (guessed)", 68, 16, Self::requirements),
        guess(1402, "OpenNvsrvSession", 0, 0, Self::driver),
        fixed(1501, "CheckPermission1501", 0, 0, Self::nothing),
        fixed(1502, "CheckPermission1502", 0, 0, Self::nothing),
        fixed(1503, "CheckPermission1503", 0, 0, Self::nothing),
        real(1510, "CalculateRequirements", 68, 16, Self::requirements),
        fixed(1601, "CheckPermission1601", 0, 0, Self::nothing),
        guess(1602, "Unknown1602", 0, ZEROS, Self::unknown),
        guess(1603, "Unknown1603", 0, ZEROS, Self::unknown),
        real(1611, "CreateFeatureImagePool1611", 72, 4, Self::create_image),
        real(1612, "DestroyFeatureImagePool1612", 4, 0, Self::destroy_image),
        real(1691, "CalculateFeatureImagePoolSize1691", 68, 16, Self::requirements),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.detach(kernel);
    }
}

/// `nx2:gpu_time`, handed out by `gsv` 1121 (upstream `INx2GpuTimeSession`).
pub struct GpuTimeSession;

impl GpuTimeSession {
    fn handshake(&mut self, call: &mut Call<'_>) -> Answer {
        Out::new().bytes(8, &call.params().bytes::<8>(8)?).reply()
    }
    fn query_span(&mut self, _: &mut Call<'_>) -> Answer {
        // IPC::ResultNotSupported (HIPC module 11, description 1).
        Err(ResultCode::new(11, 1).into())
    }
}

impl Interface for GpuTimeSession {
    const NAME: &'static str = "nx2:gpu_time";
    const TIPC: &'static [Command<Self>] = &[
        real(0, "Handshake", 8, 8, Self::handshake),
        fixed(11, "QueryApplicationGpuTimeSpan", 0, 0, Self::query_span),
    ];
}

/// `nx2:camera`, handed out by `gsv` 602 (upstream `INx2CameraSession`, speaks CMIF).
#[derive(Default)]
pub struct CameraSession {
    event: Option<EventId>,
}

impl CameraSession {
    fn open_camera(&mut self, call: &mut Call<'_>) -> Answer {
        let _name: [u8; 16] = call.params().bytes(1)?;
        Out::new().u64(0).reply()
    }
    fn camera_event(&mut self, call: &mut Call<'_>) -> Answer {
        let _id = call.params().u64()?;
        let ev = *self.event.get_or_insert_with(|| call.kernel.create_event());
        event(ev)
    }
    fn check_preference(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

impl Interface for CameraSession {
    const NAME: &'static str = "nx2:camera";
    const CMIF: &'static [Command<Self>] = &[
        guess(3, "OpenCamera", 16, 8, Self::open_camera),
        guess(21, "GetCameraEvent", 8, 0, Self::camera_event),
        guess(29, "CheckImagePreference", 0, 0, Self::check_preference),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        if let Some(ev) = self.event.take() {
            kernel.close_event(ev);
        }
    }
}

/// `nx2:chat:gsv`, handed out by `gsv` 1202 (upstream `INx2ChatGsvSession`).
#[derive(Default)]
pub struct ChatGsvSession {
    events: Events<u32>,
}

impl ChatGsvSession {
    fn event_id(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
    fn get_event(&mut self, call: &mut Call<'_>) -> Answer {
        let id = call.params().u32()?;
        event(self.events.get(id, call.kernel).0)
    }
    fn open_virtual_display(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

impl Interface for ChatGsvSession {
    const NAME: &'static str = "nx2:chat:gsv";
    const TIPC: &'static [Command<Self>] = &[
        guess(1, "GetEventId (guessed)", 0, 4, Self::event_id),
        guess(11, "GetEvent (guessed)", 4, 0, Self::get_event),
        fixed(103, "OpenVirtualDisplay", 0, 0, Self::open_virtual_display),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.events.close(kernel);
    }
}

/// The syncpoint server. It names a syncpoint by the inverse of its number.
pub struct SyncpointSession {
    syncpoints: Arc<dyn Syncpoints>,
    slots: BTreeMap<u32, Slot>,
}

/// An event that a game waits for, and what will signal it.
struct Slot {
    event: EventId,
    /// Signalled after `event` by a wait that is over. The game does not see it.
    landed: EventId,
    call: Option<u64>,
}

impl SyncpointSession {
    fn handshake(&mut self, call: &mut Call<'_>) -> Answer {
        Out::new().bytes(8, &call.params().bytes::<8>(8)?).reply()
    }
    /// The driver takes only a number below 0x400. 32 is the reference.
    fn count(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(32).reply()
    }
    /// The driver sends the smaller of command 1's answer and 63. What it wants to know is not known.
    fn unknown(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bytes(8, &[0; ZEROS]).reply()
    }
    fn value(&mut self, call: &mut Call<'_>) -> Answer {
        let id = !call.params().u32()?;
        let value = if id < SYNCPOINTS { self.syncpoints.value(id) } else { 0 };
        Out::new().u64(value.into()).u32(0).reply()
    }

    fn slot(&mut self, number: u32, kernel: &mut dyn KernelCalls) -> Result<&mut Slot, ResultCode> {
        if number >= SLOTS {
            return Err(results::UNKNOWN);
        }
        Ok(self.slots.entry(number).or_insert_with(|| Slot {
            event: kernel.create_event(),
            landed: kernel.create_event(),
            call: None,
        }))
    }
    fn slot_event(&mut self, call: &mut Call<'_>) -> Answer {
        let number = call.params().u32()?;
        event(self.slot(number, call.kernel)?.event)
    }

    /// Signals the event of a slot when a syncpoint reaches a value. What the last parameter says, 32 or 64 bits, makes no
    /// difference, as syncpoints have 32.
    fn wait(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (number, id, value) = (params.u32()?, !params.u32()?, params.i64()?);
        let syncpoints = self.syncpoints.clone();
        let slot = self.slot(number, call.kernel)?;
        // A wait that is over signals the slot, perhaps only now on another thread. A signal that came after the event
        // is cleared would end the new wait.
        if let Some(before) = slot.call
            && !syncpoints.cancel(before)
            && !call.kernel.is_signalled(slot.landed)
        {
            return Err(Halt::Wait(slot.landed));
        }
        slot.call = None;
        call.kernel.clear(slot.landed);
        call.kernel.clear(slot.event);
        if id >= SYNCPOINTS {
            call.journal.say(format!("syncpoint server 201: there is no syncpoint {id}"));
            call.kernel.signal(slot.event);
            return done();
        }
        let signals = [slot.event, slot.landed].map(|e| call.kernel.signaller(e));
        let over = Box::new(move || signals.iter().for_each(|signal| signal.signal()));
        slot.call = Some(syncpoints.on_reached(Fence { id, value: value as u32 }, over));
        done()
    }

    /// The driver waits for the slot's event after this in any case, and looks at the value again itself.
    fn cancel(&mut self, call: &mut Call<'_>) -> Answer {
        let number = call.params().u32()?;
        let syncpoints = self.syncpoints.clone();
        let slot = self.slot(number, call.kernel)?;
        if slot.call.is_some_and(|before| syncpoints.cancel(before)) {
            slot.call = None;
        }
        call.kernel.signal(slot.event);
        done()
    }
}

impl Interface for SyncpointSession {
    const NAME: &'static str = "syncpoint server";
    const TIPC: &'static [Command<Self>] = &[
        real(0, "Handshake", 8, 8, Self::handshake),
        guess(1, "GetCount", 0, 4, Self::count),
        guess(21, "Unknown21", 4, ZEROS, Self::unknown),
        guess(22, "GetSlotEvent", 4, 0, Self::slot_event),
        real(103, "QueryCounter", 4, 12, Self::value),
        guess(201, "RequestSlotEvent", 20, 0, Self::wait),
        guess(202, "CancelSlotEvent", 4, 0, Self::cancel),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        for slot in std::mem::take(&mut self.slots).into_values() {
            if let Some(call) = slot.call {
                self.syncpoints.cancel(call);
            }
            kernel.close_event(slot.event);
            kernel.close_event(slot.landed);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use nx2_kernel::ipc::{Direction, Outcome, Protocol, Request};
    use nx2_types::VAddr;

    use super::*;
    use crate::testing::{AT, Counters, FakeGpu, FakeKernel, Probe, buffer};

    const PERMISSIONS: [u32; 12] =
        [301, 401, 402, 403, 494, 801, 1101, 1102, 1501, 1502, 1503, 1601];

    fn graphics() -> (Arc<Counters>, Graphics) {
        let gpu = Arc::new(FakeGpu::default());
        (gpu.counters.clone(), Graphics::in_dock(gpu))
    }

    fn server(graphics: Graphics) -> Probe<GraphicsServer> {
        Probe::new(GraphicsServer::new(graphics)).tipc()
    }

    fn waits_for(slot: u32, id: u32, value: u64) -> Vec<u8> {
        let head = [slot.to_le_bytes(), (!id).to_le_bytes()].concat();
        [&head[..], &value.to_le_bytes(), &[0; 4]].concat()
    }

    /// Attaches two new pieces of memory, and returns where they are and the two events.
    fn attach(
        server: &mut Probe<GraphicsServer>,
        kernel: &mut FakeKernel,
    ) -> ([PAddr; 2], [EventId; 2]) {
        let memory = [0x1000, 0x2000].map(|size| kernel.game_memory(size));
        let copied = memory.map(Object::Memory);
        let reply = server.full(kernel, 204, &[1, 0, 0, 0, 0xff, 0xff, 0, 0], &[], &copied);
        assert_eq!(reply.result, ResultCode::SUCCESS);
        let [Give::WritableEvent(asked), Give::Event(answered)] = reply.copies[..] else {
            panic!("two events, the first of which the client signals")
        };
        (memory.map(|m| kernel.memory_pieces(m)[0].0), [asked, answered])
    }

    #[test]
    fn the_server() {
        let kernel = &mut FakeKernel::new();
        let (counters, graphics) = graphics();
        for _ in 0..5 {
            counters.increment(3);
        }
        let mut server = server(graphics);
        // The first commands of a game, in the order in which one was seen to send them.
        for command in [4, 11, 101] {
            server.gives(kernel, command, &[], &[]);
        }
        server.fails(kernel, 11, &[], results::UNKNOWN);
        let _: Probe<DriverSession> = server.hands(kernel, 1402, &[]);
        server.gives(kernel, 201, &[], &[]);
        // Of images that are not there. The other tests of these are with the images.
        for command in [
            112, 311, 312, 314, 315, 321, 423, 426, 427, 428, 429, 430, 612, 615, 811, 812, 912,
            961, 1211, 1212, 1611, 1612,
        ] {
            server.fails(kernel, command, &[0; 72], codes::NOT_THERE);
        }
        for command in [361, 861] {
            server.gives(kernel, command, &[0; 4], &[0; 128]);
        }
        for command in [
            113, 120, 121, 122, 123, 124, 125, 131, 133, 187, 211, 212, 213, 214, 215, 303, 424,
            425, 436, 461, 462, 463, 464, 465, 466, 467, 468, 493, 603, 613, 614, 802, 803, 813,
            814, 1003, 1011, 1012, 1091, 1112, 1113, 1203, 1602, 1603,
        ] {
            server.gives(kernel, command, &[], &[0; ZEROS]);
        }
        server.fails(kernel, 114, &[0; 20], codes::BAD_SIZE);
        server.fails(kernel, 911, &[0; 72], codes::BAD_SIZE);
        server.fails(kernel, 991, &[0; 68], codes::BAD_SIZE);
        server.gives(kernel, 111, &[0; 12], &[1, 0, 0, 0]);
        // One pixel, in blocks of 128 rows.
        server.gives(kernel, 435, &[0; 68], &0x2000_u64.to_le_bytes());
        let sizes = [0x2000_u64, 0x2000].map(u64::to_le_bytes).concat();
        for command in [391, 691, 891, 1291, 1510, 1691] {
            server.gives(kernel, command, &[0; 68], &sizes);
        }
        server.gives(kernel, 115, b"features", b"features");
        for command in PERMISSIONS {
            server.gives(kernel, command, &[], &[]);
        }
        let _: Probe<GpuSession> = server.hands(kernel, 497, &[0; 8]);
        let _: Probe<DisplaySession> = server.hands(kernel, 305, &[0; 8]);
        server.gives(kernel, 434, &[1, 0, 0, 0], &[]);
        server.gives(kernel, 5, &[], &[]);
        server.gives(kernel, 126, &[], &[0; 4]);
        server.gives(kernel, 1111, &[1, 0, 0, 0], &[]);
        let _: Probe<SyncpointSession> = server.hands(kernel, 202, &[]);
        let mut gpu_time: Probe<GpuTimeSession> = server.hands(kernel, 1121, &[]).tipc();
        gpu_time.gives(kernel, 0, b"gputime!", b"gputime!");
        gpu_time.fails(kernel, 11, &[], ResultCode::new(11, 1));
        gpu_time.all_tried(kernel);
        server.gives(kernel, 601, &[], &[]);
        let mut cam: Probe<CameraSession> = server.hands(kernel, 602, &[]);
        cam.gives(kernel, 3, &[0; 16], &[0; 8]);
        cam.event(kernel, 21, &[0; 8]);
        cam.gives(kernel, 29, &[], &[]);
        cam.session.close(kernel);
        cam.all_tried(kernel);
        server.gives(kernel, 1201, &[], &[]);
        let mut chat: Probe<ChatGsvSession> = server.hands(kernel, 1202, &[]).tipc();
        chat.gives(kernel, 1, &[], &[0; 4]);
        chat.event(kernel, 11, &[0; 4]);
        chat.gives(kernel, 103, &[], &[]);
        chat.session.close(kernel);
        chat.all_tried(kernel);
        for (first, open) in [(901, 902), (1001, 1002), (903, 905), (903, 906)] {
            server.gives(kernel, first, &[], &[]);
            let _: Probe<VideoServer> = server.hands(kernel, open, &[]);
        }
        let ([_, page], _) = attach(&mut server, kernel);
        let words: Vec<u32> =
            (0..8).map(|i| kernel.space.memory().read(PAddr(page.0 + i * 4))).collect();
        assert_eq!(words, [1, 0, 0x1f8, 0x40, 0, 0x1040, 0x100, 0x1100]);
        assert_eq!(kernel.space.memory().read::<u64>(PAddr(page.0 + 0x40 + 3 * 8)), 5);

        // Once more, then with what is not two pieces of memory of the right size.
        attach(&mut server, kernel);
        assert_eq!((kernel.kept.len(), kernel.events()), (2, 2));
        let small = kernel.game_memory(0x1000);
        for copied in [vec![], vec![Object::Other(1); 2], vec![Object::Memory(small); 2]] {
            let reply = server.full(kernel, 204, &[1, 0, 0, 0, 1, 0, 0, 0], &[], &copied);
            assert_eq!(reply.result, results::BAD_MEMORY);
        }
        attach(&mut server, kernel);
        server.session.close(kernel);
        assert_eq!((kernel.kept.len(), kernel.events()), (0, 0));
        counters.increment(3);
        server.all_tried(kernel);
    }

    /// The number comes from one session, the space from another, and the memory from a third.
    #[test]
    fn a_game_maps_memory_in_the_space_of_the_driver() {
        let kernel = &mut FakeKernel::new();
        let port = Arc::new(FakeGpu::default());
        let mut server = server(Graphics::in_dock(port.clone()));
        let mut driver: Probe<DriverSession> = server.hands(kernel, 1402, &[]);
        let mut gpu: Probe<GpuSession> = server.hands(kernel, 497, &[0; 8]).tipc();
        let mut jobs: Probe<GpuSession> = gpu.hands(kernel, 22, &[]).tipc();
        gpu.gives(kernel, 33, &[], &[1, 0, 0, 0]);
        server.gives(kernel, 434, &[1, 0, 0, 0], &[]);
        kernel.space.copy_in(VAddr(AT), b"/dev/nvhost-as-gpu\0").expect("mapped");
        let path = [buffer(0, 19, Direction::In, false)];
        driver.gives_with(kernel, 0, &[], &path, &[1, 0, 0, 0, 0, 0, 0, 0]);
        kernel.space.copy_in(VAddr(AT), &[0; 40]).expect("mapped");
        let parameters = [buffer(0, 40, Direction::In, false)];
        let allocate = [1, 0, 0, 0, 0x09, 0x41, 0x28, 0x40];
        driver.gives_with(kernel, 1, &allocate, &parameters, &[0; 4]);

        let ends = [AT, AT + 0x1fff].map(u64::to_le_bytes).concat();
        jobs.gives(kernel, 101, &ends, &[1, 0, 0, 0]);
        let mut map = [0; 64];
        map[0] = 1;
        map[4..20]
            .copy_from_slice(&[0x21_0000_0000, 0x21_0000_1fff_u64].map(u64::to_le_bytes).concat());
        (map[20], map[60]) = (1, 5);
        jobs.gives(kernel, 211, &map, &[]);
        let done = gpu.event(kernel, 12, &[5, 0, 0, 0]);
        assert!(kernel.is_signalled(done));
        let [(space, 40)] = port.spaces()[..] else { panic!("one space of 40 bits") };
        port.work(space);
        assert_eq!(port.page(space, 0x21_0000_1000), Some((PAddr(0x1000), 0)));
    }

    /// Looks at the page at the moment when it is signalled.
    #[test]
    fn whoever_waits_wakes_with_the_new_value_on_the_page() {
        let kernel = &mut FakeKernel::new();
        let gpu = Arc::new(FakeGpu::default());
        let (counters, graphics) = (gpu.counters.clone(), Graphics::in_dock(gpu.clone()));
        let mut server = server(graphics);
        let mut session: Probe<SyncpointSession> = server.hands(kernel, 202, &[]).tipc();
        let ([client, page], [asked, answered]) = attach(&mut server, kernel);
        let main = kernel.space.memory().clone();
        let value = PAddr(page.0 + 0x40 + 7 * 8);

        let seen = Arc::new(AtomicU64::new(u64::MAX));
        let event = session.event(kernel, 22, &[4, 0, 0, 0]);
        let look = {
            let (main, seen) = (main.clone(), seen.clone());
            move || seen.store(main.read(value), Ordering::Relaxed)
        };
        kernel.on_signal(event, Box::new(look));
        session.gives(kernel, 201, &waits_for(4, 7, 2), &[]);
        counters.increment(7);
        assert!(!kernel.is_signalled(event));
        assert_eq!(main.read::<u64>(value), 1);
        counters.increment(7);
        assert!(kernel.is_signalled(event));
        assert_eq!(seen.load(Ordering::Relaxed), 2);

        // The same for whoever waits with a bit in the shared memory.
        let bits = [PAddr(client.0 + 0x100), PAddr(page.0 + 0x1100)];
        kernel.clear(answered);
        let early = Arc::new(AtomicBool::new(false));
        let look = {
            let (main, early) = (main.clone(), early.clone());
            move || {
                let ready = main.read::<u64>(value) == 3 && main.read::<u64>(bits[1]) == 1 << 7;
                early.store(!ready, Ordering::Relaxed);
            }
        };
        kernel.on_signal(answered, Box::new(look));
        main.write(bits[0], 1_u64 << 7);
        counters.increment(7);
        assert!(kernel.is_signalled(answered) && !early.load(Ordering::Relaxed));
        // One that begins after the last increment is answered as soon as the client asks.
        kernel.clear(answered);
        main.write(bits[0], 0_u64);
        kernel.game_signals(asked);
        assert!(kernel.is_signalled(answered));
        // Nothing is left to answer, and another syncpoint is not its own.
        kernel.clear(answered);
        kernel.game_signals(asked);
        assert!(!kernel.is_signalled(answered));
        counters.increment(8);
        assert!(!kernel.is_signalled(answered));
    }

    #[test]
    fn an_old_value_does_not_replace_a_new_one() {
        let kernel = &mut FakeKernel::new();
        let (counters, graphics) = graphics();
        let ([_, page], _) = attach(&mut server(graphics.clone()), kernel);
        counters.increment(0);
        let read = || kernel.space.memory().read::<u64>(PAddr(page.0 + 0x40));
        lock(&graphics.pages.all)[0].set(0, 0);
        assert_eq!(read(), 1);
        for (value, there) in [(0x7fff_ffff, 0x7fff_ffff), (0xffff_fff0, 0xffff_fff0), (2, 2)] {
            lock(&graphics.pages.all)[0].set(0, value);
            assert_eq!(read(), there);
        }
    }

    #[test]
    fn the_syncpoint_server() {
        let kernel = &mut FakeKernel::new();
        let (counters, graphics) = graphics();
        let mut session: Probe<SyncpointSession> = server(graphics).hands(kernel, 202, &[]).tipc();
        session.gives(kernel, 0, b"a token!", b"a token!");
        session.gives(kernel, 1, &[], &[32, 0, 0, 0]);
        session.gives(kernel, 21, &[32, 0, 0, 0], &[0; 128]);
        counters.increment(9);
        session.gives(kernel, 103, &(!9_u32).to_le_bytes(), &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        session.gives(kernel, 103, &9_u32.to_le_bytes(), &[0; 12]);

        let event = session.event(kernel, 22, &[0; 4]);
        assert_eq!(session.event(kernel, 22, &[0; 4]), event);
        assert_ne!(session.event(kernel, 22, &[1, 0, 0, 0]), event);
        session.fails(kernel, 22, &[0, 0, 1, 0], results::UNKNOWN);

        // Reached already, not yet, and never.
        session.gives(kernel, 201, &waits_for(0, 9, 1), &[]);
        assert!(kernel.is_signalled(event));
        session.gives(kernel, 201, &waits_for(0, 9, 3), &[]);
        assert!(!kernel.is_signalled(event));
        session.gives(kernel, 201, &waits_for(0, 9, 4), &[]);
        assert_eq!(counters.waiting(), 1);
        counters.increment(9);
        counters.increment(9);
        assert!(!kernel.is_signalled(event), "the wait for 3 was replaced");
        counters.increment(9);
        assert!(kernel.is_signalled(event));
        session.gives(kernel, 201, &waits_for(0, 192, 1), &[]);
        assert!(kernel.is_signalled(event));

        // A cancel signals, also where nothing waits.
        session.gives(kernel, 201, &waits_for(0, 9, 100), &[]);
        assert!(!kernel.is_signalled(event));
        for _ in 0..2 {
            session.gives(kernel, 202, &[0; 4], &[]);
            assert!(kernel.is_signalled(event) && counters.waiting() == 0);
            kernel.clear(event);
        }
        session.gives(kernel, 201, &waits_for(0, 9, 100), &[]);
        session.session.close(kernel);
        assert_eq!((counters.waiting(), kernel.events()), (0, 0));
        session.all_tried(kernel);
    }

    /// Syncpoints whose calls the test makes itself, as another thread that is slow would.
    #[derive(Default)]
    struct Slow(Mutex<Vec<Box<dyn FnOnce() + Send>>>);

    impl Syncpoints for Slow {
        fn allocate(&self) -> Option<u32> {
            None
        }
        fn free(&self, _: u32) {}
        fn value(&self, _: u32) -> u32 {
            0
        }
        fn increment(&self, _: u32) {}
        fn watch(&self, _: Option<nx2_gpu::Watcher>) {}
        fn on_reached(&self, _: Fence, f: Box<dyn FnOnce() + Send>) -> u64 {
            lock(&self.0).push(f);
            0
        }
        fn cancel(&self, _: u64) -> bool {
            false
        }
    }

    #[test]
    fn a_late_signal_does_not_end_the_next_wait() {
        let kernel = &mut FakeKernel::new();
        let slow = Arc::new(Slow::default());
        let gpu = FakeGpu::with(slow.clone());
        let graphics = Graphics::in_dock(Arc::new(gpu));
        let mut session: Probe<SyncpointSession> = server(graphics).hands(kernel, 202, &[]).tipc();
        let event = session.event(kernel, 22, &[0; 4]);
        session.gives(kernel, 201, &waits_for(0, 9, 1), &[]);
        // The value is reached, and the signal is still on its way.
        let request = Request {
            protocol: Protocol::Tipc,
            command: 201,
            data: &waits_for(0, 9, 2),
            copied: &[],
            moved: &[],
            objects: &[],
            buffers: &[],
            pid: None,
        };
        let Outcome::Pending(landed) = session.session.request(&request, kernel) else {
            panic!("it does not wait for the signal")
        };
        let late = lock(&slow.0).remove(0);
        late();
        assert!(kernel.is_signalled(event) && kernel.is_signalled(landed));
        assert!(matches!(session.session.request(&request, kernel), Outcome::Reply(_)));
        assert!(!kernel.is_signalled(event));
    }
}
