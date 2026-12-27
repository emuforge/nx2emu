//! The graphics server's session for the display: 305 of the server gives it.
//!
//! Its numbers and meanings are the reference, mostly guesses.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nx2_gpu::Present;
use nx2_gpu::present_pacer::{
    DISPLAY_CAPABILITY_120HZ, display_refresh_rate_hz, display_refresh_rate_wire_mode,
    present_interval,
};
use nx2_kernel::ipc::{EventId, KernelCalls};
use nx2_types::ResultCode;

use crate::framework::{
    Answer, Call, Command, Interface, Out, done, event, fixed, guess, real, results,
};
use crate::graphics::{Graphics, Refresh, ZEROS};
use crate::images::{Images, Releases, fence, words};
use crate::saves::lock;
use crate::spaces::codes;

/// Events that a session has for what happens on the display.
const EVENTS: usize = 8;

/// A bit for each buffer that a layer can have.
const BUFFERS: u64 = 0x7fff;

/// The name of the only display, "default".
const DEFAULT_DISPLAY: u64 = u64::from_le_bytes(*b"default\0");

/// `VI` 7, for a display that is not there. the upstream reference has it from what the console's code compares with.
const NO_SUCH_DISPLAY: ResultCode = ResultCode::new(114, 7);

/// The commands that have an event tell of a change, where the display can have that change here.
const BIND_REFRESH_RATE: u32 = 263;
const BIND_MAX_RESOLUTION: u32 = 269;

/// The console's own screen, of which a game in handheld mode draws the top left part of its images.
const HANDHELD: [u32; 2] = [1920, 1080];

/// When pictures were shown: for each recorder the fence value of the last picture that names it, and the time in ticks.
type Shown = Arc<Mutex<[(u32, Option<u64>); 15]>>;

/// The part of an image that the display shows, of the part that was drawn (nx2_gsv.h:3126-3132): left, top, right, bottom.
fn scanned_out([left, top, right, bottom]: [u32; 4], docked: bool) -> [u32; 4] {
    match docked {
        true => [left, top, right, bottom],
        // Games keep the images that they have for a TV.
        false => [left, top, right.min(HANDHELD[0]), bottom.min(HANDHELD[1])],
    }
}

/// The display session.
pub struct DisplaySession {
    number: u64,
    graphics: Graphics,
    images: Arc<Images>,
    releases: Option<Arc<Releases>>,
    shown: Shown,
    refresh: Arc<Refresh>,
    events: [Option<EventId>; EVENTS],
    /// The command that bound each event to a change.
    changes: [Option<u32>; EVENTS],
    others: Vec<EventId>,
    /// What the game said that it can do: 120 Hz (bit 1), and a rate that varies (bit 63).
    capabilities: u64,
    /// What the game was told last: the display's rate, and whether the console is in its dock.
    refresh_hz: u32,
    docked: bool,
}

impl DisplaySession {
    pub(crate) fn new(graphics: Graphics, images: Arc<Images>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        let refresh = graphics.refresh.clone();
        let docked = graphics.applet.state().docked;
        Self {
            number,
            graphics,
            images,
            releases: None,
            shown: Shown::default(),
            refresh,
            events: [None; EVENTS],
            changes: [None; EVENTS],
            others: Vec::new(),
            capabilities: 0,
            refresh_hz: 60,
            docked,
        }
    }

    /// `UpdateDisplayRefreshRate`, and the same for the dock, of which the upstream reference does not tell a running game here. It is looked
    /// at with each picture and each question.
    fn update(&mut self, kernel: &mut dyn KernelCalls) {
        let can_120hz = self.capabilities & DISPLAY_CAPABILITY_120HZ != 0;
        let refresh_hz = display_refresh_rate_hz(can_120hz, &self.graphics.display.settings());
        if std::mem::replace(&mut self.refresh_hz, refresh_hz) != refresh_hz {
            self.graphics.display.set_refresh_hz(refresh_hz);
            self.tell(BIND_REFRESH_RATE, kernel);
        }
        let docked = self.graphics.applet.state().docked;
        if std::mem::replace(&mut self.docked, docked) != docked {
            self.tell(BIND_MAX_RESOLUTION, kernel);
        }
    }

    /// Signals the events that a command bound.
    fn tell(&self, bind: u32, kernel: &mut dyn KernelCalls) {
        for (event, _) in self.events.iter().zip(self.changes).filter(|(_, by)| *by == Some(bind)) {
            event.iter().for_each(|event| kernel.signal(*event));
        }
    }

    fn handshake(&mut self, call: &mut Call<'_>) -> Answer {
        Out::new().bytes(8, &call.params().bytes::<8>(8)?).reply()
    }
    fn one(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(1).reply()
    }
    /// The driver takes a number below 8, and makes so many recorders for each layer.
    fn recorders(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(7).reply()
    }
    /// The event is never signalled, as it is not known what for.
    fn other_event(&mut self, call: &mut Call<'_>) -> Answer {
        let made = call.kernel.create_event();
        self.others.push(made);
        event(made)
    }
    /// What it means is not known. A game goes on with zeros.
    fn unknown(&mut self, call: &mut Call<'_>) -> Answer {
        let command = call.request.command;
        call.journal.once(format!("display session {command}: not known, answered with zeros"));
        Out::new().bytes(8, &[0; ZEROS]).reply()
    }
    /// A bit for each buffer of the layer that the game may take. It may take all 15: a fence of the present says when a
    /// buffer is free again.
    fn free_buffers(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(BUFFERS).reply()
    }

    /// Shows an image. The words that are read are the image (3), the part of it that was drawn (5), flags (6), after how many
    /// refreshes and at which rate (10), a recorder for the time when it is shown, counted from 1 (16), and the fence of the
    /// drawing (20 and 22). The answer has the buffers that the game may take, and the fence that is reached when this one is
    /// free again.
    ///
    /// It never waits: a game that chooses between 30 and 60 pictures a second itself measures how long a picture takes it,
    /// with this call and without its wait for that fence. the upstream reference holds other games back in this call, as it has their
    /// buffers free too early.
    fn present(&mut self, call: &mut Call<'_>) -> Answer {
        let words = words::<23>(call)?;
        self.update(call.kernel);
        let image = self.images.image(words[3])?;
        const FLIP: u32 = 1 << 18;
        let Some((mut layer, hold)) = image.layer(&self.graphics.spaces, words[5]) else {
            call.journal.once(format!("image {} is shown and has no graphics address", words[3]));
            return Err(codes::NOT_MAPPED.into());
        };
        layer.flip_y = words[6] & FLIP != 0;
        if words[6] & !FLIP != 0 {
            let what = "a present has other flags than to be flipped, which do nothing yet";
            call.journal.once(what.into());
        }
        layer.crop = scanned_out(layer.crop, self.docked);
        let gpu = &self.graphics.spaces.gpu;
        let releases = match &self.releases {
            Some(releases) => releases,
            None => self.releases.insert(Releases::new(gpu.syncpoints())?),
        };
        let (free, released) = releases.next();
        let recorder = (words[16] & 0xf).checked_sub(1).map(|recorder| recorder as usize);
        if let Some(recorder) = recorder {
            lock(&self.shown)[recorder] = (free.value, None);
        }
        let times = self.shown.clone();
        self.graphics.presents.fetch_add(1, Ordering::Relaxed);
        gpu.present(Present {
            layers: vec![layer],
            fences: fence(words[20], words[22]).into_iter().collect(),
            interval: present_interval(
                words[10],
                &self.graphics.display.settings(),
                self.refresh_hz,
            ),
            released: Box::new(move || {
                drop(hold);
                released();
            }),
            shown: Box::new(move |ticks| {
                if let Some(recorder) = recorder {
                    let (picture, time) = &mut lock(&times)[recorder];
                    if *picture == free.value {
                        *time = Some(ticks);
                    }
                }
            }),
        });
        Out::new().u64(BUFFERS).u32(!free.id).u32(0).u32(free.value).u32(0).reply()
    }

    /// The times of the picture that a recorder (3) was given to, for each step in a set of bits (4), and at most so many (6).
    /// The answer is how many bytes they have, and 1 while there are none.
    ///
    /// All five steps have the time when the picture was shown, as in the upstream reference. It is a guess for all but that one.
    fn times(&mut self, call: &mut Call<'_>) -> Answer {
        const STEPS: u32 = 0x1f;
        let words = words::<8>(call)?;
        let recorder = usize::try_from(words[3]).ok();
        let time = recorder.and_then(|n| lock(&self.shown).get(n).copied());
        let (_, Some(ticks)) = time.ok_or(results::UNKNOWN)? else {
            return Out::new().u64(0).u32(1).reply();
        };
        let most = usize::try_from(u64::from(words[6]) | u64::from(words[7]) << 32);
        let count = ((words[4] & STEPS).count_ones() as usize).min(most.unwrap_or(usize::MAX));
        let count = call.write_items(0, &vec![ticks.to_le_bytes(); count])?;
        Out::new().u64(count as u64 * 8).u32(0).reply()
    }

    /// A buffer that the game took and does not show. It is free at once.
    fn cancel(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(BUFFERS).bytes(4, &[0; 16]).reply()
    }
    /// The rate as a bit: 60 Hz (1), 120 Hz (2), or one that varies (1 << 63), which this display never has.
    fn refresh_rate(&mut self, call: &mut Call<'_>) -> Answer {
        self.update(call.kernel);
        Out::new().u64(display_refresh_rate_wire_mode(self.refresh_hz)).reply()
    }
    /// How large the images may be, as a number that games turn into a size: 1 for 1280x720, 2 for 1920x1080, 4 and 8 for
    /// 2560x1440 (what one game does with them, from the upstream reference). The console's own screen has 1920x1080.
    fn max_resolution(&mut self, call: &mut Call<'_>) -> Answer {
        if call.params().u64()? != DEFAULT_DISPLAY {
            return Err(NO_SUCH_DISPLAY.into());
        }
        self.update(call.kernel);
        Out::new().u64(if self.docked { 4 } else { 2 }).reply()
    }
    /// What the game can do: the display's name, bits, and which of the bits count.
    fn set_capability(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (name, value, mask) = (params.u64()?, params.u64()?, params.u64()?);
        if name == DEFAULT_DISPLAY {
            self.capabilities = self.capabilities & !mask | value & mask;
            self.update(call.kernel);
        }
        done()
    }
    /// 1 is a display without high dynamic range, 2 one with it. Then how bright it gets, in candela per square metre.
    fn dynamic_range(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(1).u32(300).reply()
    }
    /// How bright white is, in the same unit. Both numbers are where the console's own setting starts, as the upstream reference has it.
    fn white(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(200).reply()
    }

    fn slot(index: u32) -> Result<usize, ResultCode> {
        usize::try_from(index).ok().filter(|slot| *slot < EVENTS).ok_or(results::UNKNOWN)
    }
    /// An event of the display. It comes with each refresh until the game says what it is for.
    fn native_event(&mut self, call: &mut Call<'_>) -> Answer {
        let index = call.params().u32()?;
        let slot = &mut self.events[Self::slot(index)?];
        if slot.is_none() {
            let made = call.kernel.create_event();
            *slot = Some(made);
            self.refresh.add((self.number, index), call.kernel.signaller(made));
        }
        event(slot.expect("it was just made"))
    }
    /// The display's name, which is always "default", and the event.
    fn bound(&self, call: &Call<'_>) -> Result<(u32, EventId), ResultCode> {
        let mut params = call.params();
        let (_name, index) = (params.i64()?, params.u32()?);
        Ok((index, self.events[Self::slot(index)?].ok_or(results::UNKNOWN)?))
    }
    fn bind_refresh(&mut self, call: &mut Call<'_>) -> Answer {
        let (index, event) = self.bound(call)?;
        self.changes[Self::slot(index)?] = None;
        self.refresh.add((self.number, index), call.kernel.signaller(event));
        done()
    }
    /// For a change of the display. It comes once now, so that the game asks for how the display is, and with each change of
    /// its rate or of the largest images. Nothing else changes here.
    fn bind_change(&mut self, call: &mut Call<'_>) -> Answer {
        let (index, event) = self.bound(call)?;
        self.changes[Self::slot(index)?] = Some(call.request.command);
        self.refresh.remove((self.number, index));
        call.kernel.signal(event);
        done()
    }
    fn unbind(&mut self, call: &mut Call<'_>) -> Answer {
        let (index, _) = self.bound(call)?;
        self.changes[Self::slot(index)?] = None;
        self.refresh.remove((self.number, index));
        done()
    }
}

impl Interface for DisplaySession {
    const NAME: &'static str = "display session";
    const TIPC: &'static [Command<Self>] = &[
        real(0, "Handshake", 8, 8, Self::handshake),
        guess(1, "Unknown1", 0, 4, Self::one),
        guess(3, "GetDisplayCount", 0, 4, Self::one),
        guess(5, "GetTimestampRecorderCount", 0, 4, Self::recorders),
        guess(11, "Unknown11", 0, 0, Self::other_event),
        guess(13, "Unknown13", 0, ZEROS, Self::unknown),
        real(31, "AcquireNativeEvent", 4, 0, Self::native_event),
        real(32, "DuplicateNativeEvent", 4, 0, Self::native_event),
        guess(51, "Unknown51", 0, ZEROS, Self::unknown),
        guess(53, "GetRecordedTimestamps", 32, 12, Self::times),
        guess(101, "Unknown101", 0, ZEROS, Self::unknown),
        guess(102, "Unknown102", 0, ZEROS, Self::unknown),
        real(103, "QueryDisplayRefreshRate", 8, 8, Self::refresh_rate),
        fixed(104, "QueryDisplayHdrStatus", 8, 12, Self::dynamic_range),
        fixed(105, "QueryDisplayHdrPaperWhite", 8, 4, Self::white),
        real(106, "GetBufferMaxResolution", 8, 8, Self::max_resolution),
        guess(107, "Unknown107", 0, ZEROS, Self::unknown),
        guess(108, "Unknown108", 0, ZEROS, Self::unknown),
        guess(111, "Unknown111", 0, ZEROS, Self::unknown),
        guess(112, "Unknown112", 0, ZEROS, Self::unknown),
        guess(113, "Unknown113", 0, ZEROS, Self::unknown),
        guess(201, "Unknown201", 0, ZEROS, Self::unknown),
        guess(202, "Unknown202", 0, ZEROS, Self::unknown),
        guess(212, "GetLayerBufferBits", 8, 8, Self::free_buffers),
        real(228, "CancelClientBuffer", 8, 24, Self::cancel),
        real(229, "PresentClientBuffer", 92, 24, Self::present),
        guess(230, "Unknown230", 0, ZEROS, Self::unknown),
        guess(231, "Unknown231", 0, ZEROS, Self::unknown),
        guess(232, "Unknown232", 0, ZEROS, Self::unknown),
        guess(251, "Unknown251", 0, ZEROS, Self::unknown),
        guess(252, "Unknown252", 0, ZEROS, Self::unknown),
        real(261, "BindDisplayVsyncEvent", 12, 0, Self::bind_refresh),
        real(262, "UnbindDisplayVsyncEvent", 12, 0, Self::unbind),
        real(263, "BindDisplayRefreshRateEvent", 12, 0, Self::bind_change),
        real(264, "UnbindDisplayRefreshRateEvent", 12, 0, Self::unbind),
        real(265, "BindDisplayHdrStatusEvent", 12, 0, Self::bind_change),
        real(266, "UnbindDisplayHdrStatusEvent", 12, 0, Self::unbind),
        real(267, "BindDisplayHdrPaperWhiteEvent", 12, 0, Self::bind_change),
        real(268, "UnbindDisplayHdrPaperWhiteEvent", 12, 0, Self::unbind),
        real(269, "BindDisplayBufferMaxResolutionEvent", 12, 0, Self::bind_change),
        real(270, "UnbindDisplayBufferMaxResolutionEvent", 12, 0, Self::unbind),
        real(271, "BindDisplayModeCapabilityEvent", 12, 0, Self::bind_change),
        real(272, "UnbindDisplayModeCapabilityEvent", 12, 0, Self::unbind),
        real(301, "SetDisplayModeCapability", 24, 0, Self::set_capability),
        guess(302, "Unknown302", 0, ZEROS, Self::unknown),
        guess(351, "Unknown351", 0, ZEROS, Self::unknown),
        guess(352, "Unknown352", 0, ZEROS, Self::unknown),
        guess(353, "Unknown353", 0, ZEROS, Self::unknown),
        guess(354, "Unknown354", 0, ZEROS, Self::unknown),
        guess(355, "Unknown355", 0, ZEROS, Self::unknown),
        guess(356, "Unknown356", 0, ZEROS, Self::unknown),
        guess(358, "Unknown358", 0, ZEROS, Self::unknown),
        guess(359, "Unknown359", 0, ZEROS, Self::unknown),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.changes = [None; EVENTS];
        for (index, event) in (0..).zip(std::mem::take(&mut self.events)) {
            self.refresh.remove((self.number, index));
            event.into_iter().for_each(|event| kernel.close_event(event));
        }
        self.others.drain(..).for_each(|event| kernel.close_event(event));
        // The next game begins at 60 Hz.
        if self.refresh_hz != 60 {
            self.graphics.display.set_refresh_hz(60);
        }
    }
}

#[cfg(test)]
mod tests {
    use nx2_gpu::DisplaySettings;

    use super::*;
    use crate::graphics::Graphics;
    use crate::testing::{FakeGpu, FakeKernel, Probe};

    fn named_event(index: u32) -> Vec<u8> {
        [b"default\0", &index.to_le_bytes()[..]].concat()
    }

    fn capability(name: &[u8; 8], value: u64) -> Vec<u8> {
        [*name, value.to_le_bytes(), 2_u64.to_le_bytes()].concat()
    }

    /// A display session, and events that are bound to a change of the rate (0) and of the largest images (1).
    fn told(kernel: &mut FakeKernel, graphics: &Graphics) -> (Probe<DisplaySession>, [EventId; 2]) {
        let mut display = Probe::new(DisplaySession::new(graphics.clone(), Arc::default())).tipc();
        let events = [(0, BIND_REFRESH_RATE), (1, BIND_MAX_RESOLUTION)].map(|(index, bind)| {
            let event = display.event(kernel, 31, &u32::to_le_bytes(index));
            display.gives(kernel, bind, &named_event(index), &[]);
            kernel.clear(event);
            event
        });
        (display, events)
    }

    #[test]
    fn a_game_that_can_do_120_hz_gets_it_unless_the_player_set_less() {
        let kernel = &mut FakeKernel::new();
        let graphics = Graphics::in_dock(Arc::new(FakeGpu::default()));
        let (mut display, [rate, size]) = told(kernel, &graphics);
        // Which rate the game gets, and whether it heard of it before.
        let mut asks = |kernel: &mut FakeKernel, can: u64, mode, heard| {
            display.gives(kernel, 301, &capability(b"default\0", can), &[]);
            display.gives(kernel, 103, b"default\0", &u64::to_le_bytes(mode));
            assert_eq!(kernel.is_signalled(rate), heard);
            kernel.clear(rate);
        };
        asks(kernel, 0, 1, false);
        let limited = DisplaySettings { fps_limit: 60, ..DisplaySettings::default() };
        asks(kernel, 2, 2, true);
        asks(kernel, 2, 2, false);
        graphics.display.set(limited);
        asks(kernel, 2, 1, true);
        graphics.display.set(DisplaySettings::default());
        asks(kernel, 2, 2, true);
        asks(kernel, 0, 1, true);
        assert!(!kernel.is_signalled(size));
    }

    #[test]
    fn the_consoles_own_screen_shows_the_top_left_of_large_images() {
        for (drawn, handheld) in
            [([3840, 2160], [1920, 1080]), ([1920, 1080], [1920, 1080]), ([1280, 720], [1280, 720])]
        {
            let [right, bottom] = drawn;
            assert_eq!(scanned_out([0, 0, right, bottom], true), [0, 0, right, bottom]);
            assert_eq!(scanned_out([0, 0, right, bottom], false), [0, 0, handheld[0], handheld[1]]);
        }
    }

    #[test]
    fn a_running_game_hears_of_the_dock() {
        let kernel = &mut FakeKernel::new();
        let graphics = Graphics::in_dock(Arc::new(FakeGpu::default()));
        let (mut display, [rate, size]) = told(kernel, &graphics);
        for (docked, mode) in [(false, 2), (true, 4)] {
            graphics.applet.set_docked(docked);
            // Also from a picture, and from one that cannot be shown.
            display.fails(kernel, 229, &[0; 92], codes::NOT_THERE);
            assert!(kernel.is_signalled(size) && !kernel.is_signalled(rate));
            kernel.clear(size);
            display.gives(kernel, 106, b"default\0", &u64::to_le_bytes(mode));
            assert!(!kernel.is_signalled(size));
        }
        display.gives(kernel, BIND_MAX_RESOLUTION + 1, &named_event(1), &[]);
        graphics.applet.set_docked(false);
        display.gives(kernel, 106, b"default\0", &u64::to_le_bytes(2));
        assert!(!kernel.is_signalled(size));
    }

    #[test]
    fn answers() {
        let kernel = &mut FakeKernel::new();
        let gpu = Arc::new(FakeGpu::default());
        let graphics = Graphics::in_dock(gpu.clone());
        let mut display = Probe::new(DisplaySession::new(graphics.clone(), Arc::default())).tipc();
        display.gives(kernel, 0, b"a token!", b"a token!");
        display.gives(kernel, 1, &[], &[1, 0, 0, 0]);
        display.gives(kernel, 3, &[], &[1, 0, 0, 0]);
        display.gives(kernel, 5, &[], &[7, 0, 0, 0]);
        for command in [
            13, 51, 101, 102, 107, 108, 111, 112, 113, 201, 202, 230, 231, 232, 251, 252, 302, 351,
            352, 353, 354, 355, 356, 358, 359,
        ] {
            display.gives(kernel, command, b"default\0", &[0; ZEROS]);
        }
        display.gives(kernel, 212, &[0; 8], &[0xff, 0x7f, 0, 0, 0, 0, 0, 0]);
        display.gives(kernel, 103, b"default\0", &[1, 0, 0, 0, 0, 0, 0, 0]);
        display.gives(kernel, 106, b"default\0", &[4, 0, 0, 0, 0, 0, 0, 0]);
        display.fails(kernel, 106, b"another\0", NO_SUCH_DISPLAY);
        display.gives(kernel, 301, &capability(b"another\0", 2), &[]);
        display.gives(kernel, 104, b"default\0", &[1, 0, 0, 0, 0, 0, 0, 0, 44, 1, 0, 0]);
        display.gives(kernel, 53, &[0; 32], &[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]);
        display.gives(kernel, 105, b"default\0", &[200, 0, 0, 0]);
        let mut free = [0; 24];
        free[..2].fill(0xff);
        free[1] = 0x7f;
        display.gives(kernel, 228, &[0; 8], &free);
        let other = display.event(kernel, 11, &[1, 0, 0, 0]);

        let event = display.event(kernel, 31, &[0; 4]);
        assert_eq!(display.event(kernel, 32, &[0; 4]), event);
        let refreshed = |kernel: &mut FakeKernel| {
            kernel.clear(event);
            gpu.refresh();
            kernel.is_signalled(event)
        };
        assert!(refreshed(kernel), "before it is bound");
        for bind in [263, 265, 267, 269, 271] {
            display.gives(kernel, 261, &named_event(0), &[]);
            assert!(refreshed(kernel));
            kernel.clear(event);
            display.gives(kernel, bind, &named_event(0), &[]);
            assert!(kernel.is_signalled(event), "once, for how it is now");
            assert!(!refreshed(kernel));
            display.gives(kernel, bind + 1, &named_event(0), &[]);
        }
        display.gives(kernel, 261, &named_event(0), &[]);
        display.gives(kernel, 262, &named_event(0), &[]);
        assert!(!refreshed(kernel) && !kernel.is_signalled(other));

        for command in [31, 32] {
            display.fails(kernel, command, &[8, 0, 0, 0], results::UNKNOWN);
        }
        // Never acquired, and out of range.
        for index in [1, 8, u32::MAX] {
            display.fails(kernel, 261, &named_event(index), results::UNKNOWN);
        }
        display.gives(kernel, 261, &named_event(0), &[]);
        display.session.close(kernel);
        assert_eq!(kernel.events(), 0);
        gpu.refresh();
        display.fails(kernel, 229, &[0; 92], codes::NOT_THERE);
        display.all_tried(kernel);
    }

    #[test]
    fn sessions_do_not_share_their_events() {
        let kernel = &mut FakeKernel::new();
        let gpu = Arc::new(FakeGpu::default());
        let graphics = Graphics::in_dock(gpu.clone());
        let new = || Probe::new(DisplaySession::new(graphics.clone(), Arc::default())).tipc();
        let (mut first, mut second) = (new(), new());
        first.event(kernel, 31, &[0; 4]);
        let event = second.event(kernel, 31, &[0; 4]);
        assert_eq!(graphics.refresh.count(), 2);
        first.session.close(kernel);
        assert_eq!(graphics.refresh.count(), 1);
        gpu.refresh();
        assert!(kernel.is_signalled(event));
    }
}
