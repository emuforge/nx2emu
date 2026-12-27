//! `core/hle/service/nx2_present_pacer.h` (upstream reference): how long a picture stays, and at which rate the display refreshes.
//!
//! [`Display`] is ours. It has the grid that the refresh event and the pictures share, and what the player sets.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Left out:
// - what paces a game whose frame rate a patch of its code unlocked: `UnpacedFpsCap` (77-93), `DisplayVsyncDeadline` (95-112),
//   `TimerVsyncSignals` (114-137), and video_core/host_vsync.h, which only they use;
// - the lock for online play, the frame rate cap of Android's display, and the speed limit, which is always 100 here;
// - `Nx2RequestedFrameDurationUs` and `Nx2RealTimeSpeedPercent` (51-59), which are for a line in the log.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

const SECOND: u64 = 1_000_000_000;

/// `Nx2DisplayCapability120Hz`, a bit of what a game says that it can do.
pub const DISPLAY_CAPABILITY_120HZ: u64 = 1 << 1;

/// What the player sets. All of it can change while a game runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplaySettings {
    /// `fps_limit`: at most so many pictures a second, or 0 for as many as the game asks for.
    pub fps_limit: u32,
    /// `nx2_frame_rate_limit`, from 30 to 240: how often a second the display tells the game that it refreshed. Games begin
    /// their pictures on that, so with another rate than 60 only one that goes by the clock keeps its speed.
    pub vsync_hz: u32,
    /// A game that can do 120 Hz gets it.
    pub allow_120hz: bool,
}

impl Default for DisplaySettings {
    fn default() -> Self {
        Self { fps_limit: 0, vsync_hz: 60, allow_120hz: true }
    }
}

/// `Nx2DisplayRefreshRateHz`: 60, or 120 when the game can do it and nothing set by the player is below that.
#[must_use]
pub const fn display_refresh_rate_hz(capability_120hz: bool, settings: &DisplaySettings) -> u32 {
    let DisplaySettings { fps_limit, vsync_hz, allow_120hz } = *settings;
    if !capability_120hz || !allow_120hz {
        return 60;
    }
    if vsync_hz != 60 && vsync_hz < 120 {
        return 60;
    }
    if fps_limit != 0 && fps_limit < 120 {
        return 60;
    }
    120
}

/// `Nx2DisplayRefreshRateWireMode`: the bit for a rate in the answer to a game.
#[must_use]
pub const fn display_refresh_rate_wire_mode(display_refresh_hz: u32) -> u64 {
    if display_refresh_hz == 120 { 2 } else { 1 }
}

/// `Nx2EffectiveVsyncRateHz`: only the default of 60 follows the display.
#[must_use]
pub const fn effective_vsync_rate_hz(configured_vsync_hz: u32, display_refresh_hz: u32) -> u32 {
    if configured_vsync_hz == 60 { display_refresh_hz } else { configured_vsync_hz }
}

/// `Nx2PacedVblankInterval`: `swap_interval` refreshes at the rate that the game names, and one of the display at least.
#[must_use]
pub fn paced_vblank_interval(
    swap_interval: u32,
    requested_refresh_hz: u32,
    display_refresh_hz: u32,
) -> Duration {
    let requested = SECOND * u64::from(swap_interval) / u64::from(requested_refresh_hz);
    Duration::from_nanos(requested.max(SECOND / u64::from(display_refresh_hz)))
}

/// `PacedInterval`: longer when the limit is below what that allows.
#[must_use]
pub fn paced_interval(vblank_interval: Duration, fps_limit: u32) -> Duration {
    match fps_limit {
        0 => vblank_interval,
        limit => vblank_interval.max(Duration::from_nanos(SECOND / u64::from(limit))),
    }
}

/// `INx2Vi2Session::PresentInterval` (nx2_gsv.h:2811-2911): how long after the last picture the next one comes. `timing` is a
/// word of the present: the swap interval in the upper half, and the rate that it counts at in the lower.
#[must_use]
pub fn present_interval(
    timing: u32,
    settings: &DisplaySettings,
    display_refresh_hz: u32,
) -> Duration {
    let swap_interval = (timing >> 16).clamp(1, 4);
    let requested_refresh = match timing & 0xffff {
        rate @ 30..=240 => rate,
        _ => 60,
    };
    // With another rate the refresh event paces the game, and its swap interval counts for nothing. the upstream reference does the second
    // part, one refresh at least, for a game that does not begin its pictures on that event. It changes nothing for others.
    let vblank_interval = match settings.vsync_hz {
        60 => paced_vblank_interval(swap_interval, requested_refresh, display_refresh_hz),
        rate => Duration::from_nanos(SECOND / u64::from(rate)),
    };
    paced_interval(vblank_interval, settings.fps_limit)
}

/// `Nx2PresentPacer::Step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    /// When the picture is shown.
    pub deadline: Instant,
    /// The picture was late, and the pacer began anew.
    pub reset: bool,
}

/// `Nx2PresentPacer`.
#[derive(Debug, Default)]
pub struct PresentPacer {
    last_deadline: Option<Instant>,
}

impl PresentPacer {
    /// The deadline for the picture that is ready at `now`: the last one and the interval, or anew from `now` once it is
    /// more than one interval late. `refresh` is the last refresh of the display. the upstream reference begins anew at `now`; here the
    /// pictures after it come with the refreshes that the game counts, as on the console.
    pub fn advance(&mut self, now: Instant, interval: Duration, refresh: Instant) -> Step {
        let deadline = self.last_deadline.map_or(now, |last| last + interval);
        let reset = self.last_deadline.is_none() || now > deadline + interval;
        let deadline = if reset { refresh.min(now) } else { deadline };
        self.last_deadline = Some(deadline);
        Step { deadline, reset }
    }
}

/// The display: what the player set, its rate, and when it refreshes.
#[derive(Debug)]
pub struct Display(Mutex<State>);

#[derive(Debug)]
struct State {
    settings: DisplaySettings,
    refresh_hz: u32,
    /// A refresh. All others are whole intervals away.
    from: Instant,
}

impl State {
    fn interval(&self) -> u64 {
        SECOND / u64::from(effective_vsync_rate_hz(self.settings.vsync_hz, self.refresh_hz))
    }
    fn before(&self, time: Instant) -> Instant {
        let since = time.saturating_duration_since(self.from).as_nanos() as u64;
        self.from + Duration::from_nanos(since - since % self.interval())
    }
    /// Another rate goes on from the last refresh.
    fn change(&mut self, change: impl FnOnce(&mut Self)) {
        self.from = self.before(Instant::now());
        change(self);
    }
}

impl Default for Display {
    fn default() -> Self {
        let settings = DisplaySettings::default();
        Self(Mutex::new(State { settings, refresh_hz: 60, from: Instant::now() }))
    }
}

impl Display {
    fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// What the player set.
    #[must_use]
    pub fn settings(&self) -> DisplaySettings {
        self.state().settings
    }

    /// Sets it, also while a game runs. The game hears of another rate with its next picture.
    pub fn set(&self, mut settings: DisplaySettings) {
        settings.vsync_hz = settings.vsync_hz.clamp(30, 240);
        self.state().change(|state| state.settings = settings);
    }

    /// The rate that the game knows: 60 or 120.
    pub fn set_refresh_hz(&self, hz: u32) {
        self.state().change(|state| state.refresh_hz = hz);
    }

    /// The last refresh at `time`.
    #[must_use]
    pub fn refresh_before(&self, time: Instant) -> Instant {
        self.state().before(time)
    }

    /// The first refresh after the one at `last`.
    #[must_use]
    pub fn refresh_after(&self, last: Instant) -> Instant {
        let state = self.state();
        match last < state.from {
            true => state.from,
            false => state.before(last) + Duration::from_nanos(state.interval()),
        }
    }
}

/// The cases of tests/core/nx2_present_pacer.cpp, without those for what is left out.
#[cfg(test)]
mod tests {
    use super::*;

    const ONE_VBLANK: Duration = Duration::from_nanos(16_666_666);
    const TWO_VBLANKS: Duration = Duration::from_nanos(33_333_333);
    const THREE_VBLANKS: Duration = Duration::from_nanos(50_000_000);

    const fn ms(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }
    const fn ns(ns: u64) -> Duration {
        Duration::from_nanos(ns)
    }

    #[test]
    fn a_limit_only_lengthens_an_interval_that_it_is_below() {
        for (interval, limit, paced) in [
            (ONE_VBLANK, 0, ONE_VBLANK),
            (TWO_VBLANKS, 0, TWO_VBLANKS),
            (ONE_VBLANK, 60, ONE_VBLANK),
            (ONE_VBLANK, 120, ONE_VBLANK),
            (TWO_VBLANKS, 60, TWO_VBLANKS),
            (ONE_VBLANK, 50, ms(20)),
            (ONE_VBLANK, 30, TWO_VBLANKS),
            (ONE_VBLANK, 20, ms(50)),
            (ONE_VBLANK, 15, ns(66_666_666)),
            (TWO_VBLANKS, 40, TWO_VBLANKS),
            (TWO_VBLANKS, 20, ms(50)),
        ] {
            assert_eq!(paced_interval(interval, limit), paced);
        }
    }

    #[test]
    fn another_interval_counts_for_the_picture_that_has_it() {
        let start = Instant::now();
        let mut pacer = PresentPacer::default();
        assert!(pacer.advance(start, THREE_VBLANKS, start).reset);
        let now = start + Duration::from_micros(2679);
        let step = pacer.advance(now, TWO_VBLANKS, now);
        assert_eq!(step, Step { deadline: start + TWO_VBLANKS, reset: false });
        let mut last = step.deadline;
        for interval in [ONE_VBLANK, THREE_VBLANKS, TWO_VBLANKS, ONE_VBLANK, ns(8_333_333)] {
            let now = last + ms(1);
            let step = pacer.advance(now, interval, now);
            assert_eq!(step, Step { deadline: last + interval, reset: false });
            last = step.deadline;
        }
    }

    #[test]
    fn a_late_picture_catches_up_by_one_interval_at_most() {
        let start = Instant::now();
        let mut pacer = PresentPacer::default();
        let mut advance = |now, interval| {
            let step = pacer.advance(start + now, interval, start + now);
            (step.deadline - start, step.reset)
        };
        advance(ms(0), ms(10));
        assert_eq!(advance(ms(20), ms(10)), (ms(10), false));
        assert_eq!(advance(ms(20), ms(10)), (ms(20), false));
        assert_eq!(advance(ms(41), ms(10)), (ms(41), true));
        assert_eq!(advance(ms(41), ms(10)), (ms(51), false));
        // The interval that decides is the new one.
        assert_eq!(advance(ms(100), THREE_VBLANKS), (ms(101), false));
        assert_eq!(advance(ms(140), ONE_VBLANK), (ms(140), true));
    }

    #[test]
    fn beginning_anew_goes_by_the_refreshes() {
        let start = Instant::now();
        let mut pacer = PresentPacer::default();
        let step = pacer.advance(start + ms(5), ONE_VBLANK, start);
        assert_eq!(step, Step { deadline: start, reset: true });
        let step = pacer.advance(start + ms(6), ONE_VBLANK, start);
        assert_eq!(step, Step { deadline: start + ONE_VBLANK, reset: false });
    }

    #[test]
    fn the_rate_follows_what_the_game_can_do_and_the_limits() {
        let hz = |can, allow_120hz, fps_limit, vsync_hz| {
            display_refresh_rate_hz(can, &DisplaySettings { fps_limit, vsync_hz, allow_120hz })
        };
        assert_eq!(hz(false, true, 0, 60), 60);
        for (limit, vsync) in [(0, 60), (120, 60), (240, 60), (0, 120), (0, 240)] {
            assert_eq!(hz(true, true, limit, vsync), 120);
        }
        assert_eq!(hz(true, false, 0, 60), 60);
        for (limit, vsync) in [(60, 60), (90, 60), (0, 30), (0, 59), (0, 90)] {
            assert_eq!(hz(true, true, limit, vsync), 60);
        }
        assert_eq!([60, 120].map(display_refresh_rate_wire_mode), [1, 2]);
        for (configured, display, rate) in
            [(30, 60, 30), (30, 120, 30), (60, 60, 60), (60, 120, 120), (90, 60, 90)]
        {
            assert_eq!(effective_vsync_rate_hz(configured, display), rate);
        }
    }

    #[test]
    fn a_present_names_its_interval() {
        let plain = DisplaySettings::default();
        for (timing, display, interval) in [
            // 60 and 30 pictures a second, as games send them.
            (0x1_003c, 60, ONE_VBLANK),
            (0x2_003c, 60, TWO_VBLANKS),
            (0x1_003c, 120, ONE_VBLANK),
            (0x1_0078, 60, ONE_VBLANK),
            (0x2_0078, 60, ONE_VBLANK),
            (0x4_0078, 60, TWO_VBLANKS),
            (0x1_0078, 120, ns(8_333_333)),
            (0x2_0078, 120, ONE_VBLANK),
            // No interval, no rate, and too many.
            (0, 60, ONE_VBLANK),
            (0x9_0000, 60, ns(66_666_666)),
        ] {
            assert_eq!(present_interval(timing, &plain, display), interval, "{timing:#x}");
        }
        let limited = DisplaySettings { fps_limit: 30, ..plain };
        assert_eq!(present_interval(0x1_003c, &limited, 60), TWO_VBLANKS);
        let faster = DisplaySettings { vsync_hz: 100, ..plain };
        assert_eq!(present_interval(0x2_003c, &faster, 60), ms(10));
    }

    #[test]
    fn refreshes_go_on_from_the_last_one_at_another_rate() {
        let display = Display::default();
        let from = display.state().from;
        assert_eq!(display.refresh_before(from + ms(40)), from + 2 * ONE_VBLANK);
        assert_eq!(display.refresh_after(from + ms(40)), from + 3 * ONE_VBLANK);
        assert_eq!(display.refresh_after(from + ONE_VBLANK), from + 2 * ONE_VBLANK);
        display.set_refresh_hz(120);
        let now = display.state().from;
        assert!((now - from).as_nanos().is_multiple_of(ONE_VBLANK.as_nanos()));
        assert_eq!(display.refresh_after(now), now + ns(8_333_333));
        display.set(DisplaySettings { vsync_hz: 0, ..DisplaySettings::default() });
        assert_eq!(display.settings().vsync_hz, 30);
        // A refresh that was waited for when the rate changed.
        assert_eq!(display.refresh_after(from - ms(1)), display.state().from);
    }
}
