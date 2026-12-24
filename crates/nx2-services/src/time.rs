//! `time:u`: the console's clocks. All of them start from the machine's clock when the console is switched on and go on with
//! its counter, so they stand still when it is stopped. The time zone is UTC: rules for other zones are in the console's own
//! data, which this emulator does not have.

use std::sync::Arc;

use nx2_kernel::ipc::{Give, KernelCalls, MemoryId, Reply};
use nx2_types::{COUNTER_HZ, ResultCode};

use crate::framework::{
    Answer, Call, Command, Events, Interface, Out, done, event, fixed, named, real, results,
};

const DENIED: ResultCode = ResultCode::new(116, 1);
const CLOCK_MISMATCH: ResultCode = ResultCode::new(116, 102);
const TIME_NOT_FOUND: ResultCode = ResultCode::new(116, 200);
const NOT_IMPLEMENTED: ResultCode = ResultCode::new(116, 990);
const NO_SUCH_ZONE: ResultCode = ResultCode::new(116, 989);

const SECOND: i64 = 1_000_000_000;
/// The number of the steady clock. A console makes one up when its battery was empty.
const SOURCE: [u8; 16] = *b"nx2emu's clock 1";
const ZONE: [u8; 0x24] = {
    let mut zone = [0; 0x24];
    (zone[0], zone[1], zone[2]) = (b'U', b'T', b'C');
    zone
};
const SNAPSHOT: usize = 0xd0;
const SHARED: u64 = 0x1000;

/// Counter ticks as nanoseconds.
pub(crate) const fn nanoseconds(ticks: u64) -> i64 {
    (ticks as i64).wrapping_mul(SECOND / COUNTER_HZ as i64)
}

/// The clocks. A handle that is cheap to clone.
#[derive(Clone)]
pub(crate) struct Clocks(Arc<Shared>);

struct Shared {
    /// Seconds since 1970 when the counter was 0.
    start: i64,
    memory: Result<MemoryId, ResultCode>,
}

impl Clocks {
    pub fn new(kernel: &mut dyn KernelCalls) -> Self {
        let clock = kernel.clock();
        let start = clock.unix_seconds() - nanoseconds(clock.ticks()) / SECOND;
        let memory = kernel.create_shared_memory(SHARED, false);
        if let Ok(memory) = memory {
            let page = shared_page(start * SECOND);
            let mut rest = &page[..];
            for (at, size) in kernel.memory_pieces(memory) {
                let (part, after) = rest.split_at(rest.len().min(size as usize));
                kernel.memory().memory().copy_in(at, part);
                rest = after;
            }
        }
        Self(Arc::new(Shared { start, memory }))
    }

    fn now(&self, call: &Call<'_>) -> i64 {
        self.0.start + call.uptime_ns() / SECOND
    }
}

/// A `SteadyClockTimePoint`.
fn point(seconds: i64) -> [u8; 0x18] {
    let mut point = [0; 0x18];
    point[..8].copy_from_slice(&seconds.to_le_bytes());
    point[8..].copy_from_slice(&SOURCE);
    point
}

/// A `SystemClockContext`. The steady clock already counts from 1970, so its offset is 0.
fn context(start: i64) -> [u8; 0x20] {
    let mut context = [0; 0x20];
    context[8..].copy_from_slice(&point(start));
    context
}

/// The page that games read the time from without asking. Each entry has a count and two copies of its value, and the count's
/// lowest bit says which of them holds. Here both do.
fn shared_page(start: i64) -> Vec<u8> {
    let mut page = vec![0; SHARED as usize];
    let mut entry = |at: usize, value: &[u8], align: usize| {
        let first = 4_usize.next_multiple_of(align);
        page[at..at + 4].copy_from_slice(&1_u32.to_le_bytes());
        for copy in 0..2 {
            let to = at + first + copy * value.len();
            page[to..to + value.len()].copy_from_slice(value);
        }
    };
    entry(0, &point(start), 8);
    entry(0x38, &context(start / SECOND), 8);
    entry(0x80, &context(start / SECOND), 8);
    entry(0xc8, &[1], 1);
    // From the counter to steady time: no slope, so both ends of its range are the start.
    let adjustment = Out::new().i64(0).i64(0).u32(0).i64(start).i64(start).bytes(8, &SOURCE);
    entry(0xd0, &adjustment.into_bytes(), 8);
    page
}

/// `time:u`.
pub struct TimeService(pub(crate) Clocks);

impl TimeService {
    fn system(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(SystemClock { clocks: self.0.clone(), events: Events::default() })
    }
    fn steady(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(SteadyClock(self.0.clone()))
    }
    fn zones(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(TimeZones { clocks: self.0.clone(), events: Events::default() })
    }
    fn shared(&mut self, _: &mut Call<'_>) -> Answer {
        Ok(Reply { copies: vec![Give::Memory(self.0.0.memory?)], ..Reply::ok() })
    }
    fn denied(&mut self, _: &mut Call<'_>) -> Answer {
        Err(DENIED.into())
    }
    fn rtc(&mut self, call: &mut Call<'_>) -> Answer {
        Out::new().i64(self.0.now(call)).reply()
    }
    fn yes(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(true).reply()
    }
    fn first_year(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().i32(1970).reply()
    }
    fn correction_point(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bytes(8, &point(self.0.0.start)).reply()
    }
    fn base_point(&mut self, call: &mut Call<'_>) -> Answer {
        let context = Context::read(&call.params().bytes(8)?);
        if context.source != SOURCE {
            return Err(CLOCK_MISMATCH.into());
        }
        let now = self.0.now(call);
        Out::new().i64(context.offset.wrapping_add(now) - call.uptime_ns() / SECOND).reply()
    }
    fn snapshot(&mut self, call: &mut Call<'_>) -> Answer {
        let kind = call.params().bytes::<1>(1)?[0];
        let context = context(self.0.0.start);
        self.write_snapshot(call, kind, context, context)
    }
    fn snapshot_of(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (kind, user, network) = (params.bytes::<1>(1)?[0], params.bytes(8)?, params.bytes(8)?);
        self.write_snapshot(call, kind, user, network)
    }
    fn write_snapshot(
        &self,
        call: &mut Call<'_>,
        kind: u8,
        user: [u8; 0x20],
        network: [u8; 0x20],
    ) -> Answer {
        let now = self.0.now(call);
        let time = |raw| {
            let context = Context::read(raw);
            (context.source == SOURCE).then(|| context.offset.wrapping_add(now))
        };
        let user_time = time(&user).ok_or(CLOCK_MISMATCH)?;
        // Without a network time, that part is zero.
        let network_time = time(&network);
        let (user_date, user_more) = calendar(user_time)?;
        let (network_date, network_more) = match network_time {
            Some(time) => calendar(time)?,
            None => ([0; 8], [0; 0x18]),
        };
        let snapshot = Out::new()
            .bytes(8, &user)
            .bytes(8, &network)
            .i64(user_time)
            .i64(network_time.unwrap_or(0))
            .bytes(1, &user_date)
            .bytes(1, &network_date)
            .bytes(1, &user_more)
            .bytes(1, &network_more)
            .bytes(8, &point(now))
            .bytes(1, &ZONE)
            .bool(true)
            .u8(kind)
            .u16(0)
            .into_bytes();
        debug_assert_eq!(snapshot.len(), SNAPSHOT);
        call.write(0, &snapshot)?;
        done()
    }
    /// How far the player moved the user's clock between two snapshots.
    fn moved(&mut self, call: &mut Call<'_>) -> Answer {
        let (a, b) = (Snapshot::read(call, 0)?, Snapshot::read(call, 1)?);
        let seconds = b.user.offset.wrapping_sub(a.user.offset);
        let same = a.user == b.user || a.user.source != b.user.source;
        let from_network =
            a.network.source == a.steady.source || b.network.source == b.steady.source;
        let nothing = same || (a.corrected && b.corrected && from_network);
        Out::new().i64(if nothing { 0 } else { seconds.wrapping_mul(SECOND) }).reply()
    }
    /// The time between two snapshots.
    fn between(&mut self, call: &mut Call<'_>) -> Answer {
        let (a, b) = (Snapshot::read(call, 0)?, Snapshot::read(call, 1)?);
        let seconds = if a.steady.source == b.steady.source {
            b.steady.time.wrapping_sub(a.steady.time)
        } else if a.network_time != 0 && b.network_time != 0 {
            b.network_time.wrapping_sub(a.network_time)
        } else {
            return Err(TIME_NOT_FOUND.into());
        };
        Out::new().i64(seconds.wrapping_mul(SECOND)).reply()
    }
}

/// A `SystemClockContext`, or with an offset of 0 a `SteadyClockTimePoint`.
#[derive(PartialEq, Eq)]
struct Context {
    offset: i64,
    time: i64,
    source: [u8; 16],
}

fn word(raw: &[u8], at: usize) -> i64 {
    i64::from_le_bytes(raw[at..at + 8].try_into().expect("the slice has 8 bytes"))
}

impl Context {
    fn read(raw: &[u8; 0x20]) -> Self {
        Self { offset: word(raw, 0), ..Self::read_point(&raw[8..]) }
    }
    fn read_point(raw: &[u8]) -> Self {
        let source = raw[8..0x18].try_into().expect("the slice has 16 bytes");
        Self { offset: 0, time: word(raw, 0), source }
    }
}

struct Snapshot {
    user: Context,
    network: Context,
    network_time: i64,
    steady: Context,
    corrected: bool,
}

impl Snapshot {
    fn read(call: &Call<'_>, index: usize) -> Result<Self, ResultCode> {
        let raw: [u8; SNAPSHOT] = call.read_array(index)?;
        let context = |at: usize| {
            Context::read(raw[at..at + 0x20].try_into().expect("the slice has 32 bytes"))
        };
        Ok(Self {
            user: context(0),
            network: context(0x20),
            network_time: word(&raw, 0x48),
            steady: Context::read_point(&raw[0x90..0xa8]),
            corrected: raw[0xcc] != 0,
        })
    }
}

/// A date as `CalendarTime` and `CalendarAdditionalInfo`, in UTC.
fn calendar(seconds: i64) -> Result<([u8; 8], [u8; 0x18]), ResultCode> {
    let (days, second) = (seconds.div_euclid(86400), seconds.rem_euclid(86400) as i32);
    let (year, month, day) = date(days);
    let year = i16::try_from(year).map_err(|_| ResultCode::new(116, 201))?;
    let mut time = [0; 8];
    time[..2].copy_from_slice(&year.to_le_bytes());
    let clock = [second / 3600, second / 60 % 60, second % 60];
    time[2..7].copy_from_slice(&[
        month as u8,
        day as u8,
        clock[0] as u8,
        clock[1] as u8,
        clock[2] as u8,
    ]);
    let more = Out::new()
        .i32((days + 4).rem_euclid(7) as i32)
        .i32((days - days_until(year.into(), 1, 1)) as i32)
        .bytes(1, b"UTC\0\0\0\0\0")
        .i32(0)
        .i32(0)
        .into_bytes();
    Ok((time, more.try_into().expect("it has 24 bytes")))
}

/// Days from 1970 to a date. Years start in March here, so that the leap day is a year's last.
fn days_until(year: i64, month: i64, day: i64) -> i64 {
    let year = year - i64::from(month <= 2);
    let (era, of_era) = (year.div_euclid(400), year.rem_euclid(400));
    let of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + of_year - 719_468
}

/// The year, month and day that are so many days after 1970 began.
fn date(days: i64) -> (i64, i64, i64) {
    let days = days + 719_468;
    let (era, of_era) = (days.div_euclid(146_097), days.rem_euclid(146_097));
    let year = (of_era - of_era / 1460 + of_era / 36524 - of_era / 146_096) / 365;
    let of_year = of_era - (365 * year + year / 4 - year / 100);
    let month = (5 * of_year + 2) / 153;
    let day = of_year - (153 * month + 2) / 5 + 1;
    let month = if month < 10 { month + 3 } else { month - 9 };
    (year + era * 400 + i64::from(month <= 2), month, day)
}

impl Interface for TimeService {
    const NAME: &'static str = "time:u";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetStandardUserSystemClock", 0, 0, Self::system),
        real(1, "GetStandardNetworkSystemClock", 0, 0, Self::system),
        real(2, "GetStandardSteadyClock", 0, 0, Self::steady),
        real(3, "GetTimeZoneService", 0, 0, Self::zones),
        real(4, "GetStandardLocalSystemClock", 0, 0, Self::system),
        real(5, "GetEphemeralNetworkSystemClock", 0, 0, Self::system),
        real(20, "GetSharedMemoryNativeHandle", 0, 0, Self::shared),
        real(50, "SetStandardSteadyClockInternalOffset", 8, 0, Self::denied),
        real(51, "GetStandardSteadyClockRtcValue", 0, 8, Self::rtc),
        fixed(100, "IsStandardUserSystemClockAutomaticCorrectionEnabled", 0, 1, Self::yes),
        real(101, "SetStandardUserSystemClockAutomaticCorrectionEnabled", 1, 0, Self::denied),
        fixed(102, "GetStandardUserSystemClockInitialYear", 0, 4, Self::first_year),
        fixed(200, "IsStandardNetworkSystemClockAccuracySufficient", 0, 1, Self::yes),
        real(
            201,
            "GetStandardUserSystemClockAutomaticCorrectionUpdatedTime",
            0,
            0x18,
            Self::correction_point,
        ),
        real(300, "CalculateMonotonicSystemClockBaseTimePoint", 0x20, 8, Self::base_point),
        real(400, "GetClockSnapshot", 1, 0, Self::snapshot),
        real(401, "GetClockSnapshotFromSystemClockContext", 0x48, 0, Self::snapshot_of),
        real(500, "CalculateStandardUserSystemClockDifferenceByUser", 0, 8, Self::moved),
        real(501, "CalculateSpanBetween", 0, 8, Self::between),
    ];
}

/// `ISystemClock`.
pub struct SystemClock {
    clocks: Clocks,
    events: Events<()>,
}

impl SystemClock {
    fn time(&mut self, call: &mut Call<'_>) -> Answer {
        Out::new().i64(self.clocks.now(call)).reply()
    }
    fn denied(&mut self, _: &mut Call<'_>) -> Answer {
        Err(DENIED.into())
    }
    fn context(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bytes(8, &context(self.clocks.0.start)).reply()
    }
    fn changed(&mut self, call: &mut Call<'_>) -> Answer {
        event(self.events.get((), call.kernel).0)
    }
}

impl Interface for SystemClock {
    const NAME: &'static str = "ISystemClock";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetCurrentTime", 0, 8, Self::time),
        real(1, "SetCurrentTime", 8, 0, Self::denied),
        real(2, "GetSystemClockContext", 0, 0x20, Self::context),
        real(3, "SetSystemClockContext", 0x20, 0, Self::denied),
        real(4, "GetOperationEventReadableHandle", 0, 0, Self::changed),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.events.close(kernel);
    }
}

/// `ISteadyClock`.
pub struct SteadyClock(Clocks);

impl SteadyClock {
    fn point(&mut self, call: &mut Call<'_>) -> Answer {
        Out::new().bytes(8, &point(self.0.now(call))).reply()
    }
    fn offset(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().i64(0).reply()
    }
    fn denied(&mut self, _: &mut Call<'_>) -> Answer {
        Err(DENIED.into())
    }
    fn rtc(&mut self, call: &mut Call<'_>) -> Answer {
        Out::new().i64(self.0.now(call)).reply()
    }
    fn no(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
    fn success(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
}

impl Interface for SteadyClock {
    const NAME: &'static str = "ISteadyClock";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetCurrentTimePoint", 0, 0x18, Self::point),
        fixed(2, "GetTestOffset", 0, 8, Self::offset),
        real(3, "SetTestOffset", 8, 0, Self::denied),
        real(100, "GetRtcValue", 0, 8, Self::rtc),
        real(101, "IsRtcResetDetected", 0, 1, Self::no),
        real(102, "GetSetupResultValue", 0, 4, Self::success),
        real(200, "GetInternalOffset", 0, 8, Self::offset),
    ];
}

/// The rules of the one zone, as a game keeps them: no changes, one kind of time with an offset of 0, and its name.
fn rules() -> Vec<u8> {
    const NAMES: usize = 0x2b38;
    let mut rules = vec![0; 0x4000];
    // How many kinds of time, and how many letters of names.
    rules[4] = 1;
    rules[8] = 4;
    rules[NAMES..NAMES + 3].copy_from_slice(b"UTC");
    rules
}

/// `ITimeZoneService`, with one zone.
pub struct TimeZones {
    clocks: Clocks,
    events: Events<()>,
}

impl TimeZones {
    fn name(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bytes(1, &ZONE).reply()
    }
    fn denied(&mut self, _: &mut Call<'_>) -> Answer {
        Err(DENIED.into())
    }
    fn count(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(1).reply()
    }
    fn names(&mut self, call: &mut Call<'_>) -> Answer {
        let count = if call.params().u32()? == 0 { call.write_items(0, &[ZONE])? } else { 0 };
        Out::new().u32(count as u32).reply()
    }
    fn updated(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bytes(1, &ZONE).bytes(8, &point(self.clocks.0.start)).reply()
    }
    fn not_implemented(&mut self, _: &mut Call<'_>) -> Answer {
        Err(NOT_IMPLEMENTED.into())
    }
    fn changed(&mut self, call: &mut Call<'_>) -> Answer {
        event(self.events.get((), call.kernel).0)
    }
    fn load(&mut self, call: &mut Call<'_>) -> Answer {
        let name: [u8; 0x24] = call.params().bytes(1)?;
        // A game leaves what it had there behind the zero.
        if !name.starts_with(b"UTC\0") {
            return Err(NO_SUCH_ZONE.into());
        }
        call.write(0, &rules())?;
        done()
    }
    /// The game has rules from [`Self::load`] only.
    fn ours(call: &mut Call<'_>) -> Result<(), ResultCode> {
        if call.read(0)? == rules() { Ok(()) } else { Err(NOT_IMPLEMENTED) }
    }
    fn date_by(&mut self, call: &mut Call<'_>) -> Answer {
        Self::ours(call)?;
        self.date_of(call)
    }
    fn time_by(&mut self, call: &mut Call<'_>) -> Answer {
        Self::ours(call)?;
        self.time_of(call)
    }
    fn date_of(&mut self, call: &mut Call<'_>) -> Answer {
        let (time, more) = calendar(call.params().i64()?)?;
        Out::new().bytes(1, &time).bytes(1, &more).reply()
    }
    fn time_of(&mut self, call: &mut Call<'_>) -> Answer {
        let raw: [u8; 8] = call.params().bytes(2)?;
        let year = i16::from_le_bytes([raw[0], raw[1]]).into();
        let [month, day, hour, minute, second] =
            [raw[2], raw[3], raw[4], raw[5], raw[6]].map(|b| i64::from(b as i8));
        if !(1..=12).contains(&month) {
            return Err(TIME_NOT_FOUND.into());
        }
        let time = days_until(year, month, day) * 86400 + hour * 3600 + minute * 60 + second;
        if call.write_items(0, &[time.to_le_bytes()])? == 0 {
            return Err(results::TOO_SHORT.into());
        }
        Out::new().u32(1).reply()
    }
}

impl Interface for TimeZones {
    const NAME: &'static str = "ITimeZoneService";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetDeviceLocationName", 0, 0x24, Self::name),
        real(1, "SetDeviceLocationName", 0x24, 0, Self::denied),
        real(2, "GetTotalLocationNameCount", 0, 4, Self::count),
        real(3, "LoadLocationNameList", 4, 4, Self::names),
        real(4, "LoadTimeZoneRule", 0x24, 0, Self::load),
        named(5, "GetTimeZoneRuleVersion"),
        real(6, "GetDeviceLocationNameAndUpdatedTime", 0, 0x40, Self::updated),
        real(7, "SetDeviceLocationNameWithTimeZoneRule", 0x24, 0, Self::denied),
        real(8, "ParseTimeZoneBinary", 0, 0, Self::not_implemented),
        real(20, "GetDeviceLocationNameOperationEventReadableHandle", 0, 0, Self::changed),
        real(100, "ToCalendarTime", 8, 0x20, Self::date_by),
        real(101, "ToCalendarTimeWithMyRule", 8, 0x20, Self::date_of),
        real(201, "ToPosixTime", 8, 4, Self::time_by),
        real(202, "ToPosixTimeWithMyRule", 8, 4, Self::time_of),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.events.close(kernel);
    }
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::{In, Out as Write};
    use nx2_types::VAddr;

    use super::*;
    use crate::testing::{AT, FakeKernel, Probe, START, buffer, memory};

    fn seconds(time: i64) -> [u8; 8] {
        time.to_le_bytes()
    }

    #[test]
    fn time_goes_on_with_the_counter() {
        let kernel = &mut FakeKernel::new();
        kernel.seconds_pass(5);
        let clocks = Clocks::new(kernel);
        let mut time = Probe::new(TimeService(clocks));
        for command in [1, 4, 5] {
            let _: Probe<SystemClock> = time.opens(kernel, command, &[]);
        }
        let mut clock: Probe<SystemClock> = time.opens(kernel, 0, &[]);
        clock.gives(kernel, 0, &[], &seconds(START + 5));
        kernel.seconds_pass(3);
        clock.gives(kernel, 0, &[], &seconds(START + 8));
        clock.fails(kernel, 1, &[0; 8], DENIED);
        clock.gives(kernel, 2, &[], &context(START));
        clock.fails(kernel, 3, &[0; 0x20], DENIED);
        clock.event(kernel, 4, &[]);
        clock.session.close(kernel);
        assert_eq!(kernel.events(), 0);
        clock.event(kernel, 4, &[]);
        clock.all_tried(kernel);

        let mut steady: Probe<SteadyClock> = time.opens(kernel, 2, &[]);
        steady.gives(kernel, 0, &[], &point(START + 8));
        steady.gives(kernel, 2, &[], &[0; 8]);
        steady.fails(kernel, 3, &[0; 8], DENIED);
        steady.gives(kernel, 100, &[], &seconds(START + 8));
        steady.gives(kernel, 101, &[], &[0; 4]);
        steady.gives(kernel, 102, &[], &[0; 4]);
        steady.gives(kernel, 200, &[], &[0; 8]);
        steady.all_tried(kernel);

        let _: Probe<TimeZones> = time.opens(kernel, 3, &[]);
        time.fails(kernel, 50, &[0; 8], DENIED);
        time.gives(kernel, 51, &[], &seconds(START + 8));
        time.gives(kernel, 100, &[], &[1, 0, 0, 0]);
        time.fails(kernel, 101, &[0], DENIED);
        time.gives(kernel, 102, &[], &1970_u32.to_le_bytes());
        time.gives(kernel, 200, &[], &[1, 0, 0, 0]);
        time.gives(kernel, 201, &[], &point(START));
        time.gives(kernel, 300, &context(START), &seconds(START));
        time.fails(kernel, 300, &[0; 0x20], CLOCK_MISMATCH);

        time.gives_with(kernel, 400, &[1], &[buffer(0, 0xd0, Write, true)], &[]);
        let raw = memory(kernel, 0, 0xd0);
        assert_eq!(raw[..0x20], context(START));
        assert_eq!(raw[0x20..0x40], context(START));
        assert_eq!(raw[0x40..0x48], seconds(START + 8));
        assert_eq!(raw[0x48..0x50], seconds(START + 8));
        // Thursday, 2025-06-05 00:00:08, day 155 of the year.
        assert_eq!(raw[0x50..0x58], [0xe9, 7, 6, 5, 0, 0, 8, 0]);
        assert_eq!(raw[0x58..0x60], raw[0x50..0x58]);
        assert_eq!(raw[0x60..0x78], *b"\x04\0\0\0\x9b\0\0\0UTC\0\0\0\0\0\0\0\0\0\0\0\0\0");
        assert_eq!(raw[0x78..0x90], raw[0x60..0x78]);
        assert_eq!(raw[0x90..0xa8], point(START + 8));
        assert_eq!(raw[0xa8..0xcc], ZONE);
        assert_eq!(raw[0xcc..], [1, 1, 0, 0]);

        kernel.seconds_pass(2);
        let mut moved = context(START);
        moved[0] = 60;
        let request = Out::new().u8(2).bytes(8, &moved).bytes(8, &[0; 0x20]).into_bytes();
        time.gives_with(kernel, 401, &request, &[buffer(0x100, 0xd0, Write, true)], &[]);
        let raw = memory(kernel, 0x100, 0xd0);
        assert_eq!(raw[0x40..0x48], seconds(START + 70));
        assert_eq!(raw[0x48..0x50], [0; 8]);
        assert_eq!(raw[0xcd], 2);
        let both = [buffer(0, 0xd0, In, true), buffer(0x100, 0xd0, In, true)];
        time.gives_with(kernel, 501, &[], &both, &seconds(2 * SECOND));
        // The first has a network time, so the clock was not moved by the player.
        time.gives_with(kernel, 500, &[], &both, &[0; 8]);
        kernel.space.copy_in(VAddr(AT + 0xcc), &[0]).expect("mapped");
        time.gives_with(kernel, 500, &[], &both, &seconds(60 * SECOND));
        let short = time.full(kernel, 500, &[], &both[..1], &[]);
        assert_eq!(short.result, results::TOO_SHORT);

        let reply = time.call(kernel, 20, &[]);
        let [Give::Memory(shared)] = reply.copies[..] else { panic!("no memory") };
        let mut page = [0; 0x148];
        let at = kernel.memory_pieces(shared)[0].0;
        kernel.space.memory().copy_out(at, &mut page);
        for copy in [8, 0x20] {
            assert_eq!(page[copy..copy + 0x18], point(START * SECOND));
        }
        for copy in [0x40, 0x60, 0x88, 0xa8] {
            assert_eq!(page[copy..copy + 0x20], context(START));
        }
        assert_eq!(page[0xc8..0xd0], [1, 0, 0, 0, 1, 1, 0, 0]);
        for copy in [0xd8, 0x110] {
            assert_eq!(page[copy..copy + 0x18], [0; 0x18]);
            assert_eq!(page[copy + 0x18..copy + 0x20], seconds(START * SECOND));
            assert_eq!(page[copy + 0x20..copy + 0x28], seconds(START * SECOND));
            assert_eq!(page[copy + 0x28..copy + 0x38], SOURCE);
        }
        time.all_tried(kernel);
    }

    #[test]
    fn zones() {
        let kernel = &mut FakeKernel::new();
        let clocks = Clocks::new(kernel);
        let mut zones = Probe::new(TimeZones { clocks, events: Events::default() });
        zones.gives(kernel, 0, &[], &ZONE);
        zones.fails(kernel, 1, &ZONE, DENIED);
        zones.gives(kernel, 2, &[], &[1, 0, 0, 0]);
        let list = [buffer(0, 0x48, Write, false)];
        zones.gives_with(kernel, 3, &[0; 4], &list, &[1, 0, 0, 0]);
        assert_eq!(memory(kernel, 0, 0x24), ZONE);
        zones.gives_with(kernel, 3, &[1, 0, 0, 0], &list, &[0; 4]);
        let mut expected = ZONE.to_vec();
        expected.extend_from_slice(&[0; 4]);
        expected.extend_from_slice(&point(START));
        zones.gives(kernel, 6, &[], &expected);
        zones.fails(kernel, 7, &ZONE, DENIED);
        zones.fails(kernel, 8, &[], NOT_IMPLEMENTED);
        zones.event(kernel, 20, &[]);
        // Sunday, 2000-12-31 23:59:58, the last day of a leap year.
        let time = seconds(978_307_198);
        zones.gives(
            kernel,
            101,
            &time,
            b"\xd0\x07\x0c\x1f\x17\x3b\x3a\0\0\0\0\0\x6d\x01\0\0UTC\0\0\0\0\0\0\0\0\0\0\0\0\0",
        );
        let date = b"\xd0\x07\x0c\x1f\x17\x3b\x3a\0";
        // With the rules that the game keeps.
        let kept = [buffer(0x1000, 0x4000, Write, false)];
        let mut asked = ZONE;
        asked[4..].fill(0xa5);
        zones.gives_with(kernel, 4, &asked, &kept, &[]);
        assert_eq!(memory(kernel, 0x1000, 0x4000), rules());
        let kept = buffer(0x1000, 0x4000, In, false);
        let answer = zones.full(kernel, 100, &time, &[kept], &[]).data;
        assert_eq!(answer, zones.call(kernel, 101, &time).data);
        zones.gives_with(kernel, 201, date, &[buffer(0, 16, Write, true), kept], &[1, 0, 0, 0]);
        assert_eq!(memory(kernel, 0, 8), time);
        zones.fails(kernel, 4, &[b'A'; 0x24], NO_SUCH_ZONE);
        zones.fails(kernel, 4, &[b"UTC+1", &[0; 0x1f][..]].concat(), NO_SUCH_ZONE);
        let out = [buffer(0, 16, Write, true)];
        zones.gives_with(kernel, 202, date, &out, &[1, 0, 0, 0]);
        assert_eq!(memory(kernel, 0, 8), time);
        zones.fails(kernel, 202, &[0; 8], TIME_NOT_FOUND);
        zones.all_tried(kernel);
    }

    #[test]
    fn every_day_is_found_again() {
        for day in -800_000..800_000 {
            let (year, month, of_month) = date(day);
            assert_eq!(days_until(year, month, of_month), day);
        }
        assert_eq!(date(0), (1970, 1, 1));
        assert!(calendar(i64::MAX).is_err());
    }
}
