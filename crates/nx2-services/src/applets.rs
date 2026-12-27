//! The console's own programs that a game can open: the ones for controllers, users and errors.
//!
//! None of them draws anything. Each has its answer as soon as it is started, from what the console knows already.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, Weak};

use nx2_kernel::ipc::{EventId, KernelCalls, MemoryId, Object};
use nx2_types::ResultCode;

use crate::applet::Applet;
use crate::framework::{
    Answer, Call, Command, Interface, Journal, Out, done, event, fixed, guess, named, real,
    results, token,
};
use crate::hid::Pads;
use crate::saves::lock;

const NO_DATA: ResultCode = ResultCode::new(128, 2);
const BAD_OFFSET: ResultCode = ResultCode::new(128, 503);
/// `nn::account`: the player chose nobody.
const NOBODY: ResultCode = ResultCode::new(124, 1);

/// Swkbd output buffer size (upstream `STRING_BUFFER_SIZE = 0x7D4`, plus 4-byte `SwkbdResult`).
const SWKBD_STRING_BYTES: usize = 0x7D4;
const SWKBD_OUTPUT_SIZE: usize = 4 + SWKBD_STRING_BYTES;
/// Switch 2 Swkbd applet revisions (upstream `applet_software_keyboard_types.h`).
const SWKBD_REV_140010: u32 = 0x140010;
const SWKBD_REV_160012: u32 = 0x160012;
const SWKBD_NATIVE_CONFIG_SIZE: usize = 0x530;

type Data = Arc<Mutex<Vec<u8>>>;
type Open = BTreeMap<u64, Weak<Mutex<Vec<u8>>>>;

/// What applets need of the console.
#[derive(Clone)]
pub(crate) struct Applets {
    pub applet: Applet,
    pub pads: Pads,
    pub user: [u8; 16],
    /// The storages that the game has open, by the numbers of their sessions.
    storages: Arc<Mutex<Open>>,
}

impl Applets {
    pub fn new(applet: Applet, pads: Pads, user: [u8; 16]) -> Self {
        Self { applet, pads, user, storages: Arc::default() }
    }

    pub fn storage(&self, data: Vec<u8>) -> Storage {
        self.share(Arc::new(Mutex::new(data)))
    }

    fn share(&self, data: Data) -> Storage {
        let token = token();
        lock(&self.storages).insert(token, Arc::downgrade(&data));
        Storage { data, token, all: self.clone() }
    }

    /// The storage that came with a request.
    fn given(&self, call: &Call<'_>) -> Option<Data> {
        let request = call.request;
        let mut given = request.objects.iter().chain(request.moved).chain(request.copied);
        let Some(Object::Session(token)) = given.next() else { return None };
        lock(&self.storages).get(token)?.upgrade()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Auth = 0x0a,
    Controllers = 0x0c,
    PhotoViewer = 0x0d,
    Error = 0x0e,
    MiiEdit = 0x0f,
    Users = 0x10,
    SoftwareKeyboard = 0x11,
    Cabinet = 0x12,
    Web = 0x13,
    NetConnect = 0x14,
    OfflineWeb = 0x15,
    MyPage = 0x18,
}

impl Kind {
    /// The bits above the first byte are not known, and the upstream reference leaves them out too.
    fn of(number: u32) -> Option<Self> {
        match number & 0xff {
            0x0a => Some(Self::Auth),
            0x0c => Some(Self::Controllers),
            0x0d => Some(Self::PhotoViewer),
            0x0e => Some(Self::Error),
            0x0f => Some(Self::MiiEdit),
            0x10 => Some(Self::Users),
            0x11 => Some(Self::SoftwareKeyboard),
            0x12 => Some(Self::Cabinet),
            0x13 => Some(Self::Web),
            0x14 => Some(Self::NetConnect),
            0x15 => Some(Self::OfflineWeb),
            0x18 => Some(Self::MyPage),
            _ => None,
        }
    }
}

/// `ILibraryAppletCreator`.
pub struct AppletCreator(pub(crate) Applets);

impl AppletCreator {
    fn create(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let [number, mode] = [params.u32()?, params.u32()?];
        let Some(kind) = Kind::of(number) else {
            call.journal
                .say(format!("applet {number:#x} is not written, and the game cannot open it"));
            return Err(results::UNKNOWN.into());
        };
        let [state, out, interactive_out, unknown] =
            std::array::from_fn(|_| call.kernel.create_event());
        self.0.applet.launchable();
        call.session(AppletAccessor {
            all: self.0.clone(),
            kind,
            mode,
            given: VecDeque::new(),
            extra: VecDeque::new(),
            answers: VecDeque::new(),
            interactive_answers: VecDeque::new(),
            started: false,
            completed: false,
            events: Events { state, out, interactive_out, unknown },
        })
    }
    /// Each has ended when its start is answered.
    fn left(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
    fn end_all(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn storage(&mut self, call: &mut Call<'_>) -> Answer {
        /// More than a game passes to an applet, so that a wrong size does not take the host's memory.
        const MOST: i64 = 64 << 20;
        let size = call.params().i64()?;
        if !(1..=MOST).contains(&size) {
            return Err(results::UNKNOWN.into());
        }
        call.session(self.0.storage(vec![0; size as usize]))
    }
    fn transfer_storage(&mut self, call: &mut Call<'_>) -> Answer {
        const MOST: i64 = 64 << 20;
        let mut params = call.params();
        let _writable = params.u64()?;
        let size = params.i64()?;
        if !(1..=MOST).contains(&size) {
            return Err(results::UNKNOWN.into());
        }
        let mut bytes = vec![0u8; size as usize];
        if let Some(Object::Memory(mem)) = call.request.copied.first().copied() {
            copy_from_memory(call.kernel, mem, &mut bytes);
        }
        call.session(self.0.storage(bytes))
    }
    fn handle_storage(&mut self, call: &mut Call<'_>) -> Answer {
        const MOST: i64 = 64 << 20;
        let size = call.params().i64()?;
        if !(1..=MOST).contains(&size) {
            return Err(results::UNKNOWN.into());
        }
        let mut bytes = vec![0u8; size as usize];
        if let Some(Object::Memory(mem)) = call.request.copied.first().copied() {
            copy_from_memory(call.kernel, mem, &mut bytes);
        }
        call.session(self.0.storage(bytes))
    }
}

fn copy_from_memory(kernel: &dyn KernelCalls, mem: MemoryId, out: &mut [u8]) {
    let pieces = kernel.memory_pieces(mem);
    let phys = kernel.memory().memory();
    let mut done = 0usize;
    for (addr, len) in pieces {
        if done >= out.len() {
            break;
        }
        let take = (out.len() - done).min(len as usize);
        phys.copy_out(addr, &mut out[done..done + take]);
        done += take;
    }
}

impl Interface for AppletCreator {
    const NAME: &'static str = "ILibraryAppletCreator";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "CreateLibraryApplet", 8, 0, Self::create),
        fixed(1, "TerminateAllLibraryApplets", 0, 0, Self::end_all),
        real(2, "AreAnyLibraryAppletsLeft", 0, 1, Self::left),
        real(3, "CreateLibraryAppletEx", 16, 0, Self::create),
        real(10, "CreateStorage", 8, 0, Self::storage),
        real(11, "CreateTransferMemoryStorage", 16, 0, Self::transfer_storage),
        real(12, "CreateHandleStorage", 8, 0, Self::handle_storage),
    ];
}

struct Events {
    state: EventId,
    out: EventId,
    interactive_out: EventId,
    unknown: EventId,
}

/// `ILibraryAppletAccessor`: one applet, from the game's side.
pub struct AppletAccessor {
    all: Applets,
    kind: Kind,
    mode: u32,
    given: VecDeque<Data>,
    extra: VecDeque<Data>,
    answers: VecDeque<Vec<u8>>,
    interactive_answers: VecDeque<Vec<u8>>,
    started: bool,
    completed: bool,
    events: Events,
}

fn word(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?))
}

/// Text up to its first zero, for the log.
fn text(data: &[u8], at: usize) -> String {
    let data = data.get(at..).unwrap_or_default();
    let data = &data[..data.len().min(0x800)];
    let end = data.iter().position(|byte| *byte == 0).unwrap_or(data.len());
    String::from_utf8_lossy(&data[..end]).into_owned()
}

/// `ControllerSupportArgPrivate` says in byte 10 what is wanted, and `ControllerSupportArg` starts with the fewest and most
/// players, and has whether it is for one player in byte 5.
fn controllers(pads: &Pads, given: &[Vec<u8>], journal: &Journal) -> Option<Vec<u8>> {
    const CANCELLED: u32 = 2;
    let [_, private, rest @ ..] = given else { return None };
    // Some games leave a value there that is not one, and mean 0.
    let shown = Some(*private.get(10)?).filter(|shown| *shown < 4).unwrap_or(0);
    let (fewest, one) = match (shown, rest) {
        (0, [wanted, ..]) => (usize::from(*wanted.first()?).max(1), *wanted.get(5)? != 0),
        (0, []) => return None,
        _ => (0, false),
    };
    let (there, first) = pads.wake();
    let enough = there >= if one { 1 } else { fewest };
    if shown > 1 {
        journal.say(format!(
            "the controller applet cannot do {shown}, and answers that it was cancelled"
        ));
    } else if !enough {
        journal.say(format!("the game wants {fewest} controllers, and there are {there}"));
    }
    let result = if enough && shown <= 1 { 0 } else { CANCELLED };
    let players = if one { 1 } else { there as u32 };
    Some(Out::new().u32(players).u32(first).u32(result).into_bytes())
}

/// `UiSettings` starts with what is wanted, and has the users that cannot be chosen from byte 8.
fn users(user: [u8; 16], given: &[Vec<u8>], journal: &Journal) -> Option<Vec<u8>> {
    let [_, wanted, ..] = given else { return None };
    let refused = wanted.get(8..0x88)?.chunks(16).any(|refused| refused == user);
    let shown = word(wanted, 0)?;
    if shown != 0 {
        journal
            .say(format!("the user applet cannot do {shown}, and answers that it was cancelled"));
    }
    let (result, user) = if shown != 0 || refused { (NOBODY.0, [0; 16]) } else { (0, user) };
    let mut answer = u64::from(result).to_le_bytes().to_vec();
    answer.extend(user);
    Some(answer)
}

/// Says in the log what the game would show.
fn error(given: &[Vec<u8>], journal: &Journal) -> Option<Vec<u8>> {
    let [_, data, ..] = given else { return None };
    let shown = *data.first()?;
    let pair = |at| Some(format!("{:04}-{:04}", word(data, at)?, word(data, at + 4)?));
    let code = |at| {
        let code = word(data, at)?;
        Some(format!("{:04}-{:04}", 2000 + (code & 0x1ff), code >> 9 & 0x1fff))
    };
    let what = match shown {
        0 if *data.get(6)? != 0 => pair(8)?,
        0 => code(16)?,
        1 => format!("{} {:?} {:?}", pair(8)?, text(data, 0x18), text(data, 0x818)),
        2 => format!("{} {:?} {:?}", code(8)?, text(data, 0x14), text(data, 0x814)),
        4 => code(8)?,
        5 => pair(8)?,
        _ => format!("of kind {shown}, which is not known"),
    };
    journal.say(format!("the game shows an error: {what}"));
    Some(vec![0; 0x1000])
}

/// Switch 1 and Switch 2 Software Keyboard applet (`0x11`, the upstream reference `applet_software_keyboard_types.h`).
/// Supports Switch 1 configs (`0x3e0`/`0x400`/`0x4c8`) as well as Switch 2 `0x140010` (`0x4c8` or `0x530`
/// UTF-8) and `0x160012` (`0x530` `SwkbdConfigNative`).
fn software_keyboard(given: &[Vec<u8>], journal: &Journal) -> Option<Vec<u8>> {
    let [common_args, config, rest @ ..] = given else { return None };
    let api_version = word(common_args, 4).unwrap_or(0);
    let (use_utf8, max_len, min_len, init_off, init_len) =
        if api_version == SWKBD_REV_160012 && config.len() == SWKBD_NATIVE_CONFIG_SIZE {
            // SwkbdConfigNative (0x530 bytes): use_utf8 at 0x3aa, max_len at 0x3ac, min_len at 0x3b0,
            // initial_string_offset at 0x3bc, initial_string_length at 0x3c0.
            (
                config[0x3aa] != 0,
                word(config, 0x3ac).unwrap_or(32),
                word(config, 0x3b0).unwrap_or(0),
                word(config, 0x3bc).unwrap_or(0),
                word(config, 0x3c0).unwrap_or(0),
            )
        } else if config.len() >= 0x3d4 {
            // SwkbdConfigCommon (0x3d4 bytes): use_utf8 at 0x3bd, max_len at 0x3ac, min_len at 0x3b0,
            // initial_string_offset at 0x3c0, initial_string_length at 0x3c4.
            let raw_utf8 = config[0x3bd] != 0;
            let utf8 = raw_utf8
                || (api_version == SWKBD_REV_140010 && config.len() == SWKBD_NATIVE_CONFIG_SIZE);
            (
                utf8,
                word(config, 0x3ac).unwrap_or(32),
                word(config, 0x3b0).unwrap_or(0),
                word(config, 0x3c0).unwrap_or(0),
                word(config, 0x3c4).unwrap_or(0),
            )
        } else {
            (false, 32, 0, 0, 0)
        };

    // Prefer the game's initial string from the work buffer when present, else default to "Player".
    let mut chosen = String::new();
    if init_len > 0
        && let Some(work) = rest.first()
    {
        let start = init_off as usize;
        if use_utf8 {
            let end = start.saturating_add(init_len as usize).min(work.len());
            if start < end {
                let raw = &work[start..end];
                let nul = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                chosen = String::from_utf8_lossy(&raw[..nul]).into_owned();
            }
        } else {
            let end = start.saturating_add((init_len as usize) * 2).min(work.len());
            if start < end {
                let units: Vec<u16> = work[start..end]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .take_while(|&u| u != 0)
                    .collect();
                chosen = String::from_utf16_lossy(&units);
            }
        }
    }
    if chosen.is_empty() {
        chosen = "Player".to_owned();
    }
    let limit = if max_len == 0 { 32 } else { max_len as usize };
    if chosen.chars().count() > limit {
        chosen = chosen.chars().take(limit).collect();
    }
    while chosen.chars().count() < (min_len as usize).min(limit) {
        chosen.push('A');
    }
    journal.say(format!(
        "software keyboard (rev {api_version:#x}, utf8={use_utf8}) answered {chosen:?}"
    ));

    let mut out = vec![0u8; SWKBD_OUTPUT_SIZE];
    // SwkbdResult::Ok = 0 at offset 0.
    if use_utf8 {
        let bytes = chosen.as_bytes();
        let copy = bytes.len().min(SWKBD_STRING_BYTES - 1);
        out[4..4 + copy].copy_from_slice(&bytes[..copy]);
    } else {
        let mut pos = 4usize;
        for unit in chosen.encode_utf16() {
            if pos + 2 > SWKBD_OUTPUT_SIZE - 2 {
                break;
            }
            out[pos..pos + 2].copy_from_slice(&unit.to_le_bytes());
            pos += 2;
        }
    }
    Some(out)
}

/// Switch 1 and Switch 2 MiiEdit applet (`0x0f`, the upstream reference `applet_mii_edit.cpp`).
/// Handles both Switch 1 (no `CommonArguments` storage) and Switch 2 (0x20-byte `CommonArguments` prefix).
fn mii_edit(given: &[Vec<u8>], journal: &Journal) -> Option<Vec<u8>> {
    let first = given.first()?;
    let input = if first.len() == 0x20
        && word(first, 0).is_some_and(|v| v <= 3)
        && word(first, 4) == Some(0x20)
    {
        given.get(1)?
    } else {
        first
    };
    let version = word(input, 0).unwrap_or(4);
    let mode = word(input, 4).unwrap_or(0);
    journal.say(format!("MiiEdit applet (v{version}, mode {mode}) answered with default success"));
    match mode {
        // CreateMii (4) / EditMii (5) return MiiEditAppletOutputForCharInfoEditing (0x80 bytes).
        4 | 5 => {
            let mut out = vec![0u8; 0x80];
            if mode == 5 && input.len() >= 0x64 {
                // Echo back the input MiiEditCharInfo (0x58 bytes at offset 0x0c in MiiEditAppletInputV4).
                out[4..0x5c].copy_from_slice(&input[0x0c..0x64]);
            }
            Some(out)
        }
        // ShowMiiEdit / AppendMii / AppendMiiImage / UpdateMiiImage return MiiEditAppletOutput (0x20 bytes).
        _ => Some(vec![0u8; 0x20]),
    }
}

impl AppletAccessor {
    fn state_event(&mut self, _: &mut Call<'_>) -> Answer {
        event(self.events.state)
    }
    fn is_completed(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(self.completed).reply()
    }
    fn end(&mut self, kernel: &mut dyn KernelCalls) {
        self.completed = true;
        kernel.signal(self.events.state);
    }
    fn start(&mut self, call: &mut Call<'_>) -> Answer {
        if self.started {
            return Err(results::UNKNOWN.into());
        }
        let given: Vec<_> = self.given.iter().map(|data| lock(data).clone()).collect();
        let answer = match self.kind {
            Kind::Controllers => controllers(&self.all.pads, &given, call.journal),
            Kind::Users => users(self.all.user, &given, call.journal),
            Kind::Error => error(&given, call.journal),
            Kind::SoftwareKeyboard => software_keyboard(&given, call.journal),
            Kind::MiiEdit => mii_edit(&given, call.journal),
            other => {
                call.journal
                    .say(format!("library applet {other:?} is stubbed and completes immediately"));
                Some(vec![0; 0x20])
            }
        };
        let Some(answer) = answer else {
            call.journal.say(format!("the applet for {:?} was given too little", self.kind));
            return Err(NO_DATA.into());
        };
        self.started = true;
        self.given.clear();
        self.extra.clear();
        self.answers.push_back(answer);
        call.kernel.signal(self.events.out);
        self.end(call.kernel);
        done()
    }
    /// One that was started has ended already.
    fn stop(&mut self, call: &mut Call<'_>) -> Answer {
        self.started = true;
        self.end(call.kernel);
        done()
    }
    fn result(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn unknown(&mut self, call: &mut Call<'_>) -> Answer {
        call.journal.once("ILibraryAppletAccessor 90 does nothing".into());
        done()
    }
    fn push(&mut self, call: &mut Call<'_>) -> Answer {
        self.given.push_back(self.all.given(call).ok_or(results::UNKNOWN)?);
        done()
    }
    fn push_extra(&mut self, call: &mut Call<'_>) -> Answer {
        self.extra.push_back(self.all.given(call).ok_or(results::UNKNOWN)?);
        done()
    }
    fn push_interactive(&mut self, call: &mut Call<'_>) -> Answer {
        let _storage = self.all.given(call).ok_or(results::UNKNOWN)?;
        done()
    }
    fn pop_interactive(&mut self, call: &mut Call<'_>) -> Answer {
        let answer = self.interactive_answers.pop_front().ok_or(NO_DATA)?;
        if self.interactive_answers.is_empty() {
            call.kernel.clear(self.events.interactive_out);
        }
        call.session(self.all.storage(answer))
    }
    fn interactive_out_event(&mut self, _: &mut Call<'_>) -> Answer {
        event(self.events.interactive_out)
    }
    fn needs_exit(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
    fn indirect_layer(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(0).reply()
    }
    fn pop(&mut self, call: &mut Call<'_>) -> Answer {
        let answer = self.answers.pop_front().ok_or(NO_DATA)?;
        if self.answers.is_empty() {
            call.kernel.clear(self.events.out);
        }
        // The game has the screen again.
        self.all.applet.tell_focus();
        call.session(self.all.storage(answer))
    }
    fn out_event(&mut self, _: &mut Call<'_>) -> Answer {
        event(self.events.out)
    }
    fn info(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.kind as u32).u32(self.mode).reply()
    }
    fn unknown_event(&mut self, call: &mut Call<'_>) -> Answer {
        call.journal.once("ILibraryAppletAccessor 170 gives an event that never comes".into());
        event(self.events.unknown)
    }
}

impl Interface for AppletAccessor {
    const NAME: &'static str = "ILibraryAppletAccessor";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetAppletStateChangedEvent", 0, 0, Self::state_event),
        real(1, "IsCompleted", 0, 1, Self::is_completed),
        real(10, "Start", 0, 0, Self::start),
        real(20, "RequestExit", 0, 0, Self::stop),
        real(25, "Terminate", 0, 0, Self::stop),
        fixed(30, "GetResult", 0, 0, Self::result),
        named(50, "SetOutOfFocusApplicationSuspendingEnabled"),
        fixed(60, "PresetLibraryAppletGpuTimeSliceZero", 0, 0, Self::nothing),
        named(80, "RequestForLibraryAppletToGetForeground"),
        named(81, "GetCurrentChildLibraryApplet"),
        guess(90, "Unknown90", 0, 0, Self::unknown),
        real(100, "PushInData", 0, 0, Self::push),
        real(101, "PopOutData", 0, 0, Self::pop),
        real(102, "PushExtraStorage", 0, 0, Self::push_extra),
        real(103, "PushInteractiveInData", 0, 0, Self::push_interactive),
        real(104, "PopInteractiveOutData", 0, 0, Self::pop_interactive),
        real(105, "GetPopOutDataEvent", 0, 0, Self::out_event),
        real(106, "GetPopInteractiveOutDataEvent", 0, 0, Self::interactive_out_event),
        fixed(110, "NeedsToExitProcess", 0, 1, Self::needs_exit),
        real(120, "GetLibraryAppletInfo", 0, 8, Self::info),
        named(150, "RequestForAppletToGetForeground"),
        fixed(160, "GetIndirectLayerConsumerHandle", 0, 8, Self::indirect_layer),
        guess(170, "Unknown170", 0, 0, Self::unknown_event),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        let Events { state, out, interactive_out, unknown } = self.events;
        [state, out, interactive_out, unknown]
            .into_iter()
            .for_each(|event| kernel.close_event(event));
    }
}

/// `IStorage`: bytes that are passed between a game and an applet.
pub struct Storage {
    data: Data,
    token: u64,
    all: Applets,
}

impl Drop for Storage {
    fn drop(&mut self) {
        lock(&self.all.storages).remove(&self.token);
    }
}

impl Storage {
    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(StorageAccessor(self.data.clone()))
    }
}

impl Interface for Storage {
    const NAME: &'static str = "IStorage";
    const CMIF: &'static [Command<Self>] =
        &[real(0, "Open", 0, 0, Self::open), named(1, "OpenTransferStorage")];
    fn token(&self) -> u64 {
        self.token
    }
}

/// `IStorageAccessor`.
pub struct StorageAccessor(Data);

fn range(offset: i64, size: usize, all: usize) -> Result<std::ops::Range<usize>, ResultCode> {
    let start = usize::try_from(offset).map_err(|_| BAD_OFFSET)?;
    let end = start.checked_add(size).filter(|end| *end <= all).ok_or(BAD_OFFSET)?;
    Ok(start..end)
}

impl StorageAccessor {
    fn size(&mut self, _: &mut Call<'_>) -> Answer {
        let size = lock(&self.0).len();
        Out::new().u64(size as u64).reply()
    }
    fn write(&mut self, call: &mut Call<'_>) -> Answer {
        let data = call.read(0)?;
        let mut all = lock(&self.0);
        let range = range(call.params().i64()?, data.len(), all.len())?;
        all[range].copy_from_slice(&data);
        done()
    }
    fn read(&mut self, call: &mut Call<'_>) -> Answer {
        let all = lock(&self.0);
        let range = range(call.params().i64()?, call.output_size(0), all.len())?;
        call.write(0, &all[range])?;
        done()
    }
}

impl Interface for StorageAccessor {
    const NAME: &'static str = "IStorageAccessor";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetSize", 0, 8, Self::size),
        real(10, "Write", 8, 0, Self::write),
        real(11, "Read", 8, 0, Self::read),
    ];
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::{In, Out as Write};
    use nx2_types::VAddr;

    use super::*;
    use crate::hid::Controllers;
    use crate::testing::{AT, FakeKernel, Probe, buffer, memory};

    const USER: [u8; 16] = [7; 16];

    fn applets() -> Applets {
        Applets::new(Applet::new(true, Vec::new()), Pads::new(false), USER)
    }

    struct Setup {
        kernel: FakeKernel,
        all: Applets,
        creator: Probe<AppletCreator>,
    }

    impl Setup {
        fn new() -> Self {
            let all = applets();
            let creator = Probe::new(AppletCreator(all.clone()));
            Self { kernel: FakeKernel::new(), all, creator }
        }

        fn open(&mut self, kind: u32, given: &[&[u8]]) -> Probe<AppletAccessor> {
            let data = Out::new().u32(kind).u32(0).into_bytes();
            let mut applet: Probe<AppletAccessor> = self.creator.opens(&mut self.kernel, 0, &data);
            for data in given {
                let storage = Probe::new(self.all.storage(data.to_vec()));
                applet.objects = vec![Object::Session(storage.session.token())];
                applet.gives(&mut self.kernel, 100, &[], &[]);
            }
            applet
        }

        /// What an applet answers, and the applet.
        fn run(&mut self, kind: u32, given: &[&[u8]]) -> (Vec<u8>, Probe<AppletAccessor>) {
            let mut applet = self.open(kind, given);
            let kernel = &mut self.kernel;
            let [state, out] = [0, 105].map(|command| applet.event(kernel, command, &[]));
            applet.gives(kernel, 1, &[], &[0, 0, 0, 0]);
            applet.fails(kernel, 101, &[], NO_DATA);
            assert!(!kernel.is_signalled(state) && !kernel.is_signalled(out));
            applet.gives(kernel, 10, &[], &[]);
            assert!(kernel.is_signalled(state) && kernel.is_signalled(out));
            applet.gives(kernel, 1, &[], &[1, 0, 0, 0]);
            applet.gives(kernel, 30, &[], &[]);
            let storage: Probe<Storage> = applet.opens(kernel, 101, &[]);
            assert!(!kernel.is_signalled(out));
            let data =
                lock(&self.all.storages)[&storage.session.token()].upgrade().expect("it is open");
            let data = lock(&data).clone();
            (data, applet)
        }
    }

    /// `ControllerSupportArgPrivate` and `ControllerSupportArg`.
    fn wanted(shown: u8, fewest: u8, one: bool) -> [Vec<u8>; 2] {
        let mut private = vec![0; 0x14];
        private[10] = shown;
        let mut wanted = vec![0; 0x430];
        [wanted[0], wanted[1], wanted[5]] = [fewest, 8, one.into()];
        [private, wanted]
    }

    #[test]
    fn the_controller_applet_says_who_is_there() {
        let mut s = Setup::new();
        let mut hid = Probe::new(Controllers(s.all.pads.clone()));
        hid.gives(&mut s.kernel, 100, &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], &[]);
        let players = [buffer(0, 8, In, true)];
        s.kernel.space.copy_in(VAddr(AT), &[0, 0, 0, 0, 1, 0, 0, 0]).expect("mapped");
        hid.gives_with(&mut s.kernel, 102, &[0; 8], &players, &[]);
        let answer = |words: [u32; 3]| words.map(u32::to_le_bytes).concat();
        for (shown, fewest, one, expected) in [
            (0, 0, false, [1, 0, 0]),
            (0, 1, false, [1, 0, 0]),
            (0, 2, true, [1, 0, 0]),
            (0, 2, false, [1, 0, 2]),
            (9, 2, false, [1, 0, 2]),
            (1, 0, false, [1, 0, 0]),
            (2, 0, false, [1, 0, 2]),
        ] {
            // It brings back a controller that the game disconnected.
            hid.gives(&mut s.kernel, 107, &[0; 16], &[]);
            let [private, wanted] = wanted(shown, fewest, one);
            let (data, _) = s.run(0x0c, &[&[0; 0x20], &private, &wanted]);
            assert_eq!(data, answer(expected), "{shown} {fewest} {one}");
        }
    }

    #[test]
    fn the_user_applet_gives_the_one_user() {
        let mut s = Setup::new();
        let mut settings = vec![0; 0xa0];
        let (data, _) = s.run(0x10, &[&[0; 0x20], &settings]);
        assert_eq!(data, [&[0; 8], &USER[..]].concat());
        // It is taken already.
        settings[0x18..0x28].copy_from_slice(&USER);
        let refused = [&u64::from(NOBODY.0).to_le_bytes()[..], &[0; 16]].concat();
        assert_eq!(s.run(0x10, &[&[0; 0x20], &settings]).0, refused);
        // Something other than to choose one.
        let mut settings = vec![0; 0x98];
        settings[0] = 2;
        assert_eq!(s.run(0x10, &[&[0; 0x20], &settings]).0, refused);
    }

    #[test]
    fn an_error_is_said_in_the_log() {
        let mut s = Setup::new();
        let mut shown = vec![0; 0x1014];
        shown[0] = 2;
        shown[8..12].copy_from_slice(&ResultCode::new(10, 221).0.to_le_bytes());
        shown[0x14..0x19].copy_from_slice(b"first");
        shown[0x814..0x81a].copy_from_slice(b"second");
        let (data, applet) = s.run(0x0e, &[&[0; 0x20], &shown]);
        assert_eq!(data, vec![0; 0x1000]);
        let lines = applet.journal.take_lines();
        let expected = r#"2010-0221 "first" "second""#;
        assert!(lines.iter().any(|line| line.contains(expected)), "{lines:?}");
        let mut shown = [0; 0x14];
        shown[6] = 1;
        shown[8..16].copy_from_slice(&(2110_u64 | 1234 << 32).to_le_bytes());
        let (_, applet) = s.run(0x0e, &[&[0; 0x20], &shown]);
        assert!(applet.journal.take_lines().iter().any(|line| line.contains("2110-1234")));
    }

    #[test]
    fn swkbd_and_mii_edit_switch2_applets_work() {
        let mut s = Setup::new();
        // Switch 2 Swkbd 0x160012 (0x530 native config, UTF-8).
        let mut common = vec![0u8; 0x20];
        common[4..8].copy_from_slice(&SWKBD_REV_160012.to_le_bytes());
        let mut native = vec![0u8; SWKBD_NATIVE_CONFIG_SIZE];
        native[0x3aa] = 1; // use_utf8
        native[0x3ac..0x3b0].copy_from_slice(&16u32.to_le_bytes()); // max_text_length
        let (out, _) = s.run(0x11, &[&common, &native]);
        assert_eq!(out.len(), SWKBD_OUTPUT_SIZE);
        assert_eq!(&out[..4], &[0; 4]);
        assert!(out[4..].starts_with(b"Player\0"));

        // Switch 2 Swkbd 0x140010 (0x530 config forces UTF-8 even when use_utf8 byte is 0).
        common[4..8].copy_from_slice(&SWKBD_REV_140010.to_le_bytes());
        let cfg_530 = vec![0u8; SWKBD_NATIVE_CONFIG_SIZE];
        let (out, _) = s.run(0x11, &[&common, &cfg_530]);
        assert!(out[4..].starts_with(b"Player\0"));

        // Switch 2 MiiEdit with 0x20-byte CommonArguments prefix and EditMii mode (5).
        let mut mii_common = vec![0u8; 0x20];
        mii_common[0..4].copy_from_slice(&1u32.to_le_bytes());
        mii_common[4..8].copy_from_slice(&0x20u32.to_le_bytes());
        let mut mii_in = vec![0u8; 0x100];
        mii_in[0..4].copy_from_slice(&4u32.to_le_bytes()); // Version4
        mii_in[4..8].copy_from_slice(&5u32.to_le_bytes()); // EditMii
        mii_in[0x0c..0x10].copy_from_slice(b"MII!");
        let (out, _) = s.run(0x0f, &[&mii_common, &mii_in]);
        assert_eq!(out.len(), 0x80);
        assert_eq!(&out[..4], &[0; 4]);
        assert_eq!(&out[4..8], b"MII!");
    }

    #[test]
    fn applets_answer_as_they_should() {
        let mut s = Setup::new();
        let unknown = Out::new().u32(0x7f).u32(0).into_bytes();
        s.creator.fails(&mut s.kernel, 0, &unknown, results::UNKNOWN);
        let mut applet = s.open(0x10, &[&[0; 0x20]]);
        let kernel = &mut s.kernel;
        applet.fails(kernel, 10, &[], NO_DATA);
        applet.objects = vec![Object::Session(0)];
        applet.fails(kernel, 100, &[], results::UNKNOWN);
        let extra = Probe::new(s.all.storage(vec![0; 8]));
        applet.objects = vec![Object::Session(extra.session.token())];
        applet.gives(kernel, 102, &[], &[]);
        applet.gives(kernel, 103, &[], &[]);
        applet.fails(kernel, 104, &[], NO_DATA);
        applet.event(kernel, 106, &[]);
        applet.gives(kernel, 110, &[], &[0, 0, 0, 0]);
        applet.gives(kernel, 160, &[], &[0; 8]);
        applet.gives(kernel, 120, &[], &[0x10, 0, 0, 0, 0, 0, 0, 0]);
        applet.gives(kernel, 60, &[], &[]);
        applet.gives(kernel, 90, &[], &[]);
        applet.event(kernel, 170, &[]);
        applet.gives(kernel, 30, &[], &[]);
        applet.gives(kernel, 25, &[], &[]);
        applet.gives(kernel, 20, &[], &[]);
        applet.gives(kernel, 1, &[], &[1, 0, 0, 0]);
        applet.fails(kernel, 10, &[], results::UNKNOWN);
        applet.fails(kernel, 101, &[], NO_DATA);
        for command in [0, 105] {
            applet.event(kernel, command, &[]);
        }
        applet.all_tried(kernel);

        let data = Out::new().u32(0x0c).u32(3).u64(0).into_bytes();
        let mut applet: Probe<AppletAccessor> = s.creator.opens(kernel, 3, &data);
        applet.gives(kernel, 120, &[], &[0x0c, 0, 0, 0, 3, 0, 0, 0]);
        s.creator.gives(kernel, 1, &[], &[]);
        s.creator.gives(kernel, 2, &[], &[0, 0, 0, 0]);
        let _: Probe<Storage> = s.creator.opens(kernel, 10, &8_i64.to_le_bytes());
        let _: Probe<Storage> = s.creator.opens(kernel, 11, &Out::new().u64(0).i64(8).into_bytes());
        let _: Probe<Storage> = s.creator.opens(kernel, 12, &8_i64.to_le_bytes());
        s.creator.all_tried(kernel);
    }

    #[test]
    fn storages_keep_their_bounds() {
        let kernel = &mut FakeKernel::new();
        let mut creator = Probe::new(AppletCreator(applets()));
        for size in [0_i64, -1, i64::MAX] {
            creator.fails(kernel, 10, &size.to_le_bytes(), results::UNKNOWN);
        }
        let mut storage: Probe<Storage> = creator.opens(kernel, 10, &8_i64.to_le_bytes());
        let mut access: Probe<StorageAccessor> = storage.opens(kernel, 0, &[]);
        storage.all_tried(kernel);
        access.gives(kernel, 0, &[], &8_u64.to_le_bytes());
        kernel.space.copy_in(VAddr(AT), b"abcd").expect("mapped");
        let from = [buffer(0, 4, In, false)];
        access.gives_with(kernel, 10, &4_i64.to_le_bytes(), &from, &[]);
        for offset in [5_i64, -1, i64::MAX] {
            let reply = access.full(kernel, 10, &offset.to_le_bytes(), &from, &[]);
            assert_eq!(reply.result, BAD_OFFSET);
        }
        // With both kinds of buffer, the one that is not empty holds.
        let to = [buffer(0, 0, Write, false), buffer(0x100, 6, Write, true)];
        let reply = access.full(kernel, 11, &2_i64.to_le_bytes(), &to, &[]);
        assert_eq!((reply.result, &reply.pointer_sizes[..]), (ResultCode::SUCCESS, &[6][..]));
        assert_eq!(memory(kernel, 0x100, 6), *b"\0\0abcd");
        access.all_tried(kernel);
    }
}
