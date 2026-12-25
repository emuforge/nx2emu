//! The console's services, and the graphics server.
//!
//! Each interface is a table of its commands with number, name and handler, so that the log and the documentation come from
//! the same place as the code. A command that nothing answers is logged once with its name and number, and answered with an
//! error.
#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use nx2_formats::{File, FileTree};
use nx2_gpu::{Display, DisplaySettings, GpuPort};
use nx2_kernel::ipc::{KernelCalls, Services, Session};
use nx2_types::ResultCode;

mod acc;
mod am;
mod aoc;
mod apm;
mod applet;
mod applets;
mod auddmg;
mod background;
mod bsd;
mod channel;
mod control;
mod display;
mod ectx;
mod font_merge;
mod framework;
mod friends;
mod fsp;
mod gpu_session;
mod graphics;
pub mod hid;
mod images;
mod language;
mod lm;
mod nfp;
mod nifm;
mod nvdrv;
mod opus;
#[cfg(test)]
mod page;
mod pctl;
mod pl;
mod ports;
mod prepo;
mod ro;
mod saves;
mod set;
mod sm;
mod sound;
mod spaces;
mod sparse;
mod streamplay;
#[cfg(test)]
mod testing;
mod time;
mod video;

pub use applet::Applet;
pub use framework::{Journal, Unanswered};
pub use language::LANGUAGES;
pub use sound::SoundOut;

/// What the services are made of.
pub struct Config {
    /// The graphics processor.
    pub gpu: Arc<dyn GpuPort>,
    /// The program's number.
    pub program_id: u64,
    /// The game's data, by its paths.
    pub romfs: FileTree,
    /// The same as one image, which is what most games read. Without it they get an error.
    pub romfs_image: Option<File>,
    /// Its control data.
    pub control: FileTree,
    /// The folder for saves. It is made when the game first needs it.
    pub saves: std::path::PathBuf,
    /// Where the sound goes. Without it, it is only mixed.
    pub sound: Option<Arc<dyn SoundOut>>,
    /// Stop at the first command that is unknown.
    pub strict: bool,
}

/// Where a console was sold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Region {
    /// Japan.
    Japan = 0,
    /// The Americas.
    Usa = 1,
    /// Europe.
    Europe = 2,
    /// Australia and New Zealand.
    Australia = 3,
    /// China.
    China = 4,
    /// Korea.
    Korea = 5,
    /// Taiwan and Hong Kong.
    Taiwan = 6,
}

/// The console's settings and its player.
#[derive(Clone, Debug)]
pub struct Profile {
    language: &'static str,
    /// Where it was sold.
    pub region: Region,
    /// Its name.
    pub console_name: String,
    /// The player's name. A game sees up to 31 bytes of it.
    pub user_name: String,
    /// The player's number. It must not be 0, and saves belong to it.
    pub user: [u8; 16],
    /// Whether it starts in its dock. [`Applet::set_docked`] changes it while a game runs.
    pub docked: bool,
    /// How often the display refreshes, and how many pictures a second there are at most.
    pub display: DisplaySettings,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            language: "en-US",
            region: Region::Usa,
            console_name: "nx2emu".to_owned(),
            user_name: "Player".to_owned(),
            user: *b"nx2emu, player 1",
            docked: true,
            display: DisplaySettings::default(),
        }
    }
}

impl Profile {
    /// Its language, one of [`LANGUAGES`].
    #[must_use]
    pub fn language(&self) -> &'static str {
        self.language
    }

    /// Sets the language, and says whether the console has it.
    pub fn set_language(&mut self, language: &str) -> bool {
        let known = LANGUAGES.iter().find(|l| **l == language);
        self.language = known.unwrap_or(&self.language);
        known.is_some()
    }
}

/// All services.
pub struct Console {
    ports: ports::Ports,
    journal: Journal,
    applet: Applet,
    pads: hid::Pads,
    display: Arc<Display>,
    siblings: Arc<Mutex<BTreeMap<u8, (FileTree, File)>>>,
    #[cfg(test)]
    shared: am::Shared,
}

impl Console {
    /// The services of a console that is just switched on, with the settings that it came with.
    #[must_use]
    pub fn new(config: Config) -> Self {
        Self::with_profile(config, Profile::default())
    }

    /// The same with other settings.
    #[must_use]
    pub fn with_profile(config: Config, profile: Profile) -> Self {
        let control = control::Control::read(&config.control);
        let applet = Applet::new(profile.docked, am::launch_user(profile.user));
        let ports = ports::Ports::default();
        let siblings = Arc::new(Mutex::new(BTreeMap::new()));
        let files = fsp::Files {
            saves: Arc::new(Mutex::new(saves::Saves::new(config.saves, config.program_id))),
            control: control.clone(),
            tree: config.romfs,
            image: config.romfs_image,
            siblings: siblings.clone(),
            systems: fsp::Systems::default(),
        };
        let graphics = graphics::Graphics::new(config.gpu, applet.clone());
        let display = graphics.display.clone();
        display.set(profile.display);
        let pads = hid::Pads::new(true);
        let controllers = pads.clone();
        let sysmix = auddmg::SysmixState::new(config.sound.clone());
        let sound = sound::Sound::new(true, config.sound);
        let applets = applets::Applets::new(applet.clone(), pads.clone(), profile.user);
        let shared =
            am::Shared { files, graphics, applet: applet.clone(), applets, control, profile };
        register(&ports, &shared, config.program_id).expect("each name is registered once");
        ports
            .register("hid", move |_| hid::Controllers(controllers.clone()))
            .expect("each name is registered once");
        let client = sound.clone();
        ports
            .register("aud:u", move |_| sound::AudioClient(client.clone()))
            .expect("each name is registered once");
        ports
            .register("audin:u", move |_| sound::AudioInManager)
            .expect("each name is registered once");
        let audout = sound.clone();
        ports
            .register("audout:u", move |_| sound::AudioOutManager(audout.clone()))
            .expect("each name is registered once");
        ports
            .register("audren:u", move |_| sound::RendererManager(sound.clone()))
            .expect("each name is registered once");
        let sysmix_dm = sysmix.clone();
        ports
            .register("auddmg:u", move |_| auddmg::AudioDeviceManager(sysmix_dm.clone()))
            .expect("each name is registered once");
        ports
            .register("audsmx:u", move |_| auddmg::SoundMixer(sysmix.clone()))
            .expect("each name is registered once");
        let fonts = pl::SharedFonts::new();
        ports
            .register("pl:u", move |_| pl::PlatformServiceManager(fonts.clone()))
            .expect("each name is registered once");
        let ro_state = ro::RoState::new();
        let ro_state_1 = ro_state.clone();
        ports
            .register("ldr:ro", move |_| ro::RoService::new("ldr:ro", ro_state.clone()))
            .expect("each name is registered once");
        ports
            .register("ro:1", move |_| ro::RoService::new("ro:1", ro_state_1.clone()))
            .expect("each name is registered once");
        ports
            .register("hwopus", |_| opus::OpusDecoders::default())
            .expect("each name is registered once");
        Self {
            journal: Journal::new(config.strict),
            ports,
            applet,
            pads,
            display,
            siblings,
            #[cfg(test)]
            shared,
        }
    }

    /// Registers sibling program RomFS trees (by program index `1..=255`) for `fsp-srv`
    /// `OpenDataFileSystemByProgramIndex` / `OpenDataStorageWithProgramIndex`.
    pub fn set_sibling_romfs(&self, programs: BTreeMap<u8, FileTree>) {
        let mut map = saves::lock(&self.siblings);
        map.clear();
        for (index, tree) in programs {
            if index != 0 {
                let image = nx2_formats::romfs_image(&tree);
                map.insert(index, (tree, image));
            }
        }
    }

    /// What the services have to say.
    #[must_use]
    pub fn journal(&self) -> &Journal {
        &self.journal
    }

    /// The controllers, for the front end.
    #[must_use]
    pub fn pads(&self) -> &hid::Pads {
        &self.pads
    }

    /// How often the display refreshes, for the front end. [`Display::set`] works while a game runs.
    #[must_use]
    pub fn display(&self) -> &Arc<Display> {
        &self.display
    }

    /// The game's place on the screen, for the front end.
    #[must_use]
    pub fn applet(&self) -> &Applet {
        &self.applet
    }
}

fn register(ports: &ports::Ports, shared: &am::Shared, program: u64) -> Result<(), ResultCode> {
    let am::Shared { files, applet, control, profile, .. } = shared;
    let all = shared.clone();
    ports.register("appletOE", move |_| am::AppletService(all.clone()))?;
    ports.register("ectx:aw", |_| ectx::ErrorContexts)?;
    let files = files.clone();
    ports.register("fsp-srv", move |_| fsp::FileService::new(files.clone(), program))?;
    for (name, application) in
        [("pctl", true), ("pctl:a", false), ("pctl:r", false), ("pctl:s", false)]
    {
        ports.register(name, move |_| pctl::ParentalControls { application })?;
    }
    let performance = applet.clone();
    ports.register("apm", move |_| apm::Performance(performance.clone()))?;
    let settings = profile.clone();
    ports.register("set", move |_| set::Settings::new(settings.clone()))?;
    let (users, data) = (profile.clone(), control.clone());
    ports.register("acc:u0", move |_| acc::Accounts::new(users.clone(), data.clone()))?;
    let data = control.clone();
    ports.register("aoc:u", move |_| aoc::AddOns::new(data.clone(), program))?;
    let mut clocks = None;
    ports.register("time:u", move |kernel| {
        time::TimeService(clocks.get_or_insert_with(|| time::Clocks::new(kernel)).clone())
    })?;
    ports.register("lm", |_| lm::LogManager)?;
    ports.register("nifm:u", |_| nifm::Network)?;
    ports.register("nfp:user", |_| nfp::NfpUser)?;
    ports.register("bsd:u", |_| bsd::Sockets::default())?;
    ports.register("prepo:u", |_| prepo::PlayReports)?;
    ports.register("stpl:u", |_| streamplay::StreamPlay)?;
    ports.register("chat:u", |_| friends::ChatService)?;
    ports.register("friend:u", |_| friends::Friends)
}

impl Services for Console {
    fn connect(
        &mut self,
        port: &str,
        _kernel: &mut dyn KernelCalls,
    ) -> Result<Box<dyn Session>, ResultCode> {
        if port != "sm:" {
            // The kernel's "not found".
            return Err(ResultCode::new(1, 121));
        }
        Ok(framework::open(sm::ServiceManager::new(self.ports.clone()), &self.journal))
    }
}

/// Puts text into a field that ends with a 0, cut between two characters where it is too long.
fn copy_text(field: &mut [u8], text: &str) {
    let end = text.floor_char_boundary(field.len() - 1);
    field[..end].copy_from_slice(&text.as_bytes()[..end]);
}

/// A console with control data that says something in each field the services read.
#[cfg(test)]
fn test_console() -> Console {
    // No folder can be made there, so a test that saves has to say where.
    test_console_in("/dev/null/saves".into())
}

/// The same with a folder for saves.
#[cfg(test)]
fn test_console_in(saves: std::path::PathBuf) -> Console {
    let mut data = vec![0; 0x4000];
    data[0x3026] = 1;
    data[0x302c] = 0b110; // British English and Japanese.
    data[0x3060..0x3065].copy_from_slice(b"2.0.1");
    data[0x3070..0x3078].copy_from_slice(&0x1234_5000_u64.to_le_bytes());
    data[0x3082] = 0x10;
    data[0x308a] = 8;
    data[0x3091] = 0x20;
    data[0x30f8] = 1;
    data[0x3169] = 0x40;
    data[0x3171] = 0x30;
    data[0x3182] = 0x10;
    data[0x3188] = 3;
    let control = FileTree([("control.nacp".to_owned(), Arc::new(data) as _)].into());
    let gpu = Arc::new(testing::FakeGpu::default());
    let file = |data: &[u8]| Arc::new(data.to_vec()) as File;
    let romfs =
        FileTree([("a/b.bin".to_owned(), file(b"inside")), ("c".to_owned(), file(b"top"))].into());
    let romfs_image = Some(file(b"an image"));
    let program_id = 0x1234;
    Console::new(Config {
        gpu,
        program_id,
        romfs,
        romfs_image,
        control,
        saves,
        sound: None,
        strict: false,
    })
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::{Outcome, Protocol, Request};

    use super::*;

    #[test]
    fn only_sm_is_a_port() {
        let kernel = &mut testing::FakeKernel::new();
        let mut console = test_console();
        assert_eq!(console.connect("sm:", kernel).expect("it opens").name(), "sm:");
        assert_eq!(console.connect("set", kernel).err(), Some(ResultCode::new(1, 121)));
    }

    #[test]
    fn an_unknown_command_is_said_once_and_stops_a_strict_console() {
        for strict in [false, true] {
            let kernel = &mut testing::FakeKernel::new();
            let journal = Journal::new(strict);
            let mut session = framework::open(set::Settings::new(Profile::default()), &journal);
            for (command, protocol) in [
                (7, Protocol::Cmif),
                (99, Protocol::Cmif),
                (7, Protocol::Cmif),
                (0, Protocol::Tipc),
            ] {
                let request = Request {
                    protocol,
                    command,
                    data: &[],
                    copied: &[],
                    moved: &[],
                    objects: &[],
                    buffers: &[],
                    pid: None,
                };
                match session.request(&request, kernel) {
                    Outcome::Reply(reply) if !strict => {
                        assert_eq!(reply.result, ResultCode::SUCCESS);
                        assert_eq!(reply.data.len(), framework::STUB_ZEROED_BYTES);
                    }
                    Outcome::Stop(why) if strict => assert!(why.ends_with("is not answered")),
                    _ => panic!("strict: {strict}"),
                }
            }
            assert_eq!(
                journal.take_lines(),
                [
                    "set 7: GetKeyCodeMap is not answered",
                    "set 99: unknown is not answered",
                    "set 0 (TIPC): unknown is not answered",
                ]
            );
        }
    }

    #[test]
    fn text_is_cut_between_characters() {
        let mut field = [0; 5];
        copy_text(&mut field, "abcé");
        assert_eq!(&field, b"abc\0\0");
    }

    #[test]
    fn the_language_is_one_of_the_console() {
        let mut profile = Profile::default();
        assert!(profile.set_language("pl") && !profile.set_language("tlh"));
        assert_eq!(profile.language(), "pl");
    }
}
