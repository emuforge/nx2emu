//! The console's services, and the graphics server.
//!
//! Each interface is a table of its commands with number, name and handler, so that the log and the documentation come from
//! the same place as the code. A command that nothing answers is logged once with its name and number, and answered with an
//! error.
#![forbid(unsafe_code)]

use std::sync::Arc;

use nx2_formats::FileTree;
use nx2_gpu::GpuPort;
use nx2_kernel::ipc::{KernelCalls, Services, Session};
use nx2_types::ResultCode;

mod acc;
mod am;
mod aoc;
mod apm;
mod applet;
mod background;
mod control;
mod framework;
mod friends;
mod language;
mod lm;
mod nifm;
#[cfg(test)]
mod page;
mod ports;
mod prepo;
mod set;
mod sm;
#[cfg(test)]
mod testing;
mod time;

pub use applet::Applet;
pub use framework::{Journal, Unanswered};
pub use language::LANGUAGES;

/// What the services are made of.
pub struct Config {
    /// The graphics processor.
    pub gpu: Arc<dyn GpuPort>,
    /// The program's number.
    pub program_id: u64,
    /// The game's data.
    pub romfs: FileTree,
    /// Its control data.
    pub control: FileTree,
    /// The folder for saves. It is made when the game first needs it.
    pub saves: std::path::PathBuf,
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
    /// Whether it starts in its dock.
    pub docked: bool,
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
    #[expect(dead_code, reason = "the graphics server, files and saves are not written yet")]
    config: Config,
    ports: ports::Ports,
    journal: Journal,
    applet: Applet,
    #[cfg(test)]
    control: control::Control,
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
        register(&ports, &applet, &control, &profile).expect("each name is registered once");
        Self {
            journal: Journal::new(config.strict),
            config,
            ports,
            applet,
            #[cfg(test)]
            control,
        }
    }

    /// What the services have to say.
    #[must_use]
    pub fn journal(&self) -> &Journal {
        &self.journal
    }

    /// The game's place on the screen, for the front end.
    #[must_use]
    pub fn applet(&self) -> &Applet {
        &self.applet
    }
}

fn register(
    ports: &ports::Ports,
    applet: &Applet,
    control: &control::Control,
    profile: &Profile,
) -> Result<(), ResultCode> {
    let shared =
        am::Shared { applet: applet.clone(), control: control.clone(), profile: profile.clone() };
    ports.register("appletOE", move |_| am::AppletService(shared.clone()))?;
    let performance = applet.clone();
    ports.register("apm", move |_| apm::Performance(performance.clone()))?;
    let settings = profile.clone();
    ports.register("set", move |_| set::Settings::new(settings.clone()))?;
    let (users, data) = (profile.clone(), control.clone());
    ports.register("acc:u0", move |_| acc::Accounts::new(users.clone(), data.clone()))?;
    let data = control.clone();
    ports.register("aoc:u", move |_| aoc::AddOns::new(data.clone()))?;
    let mut clocks = None;
    ports.register("time:u", move |kernel| {
        time::TimeService(clocks.get_or_insert_with(|| time::Clocks::new(kernel)).clone())
    })?;
    ports.register("lm", |_| lm::LogManager)?;
    ports.register("nifm:u", |_| nifm::Network)?;
    ports.register("prepo:u", |_| prepo::PlayReports)?;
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
    let mut data = vec![0; 0x4000];
    data[0x3026] = 1;
    data[0x302c] = 0b110; // British English and Japanese.
    data[0x3060..0x3065].copy_from_slice(b"2.0.1");
    data[0x3070..0x3078].copy_from_slice(&0x1234_5000_u64.to_le_bytes());
    data[0x30f8] = 1;
    data[0x3182] = 0x10;
    data[0x3188] = 3;
    let control = FileTree([("control.nacp".to_owned(), Arc::new(data) as _)].into());
    let gpu = Arc::new(testing::NoGpu);
    let (romfs, saves) = (FileTree::default(), std::path::PathBuf::new());
    Console::new(Config { gpu, program_id: 0x1234, romfs, control, saves, strict: false })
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
                    buffers: &[],
                    pid: None,
                };
                match session.request(&request, kernel) {
                    Outcome::Reply(reply) if !strict => {
                        assert_eq!(reply.result, framework::results::UNKNOWN_COMMAND);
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
