//! Interactive Unix-socket session server (`serve`) and client (`ask`) built on
//! `forge_lab::command::parse` and `forge_lab::route::Recorder`.

#[cfg(unix)]
use std::io::{BufRead, BufReader, Read, Write};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
#[cfg(unix)]
use std::path::PathBuf;
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
use forge_lab::command::{self, Command, LONGEST_MS};
#[cfg(unix)]
use forge_lab::picture::Screen;
#[cfg(unix)]
use forge_lab::route::Recorder;

#[cfg(unix)]
use crate::identify;
#[cfg(unix)]
use crate::session::{JPEG_QUALITY, Nx2Session, pad_for_buttons};
#[cfg(unix)]
use crate::sweep::{SYSTEM_ID, check_not_blocked};

/// Polling cadence while executing timed commands in `serve`.
#[cfg(unix)]
const STEP_POLL_MS: u64 = 25;
/// Mean greyscale distance below which two pictures count as still for `settle`.
#[cfg(unix)]
const STILL: f64 = 2.5;
/// Idle timeout before an unattended `serve` session exits cleanly.
#[cfg(unix)]
const IDLE: Duration = Duration::from_secs(15 * 60);

#[cfg(unix)]
fn is_safe_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= 32 && name.bytes().all(|b| b.is_ascii_alphanumeric())
}

#[cfg(unix)]
fn sleep_polling(session: &mut Nx2Session, duration: Duration) {
    let start = Instant::now();
    while start.elapsed() < duration {
        session.poll_picture();
        if session.ended().is_some() {
            break;
        }
        let rem = duration.saturating_sub(start.elapsed());
        std::thread::sleep(rem.min(Duration::from_millis(STEP_POLL_MS)));
    }
    session.poll_picture();
}

#[cfg(unix)]
struct InteractiveSession {
    session: Nx2Session,
    out: PathBuf,
    recorder: Recorder,
}

#[cfg(unix)]
impl InteractiveSession {
    fn new(session: Nx2Session, out: PathBuf) -> Result<Self, String> {
        std::fs::create_dir_all(&out).map_err(|e| format!("{}: {e}", out.display()))?;
        Ok(Self { session, out, recorder: Recorder::default() })
    }

    fn write_screen(&self) -> Result<(), String> {
        let Ok(jpg) = self.session.encode_jpeg(JPEG_QUALITY) else {
            return Ok(());
        };
        let path = self.out.join("screen.jpg");
        std::fs::write(&path, jpg).map_err(|e| format!("{}: {e}", path.display()))
    }

    fn execute_line(&mut self, line: &str) -> Result<(bool, String), String> {
        let commands = command::parse(line)?;
        if commands.is_empty() {
            return Err("empty command".into());
        }
        self.session.set_running(true);
        let mut quit = false;
        let mut notes = Vec::new();
        for cmd in commands {
            match cmd {
                Command::Press { buttons, hold_ms, run_ms } => {
                    let _ = pad_for_buttons(&buttons)?;
                    if buttons.is_empty() {
                        self.session.clear_buttons();
                    } else {
                        self.session.set_buttons(&buttons)?;
                    }
                    sleep_polling(&mut self.session, Duration::from_millis(hold_ms));
                    self.session.clear_buttons();
                    sleep_polling(&mut self.session, Duration::from_millis(run_ms));
                    self.recorder.press(&buttons, hold_ms, run_ms);
                    self.write_screen()?;
                    notes.push(format!("press({})", buttons.join("+")));
                }
                Command::Wait(ms) => {
                    self.session.clear_buttons();
                    sleep_polling(&mut self.session, Duration::from_millis(ms));
                    self.recorder.wait(ms);
                    self.write_screen()?;
                    notes.push(format!("wait({ms})"));
                }
                Command::Settle { max_ms, still_ms } => {
                    self.session.clear_buttons();
                    let start = Instant::now();
                    let max = Duration::from_millis(max_ms.max(1));
                    let need_still = Duration::from_millis(still_ms);
                    let mut prev = self.session.print();
                    let mut still_since: Option<Instant> = None;
                    while start.elapsed() < max {
                        sleep_polling(&mut self.session, Duration::from_millis(150));
                        if self.session.ended().is_some() {
                            break;
                        }
                        let cur = self.session.print();
                        let same = match (&prev, &cur) {
                            (Some(a), Some(b)) => a.distance(b) <= STILL,
                            _ => false,
                        };
                        if same {
                            let since = *still_since.get_or_insert_with(Instant::now);
                            if since.elapsed() >= need_still {
                                break;
                            }
                        } else {
                            still_since = None;
                        }
                        prev = cur;
                    }
                    let elapsed_ms = (start.elapsed().as_millis() as u64).min(LONGEST_MS);
                    self.recorder.wait(elapsed_ms);
                    self.write_screen()?;
                    notes.push(format!("settle({elapsed_ms}ms)"));
                }
                Command::Mark(name) => {
                    if !is_safe_name(&name) {
                        self.session.set_running(false);
                        return Err(format!("invalid screen name '{name}'"));
                    }
                    self.write_screen()?;
                    if let Some(print) = self.session.print()
                        && let Ok(screen) = Screen::learn(&[print])
                    {
                        self.recorder.mark(&name, screen);
                    }
                    notes.push(format!("mark({name})"));
                }
                Command::Save(_) | Command::Load(_) | Command::Prove(_) => {
                    self.session.set_running(false);
                    return Err("nx2emu does not support savestates yet".into());
                }
                Command::Quit => {
                    quit = true;
                    notes.push("quit".into());
                    break;
                }
            }
        }
        self.session.set_running(false);
        let summary = format!(
            "ok frames={} audio_peak={} {}",
            self.session.frames_seen(),
            self.session.audio_peak(),
            notes.join("; ")
        );
        Ok((quit, summary))
    }
}

/// Opens `game` read-only and serves interactive commands over `out/socket`.
#[cfg(unix)]
pub(crate) fn serve(game: &Path, out: &Path) -> Result<(), String> {
    let ident = identify::identify_path(game)?;
    check_not_blocked(SYSTEM_ID, &ident.id)?;
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let socket_path = out.join("socket");
    if UnixStream::connect(&socket_path).is_ok() {
        return Err("a session is already running at this socket".into());
    }
    let _ = std::fs::remove_file(&socket_path);
    let listener =
        UnixListener::bind(&socket_path).map_err(|e| format!("{}: {e}", socket_path.display()))?;
    std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("{}: {e}", socket_path.display()))?;
    listener.set_nonblocking(true).map_err(|e| e.to_string())?;

    let saves = out.join("saves");
    let cache = Some(out.join("cache").join(&ident.id));
    let session = Nx2Session::open(game, ident, saves, cache)?;
    let mut interactive = InteractiveSession::new(session, out.to_path_buf())?;
    println!(
        "ready {} ({}) socket={}",
        interactive.session.identity.label,
        interactive.session.identity.id,
        socket_path.display()
    );

    let mut asked = Instant::now();
    while asked.elapsed() < IDLE {
        let Ok((mut stream, _)) = listener.accept() else {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        };
        let _ = stream.set_nonblocking(false);
        let mut line = String::new();
        let _ = BufReader::new(&stream).read_line(&mut line);
        let (quit, reply) = match interactive.execute_line(line.trim()) {
            Ok((quit, msg)) => (quit, msg),
            Err(why) => (false, format!("error: {why}")),
        };
        let _ = writeln!(stream, "{reply}");
        asked = Instant::now();
        if quit || interactive.session.ended().is_some() {
            break;
        }
    }

    interactive.session.turn_off();
    let _ = std::fs::remove_file(&socket_path);
    Ok(())
}

/// Sends a semicolon-separated command string to a running `serve` Unix socket.
#[cfg(unix)]
pub(crate) fn ask(socket: &Path, commands: &str) -> Result<String, String> {
    let mut stream =
        UnixStream::connect(socket).map_err(|e| format!("{}: {e}", socket.display()))?;
    writeln!(stream, "{}", commands.replace('\n', ";"))
        .map_err(|e| format!("{}: {e}", socket.display()))?;
    let mut reply = String::new();
    stream.read_to_string(&mut reply).map_err(|e| format!("{}: {e}", socket.display()))?;
    Ok(reply.trim_end().to_owned())
}

/// Interactive `serve` requires Unix domain sockets.
#[cfg(not(unix))]
pub(crate) fn serve(_game: &Path, _out: &Path) -> Result<(), String> {
    Err("nx2emu-lab serve requires Unix domain sockets".into())
}

/// Interactive `ask` requires Unix domain sockets.
#[cfg(not(unix))]
pub(crate) fn ask(_socket: &Path, _commands: &str) -> Result<String, String> {
    Err("nx2emu-lab ask requires Unix domain sockets".into())
}
