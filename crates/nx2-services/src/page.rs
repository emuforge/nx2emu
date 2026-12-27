//! `docs/hw/services.md`, which is written from the tables.

use std::fmt::Write as _;

use crate::background::Finished;
use crate::framework::{Basis, Command, Interface};
use crate::{
    acc, am, aoc, apm, applets, auddmg, bsd, display, ectx, friends, fsp, gpu_session, graphics,
    hid, lm, nifm, nvdrv, opus, pctl, pl, ports, prepo, ro, set, sm, sound, streamplay, time,
    video,
};

const INTRO: &str = "\
# The services

A game asks the console's services for almost everything, by messages with a command's number.
nx2emu answers them itself, in `crates/nx2-services`. This page is written from the tables that also answer the
games and name the calls in the log, and a test fails when it is not current. To write it again:

```sh
NX2_WRITE_DOCS=1 cargo test -p nx2-services page
```

The numbers, names and layouts come from documented Switch/Switch 2 IPC interfaces; inferred entries are marked
as guesses. Nothing on this page was compared with a console.

| The answer | What it means |
|---|---|
| works | It does what the command is for, as far as this console has it: one player, no network, no add-ons, and UTC as its time zone. |
| fixed | It is a constant, or success with nothing done. |
| guess | What the command means is a guess too. |
| none | Only its name is known. It is logged once and answered with error 2010-0221, and with `strict` the machine has to stop there. |

A request with fewer bytes than the command's parameters is answered with error 2010-0202. Both of these errors
are from public descriptions of the message format.
";

fn rows<T: Interface>(page: &mut String, table: &[Command<T>]) {
    page.push_str("| Command | Name | In | Out | Answer |\n|---:|---|---:|---:|---|\n");
    for c in table.iter().filter(|c| c.handler.is_some()) {
        let basis = match c.handler {
            Some((Basis::Real, _)) => "works",
            Some((Basis::Fixed, _)) => "fixed",
            _ => "guess",
        };
        let _ =
            writeln!(page, "| {} | {} | {} | {} | {basis} |", c.number, c.name, c.input, c.output);
    }
}

fn section<T: Interface>(page: &mut String) {
    let _ = write!(page, "\n## {}\n\n", T::NAME);
    let table = if T::CMIF.is_empty() { T::TIPC } else { T::CMIF };
    if T::CMIF.is_empty() && !T::TIPC.is_empty() {
        page.push_str("In the shorter form of messages (TIPC).\n\n");
    }
    if table.iter().any(|c| c.handler.is_some()) {
        rows(page, table);
    } else {
        page.push_str("Nothing is answered yet.\n");
    }
    let none: Vec<_> = table.iter().filter(|c| c.handler.is_none()).collect();
    if !none.is_empty() {
        page.push_str("\nNone: ");
        for (i, c) in none.iter().enumerate() {
            let comma = if i == 0 { "" } else { ", " };
            let _ = write!(page, "{comma}{} {}", c.number, c.name);
        }
        page.push_str(".\n");
    }
    if !T::TIPC.is_empty() && !T::CMIF.is_empty() {
        page.push_str("\nThe same commands work in the shorter form of messages (TIPC).\n");
    }
}

fn write() -> String {
    let mut page = INTRO.to_owned();
    let p = &mut page;
    section::<sm::ServiceManager>(p);
    section::<set::Settings>(p);
    section::<apm::Performance>(p);
    section::<apm::PerformanceSession>(p);
    section::<lm::LogManager>(p);
    section::<lm::Logger>(p);
    section::<time::TimeService>(p);
    section::<time::SystemClock>(p);
    section::<time::SteadyClock>(p);
    section::<time::TimeZones>(p);
    section::<am::AppletService>(p);
    section::<am::ApplicationProxy>(p);
    section::<am::CommonState>(p);
    section::<am::LockAccessor>(p);
    section::<am::SelfController>(p);
    section::<am::DebugStorageChannel>(p);
    section::<am::WindowController>(p);
    section::<am::AudioController>(p);
    section::<am::DisplayController>(p);
    section::<am::WindingController>(p);
    section::<applets::AppletCreator>(p);
    section::<applets::AppletAccessor>(p);
    section::<applets::Storage>(p);
    section::<applets::StorageAccessor>(p);
    section::<am::ApplicationFunctions>(p);
    section::<am::GraphicsScale>(p);
    section::<am::DebugFunctions>(p);
    section::<ectx::ErrorContexts>(p);
    section::<ectx::ContextRegistrar>(p);
    section::<acc::Accounts>(p);
    section::<acc::UserProfile>(p);
    section::<acc::AccountManager>(p);
    section::<Finished<acc::LicenseKind>>(p);
    section::<aoc::AddOns>(p);
    section::<aoc::Purchases>(p);
    section::<nifm::Network>(p);
    section::<nifm::GeneralService>(p);
    section::<nifm::NetworkRequest>(p);
    section::<prepo::PlayReports>(p);
    section::<Finished<prepo::ReportTask>>(p);
    section::<friends::Friends>(p);
    section::<friends::FriendService>(p);
    section::<friends::Notifications>(p);
    section::<friends::ChatService>(p);
    section::<friends::ChatSession>(p);
    section::<friends::ChatScopedStub>(p);
    section::<streamplay::StreamPlay>(p);
    section::<streamplay::StreamPlayUser>(p);
    section::<pctl::ParentalControls>(p);
    section::<pctl::ParentalControl>(p);
    section::<fsp::FileService>(p);
    section::<fsp::DataStorage>(p);
    section::<fsp::FileSystem>(p);
    section::<fsp::MultiCommitManager>(p);
    section::<fsp::OpenFile>(p);
    section::<fsp::Directory>(p);
    section::<fsp::SaveList>(p);
    section::<fsp::TransferProhibiter>(p);
    section::<hid::Controllers>(p);
    section::<hid::AppletResource>(p);
    section::<hid::VibrationList>(p);
    section::<sound::AudioClient>(p);
    section::<sound::AudioInManager>(p);
    section::<sound::AudioIn>(p);
    section::<sound::AudioOutManager>(p);
    section::<sound::AudioOut>(p);
    section::<sound::RendererManager>(p);
    section::<sound::Renderer>(p);
    section::<sound::AudioDevice>(p);
    section::<auddmg::AudioDeviceManager>(p);
    section::<auddmg::VirtualDeviceManager>(p);
    section::<auddmg::SoundMixer>(p);
    section::<auddmg::SysmixSession>(p);
    section::<auddmg::SysmixStream>(p);
    section::<bsd::Sockets>(p);
    section::<pl::PlatformServiceManager>(p);
    section::<pl::Nx2FontService>(p);
    section::<ro::RoService>(p);
    section::<opus::OpusDecoders>(p);
    section::<opus::OpusDecoder>(p);
    section::<opus::HwacodClient>(p);
    section::<opus::HwacodManager>(p);
    section::<graphics::GraphicsServer>(p);
    section::<nvdrv::DriverSession>(p);
    section::<gpu_session::GpuSession>(p);
    section::<display::DisplaySession>(p);
    section::<graphics::SyncpointSession>(p);
    section::<graphics::GpuTimeSession>(p);
    section::<graphics::CameraSession>(p);
    section::<graphics::ChatGsvSession>(p);
    section::<video::VideoServer>(p);
    section::<video::VideoDecoder>(p);
    page.push_str("\n## Services that are only opened\n\n");
    page.push_str("A game can connect to these, and each of their commands is an error:\n");
    let names: Vec<_> = ports::NOT_WRITTEN.iter().map(|n| format!("`{n}`")).collect();
    let _ = writeln!(page, "{}.", names.join(", "));
    page.push_str(
        "\n`bsd:s` and `bsd:a` are refused with error 2021-0008. A game then asks for `bsd:u`.\n",
    );
    page
}

fn sorted<T: Interface>() {
    for table in [T::CMIF, T::TIPC] {
        assert!(table.is_sorted_by(|a, b| a.number < b.number), "{} is not in order", T::NAME);
    }
}

#[test]
fn page_is_current() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../docs/hw/services.md");
    let page = write();
    if std::env::var_os("NX2_WRITE_DOCS").is_some() {
        std::fs::write(path, &page).expect("the page can be written");
    }
    let there = std::fs::read_to_string(path).unwrap_or_default();
    assert!(there == page, "docs/hw/services.md is not current: NX2_WRITE_DOCS=1 writes it");
}

#[test]
fn every_table_is_in_order() {
    sorted::<sm::ServiceManager>();
    sorted::<set::Settings>();
    sorted::<apm::Performance>();
    sorted::<apm::PerformanceSession>();
    sorted::<lm::Logger>();
    sorted::<time::TimeService>();
    sorted::<time::SystemClock>();
    sorted::<time::SteadyClock>();
    sorted::<time::TimeZones>();
    sorted::<am::AppletService>();
    sorted::<am::ApplicationProxy>();
    sorted::<am::CommonState>();
    sorted::<am::LockAccessor>();
    sorted::<am::SelfController>();
    sorted::<am::WindowController>();
    sorted::<am::AudioController>();
    sorted::<am::DisplayController>();
    sorted::<am::WindingController>();
    sorted::<applets::AppletCreator>();
    sorted::<applets::AppletAccessor>();
    sorted::<applets::StorageAccessor>();
    sorted::<am::ApplicationFunctions>();
    sorted::<am::GraphicsScale>();
    sorted::<am::DebugFunctions>();
    sorted::<ectx::ErrorContexts>();
    sorted::<acc::Accounts>();
    sorted::<acc::UserProfile>();
    sorted::<acc::AccountManager>();
    sorted::<aoc::AddOns>();
    sorted::<aoc::Purchases>();
    sorted::<nifm::Network>();
    sorted::<nifm::GeneralService>();
    sorted::<nifm::NetworkRequest>();
    sorted::<prepo::PlayReports>();
    sorted::<friends::Friends>();
    sorted::<friends::FriendService>();
    sorted::<friends::Notifications>();
    sorted::<friends::ChatService>();
    sorted::<friends::ChatSession>();
    sorted::<streamplay::StreamPlay>();
    sorted::<streamplay::StreamPlayUser>();
    sorted::<fsp::FileService>();
    sorted::<fsp::DataStorage>();
    sorted::<fsp::FileSystem>();
    sorted::<fsp::MultiCommitManager>();
    sorted::<fsp::OpenFile>();
    sorted::<fsp::Directory>();
    sorted::<hid::Controllers>();
    sorted::<sound::AudioClient>();
    sorted::<sound::AudioInManager>();
    sorted::<sound::AudioIn>();
    sorted::<sound::AudioOutManager>();
    sorted::<sound::AudioOut>();
    sorted::<sound::Renderer>();
    sorted::<sound::AudioDevice>();
    sorted::<auddmg::AudioDeviceManager>();
    sorted::<auddmg::VirtualDeviceManager>();
    sorted::<auddmg::SoundMixer>();
    sorted::<auddmg::SysmixSession>();
    sorted::<auddmg::SysmixStream>();
    sorted::<bsd::Sockets>();
    sorted::<pl::PlatformServiceManager>();
    sorted::<pl::Nx2FontService>();
    sorted::<ro::RoService>();
    sorted::<opus::OpusDecoders>();
    sorted::<opus::OpusDecoder>();
    sorted::<opus::HwacodClient>();
    sorted::<opus::HwacodManager>();
    sorted::<graphics::GraphicsServer>();
    sorted::<nvdrv::DriverSession>();
    sorted::<gpu_session::GpuSession>();
    sorted::<display::DisplaySession>();
    sorted::<pctl::ParentalControl>();
    sorted::<graphics::SyncpointSession>();
    sorted::<graphics::GpuTimeSession>();
    sorted::<graphics::CameraSession>();
    sorted::<graphics::ChatGsvSession>();
    sorted::<video::VideoDecoder>();
}
