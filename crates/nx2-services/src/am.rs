//! `appletOE`: what a game asks the console's applet manager. The game's place on the screen is in [`crate::applet`].

use std::sync::{Arc, Mutex, PoisonError};

use nx2_kernel::ipc::KernelCalls;
use nx2_types::ResultCode;

use crate::applet::{Applet, Happening, Message};
use crate::control::Control;
use crate::framework::{
    Answer, Call, Command, Events, Interface, Out, Params, done, event, fixed, guess, named, real,
    results,
};
use crate::fsp::Files;
use crate::graphics::{Graphics, GraphicsServer, handle};
use crate::saves::{Which, codes, lock};
use crate::{Profile, apm, language};

const NO_DATA: ResultCode = ResultCode::new(128, 2);
const NO_MESSAGE: ResultCode = ResultCode::new(128, 3);
const BAD_OFFSET: ResultCode = ResultCode::new(128, 503);
const FATAL_SECTIONS: ResultCode = ResultCode::new(128, 512);
const NO_LANGUAGE: ResultCode = ResultCode::new(15, 300);

/// What the interfaces of a game share.
#[derive(Clone)]
pub(crate) struct Shared {
    pub files: Files,
    pub graphics: Graphics,
    pub applet: Applet,
    pub control: Control,
    pub profile: Profile,
}

/// `appletOE`.
pub struct AppletService(pub(crate) Shared);

impl AppletService {
    fn open_proxy(&mut self, call: &mut Call<'_>) -> Answer {
        // The game's applet has the number of its process.
        let process = call.request.pid.ok_or(results::TOO_SHORT)?;
        call.session(ApplicationProxy(self.0.clone(), process))
    }
}

impl Interface for AppletService {
    const NAME: &'static str = "appletOE";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "OpenApplicationProxy", 8, 0, Self::open_proxy),
        real(10, "OpenApplicationProxy (Switch 2)", 8, 0, Self::open_proxy),
        named(2000, "Unknown2000"),
    ];
}

/// `IApplicationProxy`, which has a getter for each of the others.
pub struct ApplicationProxy(Shared, u64);

impl ApplicationProxy {
    fn common(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(CommonState { applet: self.0.applet.clone(), locks: Arc::default() })
    }
    fn own(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(SelfController(self.0.applet.clone(), self.0.graphics.clone()))
    }
    fn window(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(WindowController(self.1))
    }
    fn audio(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(AudioController(self.0.applet.clone()))
    }
    fn display(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(DisplayController)
    }
    fn winding(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(WindingController)
    }
    fn creator(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(AppletCreator)
    }
    fn functions(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(ApplicationFunctions(self.0.clone()))
    }
    fn scale(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(GraphicsScale)
    }
    fn debug(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(DebugFunctions)
    }
    fn unknown<const N: u32>(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(UnknownInterface::<N>)
    }
}

impl Interface for ApplicationProxy {
    const NAME: &'static str = "IApplicationProxy";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetCommonStateGetter", 0, 0, Self::common),
        real(1, "GetSelfController", 0, 0, Self::own),
        real(2, "GetWindowController", 0, 0, Self::window),
        real(3, "GetAudioController", 0, 0, Self::audio),
        real(4, "GetDisplayController", 0, 0, Self::display),
        real(10, "GetProcessWindingController", 0, 0, Self::winding),
        real(11, "GetLibraryAppletCreator", 0, 0, Self::creator),
        real(20, "GetApplicationFunctions", 0, 0, Self::functions),
        guess(40, "Nx2Getter40", 0, 0, Self::unknown::<40>),
        guess(50, "Nx2Getter50", 0, 0, Self::unknown::<50>),
        guess(60, "GetGraphicsScaleController (Switch 2)", 0, 0, Self::scale),
        guess(70, "Nx2Getter70", 0, 0, Self::unknown::<70>),
        guess(80, "Nx2Getter80", 0, 0, Self::unknown::<80>),
        guess(90, "Nx2Getter90", 0, 0, Self::unknown::<90>),
        real(1000, "GetDebugFunctions", 0, 0, Self::debug),
    ];
}

/// What the getter `N` of `IApplicationProxy` gives. None of its commands is known.
pub struct UnknownInterface<const N: u32>;

impl<const N: u32> Interface for UnknownInterface<N> {
    const NAME: &'static str = match N {
        40 => "IApplicationProxy:40",
        50 => "IApplicationProxy:50",
        70 => "IApplicationProxy:70",
        80 => "IApplicationProxy:80",
        _ => "IApplicationProxy:90",
    };
}

/// `ICommonStateGetter`.
pub struct CommonState {
    applet: Applet,
    /// The locks for reading and writing the HOME button, by their numbers.
    locks: Arc<Mutex<Vec<(u32, bool)>>>,
}

impl CommonState {
    fn event(&self, what: Happening, call: &mut Call<'_>) -> Answer {
        event(self.applet.event(what, call.kernel).0)
    }
    fn message_event(&mut self, call: &mut Call<'_>) -> Answer {
        self.event(Happening::Message, call)
    }
    fn receive(&mut self, call: &mut Call<'_>) -> Answer {
        let message = self.applet.take_message(call.kernel).ok_or(NO_MESSAGE)?;
        Out::new().u32(message as u32).reply()
    }
    fn operation_mode(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(self.applet.state().docked).reply()
    }
    fn performance_mode(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.applet.state().docked.into()).reply()
    }
    fn focus(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u8(self.applet.state().focus as u8).reply()
    }
    fn no(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
    fn zero(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
    fn one(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(1).reply()
    }
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn hold_sleep(&mut self, call: &mut Call<'_>) -> Answer {
        let (lock, _) = self.applet.event(Happening::SleepLock, call.kernel);
        call.kernel.signal(lock);
        done()
    }
    fn let_sleep(&mut self, call: &mut Call<'_>) -> Answer {
        let (lock, _) = self.applet.event(Happening::SleepLock, call.kernel);
        call.kernel.clear(lock);
        done()
    }
    fn sleep_event(&mut self, call: &mut Call<'_>) -> Answer {
        self.event(Happening::SleepLock, call)
    }
    fn lock(&mut self, call: &mut Call<'_>) -> Answer {
        let number = if call.request.command == 30 { 0 } else { call.params().u32()? };
        let writer = call.request.command == 32;
        call.session(LockAccessor {
            locks: self.locks.clone(),
            key: (number, writer),
            held: false,
            events: Events::default(),
        })
    }
    fn is_vr(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(self.applet.state().vr).reply()
    }
    fn set_vr(&mut self, call: &mut Call<'_>) -> Answer {
        self.applet.state().vr = call.params().bool()?;
        done()
    }
    fn begin_vr(&mut self, _: &mut Call<'_>) -> Answer {
        self.applet.state().vr = true;
        done()
    }
    fn end_vr(&mut self, _: &mut Call<'_>) -> Answer {
        self.applet.state().vr = false;
        done()
    }
    fn resolution(&mut self, _: &mut Call<'_>) -> Answer {
        let (width, height) = self.applet.state().resolution();
        Out::new().i32(width).i32(height).reply()
    }
    fn resolution_event(&mut self, call: &mut Call<'_>) -> Answer {
        self.event(Happening::Resolution, call)
    }
    fn hdcp_event(&mut self, call: &mut Call<'_>) -> Answer {
        self.event(Happening::Hdcp, call)
    }
    fn boost(&mut self, call: &mut Call<'_>) -> Answer {
        apm::boost(&self.applet, call.params().u32()?)?;
        done()
    }
    fn history(&mut self, call: &mut Call<'_>) -> Answer {
        // The list is of the kinds of applet, and 1 is an application.
        let count = call.write_items(0, &[1_u32.to_le_bytes()])?;
        Out::new().u32(count as u32).reply()
    }
    fn logo(&mut self, call: &mut Call<'_>) -> Answer {
        self.applet.push(Message::StartupLogoDisappeared, call.kernel);
        done()
    }
    fn goggles(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().i32(0).i32(0).i32(1280).i32(720).reply()
    }
    fn panel_size(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().f32(137.25).f32(77.2).reply()
    }
    fn panel_pixels(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().i32(1280).i32(720).reply()
    }
}

impl Interface for CommonState {
    const NAME: &'static str = "ICommonStateGetter";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetEventHandle", 0, 0, Self::message_event),
        real(1, "ReceiveMessage", 0, 4, Self::receive),
        named(2, "GetThisAppletKind"),
        named(3, "AllowToEnterSleep"),
        named(4, "DisallowToEnterSleep"),
        real(5, "GetOperationMode", 0, 1, Self::operation_mode),
        real(6, "GetPerformanceMode", 0, 4, Self::performance_mode),
        named(7, "GetCradleStatus"),
        fixed(8, "GetBootMode", 0, 1, Self::no),
        real(9, "GetCurrentFocusState", 0, 1, Self::focus),
        real(10, "RequestToAcquireSleepLock", 0, 0, Self::hold_sleep),
        real(11, "ReleaseSleepLock", 0, 0, Self::let_sleep),
        real(12, "ReleaseSleepLockTransiently", 0, 0, Self::let_sleep),
        real(13, "GetAcquiredSleepLockEvent", 0, 0, Self::sleep_event),
        named(14, "GetWakeupCount"),
        named(15, "Unknown15"),
        named(20, "PushToGeneralChannel"),
        real(30, "GetHomeButtonReaderLockAccessor", 0, 0, Self::lock),
        real(31, "GetReaderLockAccessorEx", 4, 0, Self::lock),
        real(32, "GetWriterLockAccessorEx", 4, 0, Self::lock),
        named(40, "GetCradleFwVersion"),
        real(50, "IsVrModeEnabled", 0, 1, Self::is_vr),
        real(51, "SetVrModeEnabled", 1, 0, Self::set_vr),
        fixed(52, "SetLcdBacklighOffEnabled", 1, 0, Self::nothing),
        real(53, "BeginVrModeEx", 0, 0, Self::begin_vr),
        real(54, "EndVrModeEx", 0, 0, Self::end_vr),
        fixed(55, "IsInControllerFirmwareUpdateSection", 0, 1, Self::no),
        named(59, "SetVrPositionForDebug"),
        real(60, "GetDefaultDisplayResolution", 0, 8, Self::resolution),
        real(61, "GetDefaultDisplayResolutionChangeEvent", 0, 0, Self::resolution_event),
        fixed(62, "GetHdcpAuthenticationState", 0, 4, Self::one),
        fixed(63, "GetHdcpAuthenticationStateChangeEvent", 0, 0, Self::hdcp_event),
        named(64, "SetTvPowerStateMatchingMode"),
        named(65, "GetApplicationIdByContentActionName"),
        real(66, "SetCpuBoostMode", 4, 0, Self::boost),
        named(67, "CancelCpuBoostMode"),
        fixed(68, "GetBuiltInDisplayType", 0, 4, Self::zero),
        fixed(80, "PerformSystemButtonPressingIfInFocus", 4, 0, Self::nothing),
        named(90, "SetPerformanceConfigurationChangedNotification"),
        named(91, "GetCurrentPerformanceConfiguration"),
        fixed(100, "SetHandlingHomeButtonShortPressedEnabled", 1, 0, Self::nothing),
        named(110, "OpenMyGpuErrorHandler"),
        real(120, "GetAppletLaunchedHistory", 0, 4, Self::history),
        real(130, "EnableStartupLogoDisappearedMessage", 0, 0, Self::logo),
        fixed(200, "GetOperationModeSystemInfo", 0, 4, Self::zero),
        fixed(300, "GetSettingsPlatformRegion", 0, 4, Self::one),
        named(310, "Unknown310"),
        named(320, "Unknown320"),
        named(400, "ActivateMigrationService"),
        named(401, "DeactivateMigrationService"),
        named(500, "DisableSleepTillShutdown"),
        named(501, "SuppressDisablingSleepTemporarily"),
        named(502, "IsSleepEnabled"),
        named(503, "IsDisablingSleepSuppressed"),
        named(600, "SetHidInputMagnificationForApplication"),
        guess(610, "Unknown610", 8, 0, Self::nothing),
        guess(611, "Unknown611", 1, 0, Self::nothing),
        named(650, "Unknown650"),
        named(651, "Unknown651"),
        fixed(900, "SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled", 0, 0, Self::nothing),
        named(910, "GetLaunchRequiredTick"),
        real(1000, "BeginVrMode3d", 0, 0, Self::begin_vr),
        real(1001, "EndVrMode3d", 0, 0, Self::end_vr),
        real(1002, "IsVrModeEnabled3d", 0, 1, Self::is_vr),
        fixed(1003, "GetVrLaboGoggleViewport", 0, 16, Self::goggles),
        fixed(1004, "GetPanelPhysicalSizeForSpecificTitle", 0, 8, Self::panel_size),
        fixed(1005, "GetPanelResolutionForSpecificTitle", 0, 8, Self::panel_pixels),
        named(2000, "Unknown2000"),
        named(2010, "Unknown2010"),
    ];
}

/// `ILockAccessor`.
pub struct LockAccessor {
    locks: Arc<Mutex<Vec<(u32, bool)>>>,
    key: (u32, bool),
    held: bool,
    events: Events<()>,
}

impl LockAccessor {
    /// The event, which is signalled while the lock is free.
    fn free(&mut self, kernel: &mut dyn KernelCalls) -> nx2_kernel::ipc::EventId {
        let (event, new) = self.events.get((), kernel);
        if new && !self.held {
            kernel.signal(event);
        }
        event
    }
    fn try_lock(&mut self, call: &mut Call<'_>) -> Answer {
        let wants_event = call.params().bool()?;
        let mut locks = self.locks.lock().unwrap_or_else(PoisonError::into_inner);
        if !self.held && !locks.contains(&self.key) {
            locks.push(self.key);
            self.held = true;
        }
        drop(locks);
        let mut reply = Out::new().bool(self.held).reply()?;
        if wants_event {
            reply.copies = vec![nx2_kernel::ipc::Give::Event(self.free(call.kernel))];
        }
        Ok(reply)
    }
    fn release(&mut self) {
        if std::mem::take(&mut self.held) {
            let mut locks = self.locks.lock().unwrap_or_else(PoisonError::into_inner);
            locks.retain(|k| *k != self.key);
        }
    }
    fn unlock(&mut self, call: &mut Call<'_>) -> Answer {
        self.release();
        let event = self.free(call.kernel);
        call.kernel.signal(event);
        done()
    }
    fn event(&mut self, call: &mut Call<'_>) -> Answer {
        event(self.free(call.kernel))
    }
    fn is_locked(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(self.held).reply()
    }
}

impl Interface for LockAccessor {
    const NAME: &'static str = "ILockAccessor";
    const CMIF: &'static [Command<Self>] = &[
        real(1, "TryLock", 1, 1, Self::try_lock),
        real(2, "Unlock", 0, 0, Self::unlock),
        real(3, "GetEvent", 0, 0, Self::event),
        real(4, "IsLocked", 0, 1, Self::is_locked),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.release();
        self.events.close(kernel);
    }
}

/// `ISelfController`.
pub struct SelfController(Applet, Graphics);

impl SelfController {
    fn graphics(&mut self, call: &mut Call<'_>) -> Answer {
        handle(GraphicsServer::new(self.1.clone()), call)
    }
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn exit(&mut self, call: &mut Call<'_>) -> Answer {
        self.0.state().exited = true;
        call.kernel.exit_process();
        call.journal.say("the game ends itself");
        done()
    }
    fn lock_exit(&mut self, _: &mut Call<'_>) -> Answer {
        self.0.state().exit_locked = true;
        done()
    }
    fn unlock_exit(&mut self, _: &mut Call<'_>) -> Answer {
        self.0.state().exit_locked = false;
        done()
    }
    fn enter_fatal(&mut self, _: &mut Call<'_>) -> Answer {
        let mut state = self.0.state();
        state.fatal_sections = state.fatal_sections.saturating_add(1);
        done()
    }
    fn leave_fatal(&mut self, _: &mut Call<'_>) -> Answer {
        let mut state = self.0.state();
        state.fatal_sections = state.fatal_sections.checked_sub(1).ok_or(FATAL_SECTIONS)?;
        done()
    }
    fn launchable(&mut self, call: &mut Call<'_>) -> Answer {
        let (ready, _) = self.0.event(Happening::LibraryAppletLaunchable, call.kernel);
        call.kernel.signal(ready);
        event(ready)
    }
    fn tell_operation(&mut self, call: &mut Call<'_>) -> Answer {
        self.0.state().tell_operation = call.params().bool()?;
        done()
    }
    fn tell_performance(&mut self, call: &mut Call<'_>) -> Answer {
        self.0.state().tell_performance = call.params().bool()?;
        done()
    }
    fn handle_focus(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (tell, _background, suspend) = (params.bool()?, params.bool()?, params.bool()?);
        self.0.state().handle_focus(tell, suspend);
        self.0.settle(call.kernel);
        done()
    }
    fn tell_resume(&mut self, call: &mut Call<'_>) -> Answer {
        self.0.state().tell_resume = call.params().bool()?;
        done()
    }
    fn suspend_out_of_focus(&mut self, call: &mut Call<'_>) -> Answer {
        self.0.state().suspend_out_of_focus(call.params().bool()?);
        self.0.settle(call.kernel);
        done()
    }
    fn set_idle(&mut self, call: &mut Call<'_>) -> Answer {
        self.0.state().idle_extension = call.params().u32()?;
        done()
    }
    fn idle(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.0.state().idle_extension).reply()
    }
    fn no(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
    fn disable_sleep(&mut self, call: &mut Call<'_>) -> Answer {
        self.0.state().auto_sleep_disabled = call.params().bool()?;
        done()
    }
    fn sleep_disabled(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(self.0.state().auto_sleep_disabled).reply()
    }
    fn suspended_ticks(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(0).reply()
    }
    fn suspended_event(&mut self, call: &mut Call<'_>) -> Answer {
        event(self.0.event(Happening::SuspendedTicks, call.kernel).0)
    }
    fn unknown_230(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u16(0).reply()
    }
}

impl Interface for SelfController {
    const NAME: &'static str = "ISelfController";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "Exit", 0, 0, Self::exit),
        real(1, "LockExit", 0, 0, Self::lock_exit),
        real(2, "UnlockExit", 0, 0, Self::unlock_exit),
        real(3, "EnterFatalSection", 0, 0, Self::enter_fatal),
        real(4, "LeaveFatalSection", 0, 0, Self::leave_fatal),
        real(9, "GetLibraryAppletLaunchableEvent", 0, 0, Self::launchable),
        fixed(10, "SetScreenShotPermission", 4, 0, Self::nothing),
        real(11, "SetOperationModeChangedNotification", 1, 0, Self::tell_operation),
        real(12, "SetPerformanceModeChangedNotification", 1, 0, Self::tell_performance),
        real(13, "SetFocusHandlingMode", 3, 0, Self::handle_focus),
        real(14, "SetRestartMessageEnabled", 1, 0, Self::tell_resume),
        fixed(15, "SetScreenShotAppletIdentityInfo", 0x10, 0, Self::nothing),
        real(16, "SetOutOfFocusSuspendingEnabled", 1, 0, Self::suspend_out_of_focus),
        named(17, "SetControllerFirmwareUpdateSection"),
        named(18, "SetRequiresCaptureButtonShortPressedMessage"),
        fixed(19, "SetAlbumImageOrientation", 4, 0, Self::nothing),
        named(20, "SetDesirableKeyboardLayout"),
        named(21, "GetScreenShotProgramId"),
        named(22, "Unknown22"),
        named(23, "Unknown23"),
        named(24, "Unknown24"),
        named(40, "CreateManagedDisplayLayer"),
        named(41, "IsSystemBufferSharingEnabled"),
        named(42, "GetSystemSharedLayerHandle"),
        named(43, "GetSystemSharedBufferHandle"),
        named(44, "CreateManagedDisplaySeparableLayer"),
        named(45, "SetManagedDisplayLayerSeparationMode"),
        named(46, "SetRecordingLayerCompositionEnabled"),
        fixed(50, "SetHandlesRequestToDisplay", 1, 0, Self::nothing),
        fixed(51, "ApproveToDisplay", 0, 0, Self::nothing),
        fixed(60, "OverrideAutoSleepTimeAndDimmingTime", 16, 0, Self::nothing),
        fixed(61, "SetMediaPlaybackState", 1, 0, Self::nothing),
        real(62, "SetIdleTimeDetectionExtension", 4, 0, Self::set_idle),
        real(63, "GetIdleTimeDetectionExtension", 0, 4, Self::idle),
        named(64, "SetInputDetectionSourceSet"),
        fixed(65, "ReportUserIsActive", 0, 0, Self::nothing),
        named(66, "GetCurrentIlluminance"),
        fixed(67, "IsIlluminanceAvailable", 0, 1, Self::no),
        real(68, "SetAutoSleepDisabled", 1, 0, Self::disable_sleep),
        real(69, "IsAutoSleepDisabled", 0, 1, Self::sleep_disabled),
        named(70, "ReportMultimediaError"),
        named(71, "GetCurrentIlluminanceEx"),
        fixed(72, "SetInputDetectionPolicy", 4, 0, Self::nothing),
        named(73, "Unknown73"),
        named(80, "SetWirelessPriorityMode"),
        fixed(90, "GetAccumulatedSuspendedTickValue", 0, 8, Self::suspended_ticks),
        fixed(91, "GetAccumulatedSuspendedTickChangedEvent", 0, 0, Self::suspended_event),
        fixed(100, "SetAlbumImageTakenNotificationEnabled", 1, 0, Self::nothing),
        named(110, "SetApplicationAlbumUserData"),
        fixed(120, "SaveCurrentScreenshot", 4, 0, Self::nothing),
        fixed(130, "SetRecordVolumeMuted", 1, 0, Self::nothing),
        named(200, "Unknown200"),
        named(210, "Unknown210"),
        named(211, "Unknown211"),
        named(220, "Unknown220"),
        named(221, "Unknown221"),
        guess(230, "Unknown230", 4, 2, Self::unknown_230),
        guess(240, "Unknown240", 4, 0, Self::nothing),
        named(1000, "GetDebugStorageChannel"),
        guess(2000, "GetGraphicsSystemSession (Switch 2)", 0, 0, Self::graphics),
        named(2100, "Unknown2100"),
        named(2200, "Unknown2200"),
        named(2300, "Unknown2300"),
        named(2400, "Unknown2400"),
        named(2401, "Unknown2401"),
        named(2402, "Unknown2402"),
    ];
}

/// `IWindowController`.
pub struct WindowController(u64);

impl WindowController {
    fn resource_user(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(self.0).reply()
    }
    fn caller(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(0).reply()
    }
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

impl Interface for WindowController {
    const NAME: &'static str = "IWindowController";
    const CMIF: &'static [Command<Self>] = &[
        named(0, "CreateWindow"),
        real(1, "GetAppletResourceUserId", 0, 8, Self::resource_user),
        real(2, "GetAppletResourceUserIdOfCallerApplet", 0, 8, Self::caller),
        fixed(10, "AcquireForegroundRights", 0, 0, Self::nothing),
        fixed(11, "ReleaseForegroundRights", 0, 0, Self::nothing),
        fixed(12, "RejectToChangeIntoBackground", 0, 0, Self::nothing),
        fixed(20, "SetAppletWindowVisibility", 1, 0, Self::nothing),
        fixed(21, "SetAppletGpuTimeSlice", 8, 0, Self::nothing),
    ];
}

/// `IAudioController`. It keeps the volumes, and nothing plays them yet.
pub struct AudioController(Applet);

impl AudioController {
    fn set(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        self.0.state().volumes = [volume(params.f32()?), volume(params.f32()?)];
        done()
    }
    fn main(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().f32(self.0.state().volumes[0]).reply()
    }
    fn library(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().f32(self.0.state().volumes[1]).reply()
    }
    /// Lichii does not fade either.
    fn change(&mut self, call: &mut Call<'_>) -> Answer {
        self.0.state().volumes[0] = volume(call.params().f32()?);
        done()
    }
    fn transparent(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

/// A volume from 0 to 1. What is not a number is 0.
fn volume(value: f32) -> f32 {
    if value.is_nan() { 0.0 } else { value.clamp(0.0, 1.0) }
}

impl Interface for AudioController {
    const NAME: &'static str = "IAudioController";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "SetExpectedMasterVolume", 8, 0, Self::set),
        real(1, "GetMainAppletExpectedMasterVolume", 0, 4, Self::main),
        real(2, "GetLibraryAppletExpectedMasterVolume", 0, 4, Self::library),
        real(3, "ChangeMainAppletMasterVolume", 16, 0, Self::change),
        fixed(4, "SetTransparentVolumeRate", 4, 0, Self::transparent),
        named(5, "Unknown5"),
    ];
}

/// `IDisplayController`: pictures of what was on the screen. It needs the graphics server.
pub struct DisplayController;

impl Interface for DisplayController {
    const NAME: &'static str = "IDisplayController";
    const CMIF: &'static [Command<Self>] = &[
        named(0, "GetLastForegroundCaptureImage"),
        named(1, "UpdateLastForegroundCaptureImage"),
        named(2, "GetLastApplicationCaptureImage"),
        named(3, "GetCallerAppletCaptureImage"),
        named(4, "UpdateCallerAppletCaptureImage"),
        named(5, "GetLastForegroundCaptureImageEx"),
        named(6, "GetLastApplicationCaptureImageEx"),
        named(7, "GetCallerAppletCaptureImageEx"),
        named(8, "TakeScreenShotOfOwnLayer"),
        named(9, "CopyBetweenCaptureBuffers"),
        named(10, "AcquireLastApplicationCaptureBuffer"),
        named(11, "ReleaseLastApplicationCaptureBuffer"),
        named(12, "AcquireLastForegroundCaptureBuffer"),
        named(13, "ReleaseLastForegroundCaptureBuffer"),
        named(14, "AcquireCallerAppletCaptureBuffer"),
        named(15, "ReleaseCallerAppletCaptureBuffer"),
        named(16, "AcquireLastApplicationCaptureBufferEx"),
        named(17, "AcquireLastForegroundCaptureBufferEx"),
        named(18, "AcquireCallerAppletCaptureBufferEx"),
        named(19, "Unknown19"),
        named(20, "ClearCaptureBuffer"),
        named(21, "ClearAppletTransitionBuffer"),
        named(22, "AcquireLastApplicationCaptureSharedBuffer"),
        named(23, "ReleaseLastApplicationCaptureSharedBuffer"),
        named(24, "AcquireLastForegroundCaptureSharedBuffer"),
        named(25, "ReleaseLastForegroundCaptureSharedBuffer"),
        named(26, "AcquireCallerAppletCaptureSharedBuffer"),
        named(27, "ReleaseCallerAppletCaptureSharedBuffer"),
        named(28, "TakeScreenShotOfOwnLayerEx"),
    ];
}

/// `IProcessWindingController`, for applets that start one another.
pub struct WindingController;

impl Interface for WindingController {
    const NAME: &'static str = "IProcessWindingController";
    const CMIF: &'static [Command<Self>] = &[
        named(0, "GetLaunchReason"),
        named(11, "OpenCallingLibraryApplet"),
        named(21, "PushContext"),
        named(22, "PopContext"),
        named(23, "CancelWindingReservation"),
        named(30, "WindAndDoReserved"),
        named(40, "ReserveToStartAndWaitAndUnwindThis"),
        named(41, "ReserveToStartAndWait"),
    ];
}

/// `IDebugFunctions`.
pub struct DebugFunctions;

impl Interface for DebugFunctions {
    const NAME: &'static str = "IDebugFunctions";
    const CMIF: &'static [Command<Self>] = &[
        named(0, "NotifyMessageToHomeMenuForDebug"),
        named(1, "OpenMainApplication"),
        named(10, "PerformSystemButtonPressing"),
        named(20, "InvalidateTransitionLayer"),
        named(30, "RequestLaunchApplicationWithUserAndArgumentForDebug"),
        named(31, "RequestLaunchApplicationByApplicationLaunchInfoForDebug"),
        named(40, "GetAppletResourceUsageInfo"),
        named(50, "AddSystemProgramIdAndAppletIdForDebug"),
        named(51, "AddOperationConfirmedLibraryAppletIdForDebug"),
        named(100, "SetCpuBoostModeForApplet"),
        named(101, "CancelCpuBoostModeForApplet"),
        named(110, "PushToAppletBoundChannelForDebug"),
        named(111, "TryPopFromAppletBoundChannelForDebug"),
        named(120, "AlarmSettingNotificationEnableAppEventReserve"),
        named(121, "AlarmSettingNotificationDisableAppEventReserve"),
        named(122, "AlarmSettingNotificationPushAppEventNotify"),
        named(130, "FriendInvitationSetApplicationParameter"),
        named(131, "FriendInvitationClearApplicationParameter"),
        named(132, "FriendInvitationPushApplicationParameter"),
        named(140, "RestrictPowerOperationForSecureLaunchModeForDebug"),
        named(200, "CreateFloatingLibraryAppletAccepterForDebug"),
        named(300, "TerminateAllRunningApplicationsForDebug"),
        named(900, "GetGrcProcessLaunchedSystemEvent"),
    ];
}

/// `IGraphicsScaleController`. Lichii found it in Switch 2 games; its name and those of its commands are guesses.
pub struct GraphicsScale;

impl GraphicsScale {
    fn current(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(10).u32(0).u32(0).reply()
    }
    fn notify(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

impl Interface for GraphicsScale {
    const NAME: &'static str = "IGraphicsScaleController (guessed)";
    const CMIF: &'static [Command<Self>] = &[
        guess(10, "GetCurrentGraphicsScale (guessed)", 0, 12, Self::current),
        guess(1050, "SetGraphicsScaleChangedNotificationEnabled (guessed)", 1, 0, Self::notify),
    ];
}

/// `ILibraryAppletCreator`. It only makes storages; no applet is written yet.
pub struct AppletCreator;

impl AppletCreator {
    fn storage(&mut self, call: &mut Call<'_>) -> Answer {
        /// More than a game passes to an applet, so that a wrong size does not take the host's memory.
        const MOST: i64 = 64 << 20;
        let size = call.params().i64()?;
        if !(1..=MOST).contains(&size) {
            return Err(results::UNKNOWN.into());
        }
        call.session(Storage::new(vec![0; size as usize]))
    }
}

impl Interface for AppletCreator {
    const NAME: &'static str = "ILibraryAppletCreator";
    const CMIF: &'static [Command<Self>] = &[
        named(0, "CreateLibraryApplet"),
        named(1, "TerminateAllLibraryApplets"),
        named(2, "AreAnyLibraryAppletsLeft"),
        named(3, "CreateLibraryAppletEx"),
        real(10, "CreateStorage", 8, 0, Self::storage),
        named(11, "CreateTransferMemoryStorage"),
        named(12, "CreateHandleStorage"),
    ];
}

/// `IStorage`: bytes that are passed between a game and an applet.
pub struct Storage(Arc<Mutex<Vec<u8>>>);

impl Storage {
    fn new(data: Vec<u8>) -> Self {
        Self(Arc::new(Mutex::new(data)))
    }
    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(StorageAccessor(self.0.clone()))
    }
}

impl Interface for Storage {
    const NAME: &'static str = "IStorage";
    const CMIF: &'static [Command<Self>] =
        &[real(0, "Open", 0, 0, Self::open), named(1, "OpenTransferStorage")];
}

/// `IStorageAccessor`.
pub struct StorageAccessor(Arc<Mutex<Vec<u8>>>);

fn range(offset: i64, size: usize, all: usize) -> Result<std::ops::Range<usize>, ResultCode> {
    let start = usize::try_from(offset).map_err(|_| BAD_OFFSET)?;
    let end = start.checked_add(size).filter(|end| *end <= all).ok_or(BAD_OFFSET)?;
    Ok(start..end)
}

impl StorageAccessor {
    fn size(&mut self, _: &mut Call<'_>) -> Answer {
        let size = self.0.lock().unwrap_or_else(PoisonError::into_inner).len();
        Out::new().u64(size as u64).reply()
    }
    fn write(&mut self, call: &mut Call<'_>) -> Answer {
        let data = call.read(0)?;
        let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let range = range(call.params().i64()?, data.len(), all.len())?;
        all[range].copy_from_slice(&data);
        done()
    }
    fn read(&mut self, call: &mut Call<'_>) -> Answer {
        let all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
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

/// `IApplicationFunctions`.
pub struct ApplicationFunctions(Shared);

/// What `PopLaunchParameter` 2 gives: a mark, a 1 for "chosen", the user, and nothing up to its size.
pub(crate) fn launch_user(user: [u8; 16]) -> Vec<u8> {
    let mut data = Out::new().u32(0xc794_97ca).u32(1).bytes(8, &user).into_bytes();
    data.resize(0x88, 0);
    data
}

fn player(user: [u8; 16]) -> Result<Which, ResultCode> {
    if user == [0; 16] { Err(codes::BAD_ARGUMENT) } else { Ok(Which::Account(user)) }
}

/// The bytes for data and for changes that a game asks for.
fn sizes(params: &mut Params<'_>) -> Result<(u64, u64), ResultCode> {
    let mut size = || u64::try_from(params.i64()?).map_err(|_| codes::BAD_SIZE);
    Ok((size()?, size()?))
}

impl ApplicationFunctions {
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn no(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
    fn zero(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
    fn ensure_save(&mut self, call: &mut Call<'_>) -> Answer {
        let user = call.params().bytes(8)?;
        self.0.files.open(player(user)?, true, call)?;
        Out::new().u64(0).reply()
    }
    fn save_of(params: &mut Params<'_>) -> Result<Which, ResultCode> {
        let [kind] = params.bytes(1)?;
        let user = params.bytes(8)?;
        match kind {
            1 => player(user),
            3 => Ok(Which::Device),
            _ => Err(codes::BAD_ARGUMENT),
        }
    }
    fn extend_save(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let which = Self::save_of(&mut params)?;
        self.0.files.resize(which, sizes(&mut params)?, call)?;
        Out::new().u64(0).reply()
    }
    /// The sizes of a save, or those that it will be made with.
    fn save_size(&mut self, call: &mut Call<'_>) -> Answer {
        let which = Self::save_of(&mut call.params())?;
        let (data, changes) = match self.0.files.open(which, false, call) {
            Ok(volume) => lock(&volume).sizes,
            Err(codes::TARGET_NOT_FOUND) => self.0.files.sizes(which),
            Err(error) => return Err(error.into()),
        };
        Out::new().u64(data).u64(changes).reply()
    }
    /// Cache storage is made on the SD card (1) in Lichii's answer, and needs no more bytes (0).
    fn create_cache(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let index = u16::from_le_bytes(params.bytes(2)?);
        if index > self.0.control.cache_storage().0 {
            return Err(codes::BAD_ARGUMENT.into());
        }
        self.0.files.resize(Which::Cache(index), sizes(&mut params)?, call)?;
        Out::new().u32(1).u64(0).reply()
    }
    fn save_most(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(0xffff_ffff).u64(0xffff_ffff).reply()
    }
    fn launch_parameter(&mut self, call: &mut Call<'_>) -> Answer {
        let data = match call.params().u32()? {
            2 => self.0.applet.state().launch_user.take(),
            _ => None,
        };
        call.session(Storage::new(data.ok_or(NO_DATA)?))
    }
    fn language(&mut self, _: &mut Call<'_>) -> Answer {
        let language = language::for_game(self.0.profile.language(), self.0.control.languages());
        Out::new().bytes(8, &language::code(language.ok_or(NO_LANGUAGE)?)).reply()
    }
    fn terminate_result(&mut self, call: &mut Call<'_>) -> Answer {
        let code = ResultCode(call.params().u32()?);
        call.journal.say(format!("the game will end with {code:?}"));
        done()
    }
    fn version(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bytes(1, &self.0.control.version()).reply()
    }
    fn cache_most(&mut self, _: &mut Call<'_>) -> Answer {
        let (index, size) = self.0.control.cache_storage();
        Out::new().u32(index.into()).u64(size).reply()
    }
    fn running(&mut self, _: &mut Call<'_>) -> Answer {
        self.0.applet.state().running = true;
        Out::new().bool(true).reply()
    }
    /// A number for this console and this maker of games. The console mixes one of its own in, which Lichii leaves out too.
    fn device(&mut self, _: &mut Call<'_>) -> Answer {
        let mut state = self.0.control.device_seed();
        let mut id = [0; 16];
        for part in id.as_chunks_mut::<8>().0 {
            // SplitMix64, by Sebastiano Vigna, which is in the public domain.
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mixed = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            *part = (mixed ^ (mixed >> 31)).to_le_bytes();
        }
        id[6] = 0x50 | id[6] & 0xf;
        id[8] = 0x80 | id[8] & 0x3f;
        Out::new().bytes(8, &id).reply()
    }
    fn previous_program(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().i32(-1).reply()
    }
    fn event(&self, what: Happening, call: &mut Call<'_>) -> Answer {
        event(self.0.applet.event(what, call.kernel).0)
    }
    fn gpu_error(&mut self, call: &mut Call<'_>) -> Answer {
        self.event(Happening::GpuError, call)
    }
    fn invitation(&mut self, call: &mut Call<'_>) -> Answer {
        self.event(Happening::FriendInvitation, call)
    }
    fn no_invitation(&mut self, _: &mut Call<'_>) -> Answer {
        Err(NO_DATA.into())
    }
    fn notification(&mut self, call: &mut Call<'_>) -> Answer {
        self.event(Happening::Notification, call)
    }
    fn health(&mut self, call: &mut Call<'_>) -> Answer {
        self.event(Happening::HealthWarning, call)
    }
    fn mode_refresh(&mut self, call: &mut Call<'_>) -> Answer {
        self.event(Happening::ModeRefresh, call)
    }
    fn unknown_320(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u16(0).reply()
    }
}

impl Interface for ApplicationFunctions {
    const NAME: &'static str = "IApplicationFunctions";
    const CMIF: &'static [Command<Self>] = &[
        named(0, "Unknown0"),
        real(1, "PopLaunchParameter", 4, 0, Self::launch_parameter),
        named(10, "CreateApplicationAndPushAndRequestToStart"),
        named(11, "CreateApplicationAndPushAndRequestToStartForQuest"),
        named(12, "CreateApplicationAndRequestToStart"),
        named(13, "CreateApplicationAndRequestToStartForQuest"),
        named(14, "CreateApplicationWithAttributeAndPushAndRequestToStartForQuest"),
        named(15, "CreateApplicationWithAttributeAndRequestToStartForQuest"),
        real(20, "EnsureSaveData", 16, 8, Self::ensure_save),
        real(21, "GetDesiredLanguage", 0, 8, Self::language),
        real(22, "SetTerminateResult", 4, 0, Self::terminate_result),
        real(23, "GetDisplayVersion", 0, 16, Self::version),
        named(24, "GetLaunchStorageInfoForDebug"),
        real(25, "ExtendSaveData", 40, 8, Self::extend_save),
        real(26, "GetSaveDataSize", 24, 16, Self::save_size),
        real(27, "CreateCacheStorage", 24, 16, Self::create_cache),
        fixed(28, "GetSaveDataSizeMax", 0, 16, Self::save_most),
        real(29, "GetCacheStorageMax", 0, 16, Self::cache_most),
        fixed(30, "BeginBlockingHomeButtonShortAndLongPressed", 8, 0, Self::nothing),
        fixed(31, "EndBlockingHomeButtonShortAndLongPressed", 0, 0, Self::nothing),
        fixed(32, "BeginBlockingHomeButton", 8, 0, Self::nothing),
        fixed(33, "EndBlockingHomeButton", 0, 0, Self::nothing),
        named(34, "SelectApplicationLicense"),
        named(35, "GetDeviceSaveDataSizeMax"),
        named(36, "GetLimitedApplicationLicense"),
        named(37, "GetLimitedApplicationLicenseUpgradableEvent"),
        real(40, "NotifyRunning", 0, 1, Self::running),
        fixed(50, "GetPseudoDeviceId", 0, 16, Self::device),
        fixed(60, "SetMediaPlaybackStateForApplication", 1, 0, Self::nothing),
        real(65, "IsGamePlayRecordingSupported", 0, 1, Self::no),
        fixed(66, "InitializeGamePlayRecording", 8, 0, Self::nothing),
        fixed(67, "SetGamePlayRecordingState", 4, 0, Self::nothing),
        named(68, "RequestFlushGamePlayingMovieForDebug"),
        named(70, "RequestToShutdown"),
        named(71, "RequestToReboot"),
        named(72, "RequestToSleep"),
        named(80, "ExitAndRequestToShowThanksMessage"),
        fixed(90, "EnableApplicationCrashReport", 1, 0, Self::nothing),
        fixed(100, "InitializeApplicationCopyrightFrameBuffer", 16, 0, Self::nothing),
        fixed(101, "SetApplicationCopyrightImage", 20, 0, Self::nothing),
        fixed(102, "SetApplicationCopyrightVisibility", 1, 0, Self::nothing),
        fixed(110, "QueryApplicationPlayStatistics", 0, 4, Self::zero),
        fixed(111, "QueryApplicationPlayStatisticsByUid", 16, 4, Self::zero),
        named(112, "Unknown112"),
        named(113, "Unknown113"),
        named(120, "ExecuteProgram"),
        fixed(121, "ClearUserChannel", 0, 0, Self::nothing),
        named(122, "UnpopToUserChannel"),
        real(123, "GetPreviousProgramIndex", 0, 4, Self::previous_program),
        named(124, "EnableApplicationAllThreadDumpOnCrash"),
        real(130, "GetGpuErrorDetectedSystemEvent", 0, 0, Self::gpu_error),
        named(131, "SetDelayTimeToAbortOnGpuError"),
        real(140, "GetFriendInvitationStorageChannelEvent", 0, 0, Self::invitation),
        real(141, "TryPopFromFriendInvitationStorageChannel", 0, 0, Self::no_invitation),
        real(150, "GetNotificationStorageChannelEvent", 0, 0, Self::notification),
        named(151, "TryPopFromNotificationStorageChannel"),
        real(160, "GetHealthWarningDisappearedSystemEvent", 0, 0, Self::health),
        named(170, "SetHdcpAuthenticationActivated"),
        named(180, "GetLaunchRequiredVersion"),
        named(181, "UpgradeLaunchRequiredVersion"),
        named(190, "SendServerMaintenanceOverlayNotification"),
        named(200, "GetLastApplicationExitReason"),
        guess(210, "GetOperationModeRefreshEvent (guessed)", 0, 0, Self::mode_refresh),
        named(220, "Unknown220"),
        named(230, "Unknown230"),
        named(300, "CreateMovieWriter"),
        named(310, "Unknown310"),
        guess(320, "Unknown320", 0, 2, Self::unknown_320),
        guess(321, "Unknown321", 0, 1, Self::no),
        guess(330, "Unknown330", 0, 1, Self::no),
        named(500, "StartContinuousRecordingFlushForDebug"),
        named(1000, "CreateMovieMaker"),
        fixed(1001, "PrepareForJit", 0, 0, Self::nothing),
        named(2000, "Unknown2000"),
    ];
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::{In, Out as Write};
    use nx2_kernel::ipc::Give;
    use nx2_types::VAddr;

    use super::*;
    use crate::testing::{AT, FakeKernel, PID, Probe, buffer, memory};

    fn shared() -> Shared {
        let console = crate::test_console();
        console.shared
    }

    #[test]
    fn the_proxy_opens_all_others() {
        let kernel = &mut FakeKernel::new();
        let mut service = Probe::new(AppletService(shared()));
        let _: Probe<ApplicationProxy> = service.opens(kernel, 0, &[0; 8]);
        let mut proxy: Probe<ApplicationProxy> = service.opens(kernel, 10, &[0; 8]);
        service.all_tried(kernel);
        let _: Probe<CommonState> = proxy.opens(kernel, 0, &[]);
        let _: Probe<SelfController> = proxy.opens(kernel, 1, &[]);
        let _: Probe<AudioController> = proxy.opens(kernel, 3, &[]);
        let _: Probe<DisplayController> = proxy.opens(kernel, 4, &[]);
        let _: Probe<WindingController> = proxy.opens(kernel, 10, &[]);
        let _: Probe<AppletCreator> = proxy.opens(kernel, 11, &[]);
        let _: Probe<ApplicationFunctions> = proxy.opens(kernel, 20, &[]);
        let mut unknown: Probe<UnknownInterface<40>> = proxy.opens(kernel, 40, &[]);
        unknown.fails(kernel, 0, &[], results::UNKNOWN_COMMAND);
        let _: Probe<UnknownInterface<50>> = proxy.opens(kernel, 50, &[]);
        let _: Probe<UnknownInterface<70>> = proxy.opens(kernel, 70, &[]);
        let _: Probe<UnknownInterface<80>> = proxy.opens(kernel, 80, &[]);
        let _: Probe<UnknownInterface<90>> = proxy.opens(kernel, 90, &[]);
        let _: Probe<DebugFunctions> = proxy.opens(kernel, 1000, &[]);

        let mut scale: Probe<GraphicsScale> = proxy.opens(kernel, 60, &[]);
        scale.gives(kernel, 10, &[], &[10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        scale.gives(kernel, 1050, &[1], &[]);
        scale.all_tried(kernel);

        let mut window: Probe<WindowController> = proxy.opens(kernel, 2, &[]);
        window.gives(kernel, 1, &[], &PID.to_le_bytes());
        window.gives(kernel, 2, &[], &[0; 8]);
        for command in [10, 11, 12] {
            window.gives(kernel, command, &[], &[]);
        }
        window.gives(kernel, 20, &[1], &[]);
        window.gives(kernel, 21, &[0; 8], &[]);
        window.all_tried(kernel);
        proxy.all_tried(kernel);
    }

    #[test]
    fn common_state() {
        let kernel = &mut FakeKernel::new();
        let applet = shared().applet;
        let mut state = Probe::new(CommonState { applet: applet.clone(), locks: Arc::default() });
        let messages = state.event(kernel, 0, &[]);
        assert!(kernel.is_signalled(messages));
        state.gives(kernel, 1, &[], &[15, 0, 0, 0]);
        assert!(!kernel.is_signalled(messages));
        state.fails(kernel, 1, &[], NO_MESSAGE);
        state.gives(kernel, 5, &[], &[1, 0, 0, 0]);
        state.gives(kernel, 6, &[], &[1, 0, 0, 0]);
        state.gives(kernel, 9, &[], &[1, 0, 0, 0]);
        state.gives(kernel, 60, &[], &[0x80, 7, 0, 0, 0x38, 4, 0, 0]);
        let resolution = state.event(kernel, 61, &[]);

        applet.set_docked(false);
        assert!(kernel.is_signalled(messages) && kernel.is_signalled(resolution));
        state.gives(kernel, 1, &[], &[30, 0, 0, 0]);
        assert!(kernel.is_signalled(messages));
        state.gives(kernel, 1, &[], &[31, 0, 0, 0]);
        assert!(!kernel.is_signalled(messages));
        state.gives(kernel, 5, &[], &[0; 4]);
        state.gives(kernel, 6, &[], &[0; 4]);
        state.gives(kernel, 60, &[], &[0, 5, 0, 0, 0xd0, 2, 0, 0]);

        applet.ask_to_exit();
        applet.ask_to_exit();
        state.gives(kernel, 1, &[], &[4, 0, 0, 0]);
        state.gives(kernel, 130, &[], &[]);
        state.gives(kernel, 1, &[], &[95, 0, 0, 0]);
        state.fails(kernel, 1, &[], NO_MESSAGE);

        let sleep = state.event(kernel, 13, &[]);
        state.gives(kernel, 10, &[], &[]);
        assert!(kernel.is_signalled(sleep));
        state.gives(kernel, 11, &[], &[]);
        assert!(!kernel.is_signalled(sleep));
        state.gives(kernel, 12, &[], &[]);

        state.gives(kernel, 51, &[1], &[]);
        state.gives(kernel, 50, &[], &[1, 0, 0, 0]);
        state.gives(kernel, 54, &[], &[]);
        state.gives(kernel, 50, &[], &[0; 4]);
        state.gives(kernel, 53, &[], &[]);
        state.gives(kernel, 1002, &[], &[1, 0, 0, 0]);
        state.gives(kernel, 1001, &[], &[]);
        state.gives(kernel, 1002, &[], &[0; 4]);
        state.gives(kernel, 1000, &[], &[]);
        state.gives(kernel, 1002, &[], &[1, 0, 0, 0]);
        state.gives(kernel, 52, &[1], &[]);

        state.gives(kernel, 66, &[1, 0, 0, 0], &[]);
        assert_eq!(applet.state().performance, [0x0002_0003, 0x9222_0009]);
        state.fails(kernel, 66, &[3, 0, 0, 0], results::UNKNOWN);

        state.gives(kernel, 8, &[], &[0; 4]);
        state.gives(kernel, 55, &[], &[0; 4]);
        state.gives(kernel, 62, &[], &[1, 0, 0, 0]);
        state.event(kernel, 63, &[]);
        state.gives(kernel, 68, &[], &[0; 4]);
        state.gives(kernel, 80, &[0; 4], &[]);
        state.gives(kernel, 100, &[1], &[]);
        state.gives_with(kernel, 120, &[], &[buffer(0, 16, Write, false)], &[1, 0, 0, 0]);
        assert_eq!(memory(kernel, 0, 4), [1, 0, 0, 0]);
        state.gives(kernel, 200, &[], &[0; 4]);
        state.gives(kernel, 300, &[], &[1, 0, 0, 0]);
        state.gives(kernel, 610, &[0; 8], &[]);
        state.gives(kernel, 611, &[0], &[]);
        state.gives(kernel, 900, &[], &[]);
        state.gives(kernel, 1003, &[], b"\0\0\0\0\0\0\0\0\0\x05\0\0\xd0\x02\0\0");
        state.gives(kernel, 1004, &[], b"\0\x40\x09\x43\x66\x66\x9a\x42");
        state.gives(kernel, 1005, &[], b"\0\x05\0\0\xd0\x02\0\0");

        let _: Probe<LockAccessor> = state.opens(kernel, 30, &[]);
        let _: Probe<LockAccessor> = state.opens(kernel, 31, &[0; 4]);
        let mut a: Probe<LockAccessor> = state.opens(kernel, 32, &[0; 4]);
        let mut b: Probe<LockAccessor> = state.opens(kernel, 32, &[0; 4]);
        let reply = a.call(kernel, 1, &[1]);
        assert_eq!(reply.data, [1, 0, 0, 0]);
        let [Give::Event(event)] = reply.copies[..] else { panic!("no event") };
        assert!(!kernel.is_signalled(event));
        b.gives(kernel, 1, &[0], &[0; 4]);
        a.gives(kernel, 4, &[], &[1, 0, 0, 0]);
        a.gives(kernel, 2, &[], &[]);
        assert_eq!(a.event(kernel, 3, &[]), event);
        assert!(kernel.is_signalled(event));
        b.gives(kernel, 1, &[0], &[1, 0, 0, 0]);
        b.session.close(kernel);
        a.gives(kernel, 1, &[0], &[1, 0, 0, 0]);
        a.all_tried(kernel);
        state.all_tried(kernel);
    }

    #[test]
    fn self_controller() {
        let kernel = &mut FakeKernel::new();
        let applet = shared().applet;
        let messages = applet.event(Happening::Message, kernel).0;
        let mut own = Probe::new(SelfController(applet.clone(), shared().graphics));
        assert!(kernel.is_signalled(messages));
        // Not told of its focus, there is no message.
        own.gives(kernel, 13, &[0, 0, 0], &[]);
        assert!(!kernel.is_signalled(messages));
        applet.set_in_front(false);
        assert_eq!(applet.state().focus, crate::applet::Focus::Background);
        own.gives(kernel, 13, &[1, 0, 1], &[]);
        assert!(kernel.is_signalled(messages));
        assert_eq!(applet.state().focus, crate::applet::Focus::In);
        assert_eq!(applet.take_message(kernel), Some(Message::FocusChanged));
        own.gives(kernel, 14, &[1], &[]);
        applet.set_in_front(true);
        assert_eq!(applet.take_message(kernel), Some(Message::Resume));
        own.gives(kernel, 13, &[1, 0, 0], &[]);
        own.gives(kernel, 16, &[1], &[]);
        applet.set_in_front(false);
        assert_eq!(applet.take_message(kernel), None);
        own.gives(kernel, 11, &[0], &[]);
        own.gives(kernel, 12, &[0], &[]);
        applet.set_docked(false);
        assert_eq!(applet.take_message(kernel), None);

        own.gives(kernel, 1, &[], &[]);
        assert!(applet.exit_locked());
        own.gives(kernel, 2, &[], &[]);
        assert!(!applet.exit_locked() && !applet.exited() && !kernel.ended);
        own.gives(kernel, 0, &[], &[]);
        assert!(applet.exited() && kernel.ended);
        own.gives(kernel, 3, &[], &[]);
        own.gives(kernel, 4, &[], &[]);
        own.fails(kernel, 4, &[], FATAL_SECTIONS);
        let ready = own.event(kernel, 9, &[]);
        assert!(kernel.is_signalled(ready));
        for (command, size) in [
            (10, 4),
            (15, 16),
            (19, 4),
            (50, 1),
            (51, 0),
            (60, 16),
            (61, 1),
            (65, 0),
            (72, 4),
            (100, 1),
            (120, 4),
            (130, 1),
            (240, 4),
        ] {
            own.gives(kernel, command, &[0; 16][..size], &[]);
        }
        own.gives(kernel, 62, &[7, 0, 0, 0], &[]);
        own.gives(kernel, 63, &[], &[7, 0, 0, 0]);
        own.gives(kernel, 67, &[], &[0; 4]);
        own.gives(kernel, 68, &[1], &[]);
        own.gives(kernel, 69, &[], &[1, 0, 0, 0]);
        own.gives(kernel, 90, &[], &[0; 8]);
        own.event(kernel, 91, &[]);
        own.gives(kernel, 230, &[0; 4], &[0; 4]);
        let _: Probe<GraphicsServer> = own.hands(kernel, 2000, &[]);
        own.all_tried(kernel);
    }

    #[test]
    fn volumes_stay_in_range() {
        let kernel = &mut FakeKernel::new();
        let mut audio = Probe::new(AudioController(shared().applet));
        audio.gives(kernel, 1, &[], &0.25_f32.to_le_bytes());
        audio.gives(kernel, 2, &[], &1.0_f32.to_le_bytes());
        let wild = Out::new().f32(7.0).f32(f32::NAN).into_bytes();
        audio.gives(kernel, 0, &wild, &[]);
        audio.gives(kernel, 1, &[], &1.0_f32.to_le_bytes());
        audio.gives(kernel, 2, &[], &[0; 4]);
        audio.gives(kernel, 3, &Out::new().f32(0.5).i64(1).into_bytes(), &[]);
        audio.gives(kernel, 1, &[], &0.5_f32.to_le_bytes());
        audio.gives(kernel, 4, &[0; 4], &[]);
        audio.all_tried(kernel);
    }

    #[test]
    fn storages_keep_their_bounds() {
        let kernel = &mut FakeKernel::new();
        let mut creator = Probe::new(AppletCreator);
        for size in [0_i64, -1, i64::MAX] {
            creator.fails(kernel, 10, &size.to_le_bytes(), results::UNKNOWN);
        }
        let mut storage: Probe<Storage> = creator.opens(kernel, 10, &8_i64.to_le_bytes());
        creator.all_tried(kernel);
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

    #[test]
    fn application_functions() {
        let kernel = &mut FakeKernel::new();
        let folder = crate::saves::tests::Scratch::new();
        let shared = crate::test_console_in(folder.0.clone()).shared;
        let mut app = Probe::new(ApplicationFunctions(shared.clone()));
        app.fails(kernel, 1, &[1, 0, 0, 0], NO_DATA);
        let mut storage: Probe<Storage> = app.opens(kernel, 1, &[2, 0, 0, 0]);
        app.fails(kernel, 1, &[2, 0, 0, 0], NO_DATA);
        let mut access: Probe<StorageAccessor> = storage.opens(kernel, 0, &[]);
        let to = [buffer(0, 0x88, Write, false)];
        access.gives_with(kernel, 11, &[0; 8], &to, &[]);
        let data = memory(kernel, 0, 0x88);
        assert_eq!(data[..8], [0xca, 0x97, 0x94, 0xc7, 1, 0, 0, 0]);
        assert_eq!(data[8..24], shared.profile.user);
        assert_eq!(data[24..], [0; 0x70]);

        app.gives(kernel, 21, &[], b"en-GB\0\0\0");
        app.gives(kernel, 22, &[0; 4], &[]);
        app.gives(kernel, 23, &[], b"2.0.1\0\0\0\0\0\0\0\0\0\0\0");
        app.gives(kernel, 29, &[], &[3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x10, 0, 0, 0, 0, 0]);
        app.gives(kernel, 40, &[], &[1, 0, 0, 0]);
        assert!(shared.applet.state().running);
        let id = app.call(kernel, 50, &[]).data;
        assert_eq!((id.len(), id[6] >> 4, id[8] >> 6), (16, 5, 2));
        app.gives(kernel, 50, &[], &id);
        for (command, size) in [
            (30, 8),
            (31, 0),
            (32, 8),
            (33, 0),
            (60, 1),
            (66, 8),
            (67, 4),
            (90, 1),
            (100, 16),
            (101, 20),
            (102, 1),
            (121, 0),
            (1001, 0),
        ] {
            app.gives(kernel, command, &[0; 20][..size], &[]);
        }
        for command in [65, 110, 320, 321, 330] {
            app.gives(kernel, command, &[], &[0; 4]);
        }
        app.gives(kernel, 111, &[0; 16], &[0; 4]);
        app.gives(kernel, 123, &[], &[0xff; 4]);
        for command in [130, 140, 150, 160] {
            let event = app.event(kernel, command, &[]);
            assert!(!kernel.is_signalled(event));
        }
        app.fails(kernel, 141, &[], NO_DATA);
        let refresh = app.event(kernel, 210, &[]);
        shared.applet.set_docked(true);
        assert!(!kernel.is_signalled(refresh));
        shared.applet.set_docked(false);
        assert!(kernel.is_signalled(refresh));
        let player = shared.profile.user;
        let all = |parts: &[&[u8]]| parts.concat();
        let which = all(&[&[1, 0, 0, 0, 0, 0, 0, 0], &player]);
        let sizes = |data: u64, changes: u64| all(&[&data.to_le_bytes(), &changes.to_le_bytes()]);
        app.gives(kernel, 26, &which, &sizes(0x10_0000, 0x8_0000));
        app.gives(kernel, 20, &player, &[0; 8]);
        app.fails(kernel, 20, &[0; 16], codes::BAD_ARGUMENT);
        app.gives(kernel, 25, &all(&[&which, &sizes(5, 6)]), &[0; 8]);
        app.gives(kernel, 26, &which, &sizes(5, 6));
        app.fails(kernel, 25, &all(&[&which, &sizes(u64::MAX, 0)]), codes::BAD_SIZE);
        app.fails(kernel, 26, &[0; 24], codes::BAD_ARGUMENT);
        app.gives(kernel, 27, &all(&[&[3, 0, 0, 0, 0, 0, 0, 0], &sizes(7, 8)]), &sizes(1, 0));
        app.fails(
            kernel,
            27,
            &all(&[&[4, 0, 0, 0, 0, 0, 0, 0], &sizes(7, 8)]),
            codes::BAD_ARGUMENT,
        );
        app.gives(kernel, 28, &[], &sizes(0xffff_ffff, 0xffff_ffff));
        let made = [Which::Account(player), Which::Cache(3)];
        assert_eq!(lock(&shared.files.saves).list(), made);
        app.all_tried(kernel);
    }

    #[test]
    fn without_control_data_there_are_defaults() {
        let kernel = &mut FakeKernel::new();
        let mut app =
            Probe::new(ApplicationFunctions(Shared { control: Control::default(), ..shared() }));
        app.gives(kernel, 21, &[], b"en-US\0\0\0");
        app.gives(kernel, 23, &[], b"1.0.0\0\0\0\0\0\0\0\0\0\0\0");
    }
}
