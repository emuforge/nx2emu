//! `nfp:user`: minimal NFC/amiibo user service (no NFC tags present).

use nx2_kernel::ipc::KernelCalls;

use crate::framework::{Answer, Call, Command, Events, Interface, Out, done, event, fixed, real};

/// `nfp:user`.
pub struct NfpUser;

impl NfpUser {
    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(UserInterface { initialized: false, events: Events::default() })
    }
}

impl Interface for NfpUser {
    const NAME: &'static str = "nfp:user";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "CreateUserInterface", 0, 0, Self::open),
    ];
}

/// `NFP:IUser`.
pub struct UserInterface {
    initialized: bool,
    events: Events<u32>,
}

impl UserInterface {
    fn initialize(&mut self, _: &mut Call<'_>) -> Answer {
        self.initialized = true;
        done()
    }
    fn finalize(&mut self, _: &mut Call<'_>) -> Answer {
        self.initialized = false;
        done()
    }
    fn list_devices(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
    fn state(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(u32::from(self.initialized)).reply()
    }
    fn device_state(&mut self, _: &mut Call<'_>) -> Answer {
        // 5 = Unavailable.
        Out::new().u32(5).reply()
    }
    fn attach_event(&mut self, call: &mut Call<'_>) -> Answer {
        let (ev, _) = self.events.get(call.request.command, call.kernel);
        event(ev)
    }
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

impl Interface for UserInterface {
    const NAME: &'static str = "NFP:IUser";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "Initialize", 0, 0, Self::initialize),
        real(1, "Finalize", 0, 0, Self::finalize),
        real(2, "ListDevices", 0, 4, Self::list_devices),
        fixed(3, "StartDetection", 0, 0, Self::nothing),
        fixed(4, "StopDetection", 0, 0, Self::nothing),
        real(17, "AttachActivateEvent", 8, 0, Self::attach_event),
        real(18, "AttachDeactivateEvent", 8, 0, Self::attach_event),
        real(19, "GetState", 0, 4, Self::state),
        fixed(20, "GetDeviceState", 8, 4, Self::device_state),
        real(23, "AttachAvailabilityChangeEvent", 0, 0, Self::attach_event),
        fixed(25, "StartDetectionWithFilter", 0, 0, Self::nothing),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.events.close(kernel);
    }
}
