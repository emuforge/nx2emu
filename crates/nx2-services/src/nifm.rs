//! `nifm:u`: the network. The console is offline, as one without Wi-Fi or a cable.

use nx2_kernel::ipc::{Give, KernelCalls, Reply};
use nx2_types::ResultCode;

use crate::framework::{
    Answer, Call, Command, Events, Interface, Out, done, fixed, guess, named, real,
};

const PENDING: ResultCode = ResultCode::new(110, 111);
const DISABLED: ResultCode = ResultCode::new(110, 1111);

/// `nifm:u`.
pub struct Network;

impl Network {
    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(GeneralService)
    }
}

impl Interface for Network {
    const NAME: &'static str = "nifm:u";
    const CMIF: &'static [Command<Self>] = &[
        real(4, "CreateGeneralServiceOld", 0, 0, Self::open),
        real(5, "CreateGeneralService", 8, 0, Self::open),
    ];
}

/// `IGeneralService`.
pub struct GeneralService;

impl GeneralService {
    /// The number is in a buffer. the upstream reference answers with it as a value, which leaves the buffer as it was.
    fn client(&mut self, call: &mut Call<'_>) -> Answer {
        call.write(0, &1_u32.to_le_bytes())?;
        done()
    }
    fn request(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(NetworkRequest { state: Connection::None, events: Events::default() })
    }
    fn address(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bytes(1, &[0; 4]).reply()
    }
    fn addresses(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bytes(1, &[0; 0x16]).reply()
    }
    fn no(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
    /// Wi-Fi, no signal, and the first of the steps to a connection.
    fn status(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bytes(1, &[1, 0, 0]).reply()
    }
    fn zero(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn zeroed(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bytes(4, &[0; 128]).reply()
    }
}

impl Interface for GeneralService {
    const NAME: &'static str = "IGeneralService";
    const CMIF: &'static [Command<Self>] = &[
        fixed(1, "GetClientId", 0, 0, Self::client),
        named(2, "CreateScanRequest"),
        real(4, "CreateRequest", 4, 0, Self::request),
        named(5, "GetCurrentNetworkProfile"),
        named(6, "EnumerateNetworkInterfaces"),
        named(7, "EnumerateNetworkProfiles"),
        named(8, "GetNetworkProfile"),
        named(9, "SetNetworkProfile"),
        named(10, "RemoveNetworkProfile"),
        named(11, "GetScanDataOld"),
        fixed(12, "GetCurrentIpAddress", 0, 4, Self::address),
        named(13, "GetCurrentAccessPointOld"),
        named(14, "CreateTemporaryNetworkProfile"),
        fixed(15, "GetCurrentIpConfigInfo", 0, 0x16, Self::addresses),
        named(16, "SetWirelessCommunicationEnabled"),
        real(17, "IsWirelessCommunicationEnabled", 0, 1, Self::no),
        real(18, "GetInternetConnectionStatus", 0, 3, Self::status),
        named(19, "SetEthernetCommunicationEnabled"),
        real(20, "IsEthernetCommunicationEnabled", 0, 1, Self::no),
        real(21, "IsAnyInternetRequestAccepted", 0, 1, Self::no),
        real(22, "IsAnyForegroundRequestAccepted", 0, 1, Self::no),
        named(23, "PutToSleep"),
        named(24, "WakeUp"),
        fixed(25, "GetSsidListVersion", 0, 4, Self::zero),
        named(26, "SetExclusiveClient"),
        named(27, "GetDefaultIpSetting"),
        named(28, "SetDefaultIpSetting"),
        named(29, "SetWirelessCommunicationEnabledForTest"),
        named(30, "SetEthernetCommunicationEnabledForTest"),
        named(31, "GetTelemetorySystemEventReadableHandle"),
        named(32, "GetTelemetryInfo"),
        fixed(33, "ConfirmSystemAvailability", 0, 0, Self::nothing),
        fixed(34, "SetBackgroundRequestEnabled", 0, 0, Self::nothing),
        named(35, "GetScanData"),
        named(36, "GetCurrentAccessPoint"),
        named(37, "Shutdown"),
        named(38, "GetAllowedChannels"),
        named(39, "NotifyApplicationSuspended"),
        named(40, "SetAcceptableNetworkTypeFlag"),
        named(41, "GetAcceptableNetworkTypeFlag"),
        named(42, "NotifyConnectionStateChanged"),
        named(43, "SetWowlDelayedWakeTime"),
        named(44, "IsWiredConnectionAvailable"),
        named(45, "IsNetworkEmulationFeatureEnabled"),
        named(46, "SelectActiveNetworkEmulationProfileIdForDebug"),
        named(47, "GetScanData"),
        named(50, "IsRewriteFeatureEnabled"),
        named(51, "CreateRewriteRule"),
        named(52, "DestroyRewriteRule"),
        guess(101, "Unknown101 (guessed)", 0, 128, Self::zeroed),
    ];
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Connection {
    /// Not asked for, or refused.
    None = 1,
    OnHold = 2,
}

/// `IRequest`: a wish to be online. It is refused after it was asked for.
pub struct NetworkRequest {
    state: Connection,
    events: Events<u8>,
}

impl NetworkRequest {
    fn change(&mut self, state: Connection, call: &mut Call<'_>) {
        self.state = state;
        let (event, _) = self.events.get(0, call.kernel);
        call.kernel.signal(event);
    }
    fn state(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.state as u32).reply()
    }
    fn result(&mut self, call: &mut Call<'_>) -> Answer {
        if self.state == Connection::None {
            return Err(DISABLED.into());
        }
        self.change(Connection::None, call);
        Err(PENDING.into())
    }
    fn handles(&mut self, call: &mut Call<'_>) -> Answer {
        let events = [0, 1].map(|which| Give::Event(self.events.get(which, call.kernel).0));
        Ok(Reply { copies: events.into(), ..Reply::ok() })
    }
    fn submit(&mut self, call: &mut Call<'_>) -> Answer {
        if self.state == Connection::None {
            self.change(Connection::OnHold, call);
        }
        done()
    }
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    /// Which applet would explain the refusal: none.
    fn applet(&mut self, call: &mut Call<'_>) -> Answer {
        let size = call.output_size(0).min(0x1000);
        if size != 0 {
            call.write(0, &vec![0; size])?;
        }
        Out::new().u32(0).u32(0).u32(0).reply()
    }
}

impl Interface for NetworkRequest {
    const NAME: &'static str = "IRequest";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetRequestState", 0, 4, Self::state),
        real(1, "GetResult", 0, 0, Self::result),
        real(2, "GetSystemEventReadableHandles", 0, 0, Self::handles),
        fixed(3, "Cancel", 0, 0, Self::nothing),
        real(4, "Submit", 0, 0, Self::submit),
        named(5, "SetRequirement"),
        fixed(6, "SetRequirementPreset", 4, 0, Self::nothing),
        named(8, "SetPriority"),
        named(9, "SetNetworkProfileId"),
        named(10, "SetRejectable"),
        fixed(11, "SetConnectionConfirmationOption", 1, 0, Self::nothing),
        named(12, "SetPersistent"),
        named(13, "SetInstant"),
        named(14, "SetSustainable"),
        named(15, "SetRawPriority"),
        named(16, "SetGreedy"),
        named(17, "SetSharable"),
        named(18, "SetRequirementByRevision"),
        named(19, "GetRequirement"),
        named(20, "GetRevision"),
        fixed(21, "GetAppletInfo", 0, 12, Self::applet),
        named(22, "GetAdditionalInfo"),
        named(23, "SetKeptInSleep"),
        named(24, "RegisterSocketDescriptor"),
        named(25, "UnregisterSocketDescriptor"),
        named(26, "GetNetworkAccessStatus"),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.events.close(kernel);
    }
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::Out as Write;

    use super::*;
    use crate::testing::{FakeKernel, Probe, buffer, memory};

    #[test]
    fn answers() {
        let kernel = &mut FakeKernel::new();
        let mut nifm = Probe::new(Network);
        let _: Probe<GeneralService> = nifm.opens(kernel, 4, &[]);
        let mut general: Probe<GeneralService> = nifm.opens(kernel, 5, &[0; 8]);
        nifm.all_tried(kernel);
        general.gives_with(kernel, 1, &[], &[buffer(0, 4, Write, true)], &[]);
        assert_eq!(memory(kernel, 0, 4), [1, 0, 0, 0]);
        general.gives(kernel, 12, &[], &[0; 4]);
        general.gives(kernel, 15, &[], &[0; 0x18]);
        general.gives(kernel, 18, &[], &[1, 0, 0, 0]);
        for command in [17, 20, 21, 22, 25] {
            general.gives(kernel, command, &[], &[0; 4]);
        }
        general.gives(kernel, 33, &[], &[]);
        general.gives(kernel, 34, &[1], &[]);
        general.gives(kernel, 101, &[], &[0; 128]);

        let mut request: Probe<NetworkRequest> = general.opens(kernel, 4, &[2, 0, 0, 0]);
        general.all_tried(kernel);
        let reply = request.call(kernel, 2, &[]);
        let [Give::Event(changed), Give::Event(other)] = reply.copies[..] else {
            panic!("not two events")
        };
        request.gives(kernel, 0, &[], &[1, 0, 0, 0]);
        request.fails(kernel, 1, &[], DISABLED);
        assert!(!kernel.is_signalled(changed));
        request.gives(kernel, 4, &[], &[]);
        assert!(kernel.is_signalled(changed) && !kernel.is_signalled(other));
        kernel.clear(changed);
        request.gives(kernel, 0, &[], &[2, 0, 0, 0]);
        request.fails(kernel, 1, &[], PENDING);
        assert!(kernel.is_signalled(changed));
        request.gives(kernel, 0, &[], &[1, 0, 0, 0]);
        request.fails(kernel, 1, &[], DISABLED);
        request.gives(kernel, 3, &[], &[]);
        request.gives(kernel, 6, &[0; 4], &[]);
        request.gives(kernel, 11, &[2], &[]);
        request.gives(kernel, 21, &[], &[0; 12]);
        request.session.close(kernel);
        assert_eq!(kernel.events(), 0);
        request.all_tried(kernel);
    }
}
