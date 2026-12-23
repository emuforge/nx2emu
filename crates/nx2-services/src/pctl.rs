//! `pctl`, `pctl:a`, `pctl:r` and `pctl:s`: parental controls. They are never set up on this console, so all is allowed.

use nx2_kernel::ipc::KernelCalls;
use nx2_types::ResultCode;

use crate::framework::{
    Answer, Call, Command, Events, Interface, Out, done, event, fixed, named, real,
};

const NO_RIGHT: ResultCode = ResultCode::new(142, 131);
const NOT_SET_UP: ResultCode = ResultCode::new(142, 181);

/// One of the four services, which open the same interface with different rights.
pub struct ParentalControls {
    /// Whether it is `pctl`, the only one with the rights of an application.
    pub application: bool,
}

impl ParentalControls {
    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        let service = ParentalControl { application: self.application, events: Events::default() };
        call.session(service)
    }
}

impl Interface for ParentalControls {
    const NAME: &'static str = "pctl";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "CreateService", 8, 0, Self::open),
        real(1, "CreateServiceWithoutInitialize", 8, 0, Self::open),
    ];
}

/// `IParentalControlService`.
pub struct ParentalControl {
    application: bool,
    events: Events<u32>,
}

impl ParentalControl {
    fn right(&self) -> Result<(), ResultCode> {
        if self.application { Ok(()) } else { Err(NO_RIGHT) }
    }
    fn initialize(&mut self, _: &mut Call<'_>) -> Answer {
        self.right()?;
        done()
    }
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn no(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
    fn enabled(&mut self, _: &mut Call<'_>) -> Answer {
        self.right()?;
        Out::new().bool(false).reply()
    }
    fn zero(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
    /// The age, and whether posting and talking to others are restricted.
    fn settings(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bytes(1, &[0; 3]).reply()
    }
    fn not_enabled(&mut self, _: &mut Call<'_>) -> Answer {
        self.right()?;
        Err(NOT_SET_UP.into())
    }
    fn time_left(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().i32(i32::MAX).reply()
    }
    /// Never signalled, as nothing of what it stands for happens.
    fn event<const N: u32>(&mut self, call: &mut Call<'_>) -> Answer {
        event(self.events.get(N, call.kernel).0)
    }
}

impl Interface for ParentalControl {
    const NAME: &'static str = "IParentalControlService";
    const CMIF: &'static [Command<Self>] = &[
        real(1, "Initialize", 0, 0, Self::initialize),
        real(1001, "CheckFreeCommunicationPermission", 0, 0, Self::nothing),
        fixed(1002, "ConfirmLaunchApplicationPermission", 16, 0, Self::nothing),
        fixed(1003, "ConfirmResumeApplicationPermission", 16, 0, Self::nothing),
        named(1004, "ConfirmSnsPostPermission"),
        real(1005, "ConfirmSystemSettingsPermission", 0, 0, Self::nothing),
        real(1006, "IsRestrictionTemporaryUnlocked", 0, 1, Self::no),
        named(1007, "RevertRestrictionTemporaryUnlocked"),
        named(1008, "EnterRestrictedSystemSettings"),
        named(1009, "LeaveRestrictedSystemSettings"),
        real(1010, "IsRestrictedSystemSettingsEntered", 0, 1, Self::no),
        named(1011, "RevertRestrictedSystemSettingsEntered"),
        named(1012, "GetRestrictedFeatures"),
        real(1013, "ConfirmStereoVisionPermission", 0, 0, Self::nothing),
        named(1014, "ConfirmPlayableApplicationVideoOld"),
        named(1015, "ConfirmPlayableApplicationVideo"),
        named(1016, "ConfirmShowNewsPermission"),
        fixed(1017, "EndFreeCommunication", 0, 0, Self::nothing),
        real(1018, "IsFreeCommunicationAvailable", 0, 0, Self::nothing),
        fixed(1019, "ConfirmLaunchApplicationPermission", 16, 0, Self::nothing),
        named(1020, "ConfirmLaunchSharedApplicationPermission"),
        named(1021, "TryBeginFreeCommunicationForStreamPlay"),
        named(1022, "EndFreeCommunicationForStreamPlay"),
        real(1031, "IsRestrictionEnabled", 0, 1, Self::enabled),
        real(1032, "GetSafetyLevel", 0, 4, Self::zero),
        named(1033, "SetSafetyLevel"),
        named(1034, "GetSafetyLevelSettings"),
        real(1035, "GetCurrentSettings", 0, 3, Self::settings),
        named(1036, "SetCustomSafetyLevelSettings"),
        named(1037, "GetDefaultRatingOrganization"),
        named(1038, "SetDefaultRatingOrganization"),
        named(1039, "GetFreeCommunicationApplicationListCount"),
        named(1042, "AddToFreeCommunicationApplicationList"),
        named(1043, "DeleteSettings"),
        named(1044, "GetFreeCommunicationApplicationList"),
        named(1045, "UpdateFreeCommunicationApplicationList"),
        named(1046, "DisableFeaturesForReset"),
        named(1047, "NotifyApplicationDownloadStarted"),
        named(1048, "NotifyNetworkProfileCreated"),
        named(1049, "ResetFreeCommunicationApplicationList"),
        named(1050, "AddToFreeCommunicationApplicationList"),
        named(1051, "NotifyApplicationDownloadStarted"),
        real(1061, "ConfirmStereoVisionRestrictionConfigurable", 0, 0, Self::not_enabled),
        real(1062, "GetStereoVisionRestriction", 0, 1, Self::no),
        named(1063, "SetStereoVisionRestriction"),
        named(1064, "ResetConfirmedStereoVisionPermission"),
        named(1065, "IsStereoVisionPermitted"),
        named(1201, "UnlockRestrictionTemporarily"),
        named(1202, "UnlockSystemSettingsRestriction"),
        named(1203, "SetPinCode"),
        named(1204, "GenerateInquiryCode"),
        named(1205, "CheckMasterKey"),
        real(1206, "GetPinCodeLength", 0, 4, Self::zero),
        named(1207, "GetPinCodeChangedEvent"),
        named(1208, "GetPinCode"),
        real(1403, "IsPairingActive", 0, 1, Self::no),
        named(1406, "GetSettingsLastUpdated"),
        named(1411, "GetPairingAccountInfo"),
        named(1421, "GetAccountNickname"),
        named(1424, "GetAccountState"),
        named(1425, "RequestPostEvents"),
        named(1426, "GetPostEventInterval"),
        named(1427, "SetPostEventInterval"),
        real(1432, "GetSynchronizationEvent", 0, 0, Self::event::<1432>),
        fixed(1451, "StartPlayTimer", 0, 0, Self::nothing),
        fixed(1452, "StopPlayTimer", 0, 0, Self::nothing),
        real(1453, "IsPlayTimerEnabled", 0, 1, Self::no),
        real(1454, "GetPlayTimerRemainingTime", 0, 4, Self::time_left),
        real(1455, "IsRestrictedByPlayTimer", 0, 1, Self::no),
        named(1456, "GetPlayTimerSettingsOld"),
        real(1457, "GetPlayTimerEventToRequestSuspension", 0, 0, Self::event::<1457>),
        named(1458, "IsPlayTimerAlarmDisabled"),
        named(1459, "GetPlayTimerRemainingTimeDisplayInfo"),
        named(1460, "Unknown1460"),
        named(1471, "NotifyWrongPinCodeInputManyTimes"),
        named(1472, "CancelNetworkRequest"),
        real(1473, "GetUnlinkedEvent", 0, 0, Self::event::<1473>),
        named(1474, "ClearUnlinkedEvent"),
        named(1475, "GetExtendedPlayTimerEvent"),
        named(1601, "DisableAllFeatures"),
        named(1602, "PostEnableAllFeatures"),
        named(1603, "IsAllFeaturesDisabled"),
        named(1901, "DeleteFromFreeCommunicationApplicationListForDebug"),
        named(1902, "ClearFreeCommunicationApplicationListForDebug"),
        named(1903, "GetExemptApplicationListCountForDebug"),
        named(1904, "GetExemptApplicationListForDebug"),
        named(1905, "UpdateExemptApplicationListForDebug"),
        named(1906, "AddToExemptApplicationListForDebug"),
        named(1907, "DeleteFromExemptApplicationListForDebug"),
        named(1908, "ClearExemptApplicationListForDebug"),
        named(1941, "DeletePairing"),
        named(1951, "SetPlayTimerSettingsForDebug"),
        named(1952, "GetPlayTimerSpentTimeForTest"),
        named(1953, "SetPlayTimerAlarmDisabledForDebug"),
        named(1954, "IsBedtimeAlarmEnabled"),
        named(1955, "GetBedtimeAlarmTime"),
        named(1956, "GetBedtimeAlarmTimeHour"),
        named(1957, "GetBedtimeAlarmTimeMinute"),
        named(2001, "RequestPairingAsync"),
        named(2002, "FinishRequestPairing"),
        named(2003, "AuthorizePairingAsync"),
        named(2004, "FinishAuthorizePairing"),
        named(2005, "RetrievePairingInfoAsync"),
        named(2006, "FinishRetrievePairingInfo"),
        named(2007, "UnlinkPairingAsync"),
        named(2008, "FinishUnlinkPairing"),
        named(2009, "GetAccountMiiImageAsync"),
        named(2010, "FinishGetAccountMiiImage"),
        named(2011, "GetAccountMiiImageContentTypeAsync"),
        named(2012, "FinishGetAccountMiiImageContentType"),
        named(2013, "SynchronizeParentalControlSettingsAsync"),
        named(2014, "FinishSynchronizeParentalControlSettings"),
        named(2015, "FinishSynchronizeParentalControlSettingsWithLastUpdated"),
        named(2016, "RequestUpdateExemptionListAsync"),
        named(2017, "AuthorizePairingAsync"),
        named(2019, "RequestUpdateDeviceUsersBackground"),
        named(2021, "RequestCopyPairingAsync"),
        named(2022, "FinishRequestCopyPairing"),
        named(2023, "IsFromPairingActiveDevice"),
        named(2024, "RollbackCopyPairing"),
        named(3001, "GetErrorContextChangedEvent"),
        named(145601, "GetPlayTimerSettings"),
        named(195101, "SetPlayTimerSettingsForDebug"),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.events.close(kernel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{FakeKernel, Probe};

    #[test]
    fn all_is_allowed() {
        let kernel = &mut FakeKernel::new();
        let mut service = Probe::new(ParentalControls { application: true });
        let _: Probe<ParentalControl> = service.opens(kernel, 0, &[0; 8]);
        let mut control: Probe<ParentalControl> = service.opens(kernel, 1, &[0; 8]);
        service.all_tried(kernel);
        for command in [1, 1001, 1005, 1013, 1017, 1018, 1451, 1452] {
            control.gives(kernel, command, &[], &[]);
        }
        for command in [1002, 1003, 1019] {
            control.gives(kernel, command, &[0; 16], &[]);
        }
        for command in [1006, 1010, 1031, 1032, 1035, 1062, 1206, 1403, 1453, 1455] {
            control.gives(kernel, command, &[], &[0; 4]);
        }
        control.gives(kernel, 1454, &[], &[0xff, 0xff, 0xff, 0x7f]);
        control.fails(kernel, 1061, &[], NOT_SET_UP);
        let events = [1432, 1457, 1473].map(|command| control.event(kernel, command, &[]));
        assert!(events.iter().all(|event| !kernel.is_signalled(*event)));
        assert_eq!(control.event(kernel, 1432, &[]), events[0]);
        assert_eq!(kernel.events(), 3);
        control.session.close(kernel);
        assert_eq!(kernel.events(), 0);
        control.all_tried(kernel);
    }

    #[test]
    fn the_other_services_have_no_rights_of_an_application() {
        let kernel = &mut FakeKernel::new();
        let mut service = Probe::new(ParentalControls { application: false });
        let mut control: Probe<ParentalControl> = service.opens(kernel, 1, &[0; 8]);
        for command in [1, 1031, 1061] {
            control.fails(kernel, command, &[], NO_RIGHT);
        }
    }
}
