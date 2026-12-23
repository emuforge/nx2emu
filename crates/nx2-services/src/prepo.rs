//! `prepo:u`: what games report about how they are played. A report is taken and thrown away: nothing is kept or sent.

use crate::background::Finished;
use crate::framework::{Answer, Call, Command, Interface, Out, done, fixed, guess, named, real};

/// `prepo:u`.
pub struct PlayReports;

impl PlayReports {
    fn take(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn status(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
    fn session_id(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(0).reply()
    }
    fn unknown_10500(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(Finished::<ReportTask>::default())
    }
}

impl Interface for PlayReports {
    const NAME: &'static str = "prepo:u";
    const CMIF: &'static [Command<Self>] = &[
        real(10100, "SaveReportOld", 8, 0, Self::take),
        real(10101, "SaveReportWithUserOld", 24, 0, Self::take),
        real(10102, "SaveReportOld2", 8, 0, Self::take),
        real(10103, "SaveReportWithUserOld2", 24, 0, Self::take),
        real(10104, "SaveReportOld3", 8, 0, Self::take),
        real(10105, "SaveReportWithUserOld3", 24, 0, Self::take),
        real(10106, "SaveReport", 8, 0, Self::take),
        real(10107, "SaveReportWithUser", 24, 0, Self::take),
        fixed(10200, "RequestImmediateTransmission", 0, 0, Self::take),
        fixed(10300, "GetTransmissionStatus", 0, 4, Self::status),
        fixed(10400, "GetSystemSessionId", 0, 8, Self::session_id),
        guess(10500, "Unknown10500", 0, 0, Self::unknown_10500),
        named(20100, "SaveSystemReport"),
        named(20101, "SaveSystemReportWithUser"),
        named(20102, "SaveSystemReport"),
        named(20103, "SaveSystemReportWithUser"),
        named(20200, "SetOperationMode"),
        named(30100, "ClearStorage"),
        named(30200, "ClearStatistics"),
        named(30300, "GetStorageUsage"),
        named(30400, "GetStatistics"),
        named(30401, "GetThroughputHistory"),
        named(30500, "GetLastUploadError"),
        named(30600, "GetApplicationUploadSummary"),
        named(40100, "IsUserAgreementCheckEnabled"),
        named(40101, "SetUserAgreementCheckEnabled"),
        named(50100, "ReadAllApplicationReportFiles"),
        named(90100, "ReadAllReportFiles"),
        named(90101, "Unknown90101"),
        named(90102, "Unknown90102"),
        named(90200, "GetStatistics"),
        named(90201, "GetThroughputHistory"),
        named(90300, "GetLastUploadError"),
    ];
}

/// What `prepo:u` 10500 gives.
pub struct ReportTask;

impl Interface for Finished<ReportTask> {
    const NAME: &'static str = "prepo:IAsyncContext";
    // Which of 2 and 3 says that it is done is not known. Both say 1, which is what both would.
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetSystemEvent", 0, 0, Self::event),
        real(1, "Cancel", 0, 0, Self::cancel),
        guess(2, "Done", 0, 4, Self::one),
        guess(3, "Done", 0, 4, Self::one),
    ];
    fn close(&mut self, kernel: &mut dyn nx2_kernel::ipc::KernelCalls) {
        self.end(kernel);
    }
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::KernelCalls;

    use super::*;
    use crate::testing::{FakeKernel, Probe};

    #[test]
    fn answers() {
        let kernel = &mut FakeKernel::new();
        let mut prepo = Probe::new(PlayReports);
        for command in 10100..=10107 {
            prepo.gives(kernel, command, &[0; 24], &[]);
        }
        prepo.gives(kernel, 10200, &[], &[]);
        prepo.gives(kernel, 10300, &[], &[0; 4]);
        prepo.gives(kernel, 10400, &[], &[0; 8]);
        let mut task: Probe<Finished<ReportTask>> = prepo.opens(kernel, 10500, &[]);
        prepo.all_tried(kernel);

        let event = task.event(kernel, 0, &[]);
        assert!(kernel.is_signalled(event));
        task.gives(kernel, 1, &[], &[]);
        task.gives(kernel, 2, &[], &[1, 0, 0, 0]);
        task.gives(kernel, 3, &[], &[1, 0, 0, 0]);
        task.session.close(kernel);
        assert_eq!(kernel.events(), 0);
        task.all_tried(kernel);
    }
}
