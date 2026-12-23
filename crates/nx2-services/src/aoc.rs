//! `aoc:u`: add-on content. A `.nx` or `.nup` file holds none that this version knows of, so the list is empty.

use nx2_kernel::ipc::KernelCalls;
use nx2_types::ResultCode;

use crate::control::Control;
use crate::framework::{
    Answer, Call, Command, Events, Interface, Out, done, event, fixed, named, real, results,
};

const NO_RECORD: ResultCode = ResultCode::new(128, 37);
const NOTHING_BOUGHT: ResultCode = ResultCode::new(164, 400);

/// `aoc:u`.
pub struct AddOns {
    control: Control,
    events: Events<()>,
}

impl AddOns {
    pub(crate) fn new(control: Control) -> Self {
        Self { control, events: Events::default() }
    }
    fn count(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
    fn list(&mut self, call: &mut Call<'_>) -> Answer {
        if call.params().u32()? != 0 {
            return Err(NO_RECORD.into());
        }
        Out::new().u32(0).reply()
    }
    fn base(&mut self, call: &mut Call<'_>) -> Answer {
        let base = self.control.add_on_base();
        if base == 0 {
            call.journal.say("aoc:u 5: the control data does not say where add-ons start");
            return Err(results::UNKNOWN.into());
        }
        Out::new().u64(base).reply()
    }
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn changed(&mut self, call: &mut Call<'_>) -> Answer {
        event(self.events.get((), call.kernel).0)
    }
    fn purchases(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(Purchases::default())
    }
}

impl Interface for AddOns {
    const NAME: &'static str = "aoc:u";
    const CMIF: &'static [Command<Self>] = &[
        named(0, "CountAddOnContentByApplicationId"),
        named(1, "ListAddOnContentByApplicationId"),
        real(2, "CountAddOnContent", 8, 4, Self::count),
        real(3, "ListAddOnContent", 16, 4, Self::list),
        named(4, "GetAddOnContentBaseIdByApplicationId"),
        real(5, "GetAddOnContentBaseId", 8, 8, Self::base),
        named(6, "PrepareAddOnContentByApplicationId"),
        fixed(7, "PrepareAddOnContent", 16, 0, Self::nothing),
        real(8, "GetAddOnContentListChangedEvent", 0, 0, Self::changed),
        named(9, "GetAddOnContentLostErrorCode"),
        real(10, "GetAddOnContentListChangedEventWithProcessId", 8, 0, Self::changed),
        fixed(11, "NotifyMountAddOnContent", 0, 0, Self::nothing),
        fixed(12, "NotifyUnmountAddOnContent", 0, 0, Self::nothing),
        named(13, "IsAddOnContentMountedForDebug"),
        fixed(50, "CheckAddOnContentMountStatus", 0, 0, Self::nothing),
        real(100, "CreateEcPurchasedEventManager", 0, 0, Self::purchases),
        real(101, "CreatePermanentEcPurchasedEventManager", 0, 0, Self::purchases),
        named(110, "CreateContentsServiceManager"),
        named(200, "SetRequiredAddOnContentsOnContentsAvailabilityTransition"),
        named(300, "SetupHostAddOnContent"),
        named(301, "GetRegisteredAddOnContentPath"),
        named(302, "UpdateCachedList"),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.events.close(kernel);
    }
}

/// `IPurchaseEventManager`: tells a game that something was bought, which never happens.
#[derive(Default)]
pub struct Purchases(Events<()>);

impl Purchases {
    fn target(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn bought(&mut self, call: &mut Call<'_>) -> Answer {
        event(self.0.get((), call.kernel).0)
    }
    fn pop(&mut self, _: &mut Call<'_>) -> Answer {
        Err(NOTHING_BOUGHT.into())
    }
}

impl Interface for Purchases {
    const NAME: &'static str = "IPurchaseEventManager";
    const CMIF: &'static [Command<Self>] = &[
        fixed(0, "SetDefaultDeliveryTarget", 8, 0, Self::target),
        fixed(1, "SetDeliveryTarget", 8, 0, Self::target),
        real(2, "GetPurchasedEvent", 0, 0, Self::bought),
        real(3, "PopPurchasedProductInfo", 0, 0, Self::pop),
        real(4, "PopPurchasedProductInfoWithUid", 0, 0, Self::pop),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.0.close(kernel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{FakeKernel, Probe};

    #[test]
    fn answers() {
        let kernel = &mut FakeKernel::new();
        let mut aoc = Probe::new(AddOns::new(crate::test_console().control));
        aoc.gives(kernel, 2, &[0; 8], &[0; 4]);
        aoc.gives(kernel, 3, &[0; 16], &[0; 4]);
        let mut offset = [0; 16];
        offset[0] = 1;
        aoc.fails(kernel, 3, &offset, NO_RECORD);
        aoc.gives(kernel, 5, &[0; 8], &0x1234_5000_u64.to_le_bytes());
        aoc.gives(kernel, 7, &[0; 16], &[]);
        let event = aoc.event(kernel, 8, &[]);
        assert!(!kernel.is_signalled(event));
        assert_eq!(aoc.event(kernel, 10, &[0; 8]), event);
        for command in [11, 12, 50] {
            aoc.gives(kernel, command, &[], &[]);
        }
        let _: Probe<Purchases> = aoc.opens(kernel, 100, &[]);
        let mut bought: Probe<Purchases> = aoc.opens(kernel, 101, &[]);
        bought.gives(kernel, 0, &[0; 8], &[]);
        bought.gives(kernel, 1, &[0; 8], &[]);
        let event = bought.event(kernel, 2, &[]);
        assert!(!kernel.is_signalled(event));
        bought.fails(kernel, 3, &[], NOTHING_BOUGHT);
        bought.fails(kernel, 4, &[], NOTHING_BOUGHT);
        bought.all_tried(kernel);
        aoc.all_tried(kernel);
    }

    #[test]
    fn without_control_data_the_base_is_an_error() {
        let kernel = &mut FakeKernel::new();
        let mut aoc = Probe::new(AddOns::new(Control::default()));
        aoc.fails(kernel, 5, &[0; 8], results::UNKNOWN);
    }
}
