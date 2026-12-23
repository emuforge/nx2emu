//! `apm`: how fast the console runs. The clocks of this emulator do not depend on it, so it only remembers what was set.

use nx2_types::ResultCode;

use crate::applet::Applet;
use crate::framework::{Answer, Call, Command, Interface, Out, done, fixed, real, results};

/// The configuration of both modes until a game sets another.
pub(crate) const DEFAULT: u32 = 0x0002_0003;
/// What the three boost modes set.
const BOOST: [u32; 3] = [DEFAULT, 0x9222_0009, 0x9222_000b];
/// All configurations.
#[rustfmt::skip]
const KNOWN: [u32; 16] = [
    0x0001_0000, 0x0001_0001, 0x0001_0002, 0x0002_0000, 0x0002_0001, 0x0002_0002, 0x0002_0003, 0x0002_0004, 0x0002_0005,
    0x0002_0006, 0x9222_0007, 0x9222_0008, 0x9222_0009, 0x9222_000a, 0x9222_000b, 0x9222_000c,
];

/// The boost mode that `ICommonStateGetter` sets. A mode that is not known changes nothing.
pub(crate) fn boost(applet: &Applet, mode: u32) -> Result<(), ResultCode> {
    let Some(configuration) = BOOST.get(mode as usize) else { return Err(results::UNKNOWN) };
    applet.state().performance[1] = *configuration;
    Ok(())
}

/// `apm`.
pub struct Performance(pub(crate) Applet);

impl Performance {
    fn open_session(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(PerformanceSession(self.0.clone()))
    }
    fn mode(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.0.state().docked.into()).reply()
    }
    fn overclock(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
}

impl Interface for Performance {
    const NAME: &'static str = "apm";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "OpenSession", 0, 0, Self::open_session),
        real(1, "GetPerformanceMode", 0, 4, Self::mode),
        fixed(6, "IsCpuOverclockEnabled", 0, 1, Self::overclock),
    ];
}

/// `ISession` of `apm`.
pub struct PerformanceSession(Applet);

impl PerformanceSession {
    fn set(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (mode, configuration) = (params.u32()?, params.u32()?);
        if !KNOWN.contains(&configuration) {
            return Err(results::UNKNOWN.into());
        }
        let mut state = self.0.state();
        *state.performance.get_mut(mode as usize).ok_or(results::UNKNOWN)? = configuration;
        done()
    }
    fn get(&mut self, call: &mut Call<'_>) -> Answer {
        let mode = call.params().u32()? as usize;
        let configuration = self.0.state().performance.get(mode).copied();
        Out::new().u32(configuration.unwrap_or(DEFAULT)).reply()
    }
    fn set_overclock(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
}

impl Interface for PerformanceSession {
    const NAME: &'static str = "apm:ISession";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "SetPerformanceConfiguration", 8, 0, Self::set),
        real(1, "GetPerformanceConfiguration", 4, 4, Self::get),
        fixed(2, "SetCpuOverclockEnabled", 1, 0, Self::set_overclock),
    ];
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{FakeKernel, Probe};

    #[test]
    fn answers() {
        let kernel = &mut FakeKernel::new();
        let applet = crate::test_console().applet;
        let mut apm = Probe::new(Performance(applet.clone()));
        apm.gives(kernel, 1, &[], &[1, 0, 0, 0]);
        applet.set_docked(false);
        apm.gives(kernel, 1, &[], &[0; 4]);
        apm.gives(kernel, 6, &[], &[0; 4]);
        let mut session: Probe<PerformanceSession> = apm.opens(kernel, 0, &[]);
        apm.all_tried(kernel);

        session.gives(kernel, 1, &[1, 0, 0, 0], &[3, 0, 2, 0]);
        session.gives(kernel, 0, &[1, 0, 0, 0, 9, 0, 0x22, 0x92], &[]);
        session.gives(kernel, 1, &[1, 0, 0, 0], &[9, 0, 0x22, 0x92]);
        session.gives(kernel, 1, &[0, 0, 0, 0], &[3, 0, 2, 0]);
        session.fails(kernel, 0, &[1, 0, 0, 0, 1, 2, 3, 4], results::UNKNOWN);
        session.fails(kernel, 0, &[2, 0, 0, 0, 3, 0, 2, 0], results::UNKNOWN);
        session.gives(kernel, 2, &[1], &[]);
        session.all_tried(kernel);
    }
}
