//! `set`: the console's settings, as games may read them.

use nx2_types::ResultCode;

use crate::Profile;
use crate::framework::{Answer, Call, Command, Interface, Out, named, real};
use crate::language::{LANGUAGES, code};

const INVALID_LANGUAGE: ResultCode = ResultCode::new(105, 625);
/// How many languages the first two commands know, and how many the later ones have room for.
const OLD_COUNT: usize = 15;
const NEW_COUNT: usize = 64;

/// `set`.
pub struct Settings {
    profile: Profile,
}

impl Settings {
    pub(crate) fn new(profile: Profile) -> Self {
        Self { profile }
    }

    fn language(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bytes(8, &code(self.profile.language())).reply()
    }
    fn list(call: &mut Call<'_>, most: usize) -> Answer {
        let codes = LANGUAGES.map(code);
        let count = call.write_items(0, &codes[..most.min(codes.len())])?;
        Out::new().u32(count as u32).reply()
    }
    fn languages_old(&mut self, call: &mut Call<'_>) -> Answer {
        Self::list(call, OLD_COUNT)
    }
    fn languages(&mut self, call: &mut Call<'_>) -> Answer {
        Self::list(call, NEW_COUNT)
    }
    fn make_language(&mut self, call: &mut Call<'_>) -> Answer {
        let index = call.params().u32()? as usize;
        let language = LANGUAGES.get(index).ok_or(INVALID_LANGUAGE)?;
        Out::new().bytes(8, &code(language)).reply()
    }
    fn count_old(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(OLD_COUNT as u32).reply()
    }
    fn count(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(NEW_COUNT as u32).reply()
    }
    fn region(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.profile.region as u32).reply()
    }
    fn quest(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
    fn nickname(&mut self, call: &mut Call<'_>) -> Answer {
        let mut name = [0; 0x80];
        crate::copy_text(&mut name, &self.profile.console_name);
        call.write(0, &name)?;
        Out::new().reply()
    }
}

impl Interface for Settings {
    const NAME: &'static str = "set";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetLanguageCode", 0, 8, Self::language),
        real(1, "GetAvailableLanguageCodes", 0, 4, Self::languages_old),
        real(2, "MakeLanguageCode", 4, 8, Self::make_language),
        real(3, "GetAvailableLanguageCodeCount", 0, 4, Self::count_old),
        real(4, "GetRegionCode", 0, 4, Self::region),
        real(5, "GetAvailableLanguageCodes2", 0, 4, Self::languages),
        real(6, "GetAvailableLanguageCodeCount2", 0, 4, Self::count),
        named(7, "GetKeyCodeMap"),
        real(8, "GetQuestFlag", 0, 1, Self::quest),
        named(9, "GetKeyCodeMap2"),
        named(10, "GetFirmwareVersionForDebug"),
        real(11, "GetDeviceNickName", 0, 0, Self::nickname),
        named(12, "GetKeyCodeMapByPort"),
        named(13, "Unknown13"),
        named(14, "Unknown14"),
        named(15, "Unknown15"),
        named(16, "Unknown16"),
        named(17, "Unknown17"),
    ];
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::Out;

    use super::*;
    use crate::testing::{FakeKernel, Probe, buffer, memory};

    #[test]
    fn answers() {
        let kernel = &mut FakeKernel::new();
        let mut set = Probe::new(Settings::new(Profile::default()));
        set.gives(kernel, 0, &[], b"en-US\0\0\0");
        set.gives_with(kernel, 1, &[], &[buffer(0, 0x200, Out, true)], &[15, 0, 0, 0]);
        assert_eq!(memory(kernel, 14 * 8, 16), *b"es-419\0\0\0\0\0\0\0\0\0\0");
        set.gives_with(kernel, 5, &[], &[buffer(0, 0x200, Out, false)], &[20, 0, 0, 0]);
        assert_eq!(memory(kernel, 19 * 8, 8), *b"th\0\0\0\0\0\0");
        set.gives_with(kernel, 5, &[], &[buffer(0, 17, Out, false)], &[2, 0, 0, 0]);
        set.gives(kernel, 2, &[0, 0, 0, 0], b"ja\0\0\0\0\0\0");
        set.fails(kernel, 2, &[20, 0, 0, 0], INVALID_LANGUAGE);
        set.gives(kernel, 3, &[], &[15, 0, 0, 0]);
        set.gives(kernel, 4, &[], &[1, 0, 0, 0]);
        set.gives(kernel, 6, &[], &[64, 0, 0, 0]);
        set.gives(kernel, 8, &[], &[0; 4]);
        set.gives_with(kernel, 11, &[], &[buffer(0, 0x80, Out, false)], &[]);
        assert_eq!(memory(kernel, 0, 8), *b"nx2emu\0\0");
        let small = set.full(kernel, 11, &[], &[buffer(0, 0x7f, Out, false)], &[]);
        assert_eq!(small.result, crate::framework::results::TOO_SHORT);
        set.all_tried(kernel);
    }
}
