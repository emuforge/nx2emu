//! `acc:u0`: the players of the console. There is one, who has no online account.

use nx2_kernel::ipc::KernelCalls;
use nx2_types::ResultCode;

use crate::background::Finished;
use crate::control::Control;
use crate::framework::{Answer, Call, Command, Interface, Out, done, fixed, named, real, results};
use crate::{Profile, copy_text};

const INVALID_USER: ResultCode = ResultCode::new(124, 20);
const NO_ONLINE_ACCOUNT: ResultCode = ResultCode::new(124, 200);
/// Users that a list has room for.
const MOST_USERS: usize = 8;

/// `acc:u0`.
pub struct Accounts {
    profile: Profile,
    control: Control,
}

impl Accounts {
    pub(crate) fn new(profile: Profile, control: Control) -> Self {
        Self { profile, control }
    }
    fn count(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(1).reply()
    }
    fn exists(&mut self, call: &mut Call<'_>) -> Answer {
        let user: [u8; 16] = call.params().bytes(8)?;
        if user == [0; 16] {
            return Err(INVALID_USER.into());
        }
        Out::new().bool(user == self.profile.user).reply()
    }
    /// The rest of the list is empty users.
    fn list(&mut self, call: &mut Call<'_>) -> Answer {
        let mut users = [[0; 16]; MOST_USERS];
        users[0] = self.profile.user;
        if call.write_items(0, &users)? == 0 {
            return Err(results::TOO_SHORT.into());
        }
        done()
    }
    fn user(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bytes(8, &self.profile.user).reply()
    }
    fn known(&self, call: &Call<'_>) -> Result<(), ResultCode> {
        let user: [u8; 16] = call.params().bytes(8)?;
        if user == self.profile.user { Ok(()) } else { Err(INVALID_USER) }
    }
    fn open_profile(&mut self, call: &mut Call<'_>) -> Answer {
        self.known(call)?;
        call.session(UserProfile(self.profile.clone()))
    }
    fn manager(&mut self, call: &mut Call<'_>) -> Answer {
        self.known(call)?;
        call.session(AccountManager(self.profile.user))
    }
    fn no(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn switch_locked(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(self.control.user_switch_locked()).reply()
    }
}

impl Interface for Accounts {
    const NAME: &'static str = "acc:u0";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetUserCount", 0, 4, Self::count),
        real(1, "GetUserExistence", 16, 1, Self::exists),
        real(2, "ListAllUsers", 0, 0, Self::list),
        real(3, "ListOpenUsers", 0, 0, Self::list),
        real(4, "GetLastOpenedUser", 0, 16, Self::user),
        real(5, "GetProfile", 16, 0, Self::open_profile),
        named(6, "GetProfileDigest"),
        fixed(50, "IsUserRegistrationRequestPermitted", 0, 1, Self::no),
        real(51, "TrySelectUserWithoutInteractionDeprecated", 1, 16, Self::user),
        real(52, "TrySelectUserWithoutInteraction", 1, 16, Self::user),
        real(60, "ListOpenContextStoredUsers", 0, 0, Self::list),
        named(99, "DebugActivateOpenContextRetention"),
        fixed(100, "InitializeApplicationInfo", 8, 0, Self::nothing),
        real(101, "GetBaasAccountManagerForApplication", 16, 0, Self::manager),
        named(102, "AuthenticateApplicationAsync"),
        named(103, "CheckNetworkServiceAvailabilityAsync"),
        named(110, "StoreSaveDataThumbnail"),
        named(111, "ClearSaveDataThumbnail"),
        named(120, "CreateGuestLoginRequest"),
        named(130, "LoadOpenContext"),
        real(131, "ListOpenContextStoredUsers", 0, 0, Self::list),
        fixed(140, "InitializeApplicationInfoRestricted", 8, 0, Self::nothing),
        real(141, "ListQualifiedUsers", 0, 0, Self::list),
        real(150, "IsUserAccountSwitchLocked", 0, 1, Self::switch_locked),
        fixed(160, "InitializeApplicationInfoV2", 8, 0, Self::nothing),
    ];
}

/// `IProfile`.
pub struct UserProfile(Profile);

impl UserProfile {
    /// The user, when they last changed it, and their name.
    fn base(&self) -> Out {
        let mut name = [0; 0x20];
        copy_text(&mut name, &self.0.user_name);
        Out::new().bytes(8, &self.0.user).u64(0).bytes(1, &name)
    }
    fn get(&mut self, call: &mut Call<'_>) -> Answer {
        // The number of the picture and the colour behind it, all 0.
        call.write(0, &[0; 0x80])?;
        self.base().reply()
    }
    fn get_base(&mut self, _: &mut Call<'_>) -> Answer {
        self.base().reply()
    }
}

impl Interface for UserProfile {
    const NAME: &'static str = "IProfile";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "Get", 0, 0x38, Self::get),
        real(1, "GetBase", 0, 0x38, Self::get_base),
        named(10, "GetImageSize"),
        named(11, "LoadImage"),
        named(20, "Unknown20"),
        named(21, "Unknown21"),
        named(30, "Unknown30"),
    ];
}

/// `IManagerForApplication`: the player's online account, which there is none of.
pub struct AccountManager([u8; 16]);

impl AccountManager {
    fn id(&mut self, _: &mut Call<'_>) -> Answer {
        let (low, high) = self.0.split_at(8);
        let word = |b: &[u8]| u64::from_le_bytes(b.try_into().expect("half of 16 bytes"));
        Out::new().u64(word(high) ^ word(low).rotate_left(1)).reply()
    }
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn license(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(Finished::<LicenseKind>::default())
    }
}

impl Interface for AccountManager {
    const NAME: &'static str = "IManagerForApplication";
    const CMIF: &'static [Command<Self>] = &[
        fixed(0, "CheckAvailability", 0, 0, Self::nothing),
        fixed(1, "GetAccountId", 0, 8, Self::id),
        named(2, "EnsureIdTokenCacheAsync"),
        named(3, "LoadIdTokenCacheDeprecated"),
        named(4, "LoadIdTokenCache"),
        named(130, "GetNintendoAccountUserResourceCacheForApplication"),
        named(136, "GetNintendoAccountUserResourceCache"),
        named(150, "CreateAuthorizationRequest"),
        fixed(160, "StoreOpenContext", 0, 0, Self::nothing),
        real(170, "LoadNetworkServiceLicenseKindAsync", 0, 0, Self::license),
    ];
}

/// The question which online membership the player has.
pub struct LicenseKind;

impl Finished<LicenseKind> {
    fn outcome(&mut self, _: &mut Call<'_>) -> Answer {
        Err(NO_ONLINE_ACCOUNT.into())
    }
    fn kind(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
}

impl Interface for Finished<LicenseKind> {
    const NAME: &'static str = "IAsyncNetworkServiceLicenseKindContext";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetSystemEvent", 0, 0, Self::event),
        real(1, "Cancel", 0, 0, Self::cancel),
        real(2, "HasDone", 0, 1, Self::yes),
        real(3, "GetResult", 0, 0, Self::outcome),
        real(100, "GetNetworkServiceLicenseKind", 0, 4, Self::kind),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.end(kernel);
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
        let profile = Profile::default();
        let user = profile.user;
        let mut acc = Probe::new(Accounts::new(profile, crate::test_console().shared.control));
        acc.gives(kernel, 0, &[], &[1, 0, 0, 0]);
        acc.gives(kernel, 1, &user, &[1, 0, 0, 0]);
        acc.gives(kernel, 1, &[7; 16], &[0; 4]);
        acc.fails(kernel, 1, &[0; 16], INVALID_USER);
        for command in [2, 3, 60, 131, 141] {
            kernel.space.copy_in(nx2_types::VAddr(crate::testing::AT), &[9; 0x90]).expect("mapped");
            acc.gives_with(kernel, command, &[], &[buffer(0, 0x80, Write, true)], &[]);
            let list = memory(kernel, 0, 0x90);
            assert_eq!(list[..16], user);
            assert_eq!(list[16..0x80], [0; 0x70]);
            assert_eq!(list[0x80..], [9; 16]);
            acc.fails(kernel, command, &[], results::TOO_SHORT);
        }
        acc.gives(kernel, 4, &[], &user);
        acc.gives(kernel, 50, &[], &[0; 4]);
        acc.gives(kernel, 51, &[0], &user);
        acc.gives(kernel, 52, &[0], &user);
        for command in [100, 140, 160] {
            acc.gives(kernel, command, &[0; 8], &[]);
        }
        acc.gives(kernel, 150, &[], &[1, 0, 0, 0]);

        acc.fails(kernel, 5, &[7; 16], INVALID_USER);
        let mut profile: Probe<UserProfile> = acc.opens(kernel, 5, &user);
        let mut base = user.to_vec();
        base.extend_from_slice(&[0; 8]);
        base.extend_from_slice(b"Player");
        base.resize(0x38, 0);
        profile.gives(kernel, 1, &[], &base);
        profile.gives_with(kernel, 0, &[], &[buffer(0, 0x80, Write, true)], &base);
        assert_eq!(memory(kernel, 0, 0x80), [0; 0x80]);
        profile.all_tried(kernel);

        acc.fails(kernel, 101, &[7; 16], INVALID_USER);
        let mut manager: Probe<AccountManager> = acc.opens(kernel, 101, &user);
        manager.gives(kernel, 0, &[], &[]);
        assert_ne!(manager.call(kernel, 1, &[]).data, [0; 8]);
        manager.gives(kernel, 160, &[], &[]);
        let mut license: Probe<Finished<LicenseKind>> = manager.opens(kernel, 170, &[]);
        manager.all_tried(kernel);
        let event = license.event(kernel, 0, &[]);
        assert!(kernel.is_signalled(event));
        license.gives(kernel, 1, &[], &[]);
        license.gives(kernel, 2, &[], &[1, 0, 0, 0]);
        license.fails(kernel, 3, &[], NO_ONLINE_ACCOUNT);
        license.gives(kernel, 100, &[], &[0; 4]);
        license.all_tried(kernel);
        acc.all_tried(kernel);
    }
}
