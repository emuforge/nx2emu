//! `friend:u`: the player's friends. There are none, as the player has no online account.

use nx2_kernel::ipc::{Direction, KernelCalls};
use nx2_types::ResultCode;

use crate::framework::{
    Answer, Call, Command, Events, Interface, Out, done, event, fixed, named, real,
};

const NO_NOTIFICATION: ResultCode = ResultCode::new(124, 15);

/// `friend:u`.
pub struct Friends;

impl Friends {
    fn open(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(FriendService::default())
    }
    fn notifications(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(Notifications::default())
    }
}

impl Interface for Friends {
    const NAME: &'static str = "friend:u";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "CreateFriendService", 0, 0, Self::open),
        real(1, "CreateNotificationService", 16, 0, Self::notifications),
        named(2, "CreateDaemonSuspendSessionService"),
    ];
}

/// `IFriendService`.
#[derive(Default)]
pub struct FriendService(Events<()>);

impl FriendService {
    fn completion(&mut self, call: &mut Call<'_>) -> Answer {
        let (over, _) = self.0.get((), call.kernel);
        call.kernel.signal(over);
        event(over)
    }
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn zero(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).reply()
    }
    fn requests(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(0).u32(0).reply()
    }
    fn yes(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(true).reply()
    }
    /// The key that other consoles would know this player by. the upstream reference leaves its buffer as it was; here it is zero.
    fn play_key(&mut self, call: &mut Call<'_>) -> Answer {
        const KEY: usize = 0x40;
        if call.request.buffers.iter().any(|b| b.direction == Direction::Out && b.size != 0) {
            call.write(0, &[0; KEY])?;
        }
        done()
    }
}

impl Interface for FriendService {
    const NAME: &'static str = "IFriendService";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetCompletionEvent", 0, 0, Self::completion),
        real(1, "Cancel", 0, 0, Self::nothing),
        real(10100, "GetFriendListIds", 40, 4, Self::zero),
        real(10101, "GetFriendList", 40, 4, Self::zero),
        named(10102, "UpdateFriendInfo"),
        named(10110, "GetFriendProfileImage"),
        named(10111, "GetFriendProfileImageWithImageSize"),
        fixed(10120, "CheckFriendListAvailability", 16, 1, Self::yes),
        named(10121, "EnsureFriendListAvailable"),
        named(10200, "SendFriendRequestForApplication"),
        named(10211, "AddFacedFriendRequestForApplication"),
        real(10400, "GetBlockedUserListIds", 0, 4, Self::zero),
        fixed(10420, "CheckBlockedUserListAvailability", 16, 1, Self::yes),
        named(10421, "EnsureBlockedUserListAvailable"),
        named(10500, "GetProfileList"),
        named(10501, "GetProfileListV2"),
        named(10600, "DeclareOpenOnlinePlaySession"),
        fixed(10601, "DeclareCloseOnlinePlaySession", 16, 0, Self::nothing),
        fixed(10610, "UpdateUserPresence", 0, 0, Self::nothing),
        fixed(10700, "GetPlayHistoryRegistrationKey", 24, 0, Self::play_key),
        named(10701, "GetPlayHistoryRegistrationKeyWithNetworkServiceAccountId"),
        named(10702, "AddPlayHistory"),
        named(11000, "GetProfileImageUrl"),
        named(11001, "GetProfileImageUrlV2"),
        real(20100, "GetFriendCount", 16, 4, Self::zero),
        real(20101, "GetNewlyFriendCount", 16, 4, Self::zero),
        named(20102, "GetFriendDetailedInfo"),
        named(20103, "SyncFriendList"),
        named(20104, "RequestSyncFriendList"),
        named(20105, "GetFriendListForViewerV1"),
        named(20106, "UpdateFriendInfoForViewerV1"),
        named(20107, "GetFriendDetailedInfoV2"),
        named(20108, "GetFriendListForViewerV2"),
        named(20109, "UpdateFriendInfoForViewerV2"),
        named(20110, "LoadFriendSettingV1"),
        named(20111, "LoadFriendSettingV2"),
        real(20200, "GetReceivedFriendRequestCount", 16, 8, Self::requests),
        named(20201, "GetFriendRequestListV1"),
        named(20202, "GetFriendRequestListV2"),
        named(20203, "GetFriendRequestReceivedNotificationCount"),
        named(20300, "GetFriendCandidateList"),
        named(20301, "GetNintendoNetworkIdInfo"),
        named(20302, "GetSnsAccountLinkage"),
        named(20303, "GetSnsAccountProfile"),
        named(20304, "GetSnsAccountFriendList"),
        named(20400, "GetBlockedUserListV1"),
        named(20401, "SyncBlockedUserList"),
        named(20402, "GetBlockedUserListV2"),
        named(20500, "GetProfileExtraListV1"),
        named(20501, "GetRelationship"),
        named(20502, "GetProfileExtraListV2"),
        named(20600, "GetUserPresenceViewV1"),
        named(20601, "GetUserPresenceViewV2"),
        named(20700, "GetPlayHistoryListV1"),
        named(20701, "GetPlayHistoryStatistics"),
        named(20702, "GetPlayHistoryListV2"),
        named(20800, "LoadUserSettingV1"),
        named(20801, "SyncUserSetting"),
        named(20802, "LoadUserSettingV2"),
        named(20900, "RequestListSummaryOverlayNotification"),
        named(21000, "GetExternalApplicationCatalog"),
        named(22000, "GetReceivedFriendInvitationListV1"),
        named(22001, "GetReceivedFriendInvitationDetailedInfoV1"),
        named(22002, "GetReceivedFriendInvitationListV2"),
        named(22003, "GetReceivedFriendInvitationDetailedInfoV2"),
        real(22010, "GetReceivedFriendInvitationCountCache", 0, 4, Self::zero),
        named(30100, "DropFriendNewlyFlags"),
        named(30101, "DeleteFriend"),
        named(30110, "DropFriendNewlyFlag"),
        named(30120, "ChangeFriendFavoriteFlag"),
        named(30121, "ChangeFriendOnlineNotificationFlag"),
        named(30130, "SetFriendNote"),
        named(30131, "RequestUploadPendingNote"),
        named(30190, "RequestSyncLocalUpdates"),
        named(30200, "SendFriendRequest"),
        named(30201, "SendFriendRequestWithApplicationInfoV1"),
        named(30202, "CancelFriendRequest"),
        named(30203, "AcceptFriendRequest"),
        named(30204, "RejectFriendRequest"),
        named(30205, "ReadFriendRequest"),
        named(30210, "GetFacedFriendRequestRegistrationKey"),
        named(30211, "AddFacedFriendRequest"),
        named(30212, "CancelFacedFriendRequest"),
        named(30213, "GetFacedFriendRequestProfileImage"),
        named(30214, "GetFacedFriendRequestProfileImageFromPath"),
        named(30215, "SendFriendRequestWithExternalApplicationCatalogId"),
        named(30216, "ResendFacedFriendRequest"),
        named(30217, "SendFriendRequestWithNintendoNetworkIdInfo"),
        named(30218, "SendFriendRequestWithApplicationInfoV2"),
        named(30300, "GetSnsAccountLinkPageUrl"),
        named(30301, "UnlinkSnsAccount"),
        named(30400, "BlockUser"),
        named(30401, "BlockUserWithApplicationInfoV1"),
        named(30402, "UnblockUser"),
        named(30403, "BlockUserWithApplicationInfoV2"),
        named(30500, "GetProfileExtraFromFriendCodeV1"),
        named(30501, "GetProfileExtraFromFriendCodeV2"),
        named(30700, "DeletePlayHistory"),
        named(30701, "AddPlayHistoryWithApplication"),
        named(30810, "ChangePresencePermission"),
        named(30811, "ChangeFriendRequestReception"),
        named(30812, "ChangePlayLogPermission"),
        named(30820, "IssueFriendCode"),
        named(30830, "ClearPlayLog"),
        named(30900, "SendFriendInvitationV1"),
        named(30901, "SendFriendInvitationV2"),
        named(30910, "ReadFriendInvitation"),
        named(30911, "ReadAllFriendInvitations"),
        named(31000, "OpenUser"),
        named(40100, "DeleteFriendListCache"),
        named(40400, "DeleteBlockedUserListCache"),
        named(49900, "DeleteNetworkServiceAccountCache"),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.0.close(kernel);
    }
}

/// `INotificationService`.
#[derive(Default)]
pub struct Notifications(Events<()>);

impl Notifications {
    fn event(&mut self, call: &mut Call<'_>) -> Answer {
        event(self.0.get((), call.kernel).0)
    }
    fn clear(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn pop(&mut self, _: &mut Call<'_>) -> Answer {
        Err(NO_NOTIFICATION.into())
    }
}

impl Interface for Notifications {
    const NAME: &'static str = "INotificationService";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "GetEvent", 0, 0, Self::event),
        real(1, "Clear", 0, 0, Self::clear),
        real(2, "Pop", 0, 16, Self::pop),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.0.close(kernel);
    }
}

/// `chat:u`: Switch 2 GameChat service (after the reference `friend.cpp` `IChatService`).
pub struct ChatService;

impl ChatService {
    fn open_session(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(ChatSession::default())
    }
    fn open_scoped_stub(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(ChatScopedStub)
    }
    /// Returns an empty `nn::chat::RoomInfo` (`0xF0` zeroed bytes).
    fn room_info(&mut self, call: &mut Call<'_>) -> Answer {
        const ROOM_INFO_SIZE: usize = 0xf0;
        let out_size = call.output_size(0);
        if out_size > 0 {
            call.write(0, &vec![0u8; out_size.min(ROOM_INFO_SIZE)])?;
        }
        done()
    }
}

impl Interface for ChatService {
    const NAME: &'static str = "chat:u";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "OpenSession", 0, 0, Self::open_session),
        real(1, "OpenSessionWithArg", 0, 0, Self::open_session),
        fixed(2, "OpenUserLayoutCustomizationShimScopedObject", 0, 0, Self::open_scoped_stub),
        fixed(3, "OpenVirtualCameraShimScopedObject", 0, 0, Self::open_scoped_stub),
        fixed(4, "OpenUserSelectiveTalkShimScopedObject", 0, 0, Self::open_scoped_stub),
        fixed(11, "GetRoomInfo", 0, 0, Self::room_info),
    ];
}

/// `nx2:chat:u::0`: session returned by `chat:u` cmds 0 and 1 (upstream `IChatSession`).
#[derive(Default)]
pub struct ChatSession(Events<u32>);

impl ChatSession {
    fn event(&mut self, call: &mut Call<'_>) -> Answer {
        let (ev, _) = self.0.get(call.request.command, call.kernel);
        event(ev)
    }
}

impl Interface for ChatSession {
    const NAME: &'static str = "nx2:chat:u::0";
    const CMIF: &'static [Command<Self>] = &[
        real(1, "GetEvent (guessed)", 0, 0, Self::event),
        real(2, "AttachToRoomInfoChangedEvent", 0, 0, Self::event),
        real(3, "AttachToLocalCameraImageProcessingModeChangedEvent", 0, 0, Self::event),
        real(4, "AttachToLocalCameraZoomMagnificationChangedEvent", 0, 0, Self::event),
    ];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.0.close(kernel);
    }
}

/// Stub scoped object returned by `chat:u` cmds 2, 3, and 4.
pub struct ChatScopedStub;

impl Interface for ChatScopedStub {
    const NAME: &'static str = "nx2:chat:scoped";
    const CMIF: &'static [Command<Self>] = &[];
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::Out as Write;

    use super::*;
    use crate::framework::results;
    use crate::testing::{FakeKernel, Probe, buffer, memory};

    #[test]
    fn answers() {
        let kernel = &mut FakeKernel::new();
        let mut service = Probe::new(Friends);
        let mut notes: Probe<Notifications> = service.opens(kernel, 1, &[0; 16]);
        let mut friends: Probe<FriendService> = service.opens(kernel, 0, &[]);
        service.all_tried(kernel);

        let event = notes.event(kernel, 0, &[]);
        assert!(!kernel.is_signalled(event));
        notes.gives(kernel, 1, &[], &[]);
        notes.fails(kernel, 2, &[], NO_NOTIFICATION);
        notes.all_tried(kernel);

        let event = friends.event(kernel, 0, &[]);
        assert!(kernel.is_signalled(event));
        friends.gives(kernel, 1, &[], &[]);
        for (command, size) in
            [(10100, 40), (10101, 40), (10400, 0), (20100, 16), (20101, 16), (22010, 0)]
        {
            friends.gives(kernel, command, &[0; 40][..size], &[0; 4]);
        }
        friends.gives(kernel, 10120, &[0; 16], &[1, 0, 0, 0]);
        friends.gives(kernel, 10420, &[0; 16], &[1, 0, 0, 0]);
        friends.gives(kernel, 10601, &[0; 16], &[]);
        friends.gives(kernel, 10610, &[0; 24], &[]);
        friends.gives(kernel, 20200, &[0; 16], &[0; 8]);
        kernel.space.copy_in(nx2_types::VAddr(crate::testing::AT), &[9; 0x41]).expect("mapped");
        friends.gives_with(kernel, 10700, &[0; 24], &[buffer(0, 0x40, Write, true)], &[]);
        assert_eq!(memory(kernel, 0, 0x41)[..0x40], [0; 0x40]);
        assert_eq!(memory(kernel, 0x40, 1), [9]);
        let small = friends.full(kernel, 10700, &[0; 24], &[buffer(0, 8, Write, true)], &[]);
        assert_eq!(small.result, results::TOO_SHORT);
        friends.all_tried(kernel);

        let mut chat = Probe::new(ChatService);
        let mut session: Probe<ChatSession> = chat.opens(kernel, 0, &[]);
        let _: Probe<ChatSession> = chat.opens(kernel, 1, &[0; 4]);
        let _: Probe<ChatScopedStub> = chat.opens(kernel, 2, &[]);
        let _: Probe<ChatScopedStub> = chat.opens(kernel, 3, &[]);
        let _: Probe<ChatScopedStub> = chat.opens(kernel, 4, &[]);
        kernel.space.copy_in(nx2_types::VAddr(crate::testing::AT), &[0x55; 0xf0]).expect("mapped");
        chat.gives_with(kernel, 11, &[], &[buffer(0, 0xf0, Write, false)], &[]);
        assert_eq!(memory(kernel, 0, 0xf0), [0; 0xf0]);
        for cmd in 1..=4 {
            let ev = session.event(kernel, cmd, &[]);
            assert!(!kernel.is_signalled(ev));
        }
        session.session.close(kernel);
        chat.all_tried(kernel);
    }
}
