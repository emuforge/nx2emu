# The services

A game asks the console's services for almost everything, by messages with a command's number.
nx2emu answers them itself, in `crates/nx2-services`. This page is written from the tables that also answer the
games and name the calls in the log, and a test fails when it is not current. To write it again:

```sh
NX2_WRITE_DOCS=1 cargo test -p nx2-services page
```

The numbers, names and layouts come from documented Switch/Switch 2 IPC interfaces; inferred entries are marked
as guesses. Nothing on this page was compared with a console.

| The answer | What it means |
|---|---|
| works | It does what the command is for, as far as this console has it: one player, no network, no add-ons, and UTC as its time zone. |
| fixed | It is a constant, or success with nothing done. |
| guess | What the command means is a guess too. |
| none | Only its name is known. It is logged once and answered with error 2010-0221, and with `strict` the machine has to stop there. |

A request with fewer bytes than the command's parameters is answered with error 2010-0202. Both of these errors
are from public descriptions of the message format.

## sm:

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Initialize | 0 | 0 | fixed |
| 1 | GetService | 8 | 0 | works |

None: 2 RegisterService, 3 UnregisterService, 4 DetachClient.

The same commands work in the shorter form of messages (TIPC).

## set

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetLanguageCode | 0 | 8 | works |
| 1 | GetAvailableLanguageCodes | 0 | 4 | works |
| 2 | MakeLanguageCode | 4 | 8 | works |
| 3 | GetAvailableLanguageCodeCount | 0 | 4 | works |
| 4 | GetRegionCode | 0 | 4 | works |
| 5 | GetAvailableLanguageCodes2 | 0 | 4 | works |
| 6 | GetAvailableLanguageCodeCount2 | 0 | 4 | works |
| 8 | GetQuestFlag | 0 | 1 | works |
| 11 | GetDeviceNickName | 0 | 0 | works |

None: 7 GetKeyCodeMap, 9 GetKeyCodeMap2, 10 GetFirmwareVersionForDebug, 12 GetKeyCodeMapByPort, 13 Unknown13, 14 Unknown14, 15 Unknown15, 16 Unknown16, 17 Unknown17.

## apm

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | OpenSession | 0 | 0 | works |
| 1 | GetPerformanceMode | 0 | 4 | works |
| 6 | IsCpuOverclockEnabled | 0 | 1 | fixed |

## apm:ISession

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | SetPerformanceConfiguration | 8 | 0 | works |
| 1 | GetPerformanceConfiguration | 4 | 4 | works |
| 2 | SetCpuOverclockEnabled | 1 | 0 | fixed |

## lm

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | OpenLogger | 0 | 0 | works |

## ILogger

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Log | 0 | 0 | works |
| 1 | SetDestination | 4 | 0 | works |

None: 2 TransmitHashedLog, 3 DevNotify, 11 Unknown11.

## time:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetStandardUserSystemClock | 0 | 0 | works |
| 1 | GetStandardNetworkSystemClock | 0 | 0 | works |
| 2 | GetStandardSteadyClock | 0 | 0 | works |
| 3 | GetTimeZoneService | 0 | 0 | works |
| 4 | GetStandardLocalSystemClock | 0 | 0 | works |
| 5 | GetEphemeralNetworkSystemClock | 0 | 0 | works |
| 20 | GetSharedMemoryNativeHandle | 0 | 0 | works |
| 50 | SetStandardSteadyClockInternalOffset | 8 | 0 | works |
| 51 | GetStandardSteadyClockRtcValue | 0 | 8 | works |
| 100 | IsStandardUserSystemClockAutomaticCorrectionEnabled | 0 | 1 | fixed |
| 101 | SetStandardUserSystemClockAutomaticCorrectionEnabled | 1 | 0 | works |
| 102 | GetStandardUserSystemClockInitialYear | 0 | 4 | fixed |
| 200 | IsStandardNetworkSystemClockAccuracySufficient | 0 | 1 | fixed |
| 201 | GetStandardUserSystemClockAutomaticCorrectionUpdatedTime | 0 | 24 | works |
| 300 | CalculateMonotonicSystemClockBaseTimePoint | 32 | 8 | works |
| 400 | GetClockSnapshot | 1 | 0 | works |
| 401 | GetClockSnapshotFromSystemClockContext | 72 | 0 | works |
| 500 | CalculateStandardUserSystemClockDifferenceByUser | 0 | 8 | works |
| 501 | CalculateSpanBetween | 0 | 8 | works |

## ISystemClock

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetCurrentTime | 0 | 8 | works |
| 1 | SetCurrentTime | 8 | 0 | works |
| 2 | GetSystemClockContext | 0 | 32 | works |
| 3 | SetSystemClockContext | 32 | 0 | works |
| 4 | GetOperationEventReadableHandle | 0 | 0 | works |

## ISteadyClock

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetCurrentTimePoint | 0 | 24 | works |
| 2 | GetTestOffset | 0 | 8 | fixed |
| 3 | SetTestOffset | 8 | 0 | works |
| 100 | GetRtcValue | 0 | 8 | works |
| 101 | IsRtcResetDetected | 0 | 1 | works |
| 102 | GetSetupResultValue | 0 | 4 | works |
| 200 | GetInternalOffset | 0 | 8 | works |

## ITimeZoneService

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetDeviceLocationName | 0 | 36 | works |
| 1 | SetDeviceLocationName | 36 | 0 | works |
| 2 | GetTotalLocationNameCount | 0 | 4 | works |
| 3 | LoadLocationNameList | 4 | 4 | works |
| 4 | LoadTimeZoneRule | 36 | 0 | works |
| 6 | GetDeviceLocationNameAndUpdatedTime | 0 | 64 | works |
| 7 | SetDeviceLocationNameWithTimeZoneRule | 36 | 0 | works |
| 8 | ParseTimeZoneBinary | 0 | 0 | works |
| 20 | GetDeviceLocationNameOperationEventReadableHandle | 0 | 0 | works |
| 100 | ToCalendarTime | 8 | 32 | works |
| 101 | ToCalendarTimeWithMyRule | 8 | 32 | works |
| 201 | ToPosixTime | 8 | 4 | works |
| 202 | ToPosixTimeWithMyRule | 8 | 4 | works |

None: 5 GetTimeZoneRuleVersion.

## appletOE

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | OpenApplicationProxy | 8 | 0 | works |
| 10 | OpenApplicationProxy (Switch 2) | 8 | 0 | works |

None: 2000 Unknown2000.

## IApplicationProxy

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetCommonStateGetter | 0 | 0 | works |
| 1 | GetSelfController | 0 | 0 | works |
| 2 | GetWindowController | 0 | 0 | works |
| 3 | GetAudioController | 0 | 0 | works |
| 4 | GetDisplayController | 0 | 0 | works |
| 10 | GetProcessWindingController | 0 | 0 | works |
| 11 | GetLibraryAppletCreator | 0 | 0 | works |
| 20 | GetApplicationFunctions | 0 | 0 | works |
| 40 | Nx2Getter40 | 0 | 0 | guess |
| 50 | Nx2Getter50 | 0 | 0 | guess |
| 60 | GetGraphicsScaleController (Switch 2) | 0 | 0 | guess |
| 70 | Nx2Getter70 | 0 | 0 | guess |
| 80 | Nx2Getter80 | 0 | 0 | guess |
| 90 | Nx2Getter90 | 0 | 0 | guess |
| 1000 | GetDebugFunctions | 0 | 0 | works |

## ICommonStateGetter

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetEventHandle | 0 | 0 | works |
| 1 | ReceiveMessage | 0 | 4 | works |
| 5 | GetOperationMode | 0 | 1 | works |
| 6 | GetPerformanceMode | 0 | 4 | works |
| 8 | GetBootMode | 0 | 1 | fixed |
| 9 | GetCurrentFocusState | 0 | 1 | works |
| 10 | RequestToAcquireSleepLock | 0 | 0 | works |
| 11 | ReleaseSleepLock | 0 | 0 | works |
| 12 | ReleaseSleepLockTransiently | 0 | 0 | works |
| 13 | GetAcquiredSleepLockEvent | 0 | 0 | works |
| 30 | GetHomeButtonReaderLockAccessor | 0 | 0 | works |
| 31 | GetReaderLockAccessorEx | 4 | 0 | works |
| 32 | GetWriterLockAccessorEx | 4 | 0 | works |
| 50 | IsVrModeEnabled | 0 | 1 | works |
| 51 | SetVrModeEnabled | 1 | 0 | works |
| 52 | SetLcdBacklighOffEnabled | 1 | 0 | fixed |
| 53 | BeginVrModeEx | 0 | 0 | works |
| 54 | EndVrModeEx | 0 | 0 | works |
| 55 | IsInControllerFirmwareUpdateSection | 0 | 1 | fixed |
| 60 | GetDefaultDisplayResolution | 0 | 8 | works |
| 61 | GetDefaultDisplayResolutionChangeEvent | 0 | 0 | works |
| 62 | GetHdcpAuthenticationState | 0 | 4 | fixed |
| 63 | GetHdcpAuthenticationStateChangeEvent | 0 | 0 | fixed |
| 66 | SetCpuBoostMode | 4 | 0 | works |
| 68 | GetBuiltInDisplayType | 0 | 4 | fixed |
| 80 | PerformSystemButtonPressingIfInFocus | 4 | 0 | fixed |
| 100 | SetHandlingHomeButtonShortPressedEnabled | 1 | 0 | fixed |
| 120 | GetAppletLaunchedHistory | 0 | 4 | works |
| 130 | EnableStartupLogoDisappearedMessage | 0 | 0 | works |
| 200 | GetOperationModeSystemInfo | 0 | 4 | fixed |
| 300 | GetSettingsPlatformRegion | 0 | 4 | fixed |
| 610 | Unknown610 | 8 | 0 | guess |
| 611 | Unknown611 | 1 | 0 | guess |
| 900 | SetRequestExitToLibraryAppletAtExecuteNextProgramEnabled | 0 | 0 | fixed |
| 1000 | BeginVrMode3d | 0 | 0 | works |
| 1001 | EndVrMode3d | 0 | 0 | works |
| 1002 | IsVrModeEnabled3d | 0 | 1 | works |
| 1003 | GetVrLaboGoggleViewport | 0 | 16 | fixed |
| 1004 | GetPanelPhysicalSizeForSpecificTitle | 0 | 8 | fixed |
| 1005 | GetPanelResolutionForSpecificTitle | 0 | 8 | fixed |

None: 2 GetThisAppletKind, 3 AllowToEnterSleep, 4 DisallowToEnterSleep, 7 GetCradleStatus, 14 GetWakeupCount, 15 Unknown15, 20 PushToGeneralChannel, 40 GetCradleFwVersion, 59 SetVrPositionForDebug, 64 SetTvPowerStateMatchingMode, 65 GetApplicationIdByContentActionName, 67 CancelCpuBoostMode, 90 SetPerformanceConfigurationChangedNotification, 91 GetCurrentPerformanceConfiguration, 110 OpenMyGpuErrorHandler, 310 Unknown310, 320 Unknown320, 400 ActivateMigrationService, 401 DeactivateMigrationService, 500 DisableSleepTillShutdown, 501 SuppressDisablingSleepTemporarily, 502 IsSleepEnabled, 503 IsDisablingSleepSuppressed, 600 SetHidInputMagnificationForApplication, 650 Unknown650, 651 Unknown651, 910 GetLaunchRequiredTick, 2000 Unknown2000, 2010 Unknown2010.

## ILockAccessor

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 1 | TryLock | 1 | 1 | works |
| 2 | Unlock | 0 | 0 | works |
| 3 | GetEvent | 0 | 0 | works |
| 4 | IsLocked | 0 | 1 | works |

## ISelfController

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Exit | 0 | 0 | works |
| 1 | LockExit | 0 | 0 | works |
| 2 | UnlockExit | 0 | 0 | works |
| 3 | EnterFatalSection | 0 | 0 | works |
| 4 | LeaveFatalSection | 0 | 0 | works |
| 9 | GetLibraryAppletLaunchableEvent | 0 | 0 | works |
| 10 | SetScreenShotPermission | 4 | 0 | fixed |
| 11 | SetOperationModeChangedNotification | 1 | 0 | works |
| 12 | SetPerformanceModeChangedNotification | 1 | 0 | works |
| 13 | SetFocusHandlingMode | 3 | 0 | works |
| 14 | SetRestartMessageEnabled | 1 | 0 | works |
| 15 | SetScreenShotAppletIdentityInfo | 16 | 0 | fixed |
| 16 | SetOutOfFocusSuspendingEnabled | 1 | 0 | works |
| 19 | SetAlbumImageOrientation | 4 | 0 | fixed |
| 50 | SetHandlesRequestToDisplay | 1 | 0 | fixed |
| 51 | ApproveToDisplay | 0 | 0 | fixed |
| 60 | OverrideAutoSleepTimeAndDimmingTime | 16 | 0 | fixed |
| 61 | SetMediaPlaybackState | 1 | 0 | fixed |
| 62 | SetIdleTimeDetectionExtension | 4 | 0 | works |
| 63 | GetIdleTimeDetectionExtension | 0 | 4 | works |
| 65 | ReportUserIsActive | 0 | 0 | fixed |
| 67 | IsIlluminanceAvailable | 0 | 1 | fixed |
| 68 | SetAutoSleepDisabled | 1 | 0 | works |
| 69 | IsAutoSleepDisabled | 0 | 1 | works |
| 72 | SetInputDetectionPolicy | 4 | 0 | fixed |
| 90 | GetAccumulatedSuspendedTickValue | 0 | 8 | fixed |
| 91 | GetAccumulatedSuspendedTickChangedEvent | 0 | 0 | fixed |
| 100 | SetAlbumImageTakenNotificationEnabled | 1 | 0 | fixed |
| 120 | SaveCurrentScreenshot | 4 | 0 | fixed |
| 130 | SetRecordVolumeMuted | 1 | 0 | fixed |
| 230 | Unknown230 | 4 | 2 | guess |
| 240 | Unknown240 | 4 | 0 | guess |
| 1000 | GetDebugStorageChannel | 0 | 0 | fixed |
| 2000 | GetGraphicsSystemSession (Switch 2) | 0 | 0 | guess |
| 2100 | Unknown2100 (guessed) | 0 | 128 | guess |
| 2200 | Unknown2200 (guessed) | 0 | 128 | guess |
| 2300 | Unknown2300 (guessed) | 0 | 128 | guess |
| 2400 | Unknown2400 (guessed) | 0 | 128 | guess |
| 2401 | Unknown2401 (guessed) | 0 | 128 | guess |
| 2402 | Unknown2402 (guessed) | 0 | 128 | guess |

None: 17 SetControllerFirmwareUpdateSection, 18 SetRequiresCaptureButtonShortPressedMessage, 20 SetDesirableKeyboardLayout, 21 GetScreenShotProgramId, 22 Unknown22, 23 Unknown23, 24 Unknown24, 40 CreateManagedDisplayLayer, 41 IsSystemBufferSharingEnabled, 42 GetSystemSharedLayerHandle, 43 GetSystemSharedBufferHandle, 44 CreateManagedDisplaySeparableLayer, 45 SetManagedDisplayLayerSeparationMode, 46 SetRecordingLayerCompositionEnabled, 64 SetInputDetectionSourceSet, 66 GetCurrentIlluminance, 70 ReportMultimediaError, 71 GetCurrentIlluminanceEx, 73 Unknown73, 80 SetWirelessPriorityMode, 110 SetApplicationAlbumUserData, 200 Unknown200, 210 Unknown210, 211 Unknown211, 220 Unknown220, 221 Unknown221.

## IDebugStorageChannel

Nothing is answered yet.

## IWindowController

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 1 | GetAppletResourceUserId | 0 | 8 | works |
| 2 | GetAppletResourceUserIdOfCallerApplet | 0 | 8 | works |
| 10 | AcquireForegroundRights | 0 | 0 | fixed |
| 11 | ReleaseForegroundRights | 0 | 0 | fixed |
| 12 | RejectToChangeIntoBackground | 0 | 0 | fixed |
| 20 | SetAppletWindowVisibility | 1 | 0 | fixed |
| 21 | SetAppletGpuTimeSlice | 8 | 0 | fixed |

None: 0 CreateWindow.

## IAudioController

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | SetExpectedMasterVolume | 8 | 0 | works |
| 1 | GetMainAppletExpectedMasterVolume | 0 | 4 | works |
| 2 | GetLibraryAppletExpectedMasterVolume | 0 | 4 | works |
| 3 | ChangeMainAppletMasterVolume | 16 | 0 | works |
| 4 | SetTransparentVolumeRate | 4 | 0 | fixed |

None: 5 Unknown5.

## IDisplayController

Nothing is answered yet.

None: 0 GetLastForegroundCaptureImage, 1 UpdateLastForegroundCaptureImage, 2 GetLastApplicationCaptureImage, 3 GetCallerAppletCaptureImage, 4 UpdateCallerAppletCaptureImage, 5 GetLastForegroundCaptureImageEx, 6 GetLastApplicationCaptureImageEx, 7 GetCallerAppletCaptureImageEx, 8 TakeScreenShotOfOwnLayer, 9 CopyBetweenCaptureBuffers, 10 AcquireLastApplicationCaptureBuffer, 11 ReleaseLastApplicationCaptureBuffer, 12 AcquireLastForegroundCaptureBuffer, 13 ReleaseLastForegroundCaptureBuffer, 14 AcquireCallerAppletCaptureBuffer, 15 ReleaseCallerAppletCaptureBuffer, 16 AcquireLastApplicationCaptureBufferEx, 17 AcquireLastForegroundCaptureBufferEx, 18 AcquireCallerAppletCaptureBufferEx, 19 Unknown19, 20 ClearCaptureBuffer, 21 ClearAppletTransitionBuffer, 22 AcquireLastApplicationCaptureSharedBuffer, 23 ReleaseLastApplicationCaptureSharedBuffer, 24 AcquireLastForegroundCaptureSharedBuffer, 25 ReleaseLastForegroundCaptureSharedBuffer, 26 AcquireCallerAppletCaptureSharedBuffer, 27 ReleaseCallerAppletCaptureSharedBuffer, 28 TakeScreenShotOfOwnLayerEx.

## IProcessWindingController

Nothing is answered yet.

None: 0 GetLaunchReason, 11 OpenCallingLibraryApplet, 21 PushContext, 22 PopContext, 23 CancelWindingReservation, 30 WindAndDoReserved, 40 ReserveToStartAndWaitAndUnwindThis, 41 ReserveToStartAndWait.

## ILibraryAppletCreator

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | CreateLibraryApplet | 8 | 0 | works |
| 1 | TerminateAllLibraryApplets | 0 | 0 | fixed |
| 2 | AreAnyLibraryAppletsLeft | 0 | 1 | works |
| 3 | CreateLibraryAppletEx | 16 | 0 | works |
| 10 | CreateStorage | 8 | 0 | works |
| 11 | CreateTransferMemoryStorage | 16 | 0 | works |
| 12 | CreateHandleStorage | 8 | 0 | works |

## ILibraryAppletAccessor

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetAppletStateChangedEvent | 0 | 0 | works |
| 1 | IsCompleted | 0 | 1 | works |
| 10 | Start | 0 | 0 | works |
| 20 | RequestExit | 0 | 0 | works |
| 25 | Terminate | 0 | 0 | works |
| 30 | GetResult | 0 | 0 | fixed |
| 60 | PresetLibraryAppletGpuTimeSliceZero | 0 | 0 | fixed |
| 90 | Unknown90 | 0 | 0 | guess |
| 100 | PushInData | 0 | 0 | works |
| 101 | PopOutData | 0 | 0 | works |
| 102 | PushExtraStorage | 0 | 0 | works |
| 103 | PushInteractiveInData | 0 | 0 | works |
| 104 | PopInteractiveOutData | 0 | 0 | works |
| 105 | GetPopOutDataEvent | 0 | 0 | works |
| 106 | GetPopInteractiveOutDataEvent | 0 | 0 | works |
| 110 | NeedsToExitProcess | 0 | 1 | fixed |
| 120 | GetLibraryAppletInfo | 0 | 8 | works |
| 160 | GetIndirectLayerConsumerHandle | 0 | 8 | fixed |
| 170 | Unknown170 | 0 | 0 | guess |

None: 50 SetOutOfFocusApplicationSuspendingEnabled, 80 RequestForLibraryAppletToGetForeground, 81 GetCurrentChildLibraryApplet, 150 RequestForAppletToGetForeground.

## IStorage

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Open | 0 | 0 | works |

None: 1 OpenTransferStorage.

## IStorageAccessor

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetSize | 0 | 8 | works |
| 10 | Write | 8 | 0 | works |
| 11 | Read | 8 | 0 | works |

## IApplicationFunctions

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 1 | PopLaunchParameter | 4 | 0 | works |
| 20 | EnsureSaveData | 16 | 8 | works |
| 21 | GetDesiredLanguage | 0 | 8 | works |
| 22 | SetTerminateResult | 4 | 0 | works |
| 23 | GetDisplayVersion | 0 | 16 | works |
| 25 | ExtendSaveData | 40 | 8 | works |
| 26 | GetSaveDataSize | 24 | 16 | works |
| 27 | CreateCacheStorage | 24 | 16 | works |
| 28 | GetSaveDataSizeMax | 0 | 16 | fixed |
| 29 | GetCacheStorageMax | 0 | 16 | works |
| 30 | BeginBlockingHomeButtonShortAndLongPressed | 8 | 0 | fixed |
| 31 | EndBlockingHomeButtonShortAndLongPressed | 0 | 0 | fixed |
| 32 | BeginBlockingHomeButton | 8 | 0 | fixed |
| 33 | EndBlockingHomeButton | 0 | 0 | fixed |
| 40 | NotifyRunning | 0 | 1 | works |
| 50 | GetPseudoDeviceId | 0 | 16 | fixed |
| 60 | SetMediaPlaybackStateForApplication | 1 | 0 | fixed |
| 65 | IsGamePlayRecordingSupported | 0 | 1 | works |
| 66 | InitializeGamePlayRecording | 8 | 0 | fixed |
| 67 | SetGamePlayRecordingState | 4 | 0 | fixed |
| 90 | EnableApplicationCrashReport | 1 | 0 | fixed |
| 100 | InitializeApplicationCopyrightFrameBuffer | 16 | 0 | fixed |
| 101 | SetApplicationCopyrightImage | 20 | 0 | fixed |
| 102 | SetApplicationCopyrightVisibility | 1 | 0 | fixed |
| 110 | QueryApplicationPlayStatistics | 0 | 4 | fixed |
| 111 | QueryApplicationPlayStatisticsByUid | 16 | 4 | fixed |
| 121 | ClearUserChannel | 0 | 0 | fixed |
| 123 | GetPreviousProgramIndex | 0 | 4 | works |
| 130 | GetGpuErrorDetectedSystemEvent | 0 | 0 | works |
| 140 | GetFriendInvitationStorageChannelEvent | 0 | 0 | works |
| 141 | TryPopFromFriendInvitationStorageChannel | 0 | 0 | works |
| 150 | GetNotificationStorageChannelEvent | 0 | 0 | works |
| 160 | GetHealthWarningDisappearedSystemEvent | 0 | 0 | works |
| 210 | GetOperationModeRefreshEvent (guessed) | 0 | 0 | guess |
| 320 | Unknown320 | 0 | 2 | guess |
| 321 | Unknown321 | 0 | 1 | guess |
| 330 | Unknown330 | 0 | 1 | guess |
| 1001 | PrepareForJit | 0 | 0 | fixed |

None: 0 Unknown0, 10 CreateApplicationAndPushAndRequestToStart, 11 CreateApplicationAndPushAndRequestToStartForQuest, 12 CreateApplicationAndRequestToStart, 13 CreateApplicationAndRequestToStartForQuest, 14 CreateApplicationWithAttributeAndPushAndRequestToStartForQuest, 15 CreateApplicationWithAttributeAndRequestToStartForQuest, 24 GetLaunchStorageInfoForDebug, 34 SelectApplicationLicense, 35 GetDeviceSaveDataSizeMax, 36 GetLimitedApplicationLicense, 37 GetLimitedApplicationLicenseUpgradableEvent, 68 RequestFlushGamePlayingMovieForDebug, 70 RequestToShutdown, 71 RequestToReboot, 72 RequestToSleep, 80 ExitAndRequestToShowThanksMessage, 112 Unknown112, 113 Unknown113, 120 ExecuteProgram, 122 UnpopToUserChannel, 124 EnableApplicationAllThreadDumpOnCrash, 131 SetDelayTimeToAbortOnGpuError, 151 TryPopFromNotificationStorageChannel, 170 SetHdcpAuthenticationActivated, 180 GetLaunchRequiredVersion, 181 UpgradeLaunchRequiredVersion, 190 SendServerMaintenanceOverlayNotification, 200 GetLastApplicationExitReason, 220 Unknown220, 230 Unknown230, 300 CreateMovieWriter, 310 Unknown310, 500 StartContinuousRecordingFlushForDebug, 1000 CreateMovieMaker, 2000 Unknown2000.

## IGraphicsScaleController (guessed)

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 10 | GetCurrentGraphicsScale (guessed) | 0 | 12 | guess |
| 1050 | SetGraphicsScaleChangedNotificationEnabled (guessed) | 1 | 0 | guess |

## IDebugFunctions

Nothing is answered yet.

None: 0 NotifyMessageToHomeMenuForDebug, 1 OpenMainApplication, 10 PerformSystemButtonPressing, 20 InvalidateTransitionLayer, 30 RequestLaunchApplicationWithUserAndArgumentForDebug, 31 RequestLaunchApplicationByApplicationLaunchInfoForDebug, 40 GetAppletResourceUsageInfo, 50 AddSystemProgramIdAndAppletIdForDebug, 51 AddOperationConfirmedLibraryAppletIdForDebug, 100 SetCpuBoostModeForApplet, 101 CancelCpuBoostModeForApplet, 110 PushToAppletBoundChannelForDebug, 111 TryPopFromAppletBoundChannelForDebug, 120 AlarmSettingNotificationEnableAppEventReserve, 121 AlarmSettingNotificationDisableAppEventReserve, 122 AlarmSettingNotificationPushAppEventNotify, 130 FriendInvitationSetApplicationParameter, 131 FriendInvitationClearApplicationParameter, 132 FriendInvitationPushApplicationParameter, 140 RestrictPowerOperationForSecureLaunchModeForDebug, 200 CreateFloatingLibraryAppletAccepterForDebug, 300 TerminateAllRunningApplicationsForDebug, 900 GetGrcProcessLaunchedSystemEvent.

## ectx:aw

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | CreateContextRegistrar | 0 | 0 | works |

None: 1 CommitContext.

## IContextRegistrar

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Complete | 4 | 4 | guess |

## acc:u0

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetUserCount | 0 | 4 | works |
| 1 | GetUserExistence | 16 | 1 | works |
| 2 | ListAllUsers | 0 | 0 | works |
| 3 | ListOpenUsers | 0 | 0 | works |
| 4 | GetLastOpenedUser | 0 | 16 | works |
| 5 | GetProfile | 16 | 0 | works |
| 50 | IsUserRegistrationRequestPermitted | 0 | 1 | fixed |
| 51 | TrySelectUserWithoutInteractionDeprecated | 1 | 16 | works |
| 52 | TrySelectUserWithoutInteraction | 1 | 16 | works |
| 60 | ListOpenContextStoredUsers | 0 | 0 | works |
| 100 | InitializeApplicationInfo | 8 | 0 | fixed |
| 101 | GetBaasAccountManagerForApplication | 16 | 0 | works |
| 131 | ListOpenContextStoredUsers | 0 | 0 | works |
| 140 | InitializeApplicationInfoRestricted | 8 | 0 | fixed |
| 141 | ListQualifiedUsers | 0 | 0 | works |
| 150 | IsUserAccountSwitchLocked | 0 | 1 | works |
| 160 | InitializeApplicationInfoV2 | 8 | 0 | fixed |

None: 6 GetProfileDigest, 99 DebugActivateOpenContextRetention, 102 AuthenticateApplicationAsync, 103 CheckNetworkServiceAvailabilityAsync, 110 StoreSaveDataThumbnail, 111 ClearSaveDataThumbnail, 120 CreateGuestLoginRequest, 130 LoadOpenContext.

## IProfile

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Get | 0 | 56 | works |
| 1 | GetBase | 0 | 56 | works |

None: 10 GetImageSize, 11 LoadImage, 20 Unknown20, 21 Unknown21, 30 Unknown30.

## IManagerForApplication

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | CheckAvailability | 0 | 0 | fixed |
| 1 | GetAccountId | 0 | 8 | fixed |
| 160 | StoreOpenContext | 0 | 0 | fixed |
| 170 | LoadNetworkServiceLicenseKindAsync | 0 | 0 | works |

None: 2 EnsureIdTokenCacheAsync, 3 LoadIdTokenCacheDeprecated, 4 LoadIdTokenCache, 130 GetNintendoAccountUserResourceCacheForApplication, 136 GetNintendoAccountUserResourceCache, 150 CreateAuthorizationRequest.

## IAsyncNetworkServiceLicenseKindContext

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetSystemEvent | 0 | 0 | works |
| 1 | Cancel | 0 | 0 | works |
| 2 | HasDone | 0 | 1 | works |
| 3 | GetResult | 0 | 0 | works |
| 100 | GetNetworkServiceLicenseKind | 0 | 4 | works |

## aoc:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 2 | CountAddOnContent | 8 | 4 | works |
| 3 | ListAddOnContent | 16 | 4 | works |
| 5 | GetAddOnContentBaseId | 8 | 8 | works |
| 7 | PrepareAddOnContent | 16 | 0 | fixed |
| 8 | GetAddOnContentListChangedEvent | 0 | 0 | works |
| 10 | GetAddOnContentListChangedEventWithProcessId | 8 | 0 | works |
| 11 | NotifyMountAddOnContent | 0 | 0 | fixed |
| 12 | NotifyUnmountAddOnContent | 0 | 0 | fixed |
| 50 | CheckAddOnContentMountStatus | 0 | 0 | fixed |
| 100 | CreateEcPurchasedEventManager | 0 | 0 | works |
| 101 | CreatePermanentEcPurchasedEventManager | 0 | 0 | works |

None: 0 CountAddOnContentByApplicationId, 1 ListAddOnContentByApplicationId, 4 GetAddOnContentBaseIdByApplicationId, 6 PrepareAddOnContentByApplicationId, 9 GetAddOnContentLostErrorCode, 13 IsAddOnContentMountedForDebug, 110 CreateContentsServiceManager, 200 SetRequiredAddOnContentsOnContentsAvailabilityTransition, 300 SetupHostAddOnContent, 301 GetRegisteredAddOnContentPath, 302 UpdateCachedList.

## IPurchaseEventManager

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | SetDefaultDeliveryTarget | 8 | 0 | fixed |
| 1 | SetDeliveryTarget | 8 | 0 | fixed |
| 2 | GetPurchasedEvent | 0 | 0 | works |
| 3 | PopPurchasedProductInfo | 0 | 0 | works |
| 4 | PopPurchasedProductInfoWithUid | 0 | 0 | works |

## nifm:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 4 | CreateGeneralServiceOld | 0 | 0 | works |
| 5 | CreateGeneralService | 8 | 0 | works |

## IGeneralService

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 1 | GetClientId | 0 | 0 | fixed |
| 4 | CreateRequest | 4 | 0 | works |
| 12 | GetCurrentIpAddress | 0 | 4 | fixed |
| 15 | GetCurrentIpConfigInfo | 0 | 22 | fixed |
| 17 | IsWirelessCommunicationEnabled | 0 | 1 | works |
| 18 | GetInternetConnectionStatus | 0 | 3 | works |
| 20 | IsEthernetCommunicationEnabled | 0 | 1 | works |
| 21 | IsAnyInternetRequestAccepted | 0 | 1 | works |
| 22 | IsAnyForegroundRequestAccepted | 0 | 1 | works |
| 25 | GetSsidListVersion | 0 | 4 | fixed |
| 33 | ConfirmSystemAvailability | 0 | 0 | fixed |
| 34 | SetBackgroundRequestEnabled | 0 | 0 | fixed |
| 101 | Unknown101 (guessed) | 0 | 128 | guess |

None: 2 CreateScanRequest, 5 GetCurrentNetworkProfile, 6 EnumerateNetworkInterfaces, 7 EnumerateNetworkProfiles, 8 GetNetworkProfile, 9 SetNetworkProfile, 10 RemoveNetworkProfile, 11 GetScanDataOld, 13 GetCurrentAccessPointOld, 14 CreateTemporaryNetworkProfile, 16 SetWirelessCommunicationEnabled, 19 SetEthernetCommunicationEnabled, 23 PutToSleep, 24 WakeUp, 26 SetExclusiveClient, 27 GetDefaultIpSetting, 28 SetDefaultIpSetting, 29 SetWirelessCommunicationEnabledForTest, 30 SetEthernetCommunicationEnabledForTest, 31 GetTelemetorySystemEventReadableHandle, 32 GetTelemetryInfo, 35 GetScanData, 36 GetCurrentAccessPoint, 37 Shutdown, 38 GetAllowedChannels, 39 NotifyApplicationSuspended, 40 SetAcceptableNetworkTypeFlag, 41 GetAcceptableNetworkTypeFlag, 42 NotifyConnectionStateChanged, 43 SetWowlDelayedWakeTime, 44 IsWiredConnectionAvailable, 45 IsNetworkEmulationFeatureEnabled, 46 SelectActiveNetworkEmulationProfileIdForDebug, 47 GetScanData, 50 IsRewriteFeatureEnabled, 51 CreateRewriteRule, 52 DestroyRewriteRule.

## IRequest

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetRequestState | 0 | 4 | works |
| 1 | GetResult | 0 | 0 | works |
| 2 | GetSystemEventReadableHandles | 0 | 0 | works |
| 3 | Cancel | 0 | 0 | fixed |
| 4 | Submit | 0 | 0 | works |
| 6 | SetRequirementPreset | 4 | 0 | fixed |
| 11 | SetConnectionConfirmationOption | 1 | 0 | fixed |
| 21 | GetAppletInfo | 0 | 12 | fixed |

None: 5 SetRequirement, 8 SetPriority, 9 SetNetworkProfileId, 10 SetRejectable, 12 SetPersistent, 13 SetInstant, 14 SetSustainable, 15 SetRawPriority, 16 SetGreedy, 17 SetSharable, 18 SetRequirementByRevision, 19 GetRequirement, 20 GetRevision, 22 GetAdditionalInfo, 23 SetKeptInSleep, 24 RegisterSocketDescriptor, 25 UnregisterSocketDescriptor, 26 GetNetworkAccessStatus.

## prepo:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 10100 | SaveReportOld | 8 | 0 | works |
| 10101 | SaveReportWithUserOld | 24 | 0 | works |
| 10102 | SaveReportOld2 | 8 | 0 | works |
| 10103 | SaveReportWithUserOld2 | 24 | 0 | works |
| 10104 | SaveReportOld3 | 8 | 0 | works |
| 10105 | SaveReportWithUserOld3 | 24 | 0 | works |
| 10106 | SaveReport | 8 | 0 | works |
| 10107 | SaveReportWithUser | 24 | 0 | works |
| 10200 | RequestImmediateTransmission | 0 | 0 | fixed |
| 10300 | GetTransmissionStatus | 0 | 4 | fixed |
| 10400 | GetSystemSessionId | 0 | 8 | fixed |
| 10500 | Unknown10500 | 0 | 0 | guess |

None: 20100 SaveSystemReport, 20101 SaveSystemReportWithUser, 20102 SaveSystemReport, 20103 SaveSystemReportWithUser, 20200 SetOperationMode, 30100 ClearStorage, 30200 ClearStatistics, 30300 GetStorageUsage, 30400 GetStatistics, 30401 GetThroughputHistory, 30500 GetLastUploadError, 30600 GetApplicationUploadSummary, 40100 IsUserAgreementCheckEnabled, 40101 SetUserAgreementCheckEnabled, 50100 ReadAllApplicationReportFiles, 90100 ReadAllReportFiles, 90101 Unknown90101, 90102 Unknown90102, 90200 GetStatistics, 90201 GetThroughputHistory, 90300 GetLastUploadError.

## prepo:IAsyncContext

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetSystemEvent | 0 | 0 | works |
| 1 | Cancel | 0 | 0 | works |
| 2 | Done | 0 | 4 | guess |
| 3 | Done | 0 | 4 | guess |

## friend:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | CreateFriendService | 0 | 0 | works |
| 1 | CreateNotificationService | 16 | 0 | works |

None: 2 CreateDaemonSuspendSessionService.

## IFriendService

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetCompletionEvent | 0 | 0 | works |
| 1 | Cancel | 0 | 0 | works |
| 10100 | GetFriendListIds | 40 | 4 | works |
| 10101 | GetFriendList | 40 | 4 | works |
| 10120 | CheckFriendListAvailability | 16 | 1 | fixed |
| 10400 | GetBlockedUserListIds | 0 | 4 | works |
| 10420 | CheckBlockedUserListAvailability | 16 | 1 | fixed |
| 10601 | DeclareCloseOnlinePlaySession | 16 | 0 | fixed |
| 10610 | UpdateUserPresence | 0 | 0 | fixed |
| 10700 | GetPlayHistoryRegistrationKey | 24 | 0 | fixed |
| 20100 | GetFriendCount | 16 | 4 | works |
| 20101 | GetNewlyFriendCount | 16 | 4 | works |
| 20200 | GetReceivedFriendRequestCount | 16 | 8 | works |
| 22010 | GetReceivedFriendInvitationCountCache | 0 | 4 | works |

None: 10102 UpdateFriendInfo, 10110 GetFriendProfileImage, 10111 GetFriendProfileImageWithImageSize, 10121 EnsureFriendListAvailable, 10200 SendFriendRequestForApplication, 10211 AddFacedFriendRequestForApplication, 10421 EnsureBlockedUserListAvailable, 10500 GetProfileList, 10501 GetProfileListV2, 10600 DeclareOpenOnlinePlaySession, 10701 GetPlayHistoryRegistrationKeyWithNetworkServiceAccountId, 10702 AddPlayHistory, 11000 GetProfileImageUrl, 11001 GetProfileImageUrlV2, 20102 GetFriendDetailedInfo, 20103 SyncFriendList, 20104 RequestSyncFriendList, 20105 GetFriendListForViewerV1, 20106 UpdateFriendInfoForViewerV1, 20107 GetFriendDetailedInfoV2, 20108 GetFriendListForViewerV2, 20109 UpdateFriendInfoForViewerV2, 20110 LoadFriendSettingV1, 20111 LoadFriendSettingV2, 20201 GetFriendRequestListV1, 20202 GetFriendRequestListV2, 20203 GetFriendRequestReceivedNotificationCount, 20300 GetFriendCandidateList, 20301 GetNintendoNetworkIdInfo, 20302 GetSnsAccountLinkage, 20303 GetSnsAccountProfile, 20304 GetSnsAccountFriendList, 20400 GetBlockedUserListV1, 20401 SyncBlockedUserList, 20402 GetBlockedUserListV2, 20500 GetProfileExtraListV1, 20501 GetRelationship, 20502 GetProfileExtraListV2, 20600 GetUserPresenceViewV1, 20601 GetUserPresenceViewV2, 20700 GetPlayHistoryListV1, 20701 GetPlayHistoryStatistics, 20702 GetPlayHistoryListV2, 20800 LoadUserSettingV1, 20801 SyncUserSetting, 20802 LoadUserSettingV2, 20900 RequestListSummaryOverlayNotification, 21000 GetExternalApplicationCatalog, 22000 GetReceivedFriendInvitationListV1, 22001 GetReceivedFriendInvitationDetailedInfoV1, 22002 GetReceivedFriendInvitationListV2, 22003 GetReceivedFriendInvitationDetailedInfoV2, 30100 DropFriendNewlyFlags, 30101 DeleteFriend, 30110 DropFriendNewlyFlag, 30120 ChangeFriendFavoriteFlag, 30121 ChangeFriendOnlineNotificationFlag, 30130 SetFriendNote, 30131 RequestUploadPendingNote, 30190 RequestSyncLocalUpdates, 30200 SendFriendRequest, 30201 SendFriendRequestWithApplicationInfoV1, 30202 CancelFriendRequest, 30203 AcceptFriendRequest, 30204 RejectFriendRequest, 30205 ReadFriendRequest, 30210 GetFacedFriendRequestRegistrationKey, 30211 AddFacedFriendRequest, 30212 CancelFacedFriendRequest, 30213 GetFacedFriendRequestProfileImage, 30214 GetFacedFriendRequestProfileImageFromPath, 30215 SendFriendRequestWithExternalApplicationCatalogId, 30216 ResendFacedFriendRequest, 30217 SendFriendRequestWithNintendoNetworkIdInfo, 30218 SendFriendRequestWithApplicationInfoV2, 30300 GetSnsAccountLinkPageUrl, 30301 UnlinkSnsAccount, 30400 BlockUser, 30401 BlockUserWithApplicationInfoV1, 30402 UnblockUser, 30403 BlockUserWithApplicationInfoV2, 30500 GetProfileExtraFromFriendCodeV1, 30501 GetProfileExtraFromFriendCodeV2, 30700 DeletePlayHistory, 30701 AddPlayHistoryWithApplication, 30810 ChangePresencePermission, 30811 ChangeFriendRequestReception, 30812 ChangePlayLogPermission, 30820 IssueFriendCode, 30830 ClearPlayLog, 30900 SendFriendInvitationV1, 30901 SendFriendInvitationV2, 30910 ReadFriendInvitation, 30911 ReadAllFriendInvitations, 31000 OpenUser, 40100 DeleteFriendListCache, 40400 DeleteBlockedUserListCache, 49900 DeleteNetworkServiceAccountCache.

## INotificationService

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetEvent | 0 | 0 | works |
| 1 | Clear | 0 | 0 | works |
| 2 | Pop | 0 | 16 | works |

## chat:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | OpenSession | 0 | 0 | works |
| 1 | OpenSessionWithArg | 0 | 0 | works |
| 2 | OpenUserLayoutCustomizationShimScopedObject | 0 | 0 | fixed |
| 3 | OpenVirtualCameraShimScopedObject | 0 | 0 | fixed |
| 4 | OpenUserSelectiveTalkShimScopedObject | 0 | 0 | fixed |
| 11 | GetRoomInfo | 0 | 0 | fixed |

## nx2:chat:u::0

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 1 | GetEvent (guessed) | 0 | 0 | works |
| 2 | AttachToRoomInfoChangedEvent | 0 | 0 | works |
| 3 | AttachToLocalCameraImageProcessingModeChangedEvent | 0 | 0 | works |
| 4 | AttachToLocalCameraZoomMagnificationChangedEvent | 0 | 0 | works |

## nx2:chat:scoped

Nothing is answered yet.

## stpl:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | OpenUserService | 0 | 0 | works |

## nx2:stpl:user

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Initialize | 0 | 0 | fixed |
| 300 | GetGuestHidSharedMemory | 0 | 16 | works |

## pctl

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | CreateService | 8 | 0 | works |
| 1 | CreateServiceWithoutInitialize | 8 | 0 | works |

## IParentalControlService

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 1 | Initialize | 0 | 0 | works |
| 1001 | CheckFreeCommunicationPermission | 0 | 0 | works |
| 1002 | ConfirmLaunchApplicationPermission | 16 | 0 | fixed |
| 1003 | ConfirmResumeApplicationPermission | 16 | 0 | fixed |
| 1005 | ConfirmSystemSettingsPermission | 0 | 0 | works |
| 1006 | IsRestrictionTemporaryUnlocked | 0 | 1 | works |
| 1010 | IsRestrictedSystemSettingsEntered | 0 | 1 | works |
| 1013 | ConfirmStereoVisionPermission | 0 | 0 | works |
| 1017 | EndFreeCommunication | 0 | 0 | fixed |
| 1018 | IsFreeCommunicationAvailable | 0 | 0 | works |
| 1019 | ConfirmLaunchApplicationPermission | 16 | 0 | fixed |
| 1031 | IsRestrictionEnabled | 0 | 1 | works |
| 1032 | GetSafetyLevel | 0 | 4 | works |
| 1035 | GetCurrentSettings | 0 | 3 | works |
| 1061 | ConfirmStereoVisionRestrictionConfigurable | 0 | 0 | works |
| 1062 | GetStereoVisionRestriction | 0 | 1 | works |
| 1206 | GetPinCodeLength | 0 | 4 | works |
| 1403 | IsPairingActive | 0 | 1 | works |
| 1432 | GetSynchronizationEvent | 0 | 0 | works |
| 1451 | StartPlayTimer | 0 | 0 | fixed |
| 1452 | StopPlayTimer | 0 | 0 | fixed |
| 1453 | IsPlayTimerEnabled | 0 | 1 | works |
| 1454 | GetPlayTimerRemainingTime | 0 | 4 | works |
| 1455 | IsRestrictedByPlayTimer | 0 | 1 | works |
| 1457 | GetPlayTimerEventToRequestSuspension | 0 | 0 | works |
| 1473 | GetUnlinkedEvent | 0 | 0 | works |

None: 1004 ConfirmSnsPostPermission, 1007 RevertRestrictionTemporaryUnlocked, 1008 EnterRestrictedSystemSettings, 1009 LeaveRestrictedSystemSettings, 1011 RevertRestrictedSystemSettingsEntered, 1012 GetRestrictedFeatures, 1014 ConfirmPlayableApplicationVideoOld, 1015 ConfirmPlayableApplicationVideo, 1016 ConfirmShowNewsPermission, 1020 ConfirmLaunchSharedApplicationPermission, 1021 TryBeginFreeCommunicationForStreamPlay, 1022 EndFreeCommunicationForStreamPlay, 1033 SetSafetyLevel, 1034 GetSafetyLevelSettings, 1036 SetCustomSafetyLevelSettings, 1037 GetDefaultRatingOrganization, 1038 SetDefaultRatingOrganization, 1039 GetFreeCommunicationApplicationListCount, 1042 AddToFreeCommunicationApplicationList, 1043 DeleteSettings, 1044 GetFreeCommunicationApplicationList, 1045 UpdateFreeCommunicationApplicationList, 1046 DisableFeaturesForReset, 1047 NotifyApplicationDownloadStarted, 1048 NotifyNetworkProfileCreated, 1049 ResetFreeCommunicationApplicationList, 1050 AddToFreeCommunicationApplicationList, 1051 NotifyApplicationDownloadStarted, 1063 SetStereoVisionRestriction, 1064 ResetConfirmedStereoVisionPermission, 1065 IsStereoVisionPermitted, 1201 UnlockRestrictionTemporarily, 1202 UnlockSystemSettingsRestriction, 1203 SetPinCode, 1204 GenerateInquiryCode, 1205 CheckMasterKey, 1207 GetPinCodeChangedEvent, 1208 GetPinCode, 1406 GetSettingsLastUpdated, 1411 GetPairingAccountInfo, 1421 GetAccountNickname, 1424 GetAccountState, 1425 RequestPostEvents, 1426 GetPostEventInterval, 1427 SetPostEventInterval, 1456 GetPlayTimerSettingsOld, 1458 IsPlayTimerAlarmDisabled, 1459 GetPlayTimerRemainingTimeDisplayInfo, 1460 Unknown1460, 1471 NotifyWrongPinCodeInputManyTimes, 1472 CancelNetworkRequest, 1474 ClearUnlinkedEvent, 1475 GetExtendedPlayTimerEvent, 1601 DisableAllFeatures, 1602 PostEnableAllFeatures, 1603 IsAllFeaturesDisabled, 1901 DeleteFromFreeCommunicationApplicationListForDebug, 1902 ClearFreeCommunicationApplicationListForDebug, 1903 GetExemptApplicationListCountForDebug, 1904 GetExemptApplicationListForDebug, 1905 UpdateExemptApplicationListForDebug, 1906 AddToExemptApplicationListForDebug, 1907 DeleteFromExemptApplicationListForDebug, 1908 ClearExemptApplicationListForDebug, 1941 DeletePairing, 1951 SetPlayTimerSettingsForDebug, 1952 GetPlayTimerSpentTimeForTest, 1953 SetPlayTimerAlarmDisabledForDebug, 1954 IsBedtimeAlarmEnabled, 1955 GetBedtimeAlarmTime, 1956 GetBedtimeAlarmTimeHour, 1957 GetBedtimeAlarmTimeMinute, 2001 RequestPairingAsync, 2002 FinishRequestPairing, 2003 AuthorizePairingAsync, 2004 FinishAuthorizePairing, 2005 RetrievePairingInfoAsync, 2006 FinishRetrievePairingInfo, 2007 UnlinkPairingAsync, 2008 FinishUnlinkPairing, 2009 GetAccountMiiImageAsync, 2010 FinishGetAccountMiiImage, 2011 GetAccountMiiImageContentTypeAsync, 2012 FinishGetAccountMiiImageContentType, 2013 SynchronizeParentalControlSettingsAsync, 2014 FinishSynchronizeParentalControlSettings, 2015 FinishSynchronizeParentalControlSettingsWithLastUpdated, 2016 RequestUpdateExemptionListAsync, 2017 AuthorizePairingAsync, 2019 RequestUpdateDeviceUsersBackground, 2021 RequestCopyPairingAsync, 2022 FinishRequestCopyPairing, 2023 IsFromPairingActiveDevice, 2024 RollbackCopyPairing, 3001 GetErrorContextChangedEvent, 145601 GetPlayTimerSettings, 195101 SetPlayTimerSettingsForDebug.

## fsp-srv

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 1 | SetCurrentProcess | 8 | 0 | fixed |
| 2 | OpenDataFileSystemByCurrentProcess | 0 | 0 | works |
| 18 | OpenSdCardFileSystem | 0 | 0 | works |
| 22 | CreateSaveDataFileSystem | 144 | 0 | works |
| 27 | IsExFatSupported | 0 | 1 | fixed |
| 34 | GetCacheStorageSize | 4 | 16 | works |
| 37 | CreateSaveDataFileSystemWithCreationInfo2 | 160 | 0 | works |
| 51 | OpenSaveDataFileSystem | 72 | 0 | works |
| 53 | OpenReadOnlySaveDataFileSystem | 72 | 0 | works |
| 61 | OpenSaveDataInfoReaderBySaveDataSpaceId | 1 | 0 | works |
| 62 | OpenSaveDataInfoReaderOnlyCacheStorage | 0 | 0 | works |
| 67 | FindSaveDataWithFilter | 80 | 8 | works |
| 83 | OpenSaveDataTransferProhibiter | 8 | 0 | fixed |
| 200 | OpenDataStorageByCurrentProcess | 0 | 0 | works |
| 202 | OpenDataStorageByDataId | 16 | 0 | works |
| 203 | OpenPatchDataStorageByCurrentProcess | 16 | 0 | works |
| 204 | OpenDataFileSystemByProgramIndex | 1 | 0 | works |
| 205 | OpenDataStorageWithProgramIndex | 1 | 0 | works |
| 210 | SetCurrentProcess | 8 | 0 | fixed |
| 631 | IsSdCardAccessible | 0 | 1 | works |
| 1003 | DisableAutoSaveDataCreation | 0 | 0 | works |
| 1004 | SetGlobalAccessLogMode | 4 | 0 | works |
| 1005 | GetGlobalAccessLogMode | 0 | 4 | works |
| 1006 | OutputAccessLogToSdCard | 0 | 0 | fixed |
| 1011 | GetProgramIndexForAccessLog | 0 | 8 | fixed |
| 1016 | FlushAccessLogOnSdCard | 0 | 0 | fixed |
| 1200 | OpenMultiCommitManager | 0 | 0 | works |

None: 0 OpenFileSystem, 7 OpenFileSystemWithPatch, 8 OpenFileSystemWithId, 9 OpenDataFileSystemByApplicationId, 11 OpenBisFileSystem, 12 OpenBisStorage, 13 InvalidateBisCache, 17 OpenHostFileSystem, 19 FormatSdCardFileSystem, 21 DeleteSaveDataFileSystem, 23 CreateSaveDataFileSystemBySystemSaveDataId, 25 DeleteSaveDataFileSystemBySaveDataSpaceId, 28 DeleteSaveDataFileSystemBySaveDataAttribute, 30 OpenGameCardStorage, 31 OpenGameCardFileSystem, 32 ExtendSaveDataFileSystem, 33 DeleteCacheStorage, 35 CreateSaveDataFileSystemByHashSalt, 36 OpenHostFileSystemWithOption, 52 OpenSaveDataFileSystemBySystemSaveDataId, 57 ReadSaveDataFileSystemExtraDataBySaveDataSpaceId, 58 ReadSaveDataFileSystemExtraData, 59 WriteSaveDataFileSystemExtraData, 60 OpenSaveDataInfoReader, 64 OpenSaveDataInternalStorageFileSystem, 66 WriteSaveDataFileSystemExtraData2, 68 OpenSaveDataInfoReaderBySaveDataFilter, 69 ReadSaveDataFileSystemExtraDataBySaveDataAttribute, 70 WriteSaveDataFileSystemExtraDataWithMaskBySaveDataAttribute, 71 ReadSaveDataFileSystemExtraDataWithMaskBySaveDataAttribute, 80 OpenSaveDataMetaFile, 81 OpenSaveDataTransferManager, 82 OpenSaveDataTransferManagerVersion2, 84 ListApplicationAccessibleSaveDataOwnerId, 100 OpenImageDirectoryFileSystem, 101 OpenBaseFileSystem, 110 OpenContentStorageFileSystem, 120 OpenCloudBackupWorkStorageFileSystem, 130 OpenCustomStorageFileSystem, 201 OpenDataStorageByProgramId, 206 OpenDataStorageByPath, 400 OpenDeviceOperator, 500 OpenSdCardDetectionEventNotifier, 501 OpenGameCardDetectionEventNotifier, 510 OpenSystemDataUpdateEventNotifier, 601 QuerySaveDataTotalSize, 602 VerifySaveDataFileSystem, 612 GetFreeSpaceSizeForSaveData, 616 GetSaveDataCommitId, 800 GetAndClearFileSystemProxyErrorInfo, 810 RegisterProgramIndexMapInfo.

## fsp:IStorage

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Read | 16 | 0 | works |
| 4 | GetSize | 0 | 8 | works |

None: 1 Write, 2 Flush, 3 SetSize, 5 OperateRange.

## IFileSystem

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | CreateFile | 16 | 0 | works |
| 1 | DeleteFile | 0 | 0 | works |
| 2 | CreateDirectory | 0 | 0 | works |
| 3 | DeleteDirectory | 0 | 0 | works |
| 4 | DeleteDirectoryRecursively | 0 | 0 | works |
| 5 | RenameFile | 0 | 0 | works |
| 6 | RenameDirectory | 0 | 0 | works |
| 7 | GetEntryType | 0 | 4 | works |
| 8 | OpenFile | 4 | 0 | works |
| 9 | OpenDirectory | 4 | 0 | works |
| 10 | Commit | 0 | 0 | works |
| 11 | GetFreeSpaceSize | 0 | 8 | works |
| 12 | GetTotalSpaceSize | 0 | 8 | works |
| 13 | CleanDirectoryRecursively | 0 | 0 | works |
| 16 | GetFileSystemAttribute | 0 | 192 | fixed |

None: 14 GetFileTimeStampRaw, 15 QueryEntry.

## IMultiCommitManager

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 1 | Add | 0 | 0 | works |
| 2 | Commit | 0 | 0 | works |

## IFile

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Read | 24 | 8 | works |
| 1 | Write | 24 | 0 | works |
| 2 | Flush | 0 | 0 | works |
| 3 | SetSize | 8 | 0 | works |
| 4 | GetSize | 0 | 8 | works |

None: 5 OperateRange, 6 OperateRangeWithBuffer.

## IDirectory

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Read | 0 | 8 | works |
| 1 | GetEntryCount | 0 | 8 | works |

## ISaveDataInfoReader

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | ReadSaveDataInfo | 0 | 8 | works |

## ISaveDataTransferProhibiter

Nothing is answered yet.

## hid

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | CreateAppletResource | 8 | 0 | works |
| 1 | ActivateDebugPad | 8 | 0 | fixed |
| 11 | ActivateTouchScreen | 8 | 0 | works |
| 21 | ActivateMouse | 8 | 0 | fixed |
| 31 | ActivateKeyboard | 8 | 0 | fixed |
| 60 | ActivateSixAxisSensor | 4 | 0 | fixed |
| 61 | DeactivateSixAxisSensor | 4 | 0 | fixed |
| 66 | StartSixAxisSensor | 16 | 0 | works |
| 67 | StopSixAxisSensor | 16 | 0 | works |
| 68 | IsSixAxisSensorFusionEnabled | 16 | 1 | works |
| 69 | EnableSixAxisSensorFusion | 16 | 0 | works |
| 70 | SetSixAxisSensorFusionParameters | 24 | 0 | works |
| 71 | GetSixAxisSensorFusionParameters | 16 | 8 | works |
| 72 | ResetSixAxisSensorFusionParameters | 16 | 0 | works |
| 79 | SetGyroscopeZeroDriftMode | 16 | 0 | works |
| 80 | GetGyroscopeZeroDriftMode | 16 | 4 | works |
| 81 | ResetGyroscopeZeroDriftMode | 16 | 0 | works |
| 82 | IsSixAxisSensorAtRest | 16 | 1 | works |
| 83 | IsFirmwareUpdateAvailableForSixAxisSensor | 16 | 1 | fixed |
| 91 | ActivateGesture | 16 | 0 | fixed |
| 100 | SetSupportedNpadStyleSet | 16 | 0 | works |
| 101 | GetSupportedNpadStyleSet | 8 | 4 | works |
| 102 | SetSupportedNpadIdType | 8 | 0 | works |
| 103 | ActivateNpad | 8 | 0 | works |
| 104 | DeactivateNpad | 8 | 0 | fixed |
| 106 | AcquireNpadStyleSetUpdateEventHandle | 24 | 0 | works |
| 107 | DisconnectNpad | 16 | 0 | works |
| 108 | GetPlayerLedPattern | 4 | 8 | works |
| 109 | ActivateNpadWithRevision | 16 | 0 | works |
| 120 | SetNpadJoyHoldType | 16 | 0 | works |
| 121 | GetNpadJoyHoldType | 8 | 8 | works |
| 122 | SetNpadJoyAssignmentModeSingleByDefault | 16 | 0 | works |
| 123 | SetNpadJoyAssignmentModeSingle | 24 | 0 | works |
| 124 | SetNpadJoyAssignmentModeDual | 16 | 0 | works |
| 125 | MergeSingleJoyAsDualJoy | 16 | 0 | works |
| 126 | StartLrAssignmentMode | 8 | 0 | fixed |
| 127 | StopLrAssignmentMode | 8 | 0 | fixed |
| 128 | SetNpadHandheldActivationMode | 16 | 0 | works |
| 129 | GetNpadHandheldActivationMode | 8 | 8 | works |
| 130 | SwapNpadAssignment | 16 | 0 | works |
| 131 | IsUnintendedHomeButtonInputProtectionEnabled | 16 | 1 | works |
| 132 | EnableUnintendedHomeButtonInputProtection | 16 | 0 | works |
| 133 | SetNpadJoyAssignmentModeSingleWithDestination | 24 | 8 | works |
| 134 | SetNpadAnalogStickUseCenterClamp | 16 | 0 | fixed |
| 135 | SetNpadCaptureButtonAssignment | 24 | 0 | fixed |
| 136 | ClearNpadCaptureButtonAssignment | 8 | 0 | fixed |
| 200 | GetVibrationDeviceInfo | 4 | 8 | works |
| 201 | SendVibrationValue | 32 | 0 | fixed |
| 202 | GetActualVibrationValue | 16 | 16 | works |
| 203 | CreateActiveVibrationDeviceList | 0 | 0 | works |
| 204 | PermitVibration | 1 | 0 | works |
| 205 | IsVibrationPermitted | 0 | 1 | works |
| 206 | SendVibrationValues | 8 | 0 | fixed |
| 207 | SendVibrationGcErmCommand | 24 | 0 | fixed |
| 208 | GetActualVibrationGcErmCommand | 16 | 8 | fixed |
| 209 | BeginPermitVibrationSession | 8 | 0 | fixed |
| 210 | EndPermitVibrationSession | 0 | 0 | fixed |
| 211 | IsVibrationDeviceMounted | 16 | 1 | works |
| 212 | SendVibrationValueInBool | 16 | 0 | fixed |
| 213 | SendVibrationValueInMode | 32 | 0 | fixed |
| 214 | SendVibrationValuesInMode | 16 | 0 | fixed |
| 220 | IsOunceVibrationDeviceMounted | 16 | 1 | works |
| 320 | EnableNpadImu | 0 | 0 | guess |
| 321 | DisableNpadImu | 0 | 0 | guess |
| 1000 | SetNpadCommunicationMode | 16 | 0 | fixed |
| 1001 | GetNpadCommunicationMode | 8 | 8 | fixed |
| 1003 | IsFirmwareUpdateNeededForNotification | 16 | 1 | fixed |
| 1004 | SetTouchScreenResolution | 16 | 0 | fixed |
| 3110 | InitializeJcms | 0 | 0 | fixed |
| 3111 | FinalizeJcms | 0 | 0 | fixed |
| 3112 | StartJcms | 0 | 0 | fixed |
| 3113 | StopJcms | 0 | 0 | fixed |
| 3130 | InitializeNmouse | 0 | 0 | fixed |
| 3131 | FinalizeNmouse | 0 | 0 | fixed |
| 3132 | SetNmousePointerRanges | 0 | 0 | fixed |
| 3139 | InitializeNmouse2 | 0 | 0 | fixed |
| 3140 | SetNmousePointerPosition | 0 | 0 | fixed |
| 3150 | SetMouseLibraryVersion | 0 | 0 | fixed |

None: 26 ActivateDebugMouse, 32 SendKeyboardLockKeyEvent, 40 AcquireXpadIdEventHandle, 41 ReleaseXpadIdEventHandle, 51 ActivateXpad, 55 GetXpadIds, 56 ActivateJoyXpad, 58 GetJoyXpadLifoHandle, 59 GetJoyXpadIds, 62 GetSixAxisSensorLifoHandle, 63 ActivateJoySixAxisSensor, 64 DeactivateJoySixAxisSensor, 65 GetJoySixAxisSensorLifoHandle, 73 SetAccelerometerParameters, 74 GetAccelerometerParameters, 75 ResetAccelerometerParameters, 76 SetAccelerometerPlayMode, 77 GetAccelerometerPlayMode, 78 ResetAccelerometerPlayMode, 84 EnableSixAxisSensorUnalteredPassthrough, 85 IsSixAxisSensorUnalteredPassthroughEnabled, 86 StoreSixAxisSensorCalibrationParameter, 87 LoadSixAxisSensorCalibrationParameter, 88 GetSixAxisSensorIcInformation, 89 ResetIsSixAxisSensorDeviceNewlyAssigned, 92 SetGestureOutputRanges, 137 Unknown137, 138 Unknown138, 139 Unknown139, 140 Unknown140, 150 Unknown150, 151 Unknown151, 160 Unknown160, 300 ActivateConsoleSixAxisSensor, 301 StartConsoleSixAxisSensor, 302 StopConsoleSixAxisSensor, 303 ActivateSevenSixAxisSensor, 304 StartSevenSixAxisSensor, 305 StopSevenSixAxisSensor, 306 InitializeSevenSixAxisSensor, 307 FinalizeSevenSixAxisSensor, 308 SetSevenSixAxisSensorFusionStrength, 309 GetSevenSixAxisSensorFusionStrength, 310 ResetSevenSixAxisSensorTimestamp, 311 Unknown311, 312 Unknown312, 322 Unknown322, 323 Unknown323, 324 Unknown324, 400 IsUsbFullKeyControllerEnabled, 401 EnableUsbFullKeyController, 402 IsUsbFullKeyControllerConnected, 403 HasBattery, 404 HasLeftRightBattery, 405 GetNpadInterfaceType, 406 GetNpadLeftRightInterfaceType, 407 GetNpadOfHighestBatteryLevel, 408 GetNpadOfHighestBatteryLevelForJoyRight, 500 GetPalmaConnectionHandle, 501 InitializePalma, 502 AcquirePalmaOperationCompleteEvent, 503 GetPalmaOperationInfo, 504 PlayPalmaActivity, 505 SetPalmaFrModeType, 506 ReadPalmaStep, 507 EnablePalmaStep, 508 ResetPalmaStep, 509 ReadPalmaApplicationSection, 510 WritePalmaApplicationSection, 511 ReadPalmaUniqueCode, 512 SetPalmaUniqueCodeInvalid, 513 WritePalmaActivityEntry, 514 WritePalmaRgbLedPatternEntry, 515 WritePalmaWaveEntry, 516 SetPalmaDataBaseIdentificationVersion, 517 GetPalmaDataBaseIdentificationVersion, 518 SuspendPalmaFeature, 519 GetPalmaOperationResult, 520 ReadPalmaPlayLog, 521 ResetPalmaPlayLog, 522 SetIsPalmaAllConnectable, 523 SetIsPalmaPairedConnectable, 524 PairPalma, 525 SetPalmaBoostMode, 526 CancelWritePalmaWaveEntry, 527 EnablePalmaBoostMode, 528 GetPalmaBluetoothAddress, 529 SetDisallowedPalmaConnection, 550 Unknown550, 1002 SetTouchScreenConfiguration, 1005 Unknown1005, 1270 DeleteButtonConfigStorageRight, 1271 IsUsingCustomButtonConfig, 1272 IsAnyCustomButtonConfigEnabled, 1273 SetAllCustomButtonConfigEnabled, 1274 SetDefaultButtonConfig, 1275 SetAllDefaultButtonConfig, 1276 SetHidButtonConfigEmbedded, 1277 SetHidButtonConfigFull, 1278 SetHidButtonConfigLeft, 1279 SetHidButtonConfigRight, 1280 GetHidButtonConfigEmbedded, 1281 GetHidButtonConfigFull, 1282 GetHidButtonConfigLeft, 1283 GetHidButtonConfigRight, 1284 GetButtonConfigStorageEmbedded, 1285 GetButtonConfigStorageFull, 1286 GetButtonConfigStorageLeft, 1287 GetButtonConfigStorageRight.

## IAppletResource

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetSharedMemoryHandle | 0 | 0 | works |

## IActiveVibrationDeviceList

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | ActivateVibrationDevice | 4 | 0 | fixed |

## aud:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetAudioInManager | 0 | 0 | works |
| 1 | GetAudioOutManager (guessed) | 0 | 0 | guess |
| 2 | GetAudioRendererManager (guessed) | 0 | 0 | guess |

## audin:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | ListAudioIns | 0 | 4 | works |
| 1 | OpenAudioIn | 16 | 16 | works |
| 2 | ListAudioInsAuto | 0 | 4 | works |
| 3 | OpenAudioInAuto | 16 | 16 | works |
| 4 | ListAudioInsAutoFiltered | 0 | 4 | works |
| 5 | OpenAudioInProtocolSpecified | 20 | 16 | works |

## IAudioIn

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetAudioInState | 0 | 4 | works |
| 1 | Start | 0 | 0 | works |
| 2 | Stop | 0 | 0 | works |
| 3 | AppendAudioInBuffer | 8 | 0 | works |
| 4 | RegisterBufferEvent | 0 | 0 | works |
| 5 | GetReleasedAudioInBuffers | 0 | 4 | works |
| 6 | ContainsAudioInBuffer | 8 | 1 | works |
| 7 | AppendUacInBuffer | 8 | 0 | works |
| 8 | AppendAudioInBufferAuto | 8 | 0 | works |
| 9 | GetReleasedAudioInBuffersAuto | 0 | 4 | works |
| 10 | AppendUacInBufferAuto | 8 | 0 | works |
| 11 | GetAudioInBufferCount | 0 | 4 | works |
| 12 | SetDeviceGain | 4 | 0 | works |
| 13 | GetDeviceGain | 0 | 4 | works |
| 14 | FlushAudioInBuffers | 0 | 1 | works |

## audout:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | ListAudioOuts | 0 | 4 | works |
| 1 | OpenAudioOut | 16 | 16 | works |
| 2 | ListAudioOutsAuto | 0 | 4 | works |
| 3 | OpenAudioOutAuto | 16 | 16 | works |

## IAudioOut

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetAudioOutState | 0 | 4 | works |
| 1 | Start | 0 | 0 | works |
| 2 | Stop | 0 | 0 | works |
| 3 | AppendAudioOutBuffer | 8 | 0 | works |
| 4 | RegisterBufferEvent | 0 | 0 | works |
| 5 | GetReleasedAudioOutBuffers | 0 | 4 | works |
| 6 | ContainsAudioOutBuffer | 8 | 1 | works |
| 7 | AppendAudioOutBufferAuto | 8 | 0 | works |
| 8 | GetReleasedAudioOutBuffersAuto | 0 | 4 | works |
| 9 | GetAudioOutBufferCount | 0 | 4 | works |
| 10 | GetAudioOutPlayedSampleCount | 0 | 8 | works |
| 11 | FlushAudioOutBuffers | 0 | 1 | works |
| 12 | SetAudioOutVolume | 4 | 0 | works |
| 13 | GetAudioOutVolume | 0 | 4 | works |

## audren:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | OpenAudioRenderer | 72 | 0 | works |
| 1 | GetWorkBufferSize | 52 | 8 | works |
| 2 | GetAudioDeviceService | 8 | 0 | works |
| 4 | GetAudioDeviceServiceWithRevisionInfo | 16 | 0 | works |

None: 3 OpenAudioRendererForManualExecution.

## IAudioRenderer

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetSampleRate | 0 | 4 | works |
| 1 | GetSampleCount | 0 | 4 | works |
| 2 | GetMixBufferCount | 0 | 4 | works |
| 3 | GetState | 0 | 4 | works |
| 4 | RequestUpdate | 0 | 0 | fixed |
| 5 | Start | 0 | 0 | works |
| 6 | Stop | 0 | 0 | works |
| 7 | QuerySystemEvent | 0 | 0 | works |
| 8 | SetRenderingTimeLimit | 4 | 0 | works |
| 9 | GetRenderingTimeLimit | 0 | 4 | works |
| 10 | RequestUpdateAuto | 0 | 0 | fixed |
| 12 | SetVoiceDropParameter | 4 | 0 | works |
| 13 | GetVoiceDropParameter | 0 | 4 | works |

None: 11 ExecuteAudioRendererRendering, 14 SetAsyncMemoryPoolControlEnabled.

## IAudioDevice

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | ListAudioDeviceName | 0 | 4 | works |
| 1 | SetAudioDeviceOutputVolume | 4 | 0 | works |
| 2 | GetAudioDeviceOutputVolume | 0 | 4 | works |
| 3 | GetActiveAudioDeviceName | 0 | 0 | fixed |
| 4 | QueryAudioDeviceSystemEvent | 0 | 0 | works |
| 5 | GetActiveChannelCount | 0 | 4 | fixed |
| 6 | ListAudioDeviceNameAuto | 0 | 4 | works |
| 7 | SetAudioDeviceOutputVolumeAuto | 4 | 0 | works |
| 8 | GetAudioDeviceOutputVolumeAuto | 0 | 4 | works |
| 10 | GetActiveAudioDeviceNameAuto | 0 | 0 | fixed |
| 11 | QueryAudioDeviceInputEvent | 0 | 0 | works |
| 12 | QueryAudioDeviceOutputEvent | 0 | 0 | works |
| 13 | GetActiveAudioOutputDeviceName | 0 | 0 | fixed |
| 14 | ListAudioOutputDeviceName | 0 | 4 | works |
| 15 | AcquireAudioInputDeviceNotification | 8 | 0 | works |
| 16 | ReleaseAudioInputDeviceNotification | 8 | 0 | works |
| 17 | AcquireAudioOutputDeviceNotification | 8 | 0 | works |
| 18 | ReleaseAudioOutputDeviceNotification | 8 | 0 | works |
| 19 | SetAudioDeviceOutputVolumeAutoTuneEnabled | 1 | 0 | fixed |
| 20 | IsAudioDeviceOutputVolumeAutoTuneEnabled | 0 | 1 | fixed |

None: 21 IsActiveOutputDeviceEstimatedLowLatency.

## auddmg:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | OpenVirtualDeviceManager (guessed) | 0 | 0 | guess |

## nx2:auddmg:u:manager

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | ListVirtualOutputDevices | 4 | 4 | works |
| 100 | GetDefaultVirtualOutputDevice | 4 | 0 | works |
| 300 | IsVirtualOutputDeviceStreamFormatSupported | 16 | 0 | works |
| 401 | GetVirtualOutputDeviceProperties | 4 | 0 | works |
| 500 | AcquireVirtualOutputDeviceStateEvent (guessed) | 0 | 0 | guess |
| 700 | AttachStream | 8 | 0 | fixed |
| 800 | DetachStream | 4 | 0 | fixed |

## audsmx:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | OpenUserSession | 0 | 0 | works |

## nx2:audsmx:u:session

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 1 | CreateStream | 32 | 4 | works |
| 2 | EngageStreams | 0 | 0 | works |
| 3 | DisengageStreams | 0 | 0 | works |

## nx2:audsmx:u:stream

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | OpenStream | 24 | 0 | works |
| 1 | CloseStream | 0 | 0 | works |
| 2 | GetStreamState | 0 | 4 | works |
| 3 | GetStreamGain | 0 | 4 | works |
| 4 | SetStreamGain | 16 | 0 | works |
| 5 | AcquireStreamStateChangeEvent | 0 | 0 | works |
| 6 | ReleaseStreamStateChangeEvent | 0 | 0 | fixed |
| 7 | AcquireStreamDataEvent | 8 | 0 | works |
| 8 | ReleaseStreamDataEvent | 0 | 0 | works |
| 9 | ClockStream | 8 | 0 | fixed |
| 10 | PrimeStream | 4 | 0 | fixed |
| 11 | PurgeStream | 4 | 4 | works |
| 12 | RenameStream | 0 | 0 | fixed |

## bsd:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | RegisterClient | 0 | 4 | fixed |
| 1 | StartMonitoring | 0 | 0 | fixed |
| 2 | Socket | 12 | 8 | fixed |
| 3 | SocketExempt | 12 | 8 | fixed |
| 6 | Poll | 8 | 8 | works |
| 8 | Recv | 0 | 8 | fixed |
| 9 | RecvFrom | 0 | 8 | fixed |
| 10 | Send | 0 | 8 | fixed |
| 11 | SendTo | 0 | 8 | fixed |
| 12 | Accept | 0 | 8 | fixed |
| 13 | Bind | 0 | 8 | fixed |
| 14 | Connect | 0 | 8 | fixed |
| 15 | GetPeerName | 0 | 8 | fixed |
| 16 | GetSockName | 0 | 8 | fixed |
| 17 | GetSockOpt | 0 | 8 | fixed |
| 18 | Listen | 0 | 8 | fixed |
| 20 | Fcntl | 12 | 8 | works |
| 21 | SetSockOpt | 0 | 8 | fixed |
| 22 | Shutdown | 0 | 8 | fixed |
| 23 | ShutdownAllSockets | 0 | 0 | fixed |
| 24 | Write | 4 | 8 | works |
| 25 | Read | 4 | 8 | works |
| 26 | Close | 4 | 8 | works |
| 31 | EventFd | 16 | 8 | works |
| 33 | RegisterClientShared | 0 | 4 | fixed |
| 36 | RegisterClientSwitch2 | 16 | 4 | works |
| 37 | SetSocketBufferAttribute | 0 | 0 | guess |
| 39 | NoSfEventFd | 16 | 8 | works |
| 40 | ShutdownAllSockets2 | 0 | 0 | fixed |
| 41 | CreateNoSfEventFdPair | 4 | 8 | works |
| 200 | SetThreadCoreMask | 0 | 4 | fixed |
| 201 | GetThreadCoreMask | 0 | 4 | fixed |

## pl:u

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | RequestLoad | 4 | 0 | fixed |
| 1 | GetLoadState | 4 | 4 | fixed |
| 2 | GetSize | 4 | 4 | works |
| 3 | GetSharedMemoryAddressOffset | 4 | 4 | works |
| 4 | GetSharedMemoryNativeHandle | 0 | 0 | works |
| 5 | GetSharedFontInOrderOfPriority | 8 | 8 | works |
| 6 | GetSharedFontInOrderOfPriorityForSystem | 8 | 8 | works |
| 2000 | GetBuiltInFontSharedMemory (Switch 2) | 0 | 4 | works |
| 2010 | GetBuiltInFontData (Switch 2) | 4 | 16 | works |
| 2020 | GetBuiltInFontDataSet (Switch 2) | 0 | 8 | works |
| 2100 | RequestLoadNxFont | 8 | 0 | works |

None: 100 RequestApplicationFunctionAuthorization, 101 RequestApplicationFunctionAuthorizationByProcessId, 102 RequestApplicationFunctionAuthorizationByApplicationId, 103 RefreshApplicationFunctionBlackListDebugRecord, 104 RequestApplicationFunctionAuthorizationByProgramId, 105 GetFunctionBlackListSystemVersionToAuthorize, 106 GetFunctionBlackListVersion, 1000 LoadNgWordDataForPlatformRegionChina, 1001 GetNgWordDataSizeForPlatformRegionChina.

## nx2:pl:font

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetFontData | 4 | 16 | works |
| 1 | GetFontDataSet | 0 | 8 | works |

## ldr:ro

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | MapManualLoadModuleMemory | 40 | 8 | works |
| 1 | UnmapManualLoadModuleMemory | 16 | 0 | works |
| 2 | RegisterModuleInfo | 24 | 0 | works |
| 3 | UnregisterModuleInfo | 16 | 0 | works |
| 4 | RegisterProcessHandle | 8 | 0 | works |
| 10 | RegisterProcessModuleInfo | 24 | 0 | works |

## hwopus

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | OpenHardwareOpusDecoder | 12 | 0 | works |
| 1 | GetWorkBufferSize | 8 | 4 | works |
| 2 | OpenHardwareOpusDecoderForMultiStream | 4 | 0 | works |
| 3 | GetWorkBufferSizeForMultiStream | 0 | 4 | works |
| 4 | OpenHardwareOpusDecoderEx | 20 | 0 | works |
| 5 | GetWorkBufferSizeEx | 16 | 4 | works |
| 6 | OpenHardwareOpusDecoderForMultiStreamEx | 4 | 0 | works |
| 7 | GetWorkBufferSizeForMultiStreamEx | 0 | 4 | works |
| 8 | GetWorkBufferSizeExEx | 16 | 4 | works |
| 9 | GetWorkBufferSizeForMultiStreamExEx | 0 | 4 | works |
| 100 | GetClientSession | 0 | 0 | works |

## IHardwareOpusDecoder

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | DecodeInterleavedOld | 0 | 8 | works |
| 1 | SetContext | 0 | 0 | fixed |
| 2 | DecodeInterleavedForMultiStreamOld | 0 | 8 | works |
| 3 | SetContextForMultiStream | 0 | 0 | fixed |
| 4 | DecodeInterleavedWithPerfOld | 0 | 16 | works |
| 5 | DecodeInterleavedForMultiStreamWithPerfOld | 0 | 16 | works |
| 6 | DecodeInterleavedWithPerfAndResetOld | 1 | 16 | works |
| 7 | DecodeInterleavedForMultiStreamWithPerfAndResetOld | 1 | 16 | works |
| 8 | DecodeInterleaved | 1 | 16 | works |
| 9 | DecodeInterleavedForMultiStream | 1 | 16 | works |

## IClientSession

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | GetInstanceSize | 0 | 4 | works |
| 1 | GetManagerSize | 4 | 4 | works |
| 10 | OpenManager | 128 | 4 | works |

## IHardwareAudioCodecManagerSession

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | InitializeInstance | 4 | 0 | works |
| 1 | FinalizeInstance | 4 | 0 | works |
| 10 | Execute | 0 | 0 | works |

## graphics server

In the shorter form of messages (TIPC).

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 4 | Boot (Switch 2) | 0 | 0 | guess |
| 5 | Unknown5 | 0 | 0 | guess |
| 11 | RegisterClientHandle | 0 | 0 | fixed |
| 101 | Unknown101 | 0 | 0 | guess |
| 111 | CreateNativeMemory | 12 | 4 | works |
| 112 | DestroyNativeMemory | 4 | 0 | works |
| 113 | Unknown113 | 0 | 128 | guess |
| 114 | BindNativeMemory | 20 | 0 | works |
| 115 | QueryGrantedFeatures | 8 | 8 | fixed |
| 120 | Unknown120 | 0 | 128 | guess |
| 121 | Unknown121 | 0 | 128 | guess |
| 122 | Unknown122 | 0 | 128 | guess |
| 123 | Unknown123 | 0 | 128 | guess |
| 124 | Unknown124 | 0 | 128 | guess |
| 125 | Unknown125 | 0 | 128 | guess |
| 126 | GetSessionFlag (guessed) | 0 | 4 | guess |
| 131 | Unknown131 | 0 | 128 | guess |
| 133 | Unknown133 | 0 | 128 | guess |
| 187 | Unknown187 | 0 | 128 | guess |
| 201 | CheckPermission201 | 0 | 0 | fixed |
| 202 | OpenSyncptSession | 0 | 0 | guess |
| 204 | AttachSyncptMemory | 8 | 0 | guess |
| 211 | Unknown211 | 0 | 128 | guess |
| 212 | Unknown212 | 0 | 128 | guess |
| 213 | Unknown213 | 0 | 128 | guess |
| 214 | Unknown214 | 0 | 128 | guess |
| 215 | Unknown215 | 0 | 128 | guess |
| 301 | CheckPermission301 | 0 | 0 | fixed |
| 303 | Unknown303 | 0 | 128 | guess |
| 305 | OpenViSession | 8 | 0 | guess |
| 311 | CreateFeatureImagePool311 | 72 | 4 | works |
| 312 | DestroyFeatureImagePool312 | 4 | 0 | works |
| 314 | DestroyNativeWindowAliasImagePool | 4 | 0 | fixed |
| 315 | CreateNativeWindowAliasImagePool | 4 | 0 | fixed |
| 321 | CreateFeatureImagePool321 | 72 | 4 | works |
| 361 | GetFeatureCpuImageDescriptor361 | 4 | 128 | works |
| 391 | CalculateFeatureImagePoolSize391 | 68 | 16 | works |
| 401 | CheckPermission401 | 0 | 0 | fixed |
| 402 | CheckPermission402 | 0 | 0 | fixed |
| 403 | CheckPermission403 | 0 | 0 | fixed |
| 423 | BindNativeGpuMemory | 32 | 0 | works |
| 424 | Unknown424 | 0 | 128 | guess |
| 425 | Unknown425 | 0 | 128 | guess |
| 426 | MapNativeImage | 12 | 148 | guess |
| 427 | UnmapNativeImage | 4 | 0 | works |
| 428 | QueryNativeImage | 4 | 148 | guess |
| 429 | CreateNativeImage | 72 | 4 | works |
| 430 | DestroyNativeImage | 4 | 0 | works |
| 434 | AttachGpuAddressSpace | 4 | 0 | fixed |
| 435 | CalculateNativeImageSize | 68 | 8 | works |
| 436 | Unknown436 | 0 | 128 | guess |
| 461 | Unknown461 | 0 | 128 | guess |
| 462 | Unknown462 | 0 | 128 | guess |
| 463 | Unknown463 | 0 | 128 | guess |
| 464 | Unknown464 | 0 | 128 | guess |
| 465 | Unknown465 | 0 | 128 | guess |
| 466 | Unknown466 | 0 | 128 | guess |
| 467 | Unknown467 | 0 | 128 | guess |
| 468 | Unknown468 | 0 | 128 | guess |
| 493 | Unknown493 | 0 | 128 | guess |
| 494 | CheckPermission494 | 0 | 0 | fixed |
| 497 | OpenGpuSession | 8 | 0 | guess |
| 601 | CameraInitialize (guessed) | 0 | 0 | guess |
| 602 | OpenCameraContext (guessed) | 0 | 0 | guess |
| 603 | Unknown603 | 0 | 128 | guess |
| 612 | DestroyFeatureImagePool612 | 4 | 0 | works |
| 613 | Unknown613 | 0 | 128 | guess |
| 614 | Unknown614 | 0 | 128 | guess |
| 615 | CreateFeatureImagePool615 | 72 | 4 | works |
| 691 | CalculateFeatureImagePoolSize691 | 68 | 16 | works |
| 801 | CheckPermission801 | 0 | 0 | fixed |
| 802 | Unknown802 | 0 | 128 | guess |
| 803 | Unknown803 | 0 | 128 | guess |
| 811 | CreateFeatureImagePool811 | 72 | 4 | works |
| 812 | DestroyFeatureImagePool812 | 4 | 0 | works |
| 813 | Unknown813 | 0 | 128 | guess |
| 814 | Unknown814 | 0 | 128 | guess |
| 861 | GetFeatureCpuImageDescriptor861 | 4 | 128 | works |
| 891 | CalculateFeatureImagePoolSize891 | 68 | 16 | works |
| 901 | VideoInitialize (guessed) | 0 | 0 | guess |
| 902 | OpenVideoDecoderSession (guessed) | 0 | 0 | guess |
| 903 | VideoFinalize (guessed) | 0 | 0 | guess |
| 905 | OpenVideoDecoderSessionWithFlag (guessed) | 0 | 0 | guess |
| 906 | OpenVideoDecoderSessionWithVersion | 0 | 0 | guess |
| 911 | CreateDecoderImage | 72 | 4 | works |
| 912 | DestroyDecoderImage | 4 | 0 | works |
| 961 | GetCpuUserImageDescriptor | 4 | 128 | works |
| 991 | CalculateDecoderImagePoolBuffer | 68 | 16 | works |
| 1001 | VideoInitialize2 (guessed) | 0 | 0 | guess |
| 1002 | OpenVideoDecoderSession2 (guessed) | 0 | 0 | guess |
| 1003 | Unknown1003 | 0 | 128 | guess |
| 1011 | Unknown1011 | 0 | 128 | guess |
| 1012 | Unknown1012 | 0 | 128 | guess |
| 1091 | Unknown1091 | 0 | 128 | guess |
| 1101 | CheckPermission1101 | 0 | 0 | fixed |
| 1102 | CheckPermission1102 | 0 | 0 | fixed |
| 1111 | SetFeatureVersion | 4 | 0 | fixed |
| 1112 | Unknown1112 | 0 | 128 | guess |
| 1113 | Unknown1113 | 0 | 128 | guess |
| 1121 | OpenGpuTimeSession | 0 | 0 | works |
| 1201 | ChatInitialize (guessed) | 0 | 0 | guess |
| 1202 | OpenChatSession (guessed) | 0 | 0 | guess |
| 1203 | Unknown1203 | 0 | 128 | guess |
| 1211 | CreateChatImagePool (guessed) | 72 | 4 | works |
| 1212 | DestroyFeatureImagePool1212 | 4 | 0 | works |
| 1291 | CalculateChatImagePoolSize (guessed) | 68 | 16 | works |
| 1402 | OpenNvsrvSession | 0 | 0 | guess |
| 1501 | CheckPermission1501 | 0 | 0 | fixed |
| 1502 | CheckPermission1502 | 0 | 0 | fixed |
| 1503 | CheckPermission1503 | 0 | 0 | fixed |
| 1510 | CalculateRequirements | 68 | 16 | works |
| 1601 | CheckPermission1601 | 0 | 0 | fixed |
| 1602 | Unknown1602 | 0 | 128 | guess |
| 1603 | Unknown1603 | 0 | 128 | guess |
| 1611 | CreateFeatureImagePool1611 | 72 | 4 | works |
| 1612 | DestroyFeatureImagePool1612 | 4 | 0 | works |
| 1691 | CalculateFeatureImagePoolSize1691 | 68 | 16 | works |

## graphics driver server

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Open | 0 | 8 | works |
| 1 | Ioctl | 8 | 4 | works |
| 2 | Close | 4 | 4 | works |
| 3 | Initialize | 0 | 4 | fixed |
| 4 | QueryEvent | 8 | 4 | works |
| 11 | Ioctl2 | 8 | 4 | works |
| 12 | Ioctl3 | 8 | 4 | works |
| 13 | SetGraphicsFirmwareMemoryMarginEnabled | 0 | 0 | fixed |

None: 5 MapSharedMem, 6 GetStatus, 7 SetAruidForTest, 8 SetAruid, 9 DumpGraphicsMemoryInfo, 10 InitializeDevtools.

## graphics processor session

In the shorter form of messages (TIPC).

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Handshake | 8 | 8 | works |
| 11 | GetIdRange | 0 | 8 | guess |
| 12 | GetIdEvent | 4 | 0 | guess |
| 21 | Start | 4 | 0 | guess |
| 22 | OpenSubSession | 0 | 0 | guess |
| 23 | Unknown23 | 0 | 128 | guess |
| 24 | Unknown24 | 0 | 128 | guess |
| 25 | Unknown25 | 0 | 128 | guess |
| 33 | Unknown33 | 0 | 4 | guess |
| 34 | Unknown34 | 0 | 128 | guess |
| 41 | CreateGraphicsDevice | 24 | 4 | works |
| 42 | DestroyGraphicsDevice | 4 | 0 | works |
| 51 | Unknown51 | 0 | 128 | guess |
| 101 | CreateGpuAccessibleMemory | 16 | 4 | guess |
| 102 | DestroyGpuAccessibleMemory | 8 | 0 | guess |
| 201 | GetUserPartition | 0 | 16 | guess |
| 202 | GetGsvPartition | 0 | 16 | guess |
| 203 | GetVaRange | 0 | 24 | guess |
| 211 | NormalMapGpuMemory4K | 64 | 0 | guess |
| 212 | NormalModifyMemoryKind4K | 36 | 4 | guess |
| 213 | NormalUnmapGpuMemory4K | 28 | 0 | guess |
| 214 | CreateSparseRegion | 40 | 0 | guess |
| 215 | DestroySparseRegion | 28 | 0 | guess |
| 216 | ExecuteSparseMapRequests | 28 | 8 | guess |
| 8001 | Unknown8001 | 0 | 128 | guess |
| 8002 | Unknown8002 | 0 | 128 | guess |
| 8003 | Unknown8003 | 0 | 128 | guess |
| 8004 | Unknown8004 | 0 | 128 | guess |

## display session

In the shorter form of messages (TIPC).

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Handshake | 8 | 8 | works |
| 1 | Unknown1 | 0 | 4 | guess |
| 3 | GetDisplayCount | 0 | 4 | guess |
| 5 | GetTimestampRecorderCount | 0 | 4 | guess |
| 11 | Unknown11 | 0 | 0 | guess |
| 13 | Unknown13 | 0 | 128 | guess |
| 31 | AcquireNativeEvent | 4 | 0 | works |
| 32 | DuplicateNativeEvent | 4 | 0 | works |
| 51 | Unknown51 | 0 | 128 | guess |
| 53 | GetRecordedTimestamps | 32 | 12 | guess |
| 101 | Unknown101 | 0 | 128 | guess |
| 102 | Unknown102 | 0 | 128 | guess |
| 103 | QueryDisplayRefreshRate | 8 | 8 | works |
| 104 | QueryDisplayHdrStatus | 8 | 12 | fixed |
| 105 | QueryDisplayHdrPaperWhite | 8 | 4 | fixed |
| 106 | GetBufferMaxResolution | 8 | 8 | works |
| 107 | Unknown107 | 0 | 128 | guess |
| 108 | Unknown108 | 0 | 128 | guess |
| 111 | Unknown111 | 0 | 128 | guess |
| 112 | Unknown112 | 0 | 128 | guess |
| 113 | Unknown113 | 0 | 128 | guess |
| 201 | Unknown201 | 0 | 128 | guess |
| 202 | Unknown202 | 0 | 128 | guess |
| 212 | GetLayerBufferBits | 8 | 8 | guess |
| 228 | CancelClientBuffer | 8 | 24 | works |
| 229 | PresentClientBuffer | 92 | 24 | works |
| 230 | Unknown230 | 0 | 128 | guess |
| 231 | Unknown231 | 0 | 128 | guess |
| 232 | Unknown232 | 0 | 128 | guess |
| 251 | Unknown251 | 0 | 128 | guess |
| 252 | Unknown252 | 0 | 128 | guess |
| 261 | BindDisplayVsyncEvent | 12 | 0 | works |
| 262 | UnbindDisplayVsyncEvent | 12 | 0 | works |
| 263 | BindDisplayRefreshRateEvent | 12 | 0 | works |
| 264 | UnbindDisplayRefreshRateEvent | 12 | 0 | works |
| 265 | BindDisplayHdrStatusEvent | 12 | 0 | works |
| 266 | UnbindDisplayHdrStatusEvent | 12 | 0 | works |
| 267 | BindDisplayHdrPaperWhiteEvent | 12 | 0 | works |
| 268 | UnbindDisplayHdrPaperWhiteEvent | 12 | 0 | works |
| 269 | BindDisplayBufferMaxResolutionEvent | 12 | 0 | works |
| 270 | UnbindDisplayBufferMaxResolutionEvent | 12 | 0 | works |
| 271 | BindDisplayModeCapabilityEvent | 12 | 0 | works |
| 272 | UnbindDisplayModeCapabilityEvent | 12 | 0 | works |
| 301 | SetDisplayModeCapability | 24 | 0 | works |
| 302 | Unknown302 | 0 | 128 | guess |
| 351 | Unknown351 | 0 | 128 | guess |
| 352 | Unknown352 | 0 | 128 | guess |
| 353 | Unknown353 | 0 | 128 | guess |
| 354 | Unknown354 | 0 | 128 | guess |
| 355 | Unknown355 | 0 | 128 | guess |
| 356 | Unknown356 | 0 | 128 | guess |
| 358 | Unknown358 | 0 | 128 | guess |
| 359 | Unknown359 | 0 | 128 | guess |

## syncpoint server

In the shorter form of messages (TIPC).

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Handshake | 8 | 8 | works |
| 1 | GetCount | 0 | 4 | guess |
| 21 | Unknown21 | 4 | 128 | guess |
| 22 | GetSlotEvent | 4 | 0 | guess |
| 103 | QueryCounter | 4 | 12 | works |
| 201 | RequestSlotEvent | 20 | 0 | guess |
| 202 | CancelSlotEvent | 4 | 0 | guess |

## nx2:gpu_time

In the shorter form of messages (TIPC).

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 0 | Handshake | 8 | 8 | works |
| 11 | QueryApplicationGpuTimeSpan | 0 | 0 | fixed |

## nx2:camera

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 3 | OpenCamera | 16 | 8 | guess |
| 21 | GetCameraEvent | 8 | 0 | guess |
| 29 | CheckImagePreference | 0 | 0 | guess |

## nx2:chat:gsv

In the shorter form of messages (TIPC).

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 1 | GetEventId (guessed) | 0 | 4 | guess |
| 11 | GetEvent (guessed) | 4 | 0 | guess |
| 103 | OpenVirtualDisplay | 0 | 0 | fixed |

## nx2:vdec

In the shorter form of messages (TIPC).

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 1 | CreateVideoDecoderService | 0 | 0 | works |

## nx2:vdecsvc

In the shorter form of messages (TIPC).

| Command | Name | In | Out | Answer |
|---:|---|---:|---:|---|
| 3 | GetEvent | 0 | 0 | works |
| 6 | Start | 0 | 0 | works |
| 8 | Flush | 0 | 0 | works |
| 101 | Configure | 16 | 0 | works |
| 109 | SubmitInputBuffer | 12 | 8 | works |
| 115 | Finalize | 0 | 0 | works |
| 200 | Initialize | 20 | 0 | fixed |
| 201 | InitializeWithFlag | 24 | 0 | fixed |
| 202 | InitializeWithFlagAndValue | 32 | 0 | fixed |
| 207 | Stop | 0 | 0 | works |
| 210 | Unknown210 | 16 | 0 | guess |
| 212 | UnregisterBuffer | 4 | 0 | works |
| 213 | GetOutputInfo | 0 | 64 | works |
| 311 | RegisterBuffer | 4 | 16 | works |
| 314 | ReleaseBuffer | 24 | 16 | works |
| 400 | SubmitInputBufferWithInfo | 12 | 8 | works |

## Services that are only opened

A game can connect to these, and each of their commands is an error:
`audrec:u`, `bcat:u`, `btm:u`, `caps:su`, `caps:u`, `csrng`, `fatal:u`, `hidbus`, `irs`, `jit:u`, `ldn:u`, `mii:u`, `mm:u`, `mnpp:app`, `nfc:mf:u`, `nfc:user`, `ngc:u`, `ngct:u`, `npns:u`, `nsd:u`, `ntc`, `nvdrv`, `pdm:qry`, `psm`, `sfdnsres`, `spl:`, `ssl`, `vi:u`.

`bsd:s` and `bsd:a` are refused with error 2021-0008. A game then asks for `bsd:u`.
