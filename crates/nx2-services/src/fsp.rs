//! `fsp-srv`: the game's own files, and its saves. How saves are kept is in [`crate::saves`].

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use nx2_formats::{File, FileTree};
use nx2_kernel::ipc::Object;
use nx2_types::ResultCode;

use crate::control::Control;
use crate::framework::{
    Answer, Call, Command, Interface, Journal, Out, Params, done, fixed, named, real, results,
    token,
};
use crate::saves::{Entry, Saves, Shared, Volume, Which, codes, commit_all, lock, normalize};

/// The game's files. A handle that is cheap to clone.
#[derive(Clone)]
pub(crate) struct Files {
    pub saves: Arc<Mutex<Saves>>,
    pub control: Control,
    pub tree: FileTree,
    pub image: Option<File>,
    /// Sibling program RomFS trees and images by program index (1..=255) for multi-program titles.
    pub siblings: Arc<Mutex<BTreeMap<u8, (FileTree, File)>>>,
    pub systems: Systems,
}

/// The file systems that the game has open, by the numbers of their sessions.
#[derive(Clone, Default)]
pub(crate) struct Systems(Arc<Mutex<BTreeMap<u64, System>>>);

struct System {
    volume: Weak<Mutex<Volume>>,
    read_only: bool,
}

impl Files {
    pub fn sizes(&self, which: Which) -> (u64, u64) {
        match which {
            Which::Account(_) => self.control.account_save(),
            Which::Device => self.control.device_save(),
            Which::Temporary => (self.control.temporary_storage(), 0),
            Which::Cache(_) => self.control.cache_sizes(),
        }
    }

    /// Opens a save, which is made first when `make` is set.
    pub fn open(&self, which: Which, make: bool, call: &Call<'_>) -> Result<Shared, ResultCode> {
        let mut saves = lock(&self.saves);
        let volume =
            if make { saves.ensure(which, self.sizes(which)).map(Some) } else { saves.open(which) };
        volume.map_err(|error| failed(call, &error))?.ok_or(codes::TARGET_NOT_FOUND)
    }

    /// Makes a save with these sizes, or gives them to the one that there is.
    pub fn resize(
        &self,
        which: Which,
        sizes: (u64, u64),
        call: &Call<'_>,
    ) -> Result<(), ResultCode> {
        let volume =
            lock(&self.saves).ensure(which, sizes).map_err(|error| failed(call, &error))?;
        let mut volume = lock(&volume);
        if volume.sizes != sizes {
            volume.resize(sizes).map_err(|error| failed(call, &error))?;
        }
        Ok(())
    }
}

/// Says what went wrong with a file of the host.
fn failed(call: &Call<'_>, error: &std::io::Error) -> ResultCode {
    failed_later(call.journal, error)
}

fn failed_later(journal: &Journal, error: &std::io::Error) -> ResultCode {
    journal.say(format!("a save or a file of the game: {error}"));
    match error.kind() {
        std::io::ErrorKind::ResourceBusy => codes::LOCKED,
        std::io::ErrorKind::StorageFull | std::io::ErrorKind::OutOfMemory => codes::NO_SPACE,
        _ => results::UNKNOWN,
    }
}

/// A `SaveDataAttribute`: which save is meant, and whether the game named itself.
struct Attribute {
    which: Which,
    unnamed: bool,
}

const ATTRIBUTE: usize = 0x40;

/// `fsp-srv`.
pub struct FileService {
    files: Files,
    program: u64,
    make_saves: bool,
    log_mode: u32,
}

impl FileService {
    pub(crate) fn new(files: Files, program: u64) -> Self {
        Self { files, program, make_saves: true, log_mode: 0 }
    }

    fn attribute(&self, params: &mut Params<'_>) -> Result<Attribute, ResultCode> {
        let raw: [u8; ATTRIBUTE] = params.bytes(8)?;
        let word = |at: usize| u64::from_le_bytes(std::array::from_fn(|i| raw[at + i]));
        // A game only gets its own, and none of the console's.
        let whose = word(0);
        if (whose != 0 && whose != self.program) || word(0x18) != 0 {
            return Err(codes::TARGET_NOT_FOUND);
        }
        let user = std::array::from_fn(|i| raw[8 + i]);
        let which = match raw[0x20] {
            1 if user == [0; 16] => return Err(codes::BAD_ARGUMENT),
            1 => Which::Account(user),
            3 => Which::Device,
            4 => Which::Temporary,
            5 => Which::Cache(u16::from_le_bytes([raw[0x22], raw[0x23]])),
            _ => return Err(codes::TARGET_NOT_FOUND),
        };
        Ok(Attribute { which, unnamed: whose == 0 })
    }

    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn yes(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(true).reply()
    }
    fn no(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
    fn own_files(&mut self, call: &mut Call<'_>) -> Answer {
        let volume = Volume::of_game(&self.files.tree);
        call.session(FileSystem::new(&self.files.systems, Arc::new(Mutex::new(volume)), true))
    }
    fn sd_card(&mut self, _: &mut Call<'_>) -> Answer {
        Err(codes::NO_SD_CARD.into())
    }
    fn create(&self, call: &mut Call<'_>, which: Which, sizes: (i64, i64)) -> Answer {
        let size = |size: i64| u64::try_from(size).map_err(|_| codes::BAD_SIZE);
        let sizes = (size(sizes.0)?, size(sizes.1)?);
        if lock(&self.files.saves).open(which).map_err(|e| failed(call, &e))?.is_some() {
            return Err(codes::EXISTS.into());
        }
        self.files.resize(which, sizes, call)?;
        done()
    }
    /// The upstream reference reads the attribute after the sizes here, but before them in the next command. By public descriptions it comes
    /// first in both.
    fn create_save(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let which = self.attribute(&mut params)?.which;
        let sizes = (params.i64()?, params.i64()?);
        self.create(call, which, sizes)
    }
    fn create_save_2(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let _version = params.u32()?;
        let which = self.attribute(&mut params)?.which;
        let sizes = (params.i64()?, params.i64()?);
        self.create(call, which, sizes)
    }
    fn open_save(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let _space = params.bytes::<1>(1)?;
        let Attribute { which, unnamed } = self.attribute(&mut params)?;
        let make = match which {
            Which::Cache(_) | Which::Temporary => true,
            Which::Account(_) | Which::Device => unnamed && self.make_saves,
        };
        let volume = self.files.open(which, make, call)?;
        call.session(FileSystem::new(&self.files.systems, volume, false))
    }
    fn open_save_to_read(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let _space = params.bytes::<1>(1)?;
        let volume = self.files.open(self.attribute(&mut params)?.which, false, call)?;
        call.session(FileSystem::new(&self.files.systems, volume, true))
    }
    fn commits(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(MultiCommitManager { systems: self.files.systems.clone(), all: Vec::new() })
    }
    fn cache_size(&mut self, call: &mut Call<'_>) -> Answer {
        let index = u16::try_from(call.params().u32()?).map_err(|_| codes::BAD_ARGUMENT)?;
        let volume = self.files.open(Which::Cache(index), false, call)?;
        let (data, journal) = lock(&volume).sizes;
        Out::new().u64(data).u64(journal).reply()
    }
    /// The records of all saves that `wanted` takes.
    fn records(&self, call: &Call<'_>, wanted: impl Fn(Which) -> bool) -> Vec<[u8; INFO]> {
        let there = lock(&self.files.saves).list();
        let there = there.into_iter().filter(|which| wanted(*which));
        there
            .filter_map(|which| {
                Some(self.record(which, &self.files.open(which, false, call).ok()?))
            })
            .collect()
    }
    fn record(&self, which: Which, volume: &Shared) -> [u8; INFO] {
        let (kind, user, index) = match which {
            Which::Account(user) => (1, user, 0),
            Which::Device => (3, [0; 16], 0),
            Which::Temporary => (4, [0; 16], 0),
            Which::Cache(index) => (5, [0; 16], index),
        };
        // The number of a save, at the start and after the user, is 0 as in the upstream reference.
        let record = Out::new().u64(0).u8(USER_SPACE).u8(kind).bytes(8, &user).u64(0);
        let record = record.u64(self.program).u64(lock(volume).used()).u16(index).into_bytes();
        let mut info = [0; INFO];
        info[..record.len()].copy_from_slice(&record);
        info
    }
    fn list(&mut self, call: &mut Call<'_>) -> Answer {
        let user_space = call.params().bytes::<1>(1)?[0] == USER_SPACE;
        call.session(SaveList(self.records(call, |_| user_space)))
    }
    fn list_cache(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(SaveList(self.records(call, |which| matches!(which, Which::Cache(_)))))
    }
    /// The first save that has what the filter asks for.
    fn find(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let user_space = params.bytes::<1>(1)?[0] == USER_SPACE;
        let filter: [u8; 8] = params.bytes(8)?;
        let raw: [u8; ATTRIBUTE] = params.bytes(8)?;
        let [by_program, by_kind, by_user, by_number, by_index] =
            std::array::from_fn(|i| filter[i] != 0);
        let whose = u64::from_le_bytes(std::array::from_fn(|i| raw[i]));
        let own = !by_program || whose == self.program;
        let mut found = self.records(call, |_| own && user_space && !by_number);
        found.retain(|info| {
            (!by_kind || info[9] == raw[0x20])
                && (!by_user || info[0x10..0x20] == raw[8..0x18])
                && (!by_index || info[0x38..0x3a] == raw[0x22..0x24])
        });
        let first = found.first().ok_or(codes::TARGET_NOT_FOUND)?;
        call.write(0, first)?;
        Out::new().u64(1).reply()
    }
    fn image(&mut self, call: &mut Call<'_>) -> Answer {
        let image = self.files.image.clone().ok_or(codes::TARGET_NOT_FOUND)?;
        call.session(DataStorage(image))
    }
    fn files_of(&mut self, call: &mut Call<'_>) -> Answer {
        let index = call.params().bytes::<1>(1)?[0];
        if index == 0 {
            return self.own_files(call);
        }
        let tree = lock(&self.files.siblings)
            .get(&index)
            .map(|(tree, _)| tree.clone())
            .ok_or(codes::TARGET_NOT_FOUND)?;
        let volume = Volume::of_game(&tree);
        call.session(FileSystem::new(&self.files.systems, Arc::new(Mutex::new(volume)), true))
    }
    fn image_of(&mut self, call: &mut Call<'_>) -> Answer {
        let index = call.params().bytes::<1>(1)?[0];
        if index == 0 {
            return self.image(call);
        }
        let image = lock(&self.files.siblings)
            .get(&index)
            .map(|(_, image)| image.clone())
            .ok_or(codes::TARGET_NOT_FOUND)?;
        call.session(DataStorage(image))
    }
    fn system_data(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (_storage, number) = (params.bytes::<1>(1)?, params.i64()?);
        call.journal.say(format!("the console's own data {number:016x} is not there"));
        Err(codes::TARGET_NOT_FOUND.into())
    }
    fn no_patch(&mut self, _: &mut Call<'_>) -> Answer {
        Err(codes::TARGET_NOT_FOUND.into())
    }
    fn keep_from_making(&mut self, _: &mut Call<'_>) -> Answer {
        self.make_saves = false;
        done()
    }
    fn set_log(&mut self, call: &mut Call<'_>) -> Answer {
        self.log_mode = call.params().u32()?;
        done()
    }
    fn log(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.log_mode).reply()
    }
    fn log_index(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(2).u32(0).reply()
    }
    fn prohibiter(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(TransferProhibiter)
    }
}

/// Bytes of a `SaveDataInfo`.
const INFO: usize = 0x60;
/// The part of the console's storage that saves of games are in.
const USER_SPACE: u8 = 1;

impl Interface for FileService {
    const NAME: &'static str = "fsp-srv";
    const CMIF: &'static [Command<Self>] = &[
        named(0, "OpenFileSystem"),
        fixed(1, "SetCurrentProcess", 8, 0, Self::nothing),
        real(2, "OpenDataFileSystemByCurrentProcess", 0, 0, Self::own_files),
        named(7, "OpenFileSystemWithPatch"),
        named(8, "OpenFileSystemWithId"),
        named(9, "OpenDataFileSystemByApplicationId"),
        named(11, "OpenBisFileSystem"),
        named(12, "OpenBisStorage"),
        named(13, "InvalidateBisCache"),
        named(17, "OpenHostFileSystem"),
        real(18, "OpenSdCardFileSystem", 0, 0, Self::sd_card),
        named(19, "FormatSdCardFileSystem"),
        named(21, "DeleteSaveDataFileSystem"),
        real(22, "CreateSaveDataFileSystem", 0x90, 0, Self::create_save),
        named(23, "CreateSaveDataFileSystemBySystemSaveDataId"),
        named(25, "DeleteSaveDataFileSystemBySaveDataSpaceId"),
        fixed(27, "IsExFatSupported", 0, 1, Self::yes),
        named(28, "DeleteSaveDataFileSystemBySaveDataAttribute"),
        named(30, "OpenGameCardStorage"),
        named(31, "OpenGameCardFileSystem"),
        named(32, "ExtendSaveDataFileSystem"),
        named(33, "DeleteCacheStorage"),
        real(34, "GetCacheStorageSize", 4, 16, Self::cache_size),
        named(35, "CreateSaveDataFileSystemByHashSalt"),
        named(36, "OpenHostFileSystemWithOption"),
        real(37, "CreateSaveDataFileSystemWithCreationInfo2", 0xa0, 0, Self::create_save_2),
        real(51, "OpenSaveDataFileSystem", 0x48, 0, Self::open_save),
        named(52, "OpenSaveDataFileSystemBySystemSaveDataId"),
        real(53, "OpenReadOnlySaveDataFileSystem", 0x48, 0, Self::open_save_to_read),
        named(57, "ReadSaveDataFileSystemExtraDataBySaveDataSpaceId"),
        named(58, "ReadSaveDataFileSystemExtraData"),
        named(59, "WriteSaveDataFileSystemExtraData"),
        named(60, "OpenSaveDataInfoReader"),
        real(61, "OpenSaveDataInfoReaderBySaveDataSpaceId", 1, 0, Self::list),
        real(62, "OpenSaveDataInfoReaderOnlyCacheStorage", 0, 0, Self::list_cache),
        named(64, "OpenSaveDataInternalStorageFileSystem"),
        named(66, "WriteSaveDataFileSystemExtraData2"),
        real(67, "FindSaveDataWithFilter", 0x50, 8, Self::find),
        named(68, "OpenSaveDataInfoReaderBySaveDataFilter"),
        named(69, "ReadSaveDataFileSystemExtraDataBySaveDataAttribute"),
        named(70, "WriteSaveDataFileSystemExtraDataWithMaskBySaveDataAttribute"),
        named(71, "ReadSaveDataFileSystemExtraDataWithMaskBySaveDataAttribute"),
        named(80, "OpenSaveDataMetaFile"),
        named(81, "OpenSaveDataTransferManager"),
        named(82, "OpenSaveDataTransferManagerVersion2"),
        fixed(83, "OpenSaveDataTransferProhibiter", 8, 0, Self::prohibiter),
        named(84, "ListApplicationAccessibleSaveDataOwnerId"),
        named(100, "OpenImageDirectoryFileSystem"),
        named(101, "OpenBaseFileSystem"),
        named(110, "OpenContentStorageFileSystem"),
        named(120, "OpenCloudBackupWorkStorageFileSystem"),
        named(130, "OpenCustomStorageFileSystem"),
        real(200, "OpenDataStorageByCurrentProcess", 0, 0, Self::image),
        named(201, "OpenDataStorageByProgramId"),
        real(202, "OpenDataStorageByDataId", 16, 0, Self::system_data),
        real(203, "OpenPatchDataStorageByCurrentProcess", 16, 0, Self::no_patch),
        real(204, "OpenDataFileSystemByProgramIndex", 1, 0, Self::files_of),
        real(205, "OpenDataStorageWithProgramIndex", 1, 0, Self::image_of),
        named(206, "OpenDataStorageByPath"),
        fixed(210, "SetCurrentProcess", 8, 0, Self::nothing),
        named(400, "OpenDeviceOperator"),
        named(500, "OpenSdCardDetectionEventNotifier"),
        named(501, "OpenGameCardDetectionEventNotifier"),
        named(510, "OpenSystemDataUpdateEventNotifier"),
        named(601, "QuerySaveDataTotalSize"),
        named(602, "VerifySaveDataFileSystem"),
        named(612, "GetFreeSpaceSizeForSaveData"),
        named(616, "GetSaveDataCommitId"),
        real(631, "IsSdCardAccessible", 0, 1, Self::no),
        named(800, "GetAndClearFileSystemProxyErrorInfo"),
        named(810, "RegisterProgramIndexMapInfo"),
        real(1003, "DisableAutoSaveDataCreation", 0, 0, Self::keep_from_making),
        real(1004, "SetGlobalAccessLogMode", 4, 0, Self::set_log),
        real(1005, "GetGlobalAccessLogMode", 0, 4, Self::log),
        fixed(1006, "OutputAccessLogToSdCard", 0, 0, Self::nothing),
        fixed(1011, "GetProgramIndexForAccessLog", 0, 8, Self::log_index),
        fixed(1016, "FlushAccessLogOnSdCard", 0, 0, Self::nothing),
        real(1200, "OpenMultiCommitManager", 0, 0, Self::commits),
    ];
}

/// `ISaveDataTransferProhibiter`. Saves are never sent to another console, so there is nothing to stop.
pub struct TransferProhibiter;

impl Interface for TransferProhibiter {
    const NAME: &'static str = "ISaveDataTransferProhibiter";
}

/// `ISaveDataInfoReader`: what is left to read.
pub struct SaveList(Vec<[u8; INFO]>);

impl SaveList {
    fn read(&mut self, call: &mut Call<'_>) -> Answer {
        let count = call.write_items(0, &self.0)?;
        self.0.drain(..count);
        Out::new().u64(count as u64).reply()
    }
}

impl Interface for SaveList {
    const NAME: &'static str = "ISaveDataInfoReader";
    const CMIF: &'static [Command<Self>] = &[real(0, "ReadSaveDataInfo", 0, 8, Self::read)];
}

/// The `IStorage` of `fsp-srv`: bytes without a structure.
pub struct DataStorage(File);

/// An offset and a size from the game.
fn stretch(params: &mut Params<'_>) -> Result<(u64, u64), ResultCode> {
    let offset = u64::try_from(params.i64()?).map_err(|_| codes::BAD_OFFSET)?;
    let size = u64::try_from(params.i64()?).map_err(|_| codes::BAD_SIZE)?;
    Ok((offset, size))
}

impl DataStorage {
    fn read(&mut self, call: &mut Call<'_>) -> Answer {
        let (offset, size) = stretch(&mut call.params())?;
        if offset.checked_add(size).is_none_or(|end| end > self.0.size()) {
            return Err(codes::OUT_OF_RANGE.into());
        }
        let (file, journal) = (self.0.clone(), call.journal.clone());
        call.fill_later(0, size, move |at, part| {
            file.read_at(offset + at, part).map_err(|error| failed_later(&journal, &error))
        })?;
        done()
    }
    fn size(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(self.0.size()).reply()
    }
}

impl Interface for DataStorage {
    const NAME: &'static str = "fsp:IStorage";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "Read", 16, 0, Self::read),
        named(1, "Write"),
        named(2, "Flush"),
        named(3, "SetSize"),
        real(4, "GetSize", 0, 8, Self::size),
        named(5, "OperateRange"),
    ];
}

/// `IFileSystem`.
pub struct FileSystem {
    volume: Shared,
    read_only: bool,
    token: u64,
    systems: Systems,
}

impl Drop for FileSystem {
    fn drop(&mut self) {
        lock(&self.systems.0).remove(&self.token);
    }
}

/// `IMultiCommitManager`: one commit for several saves.
pub struct MultiCommitManager {
    systems: Systems,
    all: Vec<Shared>,
}

impl MultiCommitManager {
    /// The game names a file system that it has open: as an object of its domain, or with a handle.
    fn add(&mut self, call: &mut Call<'_>) -> Answer {
        let request = call.request;
        let mut given = request.objects.iter().chain(request.moved).chain(request.copied);
        let Some(Object::Session(token)) = given.next() else {
            return Err(codes::BAD_ARGUMENT.into());
        };
        let systems = lock(&self.systems.0);
        let system = systems.get(token).ok_or(codes::BAD_ARGUMENT)?;
        if system.read_only {
            return Err(codes::NO_WRITING.into());
        }
        let volume = system.volume.upgrade().ok_or(codes::BAD_ARGUMENT)?;
        // Two sessions can have the same save open.
        if !self.all.iter().any(|v| Arc::ptr_eq(v, &volume)) {
            self.all.push(volume);
        }
        done()
    }
    fn commit(&mut self, call: &mut Call<'_>) -> Answer {
        let mut volumes: Vec<_> = self.all.iter().map(|volume| lock(volume)).collect();
        commit_all(&mut volumes).map_err(|error| failed(call, &error))?;
        done()
    }
}

impl Interface for MultiCommitManager {
    const NAME: &'static str = "IMultiCommitManager";
    const CMIF: &'static [Command<Self>] =
        &[real(1, "Add", 0, 0, Self::add), real(2, "Commit", 0, 0, Self::commit)];
}

/// A path in a buffer, up to its 0.
fn path(call: &Call<'_>, index: usize) -> Result<String, ResultCode> {
    let raw = call.read(index)?;
    normalize(raw.split(|b| *b == 0).next().unwrap_or_default())
}

impl FileSystem {
    fn new(systems: &Systems, volume: Shared, read_only: bool) -> Self {
        let token = token();
        let system = System { volume: Arc::downgrade(&volume), read_only };
        lock(&systems.0).insert(token, system);
        Self { volume, read_only, token, systems: systems.clone() }
    }
    fn change(&self) -> Result<MutexGuard<'_, Volume>, ResultCode> {
        if self.read_only { Err(codes::NO_WRITING) } else { Ok(lock(&self.volume)) }
    }
    fn create_file(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let _option = params.u32()?;
        let size = u64::try_from(params.i64()?).map_err(|_| codes::BAD_SIZE)?;
        self.change()?.create_file(&path(call, 0)?, size)?;
        done()
    }
    fn delete_file(&mut self, call: &mut Call<'_>) -> Answer {
        self.change()?.delete_file(&path(call, 0)?)?;
        done()
    }
    fn create_folder(&mut self, call: &mut Call<'_>) -> Answer {
        self.change()?.create_folder(&path(call, 0)?)?;
        done()
    }
    fn delete_folder(&mut self, call: &mut Call<'_>) -> Answer {
        self.change()?.delete_folder(&path(call, 0)?)?;
        done()
    }
    fn delete_all(&mut self, call: &mut Call<'_>) -> Answer {
        let path = path(call, 0)?;
        let mut volume = self.change()?;
        volume.clean_folder(&path)?;
        if !path.is_empty() {
            volume.delete_folder(&path)?;
        }
        done()
    }
    fn clean(&mut self, call: &mut Call<'_>) -> Answer {
        self.change()?.clean_folder(&path(call, 0)?)?;
        done()
    }
    fn rename_file(&mut self, call: &mut Call<'_>) -> Answer {
        self.change()?.rename(&path(call, 0)?, &path(call, 1)?, true)?;
        done()
    }
    fn rename_folder(&mut self, call: &mut Call<'_>) -> Answer {
        self.change()?.rename(&path(call, 0)?, &path(call, 1)?, false)?;
        done()
    }
    fn kind(&mut self, call: &mut Call<'_>) -> Answer {
        Out::new().u32(lock(&self.volume).is_file(&path(call, 0)?)?.into()).reply()
    }
    fn open_file(&mut self, call: &mut Call<'_>) -> Answer {
        let mode = call.params().u32()?;
        if mode & 3 == 0 || mode > 7 {
            return Err(codes::BAD_MODE.into());
        }
        let volume = lock(&self.volume);
        let entry = volume.file(&path(call, 0)?)?;
        if mode & WRITE != 0 && self.read_only {
            return Err(codes::NO_WRITING.into());
        }
        drop(volume);
        call.session(OpenFile { volume: self.volume.clone(), entry, mode })
    }
    fn open_folder(&mut self, call: &mut Call<'_>) -> Answer {
        let mode = call.params().u32()?;
        let mut listed = lock(&self.volume).list(&path(call, 0)?)?;
        listed.retain(|entry| mode & if entry.size.is_some() { 2 } else { 1 } != 0);
        let entries = listed.iter().map(|entry| {
            let mut raw = [0; DIRECTORY_ENTRY];
            crate::copy_text(&mut raw[..0x301], &entry.name);
            raw[0x304] = entry.size.is_some().into();
            raw[0x308..].copy_from_slice(&entry.size.unwrap_or(0).to_le_bytes());
            raw
        });
        call.session(Directory { entries: entries.collect(), read: 0 })
    }
    fn commit(&mut self, call: &mut Call<'_>) -> Answer {
        self.change()?.commit().map_err(|error| failed(call, &error))?;
        done()
    }
    fn free_space(&mut self, call: &mut Call<'_>) -> Answer {
        path(call, 0)?;
        let volume = lock(&self.volume);
        Out::new().u64(volume.total().saturating_sub(volume.used())).reply()
    }
    fn total_space(&mut self, call: &mut Call<'_>) -> Answer {
        path(call, 0)?;
        Out::new().u64(lock(&self.volume).total()).reply()
    }
    /// Which lengths are limited, and the limits: names to 0x80 bytes and paths to 0x300, as in the upstream reference.
    fn limits(&mut self, _: &mut Call<'_>) -> Answer {
        const NAME: u32 = 0x80;
        const PATH: u32 = 0x300;
        let limits = [NAME, NAME, PATH, PATH, PATH, PATH, PATH, PATH, PATH, NAME, NAME, PATH, PATH];
        let mut out = Out::new().bytes(1, &[1; 13]).bytes(1, &[0; 0x18]);
        for limit in limits {
            out = out.u32(limit);
        }
        out.bytes(4, &[0; 0x64]).reply()
    }
}

/// Bytes of a `DirectoryEntry`.
const DIRECTORY_ENTRY: usize = 0x310;

impl Interface for FileSystem {
    const NAME: &'static str = "IFileSystem";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "CreateFile", 16, 0, Self::create_file),
        real(1, "DeleteFile", 0, 0, Self::delete_file),
        real(2, "CreateDirectory", 0, 0, Self::create_folder),
        real(3, "DeleteDirectory", 0, 0, Self::delete_folder),
        real(4, "DeleteDirectoryRecursively", 0, 0, Self::delete_all),
        real(5, "RenameFile", 0, 0, Self::rename_file),
        real(6, "RenameDirectory", 0, 0, Self::rename_folder),
        real(7, "GetEntryType", 0, 4, Self::kind),
        real(8, "OpenFile", 4, 0, Self::open_file),
        real(9, "OpenDirectory", 4, 0, Self::open_folder),
        real(10, "Commit", 0, 0, Self::commit),
        real(11, "GetFreeSpaceSize", 0, 8, Self::free_space),
        real(12, "GetTotalSpaceSize", 0, 8, Self::total_space),
        real(13, "CleanDirectoryRecursively", 0, 0, Self::clean),
        named(14, "GetFileTimeStampRaw"),
        named(15, "QueryEntry"),
        fixed(16, "GetFileSystemAttribute", 0, 0xc0, Self::limits),
    ];
    fn token(&self) -> u64 {
        self.token
    }
}

const READ: u32 = 1;
const WRITE: u32 = 2;
const APPEND: u32 = 4;

/// `IFile`.
pub struct OpenFile {
    volume: Shared,
    entry: Arc<Entry>,
    mode: u32,
}

impl OpenFile {
    fn read(&mut self, call: &mut Call<'_>) -> Answer {
        if self.mode & READ == 0 {
            return Err(codes::NO_READING.into());
        }
        let mut params = call.params();
        let _option = params.u32()?;
        let (offset, size) = stretch(&mut params)?;
        let left = self.entry.size().checked_sub(offset).ok_or(codes::OUT_OF_RANGE)?;
        let size = size.min(left);
        call.fill(0, size, |call, at, part| {
            self.entry.read(offset + at, part).map_err(|error| failed(call, &error))
        })?;
        Out::new().u64(size).reply()
    }
    /// Gives the file another size. It has room for it.
    fn change_size(&self, call: &Call<'_>, size: u64) -> Result<(), ResultCode> {
        let mut volume = lock(&self.volume);
        volume.room_for(size.saturating_sub(self.entry.size()))?;
        self.entry.resize(size).map_err(|error| failed(call, &error))?;
        volume.changed = true;
        Ok(())
    }
    fn write(&mut self, call: &mut Call<'_>) -> Answer {
        if self.mode & WRITE == 0 {
            return Err(codes::NO_WRITING.into());
        }
        let mut params = call.params();
        let _option = params.u32()?;
        let (offset, size) = stretch(&mut params)?;
        if call.input_size(0) < size {
            return Err(results::TOO_SHORT.into());
        }
        let end = offset.checked_add(size).ok_or(codes::OUT_OF_RANGE)?;
        if end > self.entry.size() {
            if self.mode & APPEND == 0 {
                return Err(codes::NO_APPEND.into());
            }
            self.change_size(call, end)?;
        }
        call.drain(0, size, |call, at, part| {
            self.entry.write(offset + at, part).map_err(|error| failed(call, &error))
        })?;
        lock(&self.volume).changed |= size != 0;
        done()
    }
    /// What is written lasts only from the commit on, so there is nothing to push along.
    fn flush(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn set_size(&mut self, call: &mut Call<'_>) -> Answer {
        if self.mode & WRITE == 0 {
            return Err(codes::NO_WRITING.into());
        }
        let size = u64::try_from(call.params().i64()?).map_err(|_| codes::BAD_SIZE)?;
        self.change_size(call, size)?;
        done()
    }
    fn size(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(self.entry.size()).reply()
    }
}

impl Interface for OpenFile {
    const NAME: &'static str = "IFile";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "Read", 24, 8, Self::read),
        real(1, "Write", 24, 0, Self::write),
        real(2, "Flush", 0, 0, Self::flush),
        real(3, "SetSize", 8, 0, Self::set_size),
        real(4, "GetSize", 0, 8, Self::size),
        named(5, "OperateRange"),
        named(6, "OperateRangeWithBuffer"),
    ];
}

/// `IDirectory`: what was in a folder when it was opened.
pub struct Directory {
    entries: Vec<[u8; DIRECTORY_ENTRY]>,
    read: usize,
}

impl Directory {
    fn next(&mut self, call: &mut Call<'_>) -> Answer {
        let count = call.write_items(0, &self.entries[self.read..])?;
        self.read += count;
        Out::new().u64(count as u64).reply()
    }
    fn count(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(self.entries.len() as u64).reply()
    }
}

impl Interface for Directory {
    const NAME: &'static str = "IDirectory";
    const CMIF: &'static [Command<Self>] =
        &[real(0, "Read", 0, 8, Self::next), real(1, "GetEntryCount", 0, 8, Self::count)];
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction::{In, Out as Write};
    use nx2_kernel::ipc::{Buffer, Outcome};
    use nx2_types::VAddr;

    use super::*;
    use crate::saves::tests::Scratch;
    use crate::testing::{AT, FakeKernel, Probe, buffer, memory};

    const PLAYER: [u8; 16] = *b"player number 1!";
    const PROGRAM: u64 = 0x1234;

    fn service(folder: &Scratch) -> Probe<FileService> {
        let files = crate::test_console_in(folder.0.clone()).shared.files;
        Probe::new(FileService::new(files, PROGRAM))
    }

    fn all(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }

    fn attribute(program: u64, kind: u8, index: u8) -> [u8; ATTRIBUTE] {
        let mut raw = [0; ATTRIBUTE];
        raw[..8].copy_from_slice(&program.to_le_bytes());
        if kind == 1 {
            raw[8..24].copy_from_slice(&PLAYER);
        }
        (raw[0x20], raw[0x22]) = (kind, index);
        raw
    }

    fn space_and(program: u64, kind: u8, index: u8) -> Vec<u8> {
        all(&[&[1, 0, 0, 0, 0, 0, 0, 0], &attribute(program, kind, index)])
    }

    /// Paths in the test memory, each in a buffer as games send them.
    fn paths<const N: usize>(kernel: &FakeKernel, paths: [&str; N]) -> [Buffer; N] {
        let mut number = 0;
        paths.map(|path| {
            let mut raw = [0xaa; 0x301];
            raw[..path.len()].copy_from_slice(path.as_bytes());
            raw[path.len()] = 0;
            number += 1;
            let offset = 0x1000 * number;
            kernel.space.copy_in(VAddr(AT + offset), &raw).expect("mapped");
            buffer(offset, 0x301, In, true)
        })
    }

    fn at(option: u32, offset: i64, size: i64) -> Vec<u8> {
        all(&[&option.to_le_bytes(), &[0; 4], &offset.to_le_bytes(), &size.to_le_bytes()])
    }

    fn open_file(
        fs: &mut Probe<FileSystem>,
        kernel: &mut FakeKernel,
        path: &str,
        mode: u8,
    ) -> Probe<OpenFile> {
        let path = paths(kernel, [path]);
        let mut reply = fs.full(kernel, 8, &[mode, 0, 0, 0], &path, &[]);
        assert_eq!(reply.result, ResultCode::SUCCESS);
        Probe::over(reply.sessions.remove(0), fs.journal.clone())
    }

    fn write_file(fs: &mut Probe<FileSystem>, kernel: &mut FakeKernel, path: &str, data: &[u8]) {
        let made = paths(kernel, [path]);
        fs.gives_with(kernel, 0, &at(0, 0, 0)[..16], &made, &[]);
        kernel.space.copy_in(VAddr(AT), data).expect("mapped");
        let mut file = open_file(fs, kernel, path, 6);
        let from = [buffer(0, data.len() as u64, In, false)];
        file.gives_with(kernel, 1, &at(1, 0, data.len() as i64), &from, &[]);
    }

    #[test]
    fn the_games_own_files() {
        let (kernel, folder) = (&mut FakeKernel::new(), Scratch::new());
        let mut fsp = service(&folder);
        let mut image: Probe<DataStorage> = fsp.opens(kernel, 200, &[]);
        image.gives(kernel, 4, &[], &8_u64.to_le_bytes());
        let to = [buffer(0, 16, Write, false)];
        let read = |offset: i64, size: i64| all(&[&offset.to_le_bytes(), &size.to_le_bytes()]);
        image.gives_with(kernel, 0, &read(3, 5), &to, &[]);
        assert_eq!(memory(kernel, 0, 6), *b"image\0");
        for (request, code) in [
            (read(4, 5), codes::OUT_OF_RANGE),
            (read(i64::MAX, i64::MAX), codes::OUT_OF_RANGE),
            (read(-1, 1), codes::BAD_OFFSET),
            (read(0, -1), codes::BAD_SIZE),
            (read(0, 8), results::TOO_SHORT),
        ] {
            let small = [buffer(0, 7, Write, false)];
            assert_eq!(image.full(kernel, 0, &request, &small, &[]).result, code);
        }
        image.all_tried(kernel);
        let _: Probe<DataStorage> = fsp.opens(kernel, 205, &[0]);
        fsp.fails(kernel, 205, &[1], codes::TARGET_NOT_FOUND);

        let mut tree: Probe<FileSystem> = fsp.opens(kernel, 2, &[]);
        let mut file = open_file(&mut tree, kernel, "/a/b.bin", 1);
        file.gives_with(kernel, 0, &at(0, 2, 100), &to, &4_u64.to_le_bytes());
        assert_eq!(memory(kernel, 0, 4), *b"side");
        let made = paths(kernel, ["/new"]);
        assert_eq!(tree.full(kernel, 0, &[0; 16], &made, &[]).result, codes::NO_WRITING);
        let there = paths(kernel, ["/c"]);
        assert_eq!(tree.full(kernel, 8, &[2, 0, 0, 0], &there, &[]).result, codes::NO_WRITING);
        assert!(!folder.0.exists());
    }

    #[test]
    fn a_large_read_is_not_done_inside_of_the_request() {
        const SIZE: usize = 0x4000;
        struct Broken;
        impl nx2_formats::Source for Broken {
            fn size(&self) -> u64 {
                SIZE as u64
            }
            fn read_at(&self, _: u64, _: &mut [u8]) -> std::io::Result<()> {
                Err(std::io::ErrorKind::NotFound.into())
            }
        }
        let kernel = &mut FakeKernel::new();
        let bytes: Vec<u8> = (0..=u8::MAX).cycle().take(SIZE + 5).collect();
        let to = [buffer(0, SIZE as u64, Write, false)];
        let read = all(&[&5_i64.to_le_bytes(), &(SIZE as i64).to_le_bytes()]);
        let request = nx2_kernel::ipc::Request {
            protocol: nx2_kernel::ipc::Protocol::Cmif,
            command: 0,
            data: &read,
            copied: &[],
            moved: &[],
            objects: &[],
            buffers: &to,
            pid: None,
        };
        let mut image = Probe::new(DataStorage(Arc::new(bytes.clone())));
        let Outcome::Later(work) = image.session.request(&request, kernel) else {
            panic!("the kernel would wait for the file");
        };
        assert_eq!(memory(kernel, 0, SIZE), [0; SIZE]);
        assert_eq!(work().result, ResultCode::SUCCESS);
        assert_eq!(memory(kernel, 0, SIZE), bytes[5..]);
        let mut broken = Probe::new(DataStorage(Arc::new(Broken)));
        let read = all(&[&[0; 8], &(SIZE as i64).to_le_bytes()]);
        assert_eq!(broken.full(kernel, 0, &read, &to, &[]).result, results::UNKNOWN);
    }

    #[test]
    fn one_commit_for_several_saves() {
        let (kernel, folder) = (&mut FakeKernel::new(), Scratch::new());
        let mut fsp = service(&folder);
        let mut commits: Probe<MultiCommitManager> = fsp.opens(kernel, 1200, &[]);
        commits.gives(kernel, 2, &[], &[]);
        let which = [space_and(0, 1, 0), space_and(0, 3, 0)];
        let mut saves = which.clone().map(|w| fsp.opens::<FileSystem>(kernel, 51, &w));
        // The same save again, and one that nobody adds.
        let again: Probe<FileSystem> = fsp.opens(kernel, 51, &which[0]);
        let cache = space_and(0, 5, 1);
        let mut other: Probe<FileSystem> = fsp.opens(kernel, 51, &cache);
        for fs in saves.iter_mut().chain([&mut other]) {
            write_file(fs, kernel, "/a", b"data");
        }
        let object = |fs: &Probe<FileSystem>| Object::Session(fs.session.token());
        assert_ne!(object(&saves[0]), object(&again));
        for given in [object(&saves[0]), object(&again)] {
            commits.objects = vec![given];
            commits.gives(kernel, 1, &[], &[]);
        }
        // Without a domain, it comes as a handle.
        commits.objects.clear();
        let handle = [object(&saves[1])];
        assert_eq!(commits.full(kernel, 1, &[], &[], &handle).result, ResultCode::SUCCESS);

        let own: Probe<FileSystem> = fsp.opens(kernel, 2, &[]);
        let gone = object(&again);
        drop(again);
        for (given, code) in [
            (object(&own), codes::NO_WRITING),
            (gone, codes::BAD_ARGUMENT),
            (Object::Session(0), codes::BAD_ARGUMENT),
            (Object::Other(1), codes::BAD_ARGUMENT),
        ] {
            commits.objects = vec![given];
            commits.fails(kernel, 1, &[], code);
        }
        commits.gives(kernel, 2, &[], &[]);
        commits.all_tried(kernel);
        drop((saves, other, fsp));

        let mut fsp = service(&folder);
        for (which, expected) in
            [(&which[0], Ok(())), (&which[1], Ok(())), (&cache, Err(codes::NOT_FOUND))]
        {
            let mut fs: Probe<FileSystem> = fsp.opens(kernel, 51, which);
            let path = paths(kernel, ["/a"]);
            let result = fs.full(kernel, 7, &[], &path, &[]).result;
            assert_eq!(result, expected.err().unwrap_or_default());
        }
    }

    #[test]
    fn a_save_is_written_committed_and_read_again() {
        let (kernel, folder) = (&mut FakeKernel::new(), Scratch::new());
        let mut fsp = service(&folder);
        // By its own number a game gets what is there, and with 0 also what is made for it.
        fsp.fails(kernel, 51, &space_and(PROGRAM, 1, 0), codes::TARGET_NOT_FOUND);
        let mut fs: Probe<FileSystem> = fsp.opens(kernel, 51, &space_and(0, 1, 0));
        let folder_path = paths(kernel, ["/d"]);
        fs.gives_with(kernel, 2, &[], &folder_path, &[]);
        write_file(&mut fs, kernel, "/d/save.bin", b"progress");
        fs.gives(kernel, 10, &[], &[]);
        write_file(&mut fs, kernel, "/d/lost", b"x");
        drop((fs, fsp));

        let mut fsp = service(&folder);
        let mut fs: Probe<FileSystem> = fsp.opens(kernel, 53, &space_and(PROGRAM, 1, 0));
        let mut file = open_file(&mut fs, kernel, "/d/save.bin", 1);
        file.gives(kernel, 4, &[], &8_u64.to_le_bytes());
        let to = [buffer(0, 8, Write, false)];
        file.gives_with(kernel, 0, &at(0, 0, 8), &to, &8_u64.to_le_bytes());
        assert_eq!(memory(kernel, 0, 8), *b"progress");
        let lost = paths(kernel, ["/d/lost"]);
        assert_eq!(fs.full(kernel, 7, &[], &lost, &[]).result, codes::NOT_FOUND);
        assert_eq!(fs.full(kernel, 1, &[], &lost, &[]).result, codes::NO_WRITING);
        fs.fails(kernel, 10, &[], codes::NO_WRITING);
    }

    #[test]
    fn files_and_folders() {
        let (kernel, folder) = (&mut FakeKernel::new(), Scratch::new());
        let mut fsp = service(&folder);
        let mut fs: Probe<FileSystem> = fsp.opens(kernel, 51, &space_and(0, 1, 0));
        write_file(&mut fs, kernel, "/a", b"12345");
        for path in ["/d", "/d/e"] {
            let path = paths(kernel, [path]);
            fs.gives_with(kernel, 2, &[], &path, &[]);
        }
        let there = paths(kernel, ["/a"]);
        fs.gives_with(kernel, 7, &[], &there, &[1, 0, 0, 0]);
        let root = paths(kernel, ["/"]);
        fs.gives_with(kernel, 7, &[], &root, &[0; 4]);
        fs.gives_with(kernel, 11, &[], &root, &(0x10_0000_u64 - 5).to_le_bytes());
        fs.gives_with(kernel, 12, &[], &root, &0x10_0000_u64.to_le_bytes());

        for (mode, count) in [(1_u8, 1_u64), (2, 1), (3, 2)] {
            let mut reply = fs.full(kernel, 9, &[mode, 0, 0, 0], &root, &[]);
            let session = reply.sessions.remove(0);
            let mut entries: Probe<Directory> = Probe::over(session, fs.journal.clone());
            entries.gives(kernel, 1, &[], &count.to_le_bytes());
            // Room for one and a half.
            let to = [buffer(0, 0x490, Write, false)];
            for _ in 0..count {
                entries.gives_with(kernel, 0, &[], &to, &1_u64.to_le_bytes());
            }
            entries.gives_with(kernel, 0, &[], &to, &0_u64.to_le_bytes());
            let last = memory(kernel, 0, DIRECTORY_ENTRY);
            let expected = if mode == 2 { (b'a', 1, 5) } else { (b'd', 0, 0) };
            assert_eq!((last[0], last[0x304], last[0x308]), expected);
            entries.all_tried(kernel);
        }

        let mut file = open_file(&mut fs, kernel, "/a", 3);
        let from = [buffer(0, 4, In, false)];
        let write = file.full(kernel, 1, &at(0, 3, 4), &from, &[]);
        assert_eq!(write.result, codes::NO_APPEND);
        let write = file.full(kernel, 1, &at(0, 0, 5), &from, &[]);
        assert_eq!(write.result, results::TOO_SHORT);
        let far = at(0, i64::MAX, 4);
        assert_eq!(file.full(kernel, 1, &far, &from, &[]).result, codes::NO_APPEND);
        file.gives(kernel, 2, &[], &[]);
        file.gives(kernel, 3, &9_u64.to_le_bytes(), &[]);
        file.fails(kernel, 3, &(1_i64 << 40).to_le_bytes(), codes::NO_SPACE);
        file.gives(kernel, 4, &[], &9_u64.to_le_bytes());
        let to = [buffer(0, 16, Write, false)];
        file.gives_with(kernel, 0, &at(0, 9, 4), &to, &0_u64.to_le_bytes());
        assert_eq!(file.full(kernel, 0, &at(0, 10, 4), &to, &[]).result, codes::OUT_OF_RANGE);
        // It is open, so it stays.
        assert_eq!(fs.full(kernel, 1, &[], &there, &[]).result, codes::LOCKED);
        file.all_tried(kernel);
        let mut reader = open_file(&mut fs, kernel, "/a", 1);
        reader.fails(kernel, 3, &[0; 8], codes::NO_WRITING);
        assert_eq!(reader.full(kernel, 1, &at(0, 0, 4), &from, &[]).result, codes::NO_WRITING);
        drop(reader);
        let mut writer = open_file(&mut fs, kernel, "/a", 2);
        assert_eq!(writer.full(kernel, 0, &at(0, 0, 4), &to, &[]).result, codes::NO_READING);
        drop(writer);
        for mode in [0, 4, 8] {
            assert_eq!(fs.full(kernel, 8, &[mode, 0, 0, 0], &there, &[]).result, codes::BAD_MODE);
        }

        let names = paths(kernel, ["/a", "/d/e/b"]);
        fs.gives_with(kernel, 5, &[], &names, &[]);
        let names = paths(kernel, ["/d/e", "/f"]);
        fs.gives_with(kernel, 6, &[], &names, &[]);
        let moved = paths(kernel, ["/f/b"]);
        fs.gives_with(kernel, 1, &[], &moved, &[]);
        let empty = paths(kernel, ["/f"]);
        fs.gives_with(kernel, 3, &[], &empty, &[]);
        let full = paths(kernel, ["/d"]);
        fs.gives_with(kernel, 13, &[], &full, &[]);
        fs.gives_with(kernel, 4, &[], &full, &[]);
        let root = paths(kernel, ["/"]);
        fs.gives_with(kernel, 4, &[], &root, &[]);
        let limits = fs.call(kernel, 16, &[]).data;
        assert_eq!((limits.len(), limits[12], limits[13]), (0xc0, 1, 0));
        assert_eq!(limits[0x28..0x32], [0x80, 0, 0, 0, 0x80, 0, 0, 0, 0, 3]);
        fs.gives(kernel, 10, &[], &[]);
        fs.all_tried(kernel);
    }

    #[test]
    fn a_path_cannot_leave_the_save() {
        let (kernel, folder) = (&mut FakeKernel::new(), Scratch::new());
        let mut fsp = service(&folder);
        let mut fs: Probe<FileSystem> = fsp.opens(kernel, 51, &space_and(0, 1, 0));
        std::fs::write(folder.0.join("secret"), b"data").expect("the folder is there");
        for path in ["/../secret", "/../../secret", "/d/../../../secret"] {
            let outside = paths(kernel, [path, path]);
            for command in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13] {
                let reply = fs.full(kernel, command, &at(1, 0, 0), &outside, &[]);
                assert_eq!(reply.result, codes::ABOVE_ROOT, "{command} {path}");
            }
        }
        // Inside the save such a name is a name, whatever the host has there.
        let host = paths(kernel, [folder.0.join("secret").to_str().expect("it is text")]);
        assert_eq!(fs.full(kernel, 7, &[], &host, &[]).result, codes::NOT_FOUND);
        assert_eq!(std::fs::read(folder.0.join("secret")).expect("it is there"), b"data");
        // Without a 0, and without a buffer.
        let no_end = [buffer(0, 0x1000, In, true)];
        assert_eq!(fs.full(kernel, 7, &[], &no_end, &[]).result, codes::BAD_FORMAT);
        fs.fails(kernel, 7, &[], results::TOO_SHORT);
    }

    #[test]
    fn saves_are_made_found_and_listed() {
        let (kernel, folder) = (&mut FakeKernel::new(), Scratch::new());
        let mut fsp = service(&folder);
        let sizes = |data: i64, journal: i64| all(&[&data.to_le_bytes(), &journal.to_le_bytes()]);
        let device = all(&[&attribute(0, 3, 0), &sizes(100, 10), &[0; 0x40]]);
        fsp.gives(kernel, 22, &device, &[]);
        fsp.fails(kernel, 22, &device, codes::EXISTS);
        let cache = all(&[&[0; 8], &attribute(PROGRAM, 5, 2), &sizes(200, 20), &[0; 0x48]]);
        fsp.gives(kernel, 37, &cache, &[]);
        fsp.gives(kernel, 34, &[2, 0, 0, 0], &sizes(200, 20));
        fsp.fails(kernel, 34, &[1, 0, 0, 0], codes::TARGET_NOT_FOUND);
        fsp.fails(kernel, 34, &[0, 0, 1, 0], codes::BAD_ARGUMENT);

        // Not another game's, and not the console's.
        for request in [space_and(PROGRAM + 1, 3, 0), space_and(0, 0, 0), space_and(0, 9, 0)] {
            fsp.fails(kernel, 51, &request, codes::TARGET_NOT_FOUND);
        }
        let mut nobody = space_and(0, 1, 0);
        nobody[16..32].fill(0);
        fsp.fails(kernel, 51, &nobody, codes::BAD_ARGUMENT);

        let to = [buffer(0, 0x100, Write, false)];
        let mut list: Probe<SaveList> = fsp.opens(kernel, 61, &[1]);
        list.gives_with(kernel, 0, &[], &to, &2_u64.to_le_bytes());
        let infos = memory(kernel, 0, 2 * INFO);
        assert_eq!((infos[8], infos[9], infos[0x38]), (1, 5, 2));
        assert_eq!((infos[INFO + 9], infos[INFO + 0x28]), (3, 0x34));
        list.gives_with(kernel, 0, &[], &to, &0_u64.to_le_bytes());
        list.all_tried(kernel);
        let mut list: Probe<SaveList> = fsp.opens(kernel, 61, &[0]);
        list.gives_with(kernel, 0, &[], &to, &0_u64.to_le_bytes());
        let mut list: Probe<SaveList> = fsp.opens(kernel, 62, &[]);
        list.gives_with(kernel, 0, &[], &to, &1_u64.to_le_bytes());

        let filter =
            |by: [u8; 8], kind| all(&[&[1, 0, 0, 0, 0, 0, 0, 0], &by, &attribute(0, kind, 0)]);
        fsp.gives_with(kernel, 67, &filter([0, 1, 0, 0, 0, 0, 0, 0], 3), &to, &1_u64.to_le_bytes());
        assert_eq!(memory(kernel, 9, 1), [3]);
        for by in [[0, 1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 0, 0]] {
            let reply = fsp.full(kernel, 67, &filter(by, 1), &to, &[]);
            assert_eq!(reply.result, codes::TARGET_NOT_FOUND);
        }

        // Temporary storage is the same as long as the game runs, and never on the disk.
        let mut first: Probe<FileSystem> = fsp.opens(kernel, 51, &space_and(0, 4, 0));
        write_file(&mut first, kernel, "/t", b"x");
        first.gives(kernel, 10, &[], &[]);
        drop(first);
        let mut again: Probe<FileSystem> = fsp.opens(kernel, 51, &space_and(0, 4, 0));
        let there = paths(kernel, ["/t"]);
        again.gives_with(kernel, 7, &[], &there, &[1, 0, 0, 0]);
        drop(again);
        let mut other = service(&folder);
        let mut fresh: Probe<FileSystem> = other.opens(kernel, 51, &space_and(0, 4, 0));
        assert_eq!(fresh.full(kernel, 7, &[], &there, &[]).result, codes::NOT_FOUND);
        let _: Probe<FileSystem> = other.opens(kernel, 53, &space_and(0, 3, 0));

        fsp.gives(kernel, 1003, &[], &[]);
        fsp.fails(kernel, 51, &space_and(0, 1, 0), codes::TARGET_NOT_FOUND);
        for command in [1, 210] {
            fsp.gives(kernel, command, &[0; 8], &[]);
        }
        let _: Probe<FileSystem> = fsp.opens(kernel, 2, &[]);
        fsp.fails(kernel, 18, &[], codes::NO_SD_CARD);
        fsp.gives(kernel, 27, &[], &[1, 0, 0, 0]);
        fsp.gives(kernel, 631, &[], &[0; 4]);
        let _: Probe<FileSystem> = fsp.opens(kernel, 53, &space_and(0, 3, 0));
        let _: Probe<TransferProhibiter> = fsp.opens(kernel, 83, &[0; 8]);
        let _: Probe<DataStorage> = fsp.opens(kernel, 200, &[]);
        let _: Probe<MultiCommitManager> = fsp.opens(kernel, 1200, &[]);
        for command in [202, 203] {
            fsp.fails(kernel, command, &[0; 16], codes::TARGET_NOT_FOUND);
        }
        let _: Probe<FileSystem> = fsp.opens(kernel, 204, &[0]);
        let _: Probe<DataStorage> = fsp.opens(kernel, 205, &[0]);
        fsp.fails(kernel, 204, &[1], codes::TARGET_NOT_FOUND);
        fsp.fails(kernel, 205, &[1], codes::TARGET_NOT_FOUND);
        // Sibling program index 1 resolves once registered.
        let sib_console = crate::test_console_in(folder.0.clone());
        let sib_file: File = Arc::new(b"sibling".to_vec());
        let sib_tree = FileTree([("s.bin".to_owned(), sib_file)].into());
        sib_console.set_sibling_romfs(BTreeMap::from([(1, sib_tree)]));
        let mut sib_fsp = Probe::new(FileService::new(sib_console.shared.files, PROGRAM));
        let _: Probe<FileSystem> = sib_fsp.opens(kernel, 204, &[1]);
        let _: Probe<DataStorage> = sib_fsp.opens(kernel, 205, &[1]);
        fsp.gives(kernel, 1004, &[3, 0, 0, 0], &[]);
        fsp.gives(kernel, 1005, &[], &[3, 0, 0, 0]);
        for command in [1006, 1016] {
            fsp.gives(kernel, command, &[], &[]);
        }
        fsp.gives(kernel, 1011, &[], &[2, 0, 0, 0, 0, 0, 0, 0]);
        fsp.all_tried(kernel);
    }
}
