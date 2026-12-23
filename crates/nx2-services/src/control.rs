//! A game's control data (`control.nacp`), as far as services answer from it.

use std::sync::Arc;

use nx2_formats::FileTree;

/// The control data. Every value is zero when the game has none.
#[derive(Clone, Default)]
pub(crate) struct Control(Arc<Vec<u8>>);

impl Control {
    pub fn read(files: &FileTree) -> Self {
        Self(Arc::new(files.read("control.nacp").unwrap_or_default()))
    }

    fn bytes<const N: usize>(&self, at: usize) -> [u8; N] {
        self.0.get(at..at + N).map_or([0; N], |part| part.try_into().expect("the part has N bytes"))
    }

    /// Whether players may be changed only in the game itself.
    pub fn user_switch_locked(&self) -> bool {
        self.bytes::<1>(0x3026)[0] != 0
    }
    /// Its languages, a bit for each. Zero when it does not say.
    pub fn languages(&self) -> u32 {
        u32::from_le_bytes(self.bytes(0x302c))
    }
    /// Its version, as the player reads it.
    pub fn version(&self) -> [u8; 16] {
        let mut version = self.bytes(0x3060);
        if version[0] == 0 {
            crate::copy_text(&mut version, "1.0.0");
        }
        version[15] = 0;
        version
    }
    /// The number that its add-ons count from.
    pub fn add_on_base(&self) -> u64 {
        u64::from_le_bytes(self.bytes(0x3070))
    }
    /// What the number of the device is made from.
    pub fn device_seed(&self) -> u64 {
        u64::from_le_bytes(self.bytes(0x30f8))
    }
    fn sizes(&self, at: usize) -> (u64, u64) {
        (u64::from_le_bytes(self.bytes(at)), u64::from_le_bytes(self.bytes(at + 8)))
    }
    /// Bytes for the data and for the changes of a player's save.
    pub fn account_save(&self) -> (u64, u64) {
        self.sizes(0x3080)
    }
    /// The same for the save of all players.
    pub fn device_save(&self) -> (u64, u64) {
        self.sizes(0x3090)
    }
    /// Bytes of temporary storage.
    pub fn temporary_storage(&self) -> u64 {
        self.sizes(0x3168).0
    }
    /// Bytes for the data and for the changes of a cache storage.
    pub fn cache_sizes(&self) -> (u64, u64) {
        self.sizes(0x3170)
    }
    /// The highest cache storage, and the most bytes in one.
    pub fn cache_storage(&self) -> (u16, u64) {
        (u16::from_le_bytes(self.bytes(0x3188)), u64::from_le_bytes(self.bytes(0x3180)))
    }
}
