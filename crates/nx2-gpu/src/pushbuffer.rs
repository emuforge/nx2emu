//! GPFIFO entries. `dma_pusher.rs` reads the words that they name.

/// A GPFIFO entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry(pub u64);

impl Entry {
    /// Where its words are.
    #[must_use]
    pub const fn address(self) -> u64 {
        self.0 & 0xff_ffff_fffc
    }
    /// How many words it has.
    #[must_use]
    pub const fn size(self) -> u64 {
        self.0 >> 42 & 0x1f_ffff
    }
    /// It is only read when the subdevice matches.
    #[must_use]
    pub const fn conditional(self) -> bool {
        self.0 & 1 == 1
    }
    /// It is read only once the engines are done with what came before it (`NVC56F_GP_ENTRY1_SYNC_WAIT`). The others are read
    /// ahead.
    #[must_use]
    pub const fn waits(self) -> bool {
        self.0 >> 63 == 1
    }
    /// What it does when it has no words: 0 is nothing.
    #[must_use]
    pub const fn opcode(self) -> u8 {
        (self.0 >> 32) as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_entry_has_its_address_size_and_opcode() {
        let entry = Entry(0x55 << 42 | 1 << 41 | 0x12_3456_7894);
        assert_eq!((entry.address(), entry.size()), (0x12_3456_7894, 0x55));
        assert!(Entry(1).conditional() && Entry(2 << 32).opcode() == 2);
    }
}
