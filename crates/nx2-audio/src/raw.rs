//! Reading of what a game hands over. What is not there reads as 0.

use nx2_mem::AddressSpace;
use nx2_types::VAddr;

pub(crate) fn word(data: &[u8], at: usize) -> u32 {
    data.get(at..at + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

pub(crate) fn number(data: &[u8], at: usize) -> i32 {
    word(data, at) as i32
}

pub(crate) fn long(data: &[u8], at: usize) -> u64 {
    u64::from(word(data, at)) | u64::from(word(data, at + 4)) << 32
}

pub(crate) fn half(data: &[u8], at: usize) -> i16 {
    data.get(at..at + 2).map_or(0, |b| i16::from_le_bytes([b[0], b[1]]))
}

pub(crate) fn float(data: &[u8], at: usize) -> f32 {
    f32::from_bits(word(data, at))
}

pub(crate) fn floats<const N: usize>(data: &[u8], at: usize) -> [f32; N] {
    std::array::from_fn(|n| float(data, at + n * 4))
}

pub(crate) fn halves<const N: usize>(data: &[u8], at: usize) -> [i16; N] {
    std::array::from_fn(|n| half(data, at + n * 2))
}

/// Guest memory for the mixer. Data that is not mapped reads as silence, as the game can take it away at any time.
#[derive(Clone, Copy)]
pub(crate) struct Guest<'a>(pub &'a AddressSpace);

impl Guest<'_> {
    pub fn read(self, at: u64, size: usize) -> Vec<u8> {
        let mut data = vec![0; size];
        if self.0.copy_out(VAddr(at), &mut data).is_err() {
            data.fill(0);
        }
        data
    }

    pub fn write(self, at: u64, data: &[u8]) {
        // Whoever unmapped it does not want it.
        let _ = self.0.copy_in(VAddr(at), data);
    }
}
