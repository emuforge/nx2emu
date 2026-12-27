//! Native Ampere 128-bit instruction representation and bitfield extraction.

/// Raw 128-bit native Ampere shader instruction stored as four 32-bit words.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Instruction {
    /// Four little-endian 32-bit words forming the 128-bit instruction encoding.
    pub words: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<Instruction>() == 16);

impl Instruction {
    /// Extracts `count` bits starting at bit `offset` (0-indexed across the 128-bit word).
    #[inline]
    pub fn bits(&self, offset: u32, count: u32) -> u32 {
        let word = (offset / 32) as usize;
        let mut bits = u64::from(self.words[word]);
        if word + 1 < self.words.len() {
            bits |= u64::from(self.words[word + 1]) << 32;
        }
        ((bits >> (offset % 32)) & ((1u64 << count) - 1)) as u32
    }

    /// Decodes an instruction from 16 little-endian bytes.
    #[inline]
    pub fn from_le_bytes(bytes: [u8; 16]) -> Self {
        Self {
            words: [
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]),
                u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]),
            ],
        }
    }

    /// Encodes this instruction into 16 little-endian bytes.
    #[inline]
    pub fn to_le_bytes(self) -> [u8; 16] {
        let w0 = self.words[0].to_le_bytes();
        let w1 = self.words[1].to_le_bytes();
        let w2 = self.words[2].to_le_bytes();
        let w3 = self.words[3].to_le_bytes();
        [
            w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3], w2[0], w2[1], w2[2], w2[3],
            w3[0], w3[1], w3[2], w3[3],
        ]
    }
}
