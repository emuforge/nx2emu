//! Trailer map linking native Ampere byte addresses to lowered Maxwell instruction addresses.

/// Magic trailer tag marking a lowered Maxwell code buffer that carries a native address map.
pub const NATIVE_ADDRESS_MAP_MAGIC: u64 = 0x5041_4d4e_4544_454e;

/// Returns `true` if `code` ends with a native address map trailer.
#[inline]
pub fn has_native_address_map(code: &[u64]) -> bool {
    code.len() >= 2 && *code.last().unwrap() == NATIVE_ADDRESS_MAP_MAGIC
}

/// Appends a native-to-Maxwell address map trailer to `code` for the given per-instruction offsets.
#[inline]
pub fn append_native_address_map(code: &mut Vec<u64>, offsets: &[u32]) {
    if offsets.is_empty() {
        return;
    }
    for &index in offsets {
        let addr = 0x50u64 + u64::from(index) * 8 + u64::from((index + 1) / 3) * 8;
        code.push(addr);
    }
    code.push(offsets.len() as u64);
    code.push(NATIVE_ADDRESS_MAP_MAGIC);
}

/// Looks up the lowered Maxwell byte address corresponding to a native byte `address`.
#[inline]
pub fn native_program_address(code: &[u64], address: u32) -> Option<u32> {
    if !has_native_address_map(code) || !address.is_multiple_of(16) {
        return None;
    }
    let count = code[code.len() - 2];
    if count == 0
        || count > 65536
        || count + 2 > code.len() as u64
        || u64::from(address / 16) >= count
    {
        return None;
    }
    let start = code.len() - (count as usize) - 2;
    let target = code[start + (address / 16) as usize];
    if target < 0x50
        || target >= (start as u64) * 8
        || !target.is_multiple_of(8)
        || target.is_multiple_of(32)
    {
        return None;
    }
    Some(target as u32)
}
