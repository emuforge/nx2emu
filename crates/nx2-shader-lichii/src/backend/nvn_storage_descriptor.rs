//! Helper checking whether a storage buffer descriptor uses an NVN buffer slot.

use crate::shader_info::{Info, StorageBufferDescriptor};

/// Returns `true` if `descriptor` corresponds to an active NVN storage buffer descriptor slot
/// in constant buffer 0.
///
/// `info.nvn_buffer_used` is indexed by the guest slot, not the position in the compact
/// descriptor list.
#[must_use]
pub const fn uses_nvn_storage_descriptor(
    info: &Info,
    descriptor: &StorageBufferDescriptor,
) -> bool {
    const DESCRIPTOR_SIZE: u32 = 0x10;
    if descriptor.cbuf_index != 0 || descriptor.cbuf_offset < info.nvn_buffer_base {
        return false;
    }
    let offset = descriptor.cbuf_offset - info.nvn_buffer_base;
    if !offset.is_multiple_of(DESCRIPTOR_SIZE) {
        return false;
    }
    let slot = offset / DESCRIPTOR_SIZE;
    info.nvn_buffer_used_at(slot)
}
