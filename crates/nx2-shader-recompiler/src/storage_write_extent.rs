//! Symbolic upper bound on storage buffer writes (ported from upstream `storage_write_extent.h`).

/// How far a program's stores and atomics to one storage buffer can reach, in bytes past the
/// pointer read from its constant buffer.
///
/// Every store ends at or below:
/// `const_end + sum(local_stride[i] * local_id[i]) + sum(group_stride[i] * group_id[i])`
/// for every invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct StorageWriteExtent {
    /// False when the reach is unknown (or the buffer is never written); take the whole binding.
    pub bounded: bool,
    /// Whether the bound requires the 16-bit guard check below.
    pub guarded: bool,
    pub const_end: u32,
    pub local_stride: [u32; 3],
    pub group_stride: [u32; 3],
    pub guard_const: u32,
    pub guard_local_stride: [u32; 3],
    pub guard_group_stride: [u32; 3],
}

/// Bytes a dispatch's stores can reach past the pointer, or `None` when unknown.
/// `grid` is `None` for an indirect dispatch, whose group count is read by the GPU.
#[must_use]
pub const fn resolve_storage_write_extent(
    extent: &StorageWriteExtent,
    block: [u32; 3],
    grid: Option<[u32; 3]>,
) -> Option<u64> {
    if !extent.bounded {
        return None;
    }
    const fn evaluate(
        constant: u64,
        local: [u32; 3],
        group: [u32; 3],
        block: [u32; 3],
        grid: Option<[u32; 3]>,
    ) -> Option<u64> {
        const LIMIT: u64 = 1u64 << 62;
        let mut total = constant;
        let mut i = 0;
        while i < 3 {
            if block[i] == 0 {
                return None;
            }
            let local_max = (block[i] as u64) - 1;
            if local[i] != 0 && local_max != 0 {
                if local_max > LIMIT / (local[i] as u64) {
                    return None;
                }
                total += (local[i] as u64) * local_max;
            }
            if group[i] != 0 {
                let Some(g) = grid else {
                    return None;
                };
                if g[i] == 0 {
                    return None;
                }
                let group_max = (g[i] as u64) - 1;
                if group_max != 0 {
                    if group_max > LIMIT / (group[i] as u64) {
                        return None;
                    }
                    total += (group[i] as u64) * group_max;
                }
                if total > LIMIT {
                    return None;
                }
            }
            i += 1;
        }
        Some(total)
    }

    if extent.guarded {
        let Some(guard) = evaluate(
            extent.guard_const as u64,
            extent.guard_local_stride,
            extent.guard_group_stride,
            block,
            grid,
        ) else {
            return None;
        };
        if guard >= 0x10000 {
            return None;
        }
    }
    evaluate(extent.const_end as u64, extent.local_stride, extent.group_stride, block, grid)
}

/// Widens `base` to also cover `other` (both bounds hold for each component's maximum).
pub fn merge_storage_write_extent(base: &mut StorageWriteExtent, other: &StorageWriteExtent) {
    if !base.bounded || !other.bounded {
        *base = StorageWriteExtent::default();
        return;
    }
    let max3 = |lhs: &mut [u32; 3], rhs: &[u32; 3]| {
        for i in 0..3 {
            lhs[i] = lhs[i].max(rhs[i]);
        }
    };
    base.const_end = base.const_end.max(other.const_end);
    max3(&mut base.local_stride, &other.local_stride);
    max3(&mut base.group_stride, &other.group_stride);
    if other.guarded {
        if base.guarded {
            base.guard_const = base.guard_const.max(other.guard_const);
            max3(&mut base.guard_local_stride, &other.guard_local_stride);
            max3(&mut base.guard_group_stride, &other.guard_group_stride);
        } else {
            base.guarded = true;
            base.guard_const = other.guard_const;
            base.guard_local_stride = other.guard_local_stride;
            base.guard_group_stride = other.guard_group_stride;
        }
    }
}
