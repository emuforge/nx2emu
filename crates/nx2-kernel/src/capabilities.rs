//! What a program's metadata lets it do (upstream `k_capabilities.cpp`).

/// The parsed capabilities. The masks of system calls are checked, and not enforced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capabilities {
    /// The cores that threads may run on. The console has eight, and [`crate::CORES`] of them run applications.
    pub cores: u64,
    /// The priorities that threads may have.
    pub priorities: u64,
    /// How many handles there can be at once.
    pub handles: usize,
}

const MOST_HANDLES: usize = 1024;

impl Capabilities {
    pub fn parse(words: &[u32]) -> Result<Self, String> {
        let mut all = Self { handles: MOST_HANDLES, ..Self::default() };
        let (mut seen, mut masks) = (0u32, 0u32);
        for &word in words {
            let bits = |low: u32, count: u32| word >> low & ((1 << count) - 1);
            let bad = |what: &str| Err(format!("its capability {word:08x} {what}"));
            // The number of ones at the low end says what it is.
            let kind = word.trailing_ones();
            // These may come more than once: system calls, regions, interrupts and padding.
            if !matches!(kind, 4 | 10 | 11 | 32) {
                if seen >> kind & 1 == 1 {
                    return bad("comes twice");
                }
                seen |= 1 << kind;
            }
            match kind {
                3 => {
                    let (lowest, highest) = (bits(4, 6), bits(10, 6));
                    let (first, last) = (bits(16, 8), bits(24, 8));
                    if highest > lowest || first > last || last >= 64 || highest < 16 {
                        return bad("has a range that is wrong");
                    }
                    let mask = |from: u32, to: u32| u64::MAX >> (63 - (to - from)) << from;
                    all.priorities = mask(highest, lowest);
                    all.cores = mask(first, last);
                }
                4 => {
                    let index = 1 << bits(29, 3);
                    if masks & index != 0 {
                        return bad("comes twice");
                    }
                    masks |= index;
                }
                15 => match bits(16, 10) as usize {
                    0 => {}
                    count if count <= MOST_HANDLES => all.handles = count,
                    _ => return bad("asks for too many handles"),
                },
                // The kind of program, the kernel it was made for, debugging, and padding.
                13 | 14 | 16 | 32 => {}
                6 | 7 | 10 | 11 => return bad("asks for a device, which no application has"),
                _ => return bad("is not known"),
            }
        }
        if all.cores & ((1 << crate::CORES) - 1) == 0 || all.priorities == 0 {
            return Err("its capabilities name no core that can run it".into());
        }
        Ok(all)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cores_priorities_and_handles_are_read() {
        // Priorities 28 to 59, and cores 0 to 5.
        let cores = 5 << 24 | 28 << 10 | 59 << 4 | 0b0111;
        let all =
            Capabilities::parse(&[cores, 0x1fff_ffef, 0x200 << 16 | 0x7fff, u32::MAX]).unwrap();
        let priorities = (1 << 60) - (1 << 28);
        assert_eq!(all, Capabilities { cores: 0x3f, priorities, handles: 0x200 });
        assert!(Capabilities::parse(&[cores, cores]).unwrap_err().contains("twice"));
        assert!(Capabilities::parse(&[]).is_err());
        assert!(Capabilities::parse(&[cores, 0x3f]).unwrap_err().contains("device"));
    }
}
