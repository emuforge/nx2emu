//! The same tests for both versions.

macro_rules! tests {
    ($name:ident) => {
        mod $name {
            use std::sync::Arc;

            use nx2_types::{PAddr, VAddr};

            use crate::$name::{AddressSpace, PhysicalMemory};
            use crate::{Fault, FaultKind, MapError, Permission, ReadBack};

            const BASE: VAddr = VAddr(0x8000_0000);

            fn space() -> AddressSpace {
                AddressSpace::new(PhysicalMemory::new(1 << 20), 39)
            }

            #[test]
            fn two_mappings_of_one_page_show_the_same_memory() {
                let space = space();
                space.map(BASE, PAddr(0x3000), 0x1000, Permission::RW).unwrap();
                space.map(BASE.add(0x9000), PAddr(0x3000), 0x1000, Permission::R).unwrap();
                space.write(BASE.add(5), 0x1122_3344_5566_7788_u64).unwrap();
                assert_eq!(space.read::<u64>(BASE.add(0x9005)), Ok(0x1122_3344_5566_7788));
                assert_eq!(space.memory().read::<u8>(PAddr(0x3005)), 0x88);
            }

            #[test]
            fn copies_and_comparisons_reach_each_byte_and_no_other() {
                let memory = PhysicalMemory::new(0x2000);
                let pattern: Vec<u8> = (0..0x2000_u32).map(|n| (n * 7 + n / 256) as u8).collect();
                for size in (0..80).chain([2047, 2048, 2080, 3001]) {
                    for at in 0..17 {
                        let (place, data) = (PAddr(0x100 + at), &pattern[at as usize..][..size]);
                        memory.fill(PAddr(0), 0x2000, 0xee);
                        memory.copy_in(place, data);
                        let mut around = vec![0; size + 2];
                        memory.copy_out(PAddr(place.0 - 1), &mut around);
                        assert_eq!((around[0], around[size + 1]), (0xee, 0xee), "{at} {size}");
                        assert_eq!(&around[1..=size], data, "{at} {size}");
                        assert!(memory.is_same(place, data));
                        for changed in [0, size / 2, size.saturating_sub(1)] {
                            let mut other = data.to_vec();
                            let Some(byte) = other.get_mut(changed) else { continue };
                            *byte ^= 0x80;
                            assert!(!memory.is_same(place, &other), "{at} {size} {changed}");
                        }
                    }
                }
            }

            #[test]
            fn a_fault_names_the_first_address_that_is_not_allowed() {
                let space = space();
                space.map(BASE, PAddr(0), 0x1000, Permission::RW).unwrap();
                space.map(BASE.add(0x1000), PAddr(0x1000), 0x1000, Permission::R).unwrap();
                let fault = |offset, kind| Fault { address: BASE.add(offset), kind };
                assert_eq!(
                    space.write(BASE.add(0xffc), 0u64),
                    Err(fault(0x1000, FaultKind::Write))
                );
                assert_eq!(
                    space.read::<u64>(BASE.add(0x1ffc)),
                    Err(fault(0x2000, FaultKind::Read))
                );
                assert_eq!(space.fetch(BASE, &mut [0; 4]), Err(fault(0, FaultKind::Execute)));
                assert_eq!(
                    space.check(BASE.add(0xff8), 16, FaultKind::Write),
                    Err(fault(0x1000, FaultKind::Write))
                );
                assert_eq!(space.check(BASE.add(0xff8), 16, FaultKind::Read), Ok(()));
            }

            #[test]
            fn an_exclusive_store_fails_after_any_exchange_there() {
                let space = space();
                space.map(BASE, PAddr(0), 0x1000, Permission::RW).unwrap();
                space.map(BASE.add(0x1000), PAddr(0), 0x1000, Permission::RW).unwrap();
                let store = |mark, new| space.store_exclusive(BASE, mark, 0_u64, new);
                let mark = || space.load_exclusive::<u64>(BASE).unwrap().1;
                let before = mark();
                assert_eq!(store(before, 0), Ok(true));
                assert_eq!(store(before, 0), Ok(false), "it wrote there itself");
                // The same value, a neighbour in the 16 bytes, and through another mapping.
                for at in [0, 0xc, 0x1000] {
                    let mark = mark();
                    assert_eq!(space.compare_exchange(BASE.add(at), 0_u32, 0), Ok(0));
                    assert_eq!(store(mark, 1), Ok(false));
                }
                let mark = mark();
                assert_eq!(space.compare_exchange(BASE, 5_u64, 6), Ok(0), "it writes nothing");
                assert_eq!(store(mark, 1), Ok(true));
                // Another value by an exchange, and back by a plain store.
                space.write(BASE, 0_u64).unwrap();
                let mark = space.load_exclusive::<u64>(BASE).unwrap().1;
                assert_eq!(space.compare_exchange(BASE, 0_u64, 7), Ok(0));
                space.write(BASE, 0_u64).unwrap();
                assert_eq!(space.store_exclusive(BASE, mark, 0_u64, 1), Ok(false));
                let unaligned = Fault { address: BASE.add(4), kind: FaultKind::Unaligned };
                assert_eq!(space.load_exclusive::<u64>(BASE.add(4)), Err(unaligned));
            }

            #[test]
            fn exclusive_stores_of_many_threads_see_each_exchange() {
                const THREADS: u64 = 4;
                const EACH: u64 = 100_000;
                let space = space();
                space.map(BASE, PAddr(0), 0x1000, Permission::RW).unwrap();
                // The value goes to 1 and back to 0. It is the count next to it that shows an exchange that was missed.
                let count = BASE.add(0x40);
                std::thread::scope(|scope| {
                    for _ in 0..THREADS {
                        scope.spawn(|| {
                            for _ in 0..EACH {
                                loop {
                                    let (value, mark) = space.load_exclusive::<u64>(BASE).unwrap();
                                    let old = space.read::<u64>(count).unwrap();
                                    if value == 0
                                        && space.store_exclusive(BASE, mark, 0, 1_u64).unwrap()
                                    {
                                        assert_eq!(
                                            space.read(count),
                                            Ok(old),
                                            "a store was missed"
                                        );
                                        space.write(count, old + 1).unwrap();
                                        break;
                                    }
                                    std::thread::yield_now();
                                }
                                assert_eq!(space.compare_exchange(BASE, 1_u64, 0), Ok(1));
                            }
                        });
                    }
                });
                assert_eq!(space.read(count), Ok(THREADS * EACH));
            }

            #[test]
            fn a_fault_says_when_only_its_top_byte_is_wrong() {
                let space = space();
                space.map(BASE, PAddr(0), 0x1000, Permission::RW).unwrap();
                let told = |address| space.tagged(space.read::<u8>(address).unwrap_err());
                assert_eq!(told(BASE.add(0x12 | 0xb4 << 56)), Some(BASE.add(0x12)));
                assert_eq!(told(BASE.add(0x1000 | 0xb4 << 56)), None);
                assert_eq!(told(BASE.add(0x1000)), None);
            }

            #[test]
            fn mappings_do_not_overlap_and_only_whole_ones_go_away() {
                let space = space();
                space.map(BASE, PAddr(0), 0x3000, Permission::RW).unwrap();
                assert_eq!(
                    space.map(BASE.add(0x2000), PAddr(0), 0x1000, Permission::RW),
                    Err(MapError::Occupied)
                );
                assert_eq!(space.unmap(BASE, 0x4000), Err(MapError::NotMapped));
                space.protect(BASE.add(0x1000), 0x1000, Permission::R).unwrap();
                assert_eq!(space.region(BASE.add(0x10)).unwrap().size, 0x1000);
                assert_eq!(
                    space.map(VAddr(1 << 39), PAddr(0), 0x1000, Permission::RW),
                    Err(MapError::OutOfRange)
                );
            }

            #[test]
            fn an_exchange_changes_only_its_own_bytes_and_only_when_it_matches() {
                let space = space();
                space.map(BASE, PAddr(0), 0x1000, Permission::RW).unwrap();
                space.write(BASE, u64::MAX).unwrap();
                assert_eq!(space.compare_exchange(BASE.add(2), 0xffff_u16, 0x1234), Ok(0xffff));
                assert_eq!(space.compare_exchange(BASE.add(2), 0xffff_u16, 0), Ok(0x1234));
                assert_eq!(space.read::<u64>(BASE), Ok(0xffff_ffff_1234_ffff));
                assert_eq!(space.compare_exchange(BASE.add(16), 0_u128, 7), Ok(0));
                assert_eq!(space.read::<u128>(BASE.add(16)), Ok(7));
                let unaligned = Fault { address: BASE.add(8), kind: FaultKind::Unaligned };
                assert_eq!(space.compare_exchange(BASE.add(8), 0_u128, 0), Err(unaligned));
            }

            #[test]
            fn exchanges_of_many_threads_all_count() {
                let space = space();
                space.map(BASE, PAddr(0), 0x1000, Permission::RW).unwrap();
                std::thread::scope(|scope| {
                    for _ in 0..4 {
                        scope.spawn(|| {
                            for _ in 0..1000 {
                                let mut old = space.read::<u32>(BASE).unwrap();
                                loop {
                                    let found = space.compare_exchange(BASE, old, old + 1).unwrap();
                                    if found == old {
                                        break;
                                    }
                                    old = found;
                                }
                            }
                        });
                    }
                });
                assert_eq!(space.read::<u32>(BASE), Ok(4000));
            }

            #[test]
            fn a_guest_write_to_a_watched_page_is_told_once() {
                let memory = PhysicalMemory::new(1 << 16);
                let space = AddressSpace::new(memory.clone(), 39);
                space.map(VAddr(0x1000), PAddr(0x4000), 0x2000, Permission::RW).unwrap();
                memory.tracker().watch(PAddr(0x4000)..PAddr(0x6000));
                space.write(VAddr(0x2008), 1u32).unwrap();
                memory.write(PAddr(0x4000), 1u32); // the graphics side's own write
                let mut told = Vec::new();
                memory.tracker().take_written(PAddr(0)..PAddr(0x10000), |page| told.push(page));
                memory.tracker().take_written(PAddr(0)..PAddr(0x10000), |page| told.push(page));
                assert_eq!(told, [PAddr(0x5000)]);
            }

            #[test]
            fn a_guest_read_first_brings_back_what_the_card_wrote() {
                struct Card(PhysicalMemory);
                impl ReadBack for Card {
                    fn read_back(&self, page: PAddr) {
                        self.0.write(page, 0x55u32);
                    }
                }
                let memory = PhysicalMemory::new(1 << 16);
                let space = AddressSpace::new(memory.clone(), 39);
                space.map(VAddr(0x1000), PAddr(0x4000), 0x1000, Permission::RW).unwrap();
                memory.tracker().set_read_back(Some(Arc::new(Card(memory.clone()))));
                memory.tracker().mark_gpu_written(PAddr(0x4000)..PAddr(0x4004));
                assert_eq!(space.read::<u32>(VAddr(0x1000)), Ok(0x55));
                memory.write(PAddr(0x4000), 1u32);
                assert_eq!(space.read::<u32>(VAddr(0x1000)), Ok(1));
                memory.tracker().set_read_back(None); // Card holds the memory that holds it
            }
        }
    };
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
tests!(fast);
tests!(slow);
