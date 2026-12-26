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
            fn bytes_are_copied_and_compared_at_every_offset_and_size() {
                let memory = PhysicalMemory::new(0x4000);
                let data: Vec<u8> = (0..200u8).map(|n| n.wrapping_mul(7).wrapping_add(1)).collect();
                for at in (0..17).chain([0xff8]) {
                    for size in (0..40).chain([64, 127, 200]) {
                        memory.fill(PAddr(0), 0x2000, 0);
                        memory.copy_in(PAddr(at), &data[..size]);
                        let mut out = vec![9; size + 2];
                        memory.copy_out(PAddr(at), &mut out);
                        assert_eq!((&out[..size], &out[size..]), (&data[..size], &[0, 0][..]));
                        assert!(memory.matches(PAddr(at), &data[..size]));
                        for n in 0..size {
                            memory.write(PAddr(at + n as u64), data[n] ^ 1);
                            assert!(!memory.matches(PAddr(at), &data[..size]), "{at} {size} {n}");
                            memory.write(PAddr(at + n as u64), data[n]);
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
                let told = |address| space.tagged(Fault { address, kind: FaultKind::Read });
                assert_eq!(told(BASE.add(0x12 | 0xb4 << 56)), Some(BASE.add(0x12)));
                assert_eq!(told(BASE.add(0x1000 | 0xb4 << 56)), None);
                assert_eq!(told(BASE.add(0x1000)), None);
            }

            #[test]
            fn top_byte_ignore_strips_tags_for_all_guest_accesses() {
                let space = space();
                space.map(BASE, PAddr(0x2000), 0x2000, Permission::RW).unwrap();
                space.map(BASE.add(0x4000), PAddr(0x4000), 0x1000, Permission::RX).unwrap();
                let tagged = BASE.add(0x12 | 0xb4 << 56);
                space.write(tagged, 0xdead_beef_u32).unwrap();
                assert_eq!(space.read::<u32>(BASE.add(0x12)), Ok(0xdead_beef));
                assert_eq!(space.read::<u32>(BASE.add(0x12 | 0xff << 56)), Ok(0xdead_beef));
                assert_eq!(space.translate(tagged), Some(PAddr(0x2012)));
                assert_eq!(space.region(tagged).unwrap().start, BASE);
                // Page-straddling copy with a tag byte.
                let straddle = BASE.add(0xffc | 0xa5 << 56);
                space.copy_in(straddle, b"abcdefgh").unwrap();
                let mut buf = [0u8; 8];
                space.copy_out(straddle, &mut buf).unwrap();
                assert_eq!(&buf, b"abcdefgh");
                // Atomic operations with tagged pointers.
                let aligned = BASE.add(0x20 | 0x3c << 56);
                assert_eq!(space.compare_exchange(aligned, 0_u64, 99), Ok(0));
                let (val, mark) = space.load_exclusive::<u64>(aligned).unwrap();
                assert_eq!(val, 99);
                assert_eq!(space.store_exclusive(aligned, mark, 99_u64, 123), Ok(true));
                assert_eq!(space.read::<u64>(BASE.add(0x20)), Ok(123));
                // Instruction fetch with a tag byte.
                let mut insn = [0u8; 4];
                space.fetch(BASE.add(0x4000 | 0x77 << 56), &mut insn).unwrap();
                // Unmapped tagged address still faults.
                assert_eq!(
                    space.read::<u8>(BASE.add(0x3000 | 0xb4 << 56)),
                    Err(Fault { address: BASE.add(0x3000 | 0xb4 << 56), kind: FaultKind::Read })
                );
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
            fn unaligned_lse2_exchanges_work_within_and_across_pages() {
                let space = space();
                space.map(BASE, PAddr(0), 0x2000, Permission::RW).unwrap();
                // Offset +1 (e.g. 0x...5f1) inside a 16-byte granule.
                let off1 = BASE.add(0x5f1);
                space.write(off1, 0x1122_3344_5566_7788_u64).unwrap();
                assert_eq!(
                    space.compare_exchange(off1, 0x1122_3344_5566_7788_u64, 0x99aa_bbcc_ddee_ff00),
                    Ok(0x1122_3344_5566_7788)
                );
                assert_eq!(space.read::<u64>(off1), Ok(0x99aa_bbcc_ddee_ff00));
                assert_eq!(space.compare_exchange(off1, 0x7788_u16, 0x1234), Ok(0xff00));
                assert_eq!(space.compare_exchange(off1, 0xff00_u16, 0x1234), Ok(0xff00));
                assert_eq!(space.read::<u16>(off1), Ok(0x1234));
                // Crossing a 16-byte granule boundary (0x5fc..0x604) invalidates marks in both granules.
                let cross16 = BASE.add(0x5fc);
                let mark_hi = space.load_exclusive::<u64>(BASE.add(0x600)).unwrap().1;
                assert_eq!(space.compare_exchange(cross16, 0_u64, 0xdead_beef_cafe_babe), Ok(0));
                assert_eq!(space.read::<u64>(cross16), Ok(0xdead_beef_cafe_babe));
                assert_eq!(
                    space.store_exclusive(BASE.add(0x600), mark_hi, 0xdead_beef_u64, 1),
                    Ok(false)
                );
                // Crossing a 4 KiB page boundary (0xffd..0x1005).
                let cross_page = BASE.add(0xffd);
                space.write(cross_page, 0x0102_0304_0506_0708_u64).unwrap();
                assert_eq!(
                    space.compare_exchange(
                        cross_page,
                        0x0102_0304_0506_0708_u64,
                        0xf1f2_f3f4_f5f6_f7f8
                    ),
                    Ok(0x0102_0304_0506_0708)
                );
                assert_eq!(space.read::<u64>(cross_page), Ok(0xf1f2_f3f4_f5f6_f7f8));
                // Page-straddling exchange where second page is read-only faults without partial write.
                space.protect(BASE.add(0x1000), 0x1000, Permission::R).unwrap();
                assert_eq!(
                    space.compare_exchange(cross_page, 0xf1f2_f3f4_f5f6_f7f8_u64, 0),
                    Err(Fault { address: BASE.add(0x1000), kind: FaultKind::Write })
                );
                assert_eq!(space.read::<u64>(cross_page), Ok(0xf1f2_f3f4_f5f6_f7f8));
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
#[cfg(any(
    all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")),
    all(target_os = "android", target_arch = "aarch64"),
    all(target_os = "macos", target_arch = "aarch64"),
))]
tests!(fast);
tests!(slow);
