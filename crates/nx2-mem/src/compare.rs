//! What only the fast version has, and the fast version against the slow one.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use nx2_types::{PAGE_SIZE, PAddr, VAddr};

use crate::{FaultKind, Permission, ReadBack, fast, slow};

const BASE: VAddr = VAddr(0x71_0000_0000);

struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }
}

/// 200,000 random operations in 32 pages of guest addresses and 16 of memory give the same on both.
#[test]
fn both_versions_do_the_same() {
    let quick = fast::AddressSpace::new(fast::PhysicalMemory::new(16 * PAGE_SIZE), 39);
    let safe = slow::AddressSpace::new(slow::PhysicalMemory::new(16 * PAGE_SIZE), 39);
    assert_eq!(quick.memory().size(), safe.memory().size());
    let mut random = Random(7);
    // A view is there for the second half, so that its paths run too.
    for n in 0..200_000 {
        if n == 100_000 {
            let _ = quick.host_view();
        }
        let at = BASE.add(random.below(33 * PAGE_SIZE));
        let page = at.page();
        let size = (1 + random.below(6)) * PAGE_SIZE;
        let physical = PAddr(random.below(16) * PAGE_SIZE);
        let bits = random.below(8);
        let permission =
            Permission { read: bits & 1 != 0, write: bits & 2 != 0, execute: bits & 4 != 0 };
        let value = u128::from(random.below(u64::MAX)) * 0x1_0001_0000_0001;
        macro_rules! same {
            (|$space:ident| $what:expr) => {{
                let one = {
                    let $space = &quick;
                    $what
                };
                let other = {
                    let $space = &safe;
                    $what
                };
                assert_eq!(one, other, "operation {n} at {at:?}");
            }};
        }
        match random.below(22) {
            0 | 1 => same!(|s| s.map(page, physical, size, permission)),
            2 => same!(|s| s.map(page, physical, size, Permission::RW)),
            3 => same!(|s| s.unmap(page, size)),
            4 => same!(|s| s.protect(page, size, permission)),
            5 => same!(|s| s.region(at)),
            6 => same!(|s| s.translate(at)),
            7 => same!(|s| s.write(at, value as u8)),
            8 => same!(|s| s.write(at, value as u16)),
            9 => same!(|s| s.write(at, value as u32)),
            10 => same!(|s| s.write(at, value as u64)),
            11 => same!(|s| s.write(at, value)),
            12 => same!(|s| (s.read::<u8>(at), s.read::<u16>(at), s.read::<u32>(at))),
            13 => same!(|s| (s.read::<u64>(at), s.read::<u128>(at))),
            14 => same!(|s| s.check(at, 1 + (value % 9000) as usize, FaultKind::Write)),
            15 => same!(|s| {
                let mut out = [0; 4];
                (s.fetch(at, &mut out), out)
            }),
            16 => same!(|s| {
                let mut out = vec![0; (value % 9000) as usize];
                (s.copy_out(at, &mut out), out)
            }),
            17 => {
                let data: Vec<u8> = (0..value % 9000).map(|n| (n * 31 + value) as u8).collect();
                same!(|s| s.copy_in(at, &data));
            }
            18 => same!(|s| {
                let old = s.read::<u16>(at).unwrap_or(0) ^ (value & 1) as u16;
                (
                    s.compare_exchange(at, old as u8, value as u8),
                    s.compare_exchange(at, old, value as u16),
                )
            }),
            19 => same!(|s| {
                let at = VAddr(at.0 & !(value as u64 & 15));
                let old = s.read::<u128>(at).unwrap_or(0) ^ (value & 1);
                (
                    s.compare_exchange(at, old as u32, value as u32),
                    s.compare_exchange(at, old as u64, value as u64),
                    s.compare_exchange(at, old, value),
                )
            }),
            20 => same!(|s| {
                let start = physical.add(value as u64 % 100);
                s.memory().tracker().watch(start..start.add(size));
            }),
            _ => same!(|s| {
                let mut told = Vec::new();
                if value % 3 == 0 {
                    s.memory().tracker().take_all_written(|p| told.push(p));
                    told.sort_unstable();
                }
                s.memory().tracker().take_written(physical..physical.add(size), |p| told.push(p));
                if value % 50 == 0 {
                    s.memory().tracker().clear_gpu_written(physical..physical.add(size));
                    let size = (value as u64 % 5000).min(16 * PAGE_SIZE - physical.0);
                    s.memory().fill(physical, size, value as u8);
                }
                told
            }),
        }
    }
    let content = |out: &mut dyn FnMut(&mut [u8])| {
        let mut all = vec![0; 16 * PAGE_SIZE as usize];
        out(&mut all);
        all
    };
    assert_eq!(
        content(&mut |out| quick.memory().copy_out(PAddr(0), out)),
        content(&mut |out| safe.memory().copy_out(PAddr(0), out))
    );
}

#[test]
fn a_large_fill_with_zeros_clears_exactly_its_range() {
    let memory = fast::PhysicalMemory::new(1 << 20);
    memory.fill(PAddr(0), 1 << 20, 0xff);
    memory.fill(PAddr(0x1234), 0x5_0000, 0);
    let mut all = vec![0; 1 << 20];
    memory.copy_out(PAddr(0), &mut all);
    let zeros = all.iter().filter(|&&b| b == 0).count();
    assert_eq!((zeros, all[0x1233], all[0x1234], all[0x5_1234]), (0x5_0000, 0xff, 0, 0xff));
}

/// One thread adds to the low half with 16-byte exchanges, and another writes the high half with plain stores. An
/// exchange that is not one operation against stores would write an old high half back.
#[test]
fn a_wide_exchange_never_undoes_a_plain_store() {
    let space = fast::AddressSpace::new(fast::PhysicalMemory::new(PAGE_SIZE), 39);
    space.map(BASE, PAddr(0), PAGE_SIZE, Permission::RW).unwrap();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for n in 1..=200_000_u64 {
                space.write(BASE.add(8), n).unwrap();
                assert_eq!(space.read::<u64>(BASE.add(8)), Ok(n));
            }
        });
        let mut old = 0_u128;
        for _ in 0..200_000 {
            loop {
                let found = space.compare_exchange(BASE, old, old + 1).unwrap();
                if found == old {
                    old += 1;
                    break;
                }
                old = found;
            }
        }
    });
    assert_eq!(space.read::<u128>(BASE), Ok(200_000 << 64 | 200_000));
}

/// Accesses while another thread unmaps and protects the page end with the value or a fault.
#[test]
fn an_access_survives_a_page_that_goes_away() {
    let space = fast::AddressSpace::new(fast::PhysicalMemory::new(0x10_0000), 39);
    let _ = space.host_view();
    let stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        for _ in 0..3 {
            scope.spawn(|| {
                let mut large = vec![0; 0x8000];
                while !stop.load(Ordering::Relaxed) {
                    let _ = space.write(BASE.add(0x100), 5_u64);
                    let found = space.read::<u64>(BASE.add(0x100));
                    assert!(matches!(found, Ok(0 | 5) | Err(_)));
                    let _ = space.copy_out(BASE, &mut large);
                    let _ = space.compare_exchange(BASE.add(0x200), 0_u128, 0);
                }
            });
        }
        for _ in 0..3000 {
            space.map(BASE, PAddr(0), 0x8000, Permission::RW).unwrap();
            space.protect(BASE.add(0x1000), 0x3000, Permission::R).unwrap();
            space.protect(BASE, 0x1000, Permission::NONE).unwrap();
            space.unmap(BASE, 0x8000).unwrap();
        }
        stop.store(true, Ordering::Relaxed);
    });
}

/// What the host allows at an address: the system reads or writes one byte there, and says so when it cannot.
fn allowed(at: *mut u8) -> (bool, bool) {
    let mut pipe = [0; 2];
    // SAFETY: the system checks the addresses itself, `pipe` has room for two numbers, and both are closed once. The
    // byte that is written is the one that was read before.
    unsafe {
        assert_eq!(libc::pipe(pipe.as_mut_ptr()), 0);
        let read = libc::write(pipe[1], at.cast(), 1) == 1;
        let write = read && libc::read(pipe[0], at.cast(), 1) == 1;
        libc::close(pipe[0]);
        libc::close(pipe[1]);
        (read, write)
    }
}

#[test]
fn the_view_shows_the_mappings_and_what_the_tracker_needs() {
    struct Nothing;
    impl ReadBack for Nothing {
        fn read_back(&self, _: PAddr) {}
    }
    let memory = fast::PhysicalMemory::new(16 * PAGE_SIZE);
    let space = fast::AddressSpace::new(memory.clone(), 39);
    let tracker = memory.tracker();
    space.map(BASE, PAddr(0x3000), 0x4000, Permission::RW).unwrap();
    let view = space.host_view();
    let alias = VAddr(0x1000);
    space.map(alias, PAddr(0x4000), 0x1000, Permission::R).unwrap();
    // SAFETY: the addresses that are used are inside of the reserved range.
    let at = |address: VAddr| allowed(unsafe { view.add(address.0 as usize) });
    let (none, read, both) = ((false, false), (true, false), (true, true));

    assert_eq!([at(BASE), at(BASE.add(0x3fff)), at(BASE.add(0x4000))], [both, both, none]);
    assert_eq!(at(alias), read);
    space.protect(BASE.add(0x1000), 0x1000, Permission::R).unwrap();
    assert_eq!([at(BASE), at(BASE.add(0x1000)), at(BASE.add(0x2000))], [both, read, both]);
    space.protect(BASE.add(0x1000), 0x1000, Permission::RW).unwrap();

    tracker.watch(PAddr(0x4000)..PAddr(0x5000));
    assert_eq!([at(BASE), at(BASE.add(0x1000)), at(BASE.add(0x2000))], [both, read, both]);
    space.write(BASE.add(0x1008), 1_u8).unwrap();
    assert_eq!([at(BASE.add(0x1000)), at(alias)], [both, read]);

    tracker.set_read_back(Some(Arc::new(Nothing)));
    tracker.mark_gpu_written(PAddr(0x4000)..PAddr(0x4001));
    assert_eq!([at(BASE.add(0x1000)), at(alias)], [none, none]);
    space.read::<u8>(alias).unwrap();
    assert_eq!([at(BASE.add(0x1000)), at(alias)], [both, read]);

    space.unmap(BASE.add(0x1000), 0x2000).unwrap();
    assert_eq!([at(BASE), at(BASE.add(0x1000)), at(BASE.add(0x3000))], [both, none, both]);
}
