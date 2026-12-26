//! What only the fast version has, and the fast version against the slow one.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nx2_types::{PAGE_SIZE, PAddr, VAddr};

use crate::{
    FaultKind, Permission, ReadBack, TABLE_FAST_READ_BIT, TABLE_FAST_WRITE_BIT, fast, slow,
};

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

#[cfg(not(target_os = "macos"))]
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

#[cfg(not(target_os = "macos"))]
#[test]
fn a_page_stays_shut_until_the_guest_comes_and_then_its_block_opens() {
    let memory = fast::PhysicalMemory::new(64 * PAGE_SIZE);
    let space = fast::AddressSpace::new(memory.clone(), 39);
    let tracker = memory.tracker();
    space.map(BASE, PAddr(0), 64 * PAGE_SIZE, Permission::RW).unwrap();
    let view = space.host_view();
    // SAFETY: the addresses that are used are inside of the reserved range.
    let at = |page: u64| allowed(unsafe { view.add((BASE.0 + page * PAGE_SIZE) as usize) });
    let pages = |from: u64, to: u64| PAddr(from * PAGE_SIZE)..PAddr(to * PAGE_SIZE);
    let (none, read, both) = ((false, false), (true, false), (true, true));

    tracker.watch(pages(0, 20));
    tracker.mark_gpu_written(pages(2, 20));
    tracker.clear_gpu_written(pages(2, 19));
    assert_eq!([at(1), at(2), at(18), at(19)], [read, none, none, none]);
    // Pages 2 to 15 are in one block. Only the card has page 19.
    space.read::<u8>(BASE.add(5 * PAGE_SIZE)).unwrap();
    assert_eq!([at(1), at(2), at(15), at(16), at(19)], [read, read, read, none, none]);
    // A mapping that is made now keeps to it as well, and opens with the others.
    space.map(VAddr(0), PAddr(16 * PAGE_SIZE), PAGE_SIZE, Permission::RW).unwrap();
    // SAFETY: as above.
    let alias = || allowed(view);
    assert_eq!(alias(), none);
    space.write(BASE.add(16 * PAGE_SIZE), 1_u8).unwrap();
    assert_eq!([alias(), at(16), at(17), at(18), at(19)], [both, both, read, read, none]);
}

#[cfg(target_os = "macos")]
#[test]
fn the_16k_view_maps_aligned_groups_intersects_permissions_and_keeps_unaligned_none() {
    struct Nothing;
    impl ReadBack for Nothing {
        fn read_back(&self, _: PAddr) {}
    }
    let memory = fast::PhysicalMemory::new(16 * PAGE_SIZE);
    let space = fast::AddressSpace::new(memory.clone(), 39);
    let tracker = memory.tracker();
    // Contiguous 16 KiB-aligned group at BASE -> PAddr(0x4000..0x8000).
    space.map(BASE, PAddr(0x4000), 0x4000, Permission::RW).unwrap();
    // Unaligned physical base (0x3000) must stay PROT_NONE in the 16 KiB host view.
    let unaligned = BASE.add(0x4000);
    space.map(unaligned, PAddr(0x3000), 0x4000, Permission::RW).unwrap();
    let view = space.host_view();
    // 16 KiB-aligned read-only alias of the same physical 16 KiB block.
    let alias = VAddr(0x4000);
    space.map(alias, PAddr(0x4000), 0x4000, Permission::R).unwrap();
    // Partial 16 KiB group (3 of 4 guest pages) stays PROT_NONE until the 4th completes it.
    let partial = BASE.add(0x8000);
    space.map(partial, PAddr(0x8000), 0x3000, Permission::RW).unwrap();
    // SAFETY: all queried addresses lie inside the reserved guest view range.
    let at = |address: VAddr| allowed(unsafe { view.add(address.0 as usize) });
    let (none, read, both) = ((false, false), (true, false), (true, true));

    assert_eq!(
        [at(BASE), at(BASE.add(0x3fff)), at(unaligned), at(partial)],
        [both, both, none, none]
    );
    assert_eq!(at(alias), read);
    // Completing the 4th contiguous guest page maps the 16 KiB host page immediately.
    space.map(partial.add(0x3000), PAddr(0xb000), 0x1000, Permission::RW).unwrap();
    assert_eq!([at(partial), at(partial.add(0x3fff))], [both, both]);
    // Software access to the unaligned mapping still works identically.
    space.write(unaligned.add(0x12), 0x5a_u8).unwrap();
    assert_eq!(space.read::<u8>(unaligned.add(0x12)), Ok(0x5a));

    // Permission intersection across the 4 guest pages in a 16 KiB group.
    space.protect(BASE.add(0x1000), 0x1000, Permission::R).unwrap();
    assert_eq!([at(BASE), at(BASE.add(0x1000)), at(BASE.add(0x2000))], [read, read, read]);
    space.protect(BASE.add(0x1000), 0x1000, Permission::NONE).unwrap();
    assert_eq!([at(BASE), at(BASE.add(0x1000)), at(BASE.add(0x2000))], [none, none, none]);
    space.protect(BASE.add(0x1000), 0x1000, Permission::RW).unwrap();
    assert_eq!([at(BASE), at(BASE.add(0x1000)), at(BASE.add(0x2000))], [both, both, both]);

    // Tracker write-watching tightens the enclosing 16 KiB host page to read-only until written.
    tracker.watch(PAddr(0x5000)..PAddr(0x6000));
    assert_eq!([at(BASE), at(BASE.add(0x1000)), at(alias)], [read, read, read]);
    space.write(BASE.add(0x1008), 1_u8).unwrap();
    assert_eq!([at(BASE), at(BASE.add(0x1000)), at(alias)], [both, both, read]);

    // Tracker GPU read-back shuts both the primary 16 KiB group and its alias until read back.
    tracker.set_read_back(Some(Arc::new(Nothing)));
    tracker.mark_gpu_written(PAddr(0x5000)..PAddr(0x5001));
    assert_eq!([at(BASE.add(0x1000)), at(alias)], [none, none]);
    space.read::<u8>(alias.add(0x1000)).unwrap();
    assert_eq!([at(BASE.add(0x1000)), at(alias)], [both, read]);

    // Unmapping 1 guest page reverts the entire enclosing 16 KiB host page to PROT_NONE.
    space.unmap(BASE.add(0x1000), 0x1000).unwrap();
    assert_eq!([at(BASE), at(BASE.add(0x1000)), at(BASE.add(0x3000))], [none, none, none]);
    // Remaining mapped guest pages still work via software fallback.
    space.write(BASE.add(0x3000), 0x77_u8).unwrap();
    assert_eq!(space.read::<u8>(BASE.add(0x3000)), Ok(0x77));
}

#[cfg(target_os = "macos")]
#[test]
fn a_16k_host_group_stays_shut_until_its_block_opens() {
    let memory = fast::PhysicalMemory::new(64 * PAGE_SIZE);
    let space = fast::AddressSpace::new(memory.clone(), 39);
    let tracker = memory.tracker();
    space.map(BASE, PAddr(0), 64 * PAGE_SIZE, Permission::RW).unwrap();
    let view = space.host_view();
    // SAFETY: the addresses used lie inside the reserved guest view range.
    let at = |page: u64| allowed(unsafe { view.add((BASE.0 + page * PAGE_SIZE) as usize) });
    let pages = |from: u64, to: u64| PAddr(from * PAGE_SIZE)..PAddr(to * PAGE_SIZE);
    let (none, read, both) = ((false, false), (true, false), (true, true));

    tracker.watch(pages(0, 20));
    tracker.mark_gpu_written(pages(4, 20));
    tracker.clear_gpu_written(pages(4, 16));
    assert_eq!([at(0), at(4), at(15), at(16)], [read, none, none, none]);
    // Pages 4..16 are in the same 16-page tracker block and cover 3 full 16 KiB host groups.
    space.read::<u8>(BASE.add(5 * PAGE_SIZE)).unwrap();
    assert_eq!([at(0), at(4), at(15), at(16)], [read, read, read, none]);
    // A 16 KiB alias made while pages 16..20 are still on card starts shut and opens together.
    tracker.clear_gpu_written(pages(16, 20));
    space.map(VAddr(0), PAddr(16 * PAGE_SIZE), 4 * PAGE_SIZE, Permission::RW).unwrap();
    // SAFETY: as above.
    let alias = || allowed(view);
    assert_eq!(alias(), none);
    for p in 16..20 {
        space.write(BASE.add(p * PAGE_SIZE), 1_u8).unwrap();
    }
    assert_eq!([alias(), at(16), at(19)], [both, both, both]);
}

/// Loads or stores a byte as generated code does: straight in the view, and with the functions after a fault.
struct Guest<'a> {
    space: &'a fast::AddressSpace,
    pipe: [i32; 2],
}

impl Guest<'_> {
    fn new(space: &fast::AddressSpace) -> Guest<'_> {
        let mut pipe = [0; 2];
        // SAFETY: there is room for two numbers.
        assert_eq!(unsafe { libc::pipe(pipe.as_mut_ptr()) }, 0);
        Guest { space, pipe }
    }

    fn at(&self, address: VAddr) -> *mut u8 {
        // SAFETY: the tests only use addresses inside of the reserved range.
        unsafe { self.space.host_view().add(address.0 as usize) }
    }

    fn load(&self, address: VAddr) -> u8 {
        let mut value = 0_u8;
        // SAFETY: the system checks the address in the view itself, and `value` has the byte that comes back.
        let is_done = unsafe {
            libc::write(self.pipe[1], self.at(address).cast(), 1) == 1
                && libc::read(self.pipe[0], (&raw mut value).cast(), 1) == 1
        };
        if is_done { value } else { self.space.read(address).unwrap() }
    }

    fn store(&self, address: VAddr, value: u8) {
        // SAFETY: as above. A byte that could not be stored stays in the pipe, and is taken out.
        unsafe {
            assert_eq!(libc::write(self.pipe[1], (&raw const value).cast(), 1), 1);
            if libc::read(self.pipe[0], self.at(address).cast(), 1) != 1 {
                let mut rest = 0_u8;
                assert_eq!(libc::read(self.pipe[0], (&raw mut rest).cast(), 1), 1);
                self.space.write(address, value).unwrap();
            }
        }
    }
}

impl Drop for Guest<'_> {
    fn drop(&mut self) {
        // SAFETY: nobody else has them.
        self.pipe.iter().for_each(|&end| assert_eq!(unsafe { libc::close(end) }, 0));
    }
}

/// Four pages next to each other. In each a thread of the guest writes a byte, which the renderer keeps a copy of, and reads
/// another, which the card writes. The page is mapped twice.
#[test]
fn no_write_and_no_picture_is_lost_between_threads() {
    const PAGES: usize = 4;
    const ROUNDS: usize = 4000;
    const FROM_CARD: u64 = 0x800;
    /// What the card has, as long as guest memory does not.
    struct Card(Mutex<[Option<u8>; PAGES]>, fast::PhysicalMemory);
    impl Card {
        fn bring(&self, page: usize) {
            let mut card = self.0.lock().unwrap();
            if let Some(value) = card[page].take() {
                self.1.write(PAddr(page as u64 * PAGE_SIZE + FROM_CARD), value);
            }
        }
    }
    impl ReadBack for Card {
        fn read_back(&self, page: PAddr) {
            self.bring(page.page_index() as usize);
        }
    }
    let memory = fast::PhysicalMemory::new(16 * PAGE_SIZE);
    let space = fast::AddressSpace::new(memory.clone(), 39);
    space.map(BASE, PAddr(0), 16 * PAGE_SIZE, Permission::RW).unwrap();
    space.map(VAddr(0), PAddr(0), 16 * PAGE_SIZE, Permission::RW).unwrap();
    let _ = space.host_view();
    let card = Arc::new(Card(Mutex::default(), memory.clone()));
    let tracker = memory.tracker();
    tracker.set_read_back(Some(card.clone()));
    // How often the card has written, and what the guest may see at most.
    let done = [const { AtomicUsize::new(0) }; PAGES];
    let running = AtomicUsize::new(PAGES);
    let range = |page: usize| PAddr(page as u64 * PAGE_SIZE)..PAddr((page as u64 + 1) * PAGE_SIZE);

    std::thread::scope(|threads| {
        for page in 0..PAGES {
            let (space, done, running) = (&space, &done[page], &running);
            threads.spawn(move || {
                let guest = Guest::new(space);
                let at = [BASE, VAddr(0)].map(|base| base.add(page as u64 * PAGE_SIZE));
                for round in 1..=ROUNDS {
                    guest.store(at[round % 2], round as u8);
                    let before = done.load(Ordering::SeqCst);
                    let seen = guest.load(at[round / 2 % 2].add(FROM_CARD));
                    let after = done.load(Ordering::SeqCst);
                    // The number that is seen has eight bits. The card can have written once more than it has said.
                    let (more, most) = (seen.wrapping_sub(before as u8), after + 1 - before);
                    assert!(usize::from(more) <= most, "page {page}: {seen} after {before}");
                }
                running.fetch_sub(1, Ordering::SeqCst);
            });
        }
        let mut copies = [0; PAGES];
        let mut watched = [false; PAGES];
        for round in 0.. {
            let last = running.load(Ordering::SeqCst) == 0;
            tracker.take_all_written(|at| watched[at.page_index() as usize] = false);
            for page in 0..PAGES {
                if !std::mem::replace(&mut watched[page], true) {
                    tracker.watch(range(page));
                    copies[page] = memory.read::<u8>(PAddr(page as u64 * PAGE_SIZE));
                }
                let number = done[page].load(Ordering::SeqCst) + 1;
                {
                    // Who reads back waits until the renderer has both.
                    let mut card = card.0.lock().unwrap();
                    tracker.mark_gpu_written(range(page));
                    card[page] = Some(number as u8);
                }
                // The guest hears of it only now, as from a fence.
                done[page].store(number, Ordering::SeqCst);
                if (round + page) % 3 == 0 {
                    // The renderer can bring it back on its own, too.
                    card.bring(page);
                    let card = card.0.lock().unwrap();
                    assert!(card[page].is_none(), "only this thread writes on the card");
                    tracker.clear_gpu_written(range(page));
                }
            }
            if last {
                break;
            }
        }
        assert_eq!(copies, [ROUNDS as u8; PAGES], "the renderer has the last bytes of the guest");
    });
}

#[test]
fn the_fast_table_tracks_exact_4k_permissions_aliases_and_tracker_state() {
    struct Nothing;
    impl ReadBack for Nothing {
        fn read_back(&self, _: PAddr) {}
    }
    const PADDR_MASK: u64 = 0x0000_00ff_ffff_f000;
    const FAST_READ: u64 = 1 << TABLE_FAST_READ_BIT;
    const FAST_WRITE: u64 = 1 << TABLE_FAST_WRITE_BIT;

    let memory = fast::PhysicalMemory::new(16 * PAGE_SIZE);
    let space = fast::AddressSpace::new(memory.clone(), 39);
    let tracker = memory.tracker();

    // Map single unaligned 4 KiB pages next to an unmapped guard page (same 16 KiB host group).
    let rw_va = VAddr(0x1000);
    let ro_va = VAddr(0x2000);
    let guard_va = VAddr(0x3000);
    space.map(rw_va, PAddr(0x3000), PAGE_SIZE, Permission::RW).unwrap();
    space.map(ro_va, PAddr(0x3000), PAGE_SIZE, Permission::R).unwrap();

    // Activate `fast_table()` without calling `host_view()` to prove standalone tracker wiring.
    let table = space.fast_table();
    let phys_base = space.phys_base();
    assert!(!phys_base.is_null());
    let entry_of = |va: VAddr| {
        // SAFETY: `va` is inside the 39-bit address space covered by `table`.
        unsafe { (*table.add(va.page_index() as usize)).load(Ordering::Acquire) }
    };
    let flags = |va: VAddr| {
        let e = entry_of(va);
        (e & FAST_READ != 0, e & FAST_WRITE != 0, e & PADDR_MASK)
    };

    assert_eq!(flags(rw_va), (true, true, 0x3000));
    assert_eq!(flags(ro_va), (true, false, 0x3000));
    assert_eq!(entry_of(guard_va), 0);

    // Confirm `phys_base` points directly at the guest physical memory bytes.
    space.write(rw_va.add(0x10), 0xdead_beef_u32).unwrap();
    // SAFETY: `0x3010` is inside the 16-page `PhysicalMemory` and no concurrent writers exist here.
    let seen = unsafe { phys_base.add(0x3010).cast::<u32>().read() };
    assert_eq!(seen, 0xdead_beef);

    // Protect transitions update fast bits per 4 KiB page.
    space.protect(rw_va, PAGE_SIZE, Permission::R).unwrap();
    assert_eq!(flags(rw_va), (true, false, 0x3000));
    space.protect(rw_va, PAGE_SIZE, Permission::NONE).unwrap();
    assert_eq!(flags(rw_va), (false, false, 0x3000));
    space.protect(rw_va, PAGE_SIZE, Permission::RW).unwrap();
    assert_eq!(flags(rw_va), (true, true, 0x3000));

    // GPU write-watch clears FAST_WRITE on writable mappings while keeping FAST_READ.
    tracker.watch(PAddr(0x3000)..PAddr(0x4000));
    assert_eq!(flags(rw_va), (true, false, 0x3000));
    assert_eq!(flags(ro_va), (true, false, 0x3000));
    space.write(rw_va.add(4), 1_u8).unwrap();
    assert_eq!(flags(rw_va), (true, true, 0x3000));
    assert_eq!(flags(ro_va), (true, false, 0x3000));

    // GPU read-back clears both FAST_READ and FAST_WRITE on every alias until read back.
    tracker.set_read_back(Some(Arc::new(Nothing)));
    tracker.mark_gpu_written(PAddr(0x3000)..PAddr(0x3001));
    assert_eq!(flags(rw_va), (false, false, 0x3000));
    assert_eq!(flags(ro_va), (false, false, 0x3000));
    space.read::<u8>(ro_va).unwrap();
    assert_eq!(flags(rw_va), (true, true, 0x3000));
    assert_eq!(flags(ro_va), (true, false, 0x3000));

    // Unmapping clears only the unmapped 4 KiB entry, leaving its alias intact.
    space.unmap(rw_va, PAGE_SIZE).unwrap();
    assert_eq!(entry_of(rw_va), 0);
    assert_eq!(flags(ro_va), (true, false, 0x3000));

    // Activating `host_view()` alongside `fast_table()` keeps both synchronized.
    let _ = space.host_view();
    tracker.mark_gpu_written(PAddr(0x3000)..PAddr(0x3001));
    assert_eq!(flags(ro_va), (false, false, 0x3000));
    space.read::<u8>(ro_va).unwrap();
    assert_eq!(flags(ro_va), (true, false, 0x3000));
}
