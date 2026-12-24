//! Programs that are kept for the next start.

use nx2_gpu::{DrawKind, Later, Upcoming};

use super::draws::{
    COLOURS, CONSTANTS, PROGRAMS, VERTICES, bytes_of, corners, drawing, program, put_program,
};
use super::*;

/// A pixel program with a number in it.
fn pixel(number: f32) -> String {
    format!(
        "
        FADD R0, RZ, {:#x}
        FADD R1, RZ, c[0x3][0x14]
        FADD R2, RZ, c[0x3][0x18]
        FADD R3, RZ, c[0x3][0x1c]
        EXIT PT",
        number.to_bits()
    )
}

/// Draws with the pixel program `text` at `at`, and gives the first pixel.
fn draw(bench: &mut Bench, at: u64, text: &str) -> [u8; 4] {
    let mut state = drawing(&bench.guest);
    let mut header = [0; 32];
    header[18] = 0xf;
    put_program(&bench.guest, at, text, header);
    bench.renderer.invalidate(PAddr(at), 0x200);
    state.set(0x2000 + 5 * 0x40 + 0x18, (VA + at) as u32);
    bench.guest.copy_in(PAddr(VERTICES), &bytes_of(&corners([0, 0, 64, 48], 0.5).concat()));
    bench.guest.copy_in(PAddr(CONSTANTS + 0x10), &bytes_of(&[0.2, 0.4, 0.6, 0.8]));
    let kind = DrawKind::Array { first: 0, count: 4 };
    let draw = Draw { kind, topology: 7, first_instance: 0, instances: 1, inline_indices: &[] };
    bench.renderer.draw(&mut state, &draw);
    bench.target(COLOURS, 0, COLOUR)[..4].try_into().unwrap()
}

#[test]
fn programs_of_an_earlier_start_need_no_translation() {
    each_card(&[], |bench| {
        let folder = std::env::temp_dir().join(format!("nx2-programs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        let name = bench.renderer.card();
        let card = name.split(' ').next().unwrap().to_owned();
        let options = Options {
            card: Some(card),
            validation: true,
            cache: Some(folder.clone()),
            ..Options::default()
        };
        let red = |number: f32| [(number * 255.0f32).round() as u8, 102, 153, 204];
        // How many translations a start needs, and how many pipelines there are.
        let start = |pictures: &[(u64, f32)]| {
            let mut bench = Bench::open(&options).unwrap();
            for &(at, number) in pictures {
                assert_eq!(draw(&mut bench, at, &pixel(number)), red(number));
            }
            let messages = bench.renderer.messages();
            let made = bench.renderer.report().made.map(|(count, _)| count);
            drop(bench);
            assert_eq!(messages.take(), Vec::<String>::new());
            made
        };
        let [first, second] = [PROGRAMS[1], PROGRAMS[1] + 0x3000];
        // The same program at another place, further into its page, is not translated again.
        assert_eq!(start(&[(first, 0.2), (second + 0x100, 0.2)]), [2, 1]);
        assert_eq!(start(&[(second, 0.2)]), [0, 1]);
        // It is another program when a number in it differs, and the old ones are still there after that.
        assert_eq!(start(&[(first, 0.4), (first, 0.2), (first, 0.4)]), [1, 2]);
        assert_eq!(start(&[(first, 0.2), (second, 0.4)]), [0, 2]);
        // What is broken is made again.
        std::fs::write(folder.join("pipelines"), b"nothing that a driver knows").unwrap();
        let file = std::fs::File::options().write(true).open(folder.join("programs")).unwrap();
        file.set_len(100).unwrap();
        assert_eq!(start(&[(first, 0.2), (second, 0.4)]), [3, 2]);
        std::fs::remove_dir_all(&folder).unwrap();
    });
}

/// What a draw needs is made before it comes, also when its program is only in the command lists yet.
#[test]
fn a_draw_that_was_prepared_makes_nothing_new() {
    each_card(&[], |bench| {
        let mut state = drawing(&bench.guest);
        let mut header = [0; 32];
        header[18] = 0xf;
        let code = program(&pixel(0.4), header);
        bench.guest.copy_in(PAddr(VERTICES), &bytes_of(&corners([0, 0, 64, 48], 0.5).concat()));
        bench.guest.copy_in(PAddr(CONSTANTS + 0x10), &bytes_of(&[0.2, 0.4, 0.6, 0.8]));
        let kind = DrawKind::Array { first: 0, count: 4 };
        let draw = Draw { kind, topology: 7, first_instance: 0, instances: 1, inline_indices: &[] };
        let made = |bench: &Bench| bench.renderer.report().made.map(|(count, _)| count);
        // The old pixel program is in memory until the new one is written.
        let mut later = Later::default();
        later.write(PAddr(PROGRAMS[1]), &code);
        bench.renderer.prepare(&state, Upcoming::Draw(&draw), &later);
        assert_eq!(made(bench)[0], 2);
        bench.renderer.inline_write(PAddr(PROGRAMS[1]), &code);
        while !bench.renderer.try_draw(&mut state, &draw) {
            while !bench.renderer.wait(Duration::from_millis(1)) {}
        }
        assert_eq!(bench.target(COLOURS, 0, COLOUR)[..4], [102, 102, 153, 204]);
        assert_eq!(made(bench), [2, 1]);
        // One that nobody prepared.
        put_program(&bench.guest, PROGRAMS[1], &pixel(0.2), header);
        bench.renderer.invalidate(PAddr(PROGRAMS[1]), 0x200);
        assert!(!bench.renderer.try_draw(&mut state, &draw));
        assert!(bench.renderer.pictures().making().1.is_some());
        while !bench.renderer.wait(Duration::from_millis(1)) {}
        assert!(bench.renderer.pictures().making().1.is_none());
        assert!(bench.renderer.try_draw(&mut state, &draw));
        assert_eq!(bench.target(COLOURS, 0, COLOUR)[..4], [51, 102, 153, 204]);
        assert_eq!(made(bench), [3, 2]);
    });
}
