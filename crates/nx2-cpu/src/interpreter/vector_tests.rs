//! Vector, floating-point and cryptographic instructions, as in `tests.rs`: results worked out by hand from the Arm
//! manual, published test vectors, and the host's own arithmetic where IEEE 754 leaves no choice.

use super::tests::run;
use crate::ThreadContext;
use crate::float::{Float, Format, Rounding};

const QC: u32 = 1 << 27;
const IOC: u32 = 1;
const DZC: u32 = 2;
const OFC: u32 = 4;
const UFC: u32 = 8;
const IXC: u32 = 16;
const IDC: u32 = 128;

/// V0 to V2 and FPCR before, V0 and FPSR after.
#[track_caller]
fn with(fpcr: u32, instruction: (u32, &str), before: [u128; 3], after: u128, fpsr: u32) {
    let mut t = ThreadContext { fpcr, ..Default::default() };
    t.v[..3].copy_from_slice(&before);
    run(&mut t, instruction);
    assert_eq!(t.v[0], after, "{}: {:#x}", instruction.1, t.v[0]);
    assert_eq!(t.fpsr, fpsr, "{}: FPSR {:#x}", instruction.1, t.fpsr);
}

#[track_caller]
fn gives(instruction: (u32, &str), before: [u128; 3], after: u128, fpsr: u32) {
    with(0, instruction, before, after, fpsr);
}

/// Bytes 0 to 15, and 16 to 31.
const LOW: u128 = 0x0f0e_0d0c_0b0a_0908_0706_0504_0302_0100;
const HIGH: u128 = 0x1f1e_1d1c_1b1a_1918_1716_1514_1312_1110;

#[test]
fn sums_and_comparisons() {
    let ones = 0x0000_0001_0000_0001_0000_0001_0000_0001;
    let mixed = 0x0000_0001_ffff_ffff_7fff_ffff_8000_0000;
    let sum = 0x0000_0002_0000_0000_8000_0000_8000_0001;
    gives((0x4ea28420, "add v0.4s, v1.4s, v2.4s"), [9, mixed, ones], sum, 0);
    gives((0x2e228420, "sub v0.8b, v1.8b, v2.8b"), [u128::MAX, 0, 1 << 64 | 0x20], 0xe0, 0);
    gives((0x4e620c20, "sqadd v0.8h, v1.8h, v2.8h"), [0, 0x7fff, 1], 0x7fff, QC);
    gives((0x6e222c20, "uqsub v0.16b, v1.16b, v2.16b"), [0, 1, 2], 0, QC);
    gives((0x5ee22c20, "sqsub d0, d1, d2"), [0, 1 << 63, 1], 1 << 63, QC);
    gives((0x7ee20c20, "uqadd d0, d1, d2"), [0, 5, 6], 11, 0);
    gives((0x0e220420, "shadd v0.8b, v1.8b, v2.8b"), [0, 0x80, 0x81], 0x80, 0);
    gives((0x2e221420, "urhadd v0.8b, v1.8b, v2.8b"), [0, 0xff, 0xfe], 0xff, 0);
    gives((0x2e222420, "uhsub v0.8b, v1.8b, v2.8b"), [0, 1, 2], 0xff, 0);
    gives(
        (0x4ea23420, "cmgt v0.4s, v1.4s, v2.4s"),
        [0, mixed, 0],
        0xffff_ffff << 96 | 0xffff_ffff << 32,
        0,
    );
    gives((0x2ea23420, "cmhi v0.2s, v1.2s, v2.2s"), [0, 0xffff_ffff, 1], 0xffff_ffff, 0);
    gives((0x5ee28c20, "cmtst d0, d1, d2"), [0, 6, 2], u64::MAX.into(), 0);
    gives((0x4ee09820, "cmeq v0.2d, v1.2d, #0"), [0, 1, 0], (u64::MAX as u128) << 64, 0);
    gives((0x0e227420, "sabd v0.8b, v1.8b, v2.8b"), [0, 0x7f, 0x80], 0xff, 0);
    gives((0x2e627c20, "uaba v0.4h, v1.4h, v2.4h"), [5, 1, 3], 7, 0);
    let pairs = [0, 0x0003_0005_ffff_0001, 0x0009_0000_fffd_fffc];
    gives((0x0e62a420, "smaxp v0.4h, v1.4h, v2.4h"), pairs, 0x0009_fffd_0005_0001, 0);
    gives((0x0e62bc20, "addp v0.4h, v1.4h, v2.4h"), pairs, 0x0009_fff9_0008_0000, 0);
    gives((0x5ef1b820, "addp d0, v1.2d"), [0, 3 << 64 | 4, 0], 7, 0);
    gives((0x5e203820, "suqadd b0, b1"), [0x7f, 1, 0], 0x7f, QC);
    gives((0x7e203820, "usqadd b0, b1"), [0, 0xff, 0], 0, QC);
    gives((0x2e203820, "usqadd v0.8b, v1.8b"), [5, 0xff, 0], 4, 0);
    gives((0x0e207820, "sqabs v0.8b, v1.8b"), [0, 0xff80, 0], 0x017f, QC);
    gives((0x0e20b820, "abs v0.8b, v1.8b"), [0, 0xff80, 0], 0x0180, 0);
    gives((0x7ee0b820, "neg d0, d1"), [0, 1, 0], u64::MAX.into(), 0);
}

#[test]
fn products() {
    gives((0x4ea29420, "mla v0.4s, v1.4s, v2.4s"), [1, 3, 5], 16, 0);
    gives((0x6e629420, "mls v0.8h, v1.8h, v2.8h"), [1, 3, 5], 0xfff2, 0);
    gives((0x2e229c20, "pmul v0.8b, v1.8b, v2.8b"), [0, 0xff03, 0xff03], 0x5505, 0);
    gives((0x5e62b420, "sqdmulh h0, h1, h2"), [0, 0x8000, 0x8000], 0x7fff, QC);
    gives((0x0f72d820, "sqrdmulh v0.4h, v1.4h, v2.h[7]"), [0, 0x4000, 1 << 112], 1, 0);
    gives((0x2e428420, "sqrdmlah v0.4h, v1.4h, v2.4h"), [1, 0x4000, 0x4000], 0x2001, 0);
    gives((0x7f42f020, "sqrdmlsh h0, h1, v2.h[0]"), [1, 0x4000, 0x4000], 0xe001, 0);
    gives((0x0e829420, "sdot v0.2s, v1.8b, v2.8b"), [10, 0x0302_ff01, 0x07fa_0504], 18, 0);
    let four = 0x0202_0202_0000_0000;
    gives(
        (0x2fa2e020, "udot v0.2s, v1.8b, v2.4b[1]"),
        [1, 0x0202_0202_ff01_0101, four],
        16 << 32 | 517,
        0,
    );
    gives(
        (0x6ea28020, "umlal2 v0.2d, v1.4s, v2.4s"),
        [7, 0xffff_ffff << 64, 2 << 64],
        0x2_0000_0005,
        0,
    );
    gives((0x0e22a020, "smlsl v0.8h, v1.8b, v2.8b"), [1, 0xff, 3], 4, 0);
    gives((0x0f52a820, "smull v0.4s, v1.4h, v2.h[5]"), [0, 0xffff, 9 << 80], 0xffff_fff7, 0);
    let least = 0x8000_0000;
    gives((0x5ea2d020, "sqdmull d0, s1, s2"), [0, least, least], (1 << 63) - 1, QC);
    gives((0x0f523020, "sqdmlal v0.4s, v1.4h, v2.h[1]"), [1, 2, 3 << 16], 13, 0);
    gives((0x4ea2b020, "sqdmlsl2 v0.2d, v1.4s, v2.4s"), [1, 2 << 64, 3 << 64], (1 << 64) - 11, 0);
    gives(
        (0x0ee2e020, "pmull v0.1q, v1.1d, v2.1d"),
        [0, 1 << 63 | 1, 1 << 63],
        1 << 126 | 1 << 63,
        0,
    );
    gives((0x4e22e020, "pmull2 v0.8h, v1.16b, v2.16b"), [0, 0xff << 64, 0xff << 64], 0x5555, 0);
    gives((0x0f728020, "mul v0.4h, v1.4h, v2.h[3]"), [0, 3, 7 << 48], 21, 0);
    gives((0x2fa24820, "mls v0.2s, v1.2s, v2.s[3]"), [30, 3, 7 << 96], 9, 0);
}

#[test]
fn long_and_narrow() {
    gives((0x6e220020, "uaddl2 v0.8h, v1.16b, v2.16b"), [0, 0xff << 64, 1 << 64], 0x100, 0);
    gives((0x0e223020, "ssubw v0.8h, v1.8h, v2.8b"), [0, 5, 0xff], 6, 0);
    gives((0x2e224020, "raddhn v0.8b, v1.8h, v2.8h"), [0, 0x70, 0x10], 1, 0);
    gives((0x4e226020, "subhn2 v0.16b, v1.8h, v2.8h"), [9, 0x500, 0x100], 4 << 64 | 9, 0);
    gives((0x0e225020, "sabal v0.8h, v1.8b, v2.8b"), [1, 0x7f, 0x80], 0x100, 0);
    gives((0x2e227020, "uabdl v0.8h, v1.8b, v2.8b"), [1, 0x7f, 0x80], 1, 0);
    gives((0x0e202820, "saddlp v0.4h, v1.8b"), [0, 0x80ff_ff01, 0], 0xff7f_0000, 0);
    gives((0x2e206820, "uadalp v0.4h, v1.8b"), [2, 0xffff, 0], 0x200, 0);
    gives((0x4e212820, "xtn2 v0.16b, v1.8h"), [7, 0x1234, 0], 0x34 << 64 | 7, 0);
    gives((0x2e212820, "sqxtun v0.8b, v1.8h"), [7, 0xffff, 0], 0, QC);
    gives((0x7e214820, "uqxtn b0, h1"), [7, 0x100, 0], 0xff, QC);
    gives((0x0e614820, "sqxtn v0.4h, v1.4s"), [7, 0xffff_8000, 0], 0x8000, 0);
    gives((0x2e213820, "shll v0.8h, v1.8b, #8"), [7, 0x12, 0], 0x1200, 0);
    gives((0x4e31b820, "addv b0, v1.16b"), [0, LOW, 0], 120, 0);
    gives((0x0e303820, "saddlv h0, v1.8b"), [0, 0xffff, 0], 0xfffe, 0);
    gives((0x0e70a820, "smaxv h0, v1.4h"), [0, 0x8000_ffff_fffe_fffd, 0], 0xffff, 0);
    gives((0x6eb1a820, "uminv s0, v1.4s"), [0, HIGH, 0], 0x1312_1110, 0);
}

#[test]
fn shifts() {
    let least = 0x8000_0000;
    gives((0x4ea24420, "sshl v0.4s, v1.4s, v2.4s"), [0, least, 0xfc], 0xf800_0000, 0);
    gives((0x4ea25420, "srshl v0.4s, v1.4s, v2.4s"), [0, 7, 0xfe], 2, 0);
    gives((0x6ea25c20, "uqrshl v0.4s, v1.4s, v2.4s"), [0, 0xffff_ffff, 1], 0xffff_ffff, QC);
    gives((0x5e224c20, "sqshl b0, b1, b2"), [0, 0x80, 1], 0x80, QC);
    gives((0x7ee24420, "ushl d0, d1, d2"), [0, 1, 64], 0, 0);
    gives((0x7ee24420, "ushl d0, d1, d2"), [0, u64::MAX.into(), 0xc0], 0, 0);
    gives((0x5ee25420, "srshl d0, d1, d2"), [0, u64::MAX.into(), 0xc0], 0, 0);
    gives((0x5ee24420, "sshl d0, d1, d2"), [0, u64::MAX.into(), 0x80], u64::MAX.into(), 0);
    gives((0x5ee24c20, "sqshl d0, d1, d2"), [0, 1, 0x7f], (1 << 63) - 1, QC);
    gives((0x0f200420, "sshr v0.2s, v1.2s, #32"), [0, least, 0], 0xffff_ffff, 0);
    gives((0x6f401420, "usra v0.2d, v1.2d, #64"), [5, u128::MAX, 0], 5, 0);
    gives((0x4f3f2420, "srshr v0.4s, v1.4s, #1"), [0, 0xffff_ffff, 0], 0, 0);
    gives((0x7f403420, "ursra d0, d1, #64"), [5, 1 << 63, 0], 6, 0);
    gives((0x6f1c4420, "sri v0.8h, v1.8h, #4"), [0xabcd, 0x1234, 0], 0xa123, 0);
    gives((0x6f145420, "sli v0.8h, v1.8h, #4"), [0xabcd, 0x1234, 0], 0x234d, 0);
    gives((0x5f7f5420, "shl d0, d1, #63"), [0, 3, 0], 1 << 63, 0);
    gives((0x2f096420, "sqshlu v0.8b, v1.8b, #1"), [0, 0xff40, 0], 0x80, QC);
    gives((0x2f097420, "uqshl v0.8b, v1.8b, #1"), [0, 0x80, 0], 0xff, QC);
    gives((0x4f0c8420, "shrn2 v0.16b, v1.8h, #4"), [9, 0x1234, 0], 0x23 << 64 | 9, 0);
    gives((0x0f088c20, "rshrn v0.8b, v1.8h, #8"), [9, 0x0180, 0], 2, 0);
    gives((0x2f0c8420, "sqshrun v0.8b, v1.8h, #4"), [0, 0xfff0, 0], 0, QC);
    gives((0x7f209c20, "uqrshrn s0, d1, #32"), [0, 0xffff_ffff_8000_0000, 0], 0xffff_ffff, QC);
    gives((0x0f109c20, "sqrshrn v0.4h, v1.4s, #16"), [0, 0xffff_8000, 0], 0, 0);
    let long = 2 << 64 | 0xffff_ffff_0000_0000;
    gives((0x4f21a420, "sshll2 v0.2d, v1.4s, #1"), [0, 1 << 96 | 0x8000_0000 << 64, 0], long, 0);
}

#[test]
fn moves_and_permutations() {
    let two = [0, LOW, HIGH];
    gives(
        (0x4e023820, "zip1 v0.16b, v1.16b, v2.16b"),
        two,
        0x1707_1606_1505_1404_1303_1202_1101_1000,
        0,
    );
    gives(
        (0x4e827820, "zip2 v0.4s, v1.4s, v2.4s"),
        two,
        0x1f1e_1d1c_0f0e_0d0c_1b1a_1918_0b0a_0908,
        0,
    );
    gives(
        (0x4e821820, "uzp1 v0.4s, v1.4s, v2.4s"),
        two,
        0x1b1a_1918_1312_1110_0b0a_0908_0302_0100,
        0,
    );
    gives((0x0e825820, "uzp2 v0.2s, v1.2s, v2.2s"), two, 0x1716_1514_0706_0504, 0);
    gives(
        (0x4ec22820, "trn1 v0.2d, v1.2d, v2.2d"),
        two,
        0x1716_1514_1312_1110_0706_0504_0302_0100,
        0,
    );
    gives(
        (0x4e826820, "trn2 v0.4s, v1.4s, v2.4s"),
        two,
        0x1f1e_1d1c_0f0e_0d0c_1716_1514_0706_0504,
        0,
    );
    gives(
        (0x6e021820, "ext v0.16b, v1.16b, v2.16b, #3"),
        two,
        0x1211_100f_0e0d_0c0b_0a09_0807_0605_0403,
        0,
    );
    gives((0x2e021820, "ext v0.8b, v1.8b, v2.8b, #3"), two, 0x1211_1007_0605_0403, 0);
    gives((0x0e600820, "rev64 v0.4h, v1.4h"), [0, HIGH, 0], 0x1110_1312_1514_1716, 0);
    gives((0x2e200820, "rev32 v0.8b, v1.8b"), [0, HIGH, 0], 0x1415_1617_1011_1213, 0);
    gives((0x0e201820, "rev16 v0.8b, v1.8b"), two, 0x0607_0405_0203_0001, 0);
    gives((0x0e205820, "cnt v0.8b, v1.8b"), [0, 0xff07, 0], 0x0803, 0);
    gives((0x2e605820, "rbit v0.8b, v1.8b"), [0, 0x0180, 0], 0x8001, 0);
    gives((0x2e205820, "not v0.8b, v1.8b"), [0, 0xff, 0], 0xffff_ffff_ffff_ff00, 0);
    gives((0x2e604820, "clz v0.4h, v1.4h"), [0, 0x0001_ffff, 0], 0x0010_0010_000f_0000, 0);
    gives((0x0e604820, "cls v0.4h, v1.4h"), [0, 0x4000_ffff, 0], 0x000f_000f_0000_000f, 0);
    gives((0x2e621c20, "bsl v0.8b, v1.8b, v2.8b"), [0xf0, 0x55, 0xaa], 0x5a, 0);
    gives((0x2ea21c20, "bit v0.8b, v1.8b, v2.8b"), [0xf0, 0x55, 0x0f], 0xf5, 0);
    gives((0x2ee21c20, "bif v0.8b, v1.8b, v2.8b"), [0xf0, 0x55, 0x0f], 0x50, 0);
    gives((0x4ee21c20, "orn v0.16b, v1.16b, v2.16b"), [0, 0, u128::MAX - 1], 1, 0);
    gives((0x0e1e0420, "dup v0.4h, v1.h[7]"), two, 0x0f0e_0f0e_0f0e_0f0e, 0);
    gives((0x5e130420, "mov b0, v1.b[9]"), two, 9, 0);
    gives((0x6e1c2420, "mov v0.s[3], v1.s[1]"), two, 0x0706_0504 << 96, 0);

    let mut t = ThreadContext::default();
    (t.v[1], t.v[2], t.v[3]) = (LOW, HIGH, 0x0001_101f_20ff_0f08);
    t.v[0] = u128::MAX;
    run(&mut t, (0x0e033020, "tbx v0.8b, { v1.16b, v2.16b }, v3.8b"));
    assert_eq!(t.v[0], 0x0001_101f_ffff_0f08);
    run(&mut t, (0x0e032020, "tbl v0.8b, { v1.16b, v2.16b }, v3.8b"));
    assert_eq!(t.v[0], 0x0001_101f_0000_0f08);
    t.x[1] = 0xffff_ffff_ffff_ff85;
    run(&mut t, (0x4e080c20, "dup v0.2d, x1"));
    assert_eq!(t.v[0], u128::from(t.x[1]) << 64 | u128::from(t.x[1]));
    run(&mut t, (0x4e1f1fe0, "mov v0.b[15], wzr"));
    run(&mut t, (0x0e112c02, "smov w2, v0.b[8]"));
    run(&mut t, (0x4e122c03, "smov x3, v0.h[4]"));
    run(&mut t, (0x0e113c04, "umov w4, v0.b[8]"));
    run(&mut t, (0x4e183c05, "umov x5, v0.d[1]"));
    assert_eq!(t.x[2..6], [0xffff_ff85, 0xffff_ffff_ffff_ff85, 0x85, 0x00ff_ffff_ffff_ff85]);
}

#[test]
fn constants() {
    let all = |word: u32| u128::from(word) * 0x0000_0001_0000_0001_0000_0001_0000_0001;
    gives((0x4f052560, "movi v0.4s, #0xab, lsl #8"), [9; 3], all(0xab00), 0);
    gives((0x6f00c420, "mvni v0.4s, #1, msl #8"), [9; 3], all(0xffff_fe00), 0);
    gives((0x4f05a560, "movi v0.8h, #0xab, lsl #8"), [9; 3], all(0xab00_ab00), 0);
    gives((0x0f02e740, "movi v0.8b, #0x5a"), [9; 3], 0x5a5a_5a5a_5a5a_5a5a, 0);
    gives((0x2f05e4a0, "movi d0, #0xff00ff0000ff00ff"), [9; 3], 0xff00_ff00_00ff_00ff, 0);
    gives(
        (0x0f04b420, "orr v0.4h, #0x81, lsl #8"),
        [u128::MAX << 64 | 2, 0, 0],
        0x8100_8100_8100_8102,
        0,
    );
    gives((0x6f0717e0, "bic v0.4s, #0xff"), [u128::MAX, 0, 0], all(0xffff_ff00), 0);
    gives((0x4f02f400, "fmov v0.4s, #0.125"), [9; 3], all(0x3e00_0000), 0);
    gives((0x4f01ffe0, "fmov v0.8h, #31.0"), [9; 3], all(0x4fc0_4fc0), 0);
    let double = 0xbff8_0000_0000_0000;
    gives((0x6f07f700, "fmov v0.2d, #-1.5"), [9; 3], double << 64 | double, 0);
    gives((0x1e7f1000, "fmov d0, #-1.5"), [9; 3], double, 0);
    gives((0x1e281000, "fmov s0, #0.125"), [9; 3], 0x3e00_0000, 0);
    gives((0x1ee7f000, "fmov h0, #31.0"), [9; 3], 0x4fc0, 0);
}

const ONE: u128 = 0x3f80_0000;
const TWO: u128 = 0x4000_0000;
const THREE: u128 = 0x4040_0000;
const INFINITY: u128 = 0x7f80_0000;
const NAN: u128 = 0x7fc0_0000;
const MINUS: u128 = 0x8000_0000;
/// FPCR: flush to zero, default NaN, and three ways to round.
const FZ: u32 = 1 << 24;
const DN: u32 = 1 << 25;
const UP: u32 = 1 << 22;
const DOWN: u32 = 2 << 22;

#[test]
fn arithmetic_and_its_flags() {
    let tiny = 0x3380_0000; // 2^-24
    gives((0x1e222820, "fadd s0, s1, s2"), [9, ONE, tiny], ONE, IXC);
    with(UP, (0x1e222820, "fadd s0, s1, s2"), [9, ONE, tiny], ONE + 1, IXC);
    gives((0x1e223820, "fsub s0, s1, s2"), [9, ONE, ONE], 0, 0);
    with(DOWN, (0x1e223820, "fsub s0, s1, s2"), [9, ONE, ONE], MINUS, 0);
    gives((0x1e223820, "fsub s0, s1, s2"), [0, INFINITY, INFINITY], NAN, IOC);
    gives((0x1e222820, "fadd s0, s1, s2"), [0, 0x7fc0_0005, 0x7f80_0001], NAN + 1, IOC);
    gives((0x1e222820, "fadd s0, s1, s2"), [0, ONE, 0xffc0_0005], 0xffc0_0005, 0);
    with(DN, (0x1e222820, "fadd s0, s1, s2"), [0, ONE, 0xffc0_0005], NAN, 0);
    let (small, smaller) = (0x0d80_0000, 0x3080_0000); // 2^-100 and 2^-30
    gives((0x1e220820, "fmul s0, s1, s2"), [0, small, smaller], 0x0008_0000, 0);
    with(FZ, (0x1e220820, "fmul s0, s1, s2"), [0, small, smaller], 0, UFC);
    with(FZ, (0x1e220820, "fmul s0, s1, s2"), [0, 0x8000_0001, ONE], MINUS, IDC);
    gives((0x1e220820, "fmul s0, s1, s2"), [0, 1, 0x3f00_0000], 0, UFC | IXC);
    gives((0x1e220820, "fmul s0, s1, s2"), [0, 0x7f7f_ffff, TWO], INFINITY, OFC | IXC);
    with(DOWN, (0x1e220820, "fmul s0, s1, s2"), [0, 0x7f7f_ffff, TWO], 0x7f7f_ffff, OFC | IXC);
    gives((0x1e228820, "fnmul s0, s1, s2"), [0, ONE, TWO], MINUS | TWO, 0);
    gives((0x1e221820, "fdiv s0, s1, s2"), [0, ONE, MINUS], MINUS | INFINITY, DZC);
    gives((0x1e221820, "fdiv s0, s1, s2"), [0, 0, MINUS], NAN, IOC);
    gives((0x1e221820, "fdiv s0, s1, s2"), [0, ONE, THREE], 0x3eaa_aaab, IXC);
    gives((0x1e21c020, "fsqrt s0, s1"), [0, TWO, 0], 0x3fb5_04f3, IXC);
    gives((0x1e21c020, "fsqrt s0, s1"), [0, MINUS | ONE, 0], NAN, IOC);
    gives((0x1e21c020, "fsqrt s0, s1"), [0, MINUS, 0], MINUS, 0);
    gives((0x1e224820, "fmax s0, s1, s2"), [0, MINUS, 0], 0, 0);
    gives((0x1e225820, "fmin s0, s1, s2"), [0, MINUS, 0], MINUS, 0);
    gives((0x1e224820, "fmax s0, s1, s2"), [0, NAN + 3, ONE], NAN + 3, 0);
    gives((0x1e226820, "fmaxnm s0, s1, s2"), [0, NAN + 3, ONE], ONE, 0);
    gives((0x1e227820, "fminnm s0, s1, s2"), [0, 0x7f80_0001, ONE], NAN + 1, IOC);
    gives((0x1ee22820, "fadd h0, h1, h2"), [0, 0x3c00, 0x4000], 0x4200, 0);
    gives((0x5e22dc20, "fmulx s0, s1, s2"), [0, MINUS, INFINITY], MINUS | TWO, 0);
    gives((0x7ea2d420, "fabd s0, s1, s2"), [0, ONE, THREE], TWO, 0);
}

#[test]
fn a_product_and_a_sum_are_rounded_once() {
    let mut t = ThreadContext::default();
    let three = |t: &mut ThreadContext, values: [u64; 3]| {
        for (n, value) in values.into_iter().enumerate() {
            t.v[n + 1] = value.into();
        }
    };
    // (1 + 2^-52) * (1 - 2^-51 / 2) - 1 = -2^-104
    three(&mut t, [0x3ff0_0000_0000_0001, 0x3fef_ffff_ffff_fffe, 0xbff0_0000_0000_0000]);
    run(&mut t, (0x1f420c20, "fmadd d0, d1, d2, d3"));
    assert_eq!((t.v[0], t.fpsr), (0xb970_0000_0000_0000, 0));
    for (instruction, result) in [
        ((0x1f020c20, "fmadd s0, s1, s2, s3"), 7_f32),
        ((0x1f028c20, "fmsub s0, s1, s2, s3"), -5.0),
        ((0x1f220c20, "fnmadd s0, s1, s2, s3"), -7.0),
        ((0x1f228c20, "fnmsub s0, s1, s2, s3"), 5.0),
    ] {
        three(&mut t, [TWO as u64, THREE as u64, ONE as u64]);
        run(&mut t, instruction);
        assert_eq!(t.v[0], result.to_bits().into(), "{}", instruction.1);
    }
    // Infinity times zero is invalid even with a quiet NaN.
    three(&mut t, [INFINITY as u64, 0, NAN as u64 + 7]);
    run(&mut t, (0x1f020c20, "fmadd s0, s1, s2, s3"));
    assert_eq!((t.v[0], t.fpsr), (NAN, IOC));
    gives(
        (0x0fa21820, "fmla v0.2s, v1.2s, v2.s[3]"),
        [ONE, TWO, THREE << 96],
        7_f32.to_bits().into(),
        0,
    );
    gives(
        (0x0ea2cc20, "fmls v0.2s, v1.2s, v2.2s"),
        [ONE, TWO, THREE],
        (-5_f32).to_bits().into(),
        0,
    );
}

#[test]
fn rounding_and_conversion() {
    let (half, five) = (0x3f00_0000, 0x4020_0000); // 0.5 and 2.5
    gives((0x1e244020, "frintn s0, s1"), [0, five, 0], TWO, 0);
    gives((0x1e264020, "frinta s0, s1"), [0, five, 0], THREE, 0);
    gives((0x1e274020, "frintx s0, s1"), [0, five, 0], TWO, IXC);
    gives((0x1e24c020, "frintp s0, s1"), [0, MINUS | half, 0], MINUS, 0);
    gives((0x1e254020, "frintm s0, s1"), [0, MINUS | half, 0], MINUS | ONE, 0);
    gives((0x1e624020, "fcvt s0, d1"), [0, 0x3ff0_0000_1000_0000, 0], ONE, IXC);
    gives((0x1e23c020, "fcvt h0, s1"), [0, 0x477f_e000, 0], 0x7bff, 0);
    gives((0x1e23c020, "fcvt h0, s1"), [0, 0x477f_f000, 0], 0x7c00, OFC | IXC);
    gives((0x1e23c020, "fcvt h0, s1"), [0, 0x7fc0_2000, 0], 0x7e01, 0);
    gives((0x1ee2c020, "fcvt d0, h1"), [0, 1, 0], 0x3e70_0000_0000_0000, 0);
    let alternative = 1 << 26;
    with(alternative, (0x1ee24020, "fcvt s0, h1"), [0, 0x7c00, 0], 0x4780_0000, 0);
    with(alternative, (0x1e23c020, "fcvt h0, s1"), [0, INFINITY, 0], 0x7fff, IOC);
    with(alternative, (0x1ee22820, "fadd h0, h1, h2"), [0, 0x7c00, 0], 0x7c00, 0);
    gives((0x7e616820, "fcvtxn s0, d1"), [0, 0x3ff0_0000_0000_0001, 0], ONE + 1, IXC);
    gives((0x4e616820, "fcvtn2 v0.4s, v1.2d"), [9, 0x3ff0 << 48, 0], ONE << 64 | 9, 0);
    gives((0x4e217820, "fcvtl2 v0.4s, v1.8h"), [9, 0x3c00 << 64, 0], ONE, 0);
    gives((0x0e21d820, "scvtf v0.2s, v1.2s"), [9, 0xffff_ffff, 0], MINUS | ONE, 0);
    gives((0x6f3fe420, "ucvtf v0.4s, v1.4s, #1"), [9, 3, 0], 0x3fc0_0000, 0);
    gives((0x0f3ffc20, "fcvtzs v0.2s, v1.2s, #1"), [9, five, 0], 5, 0);
    gives((0x6e21c820, "fcvtau v0.4s, v1.4s"), [9, five, 0], 3, IXC);

    #[track_caller]
    fn general(instruction: (u32, &str), x: u64, v: u128, after: (u64, u32)) {
        let mut t = ThreadContext::default();
        (t.x[1], t.v[1]) = (x, v);
        run(&mut t, instruction);
        assert_eq!((t.x[0] | t.v[0] as u64, t.fpsr), after, "{}", instruction.1);
    }
    general((0x1e380020, "fcvtzs w0, s1"), 0, 0x4f32_d05e, (0x7fff_ffff, IOC));
    general((0x1e390020, "fcvtzu w0, s1"), 0, MINUS | half, (0, IXC));
    general((0x1e390020, "fcvtzu w0, s1"), 0, MINUS | ONE, (0, IOC));
    general((0x9e380020, "fcvtzs x0, s1"), 0, NAN, (0, IOC));
    general((0x9e380020, "fcvtzs x0, s1"), 0, MINUS | INFINITY, (1 << 63, IOC));
    general((0x9e240020, "fcvtas x0, s1"), 0, five, (3, IXC));
    general((0x9e200020, "fcvtns x0, s1"), 0, five, (2, IXC));
    general((0x1e300020, "fcvtms w0, s1"), 0, MINUS | half, (0xffff_ffff, IXC));
    general((0x1e18f020, "fcvtzs w0, s1, #4"), 0, 0x3fc0_0000, (24, 0));
    general((0x1e220020, "scvtf s0, w1"), 0x7fff_ffff, 0, (0x4f00_0000, IXC));
    general((0x9e630020, "ucvtf d0, x1"), u64::MAX, 0, (0x43f0_0000_0000_0000, IXC));
    general((0x1e02e020, "scvtf s0, w1, #8"), 0x180, 0, (0x3fc0_0000, 0));
    general((0x9e660020, "fmov x0, d1"), 0, u128::MAX, (u64::MAX, 0));
    general((0x9eae0020, "fmov x0, v1.d[1]"), 0, 7 << 64, (7, 0));
    general((0x1e270020, "fmov s0, w1"), u64::MAX, 0, (0xffff_ffff, 0));
}

#[test]
fn comparisons() {
    #[track_caller]
    fn flags(instruction: (u32, &str), a: u128, b: u128, nzcv: u32, fpsr: u32) {
        let mut t = ThreadContext::default();
        (t.v[1], t.v[2]) = (a, b);
        run(&mut t, instruction);
        assert_eq!((t.nzcv >> 28, t.fpsr), (nzcv, fpsr), "{}", instruction.1);
    }
    flags((0x1e222020, "fcmp s1, s2"), ONE, TWO, 0b1000, 0);
    flags((0x1e222020, "fcmp s1, s2"), MINUS, 0, 0b0110, 0);
    flags((0x1e222020, "fcmp s1, s2"), ONE, MINUS | INFINITY, 0b0010, 0);
    flags((0x1e222020, "fcmp s1, s2"), ONE, NAN, 0b0011, 0);
    flags((0x1e222030, "fcmpe s1, s2"), ONE, NAN, 0b0011, IOC);
    flags((0x1e202028, "fcmp s1, #0.0"), MINUS | 1, 0, 0b1000, 0);
    flags((0x1e220429, "fccmp s1, s2, #9, eq"), ONE, ONE, 9, 0);
    flags((0x1e221429, "fccmp s1, s2, #9, ne"), ONE, ONE, 0b0110, 0);
    gives((0x1e220c20, "fcsel s0, s1, s2, eq"), [0, ONE, TWO], TWO, 0);
    let (some, all) = (THREE << 32 | ONE, 0xffff_ffff);
    gives((0x2ea2e420, "fcmgt v0.2s, v1.2s, v2.2s"), [0, some, TWO << 32 | ONE], all << 32, 0);
    gives((0x7e22e420, "fcmge s0, s1, s2"), [0, ONE, NAN], 0, IOC);
    gives((0x5e22e420, "fcmeq s0, s1, s2"), [0, ONE, NAN], 0, 0);
    gives((0x7ea2ec20, "facgt s0, s1, s2"), [0, MINUS | TWO, ONE], all, 0);
    gives((0x2ea0d820, "fcmle v0.2s, v1.2s, #0.0"), [0, some, 0], 0, 0);
    gives(
        (0x2e22d420, "faddp v0.2s, v1.2s, v2.2s"),
        [0, TWO << 32 | ONE, ONE],
        ONE << 32 | THREE,
        0,
    );
    gives((0x7e30c820, "fmaxnmp s0, v1.2s"), [0, NAN << 32 | ONE, 0], ONE, 0);
    gives((0x6e30f820, "fmaxv s0, v1.4s"), [0, TWO << 96 | THREE << 32 | ONE, 0], THREE, 0);
    gives((0x0eb0f820, "fminv h0, v1.4h"), [0, 0x3c00_bc00_4000_4200, 0], 0xbc00, 0);
}

#[test]
fn estimates() {
    let nearly = 0x3f7f_8000;
    gives((0x5ea1d820, "frecpe s0, s1"), [0, ONE, 0], nearly, 0);
    gives((0x7ea1d820, "frsqrte s0, s1"), [0, ONE, 0], nearly, 0);
    gives((0x5ea1d820, "frecpe s0, s1"), [0, MINUS, 0], MINUS | INFINITY, DZC);
    gives((0x5ea1d820, "frecpe s0, s1"), [0, 1, 0], INFINITY, OFC | IXC);
    // 2^127: the result is 2^-128 * 511/256, below the normal numbers.
    gives((0x5ea1d820, "frecpe s0, s1"), [0, 0x7f00_0000, 0], 0x003f_e000, 0);
    gives((0x7ea1d820, "frsqrte s0, s1"), [0, MINUS | ONE, 0], NAN, IOC);
    // 1/2: a = 514, and 722 is the last b with 514 * b * b < 2^28, so the estimate is 723 / 2 = 0x169.
    gives((0x7ea1d820, "frsqrte s0, s1"), [0, 0x3f00_0000, 0], 0x3fb4_8000, 0);
    gives(
        (0x0ea1c820, "urecpe v0.2s, v1.2s"),
        [0, 0x7fff_ffff_8000_0000, 0],
        0xffff_ffff_ff80_0000,
        0,
    );
    gives(
        (0x2ea1c820, "ursqrte v0.2s, v1.2s"),
        [0, 0x3fff_ffff_4000_0000, 0],
        0xffff_ffff_ff80_0000,
        0,
    );
    gives((0x5ea1f820, "frecpx s0, s1"), [0, MINUS | ONE, 0], MINUS | TWO, 0);
    gives((0x5e22fc20, "frecps s0, s1, s2"), [0, ONE, ONE], ONE, 0);
    gives((0x5e22fc20, "frecps s0, s1, s2"), [0, 0, INFINITY], TWO, 0);
    gives((0x5ea2fc20, "frsqrts s0, s1, s2"), [0, ONE, ONE], ONE, 0);
    gives((0x5ea2fc20, "frsqrts s0, s1, s2"), [0, 0, INFINITY], 0x3fc0_0000, 0);
}

/// Numbers with exponents near each other, near the ends, and anywhere.
fn random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    let value = state.wrapping_mul(0x2545_f491_4f6c_dd1d);
    match value >> 60 & 3 {
        0 => value & !(0x7f0 << 52) | 0x3f8 << 52,
        1 => value & !(0x7c0 << 52),
        _ => value,
    }
}

/// IEEE 754 fixes these results in every bit but for NaNs, and the host's processor has them.
#[test]
fn arithmetic_is_the_hosts() {
    let mut state = 0x9e37_79b9_7f4a_7c15;
    let mut fp = Float::new(0);
    for _ in 0..300_000 {
        let [a, b, c] = [(); 3].map(|()| random(&mut state));
        let [x, y, z] = [a, b, c].map(f64::from_bits);
        let same = |ours: u64, host: f64, what| {
            let ours = f64::from_bits(ours);
            assert!(
                ours.to_bits() == host.to_bits() || ours.is_nan() && host.is_nan(),
                "{what} {a:#x} {b:#x} {c:#x}: {ours:e} and not {host:e}"
            );
        };
        let f = Format::Double;
        same(fp.add(f, a, b), x + y, "add");
        same(fp.sub(f, a, b), x - y, "sub");
        same(fp.mul(f, a, b), x * y, "mul");
        same(fp.div(f, a, b), x / y, "div");
        same(fp.sqrt(f, a), x.sqrt(), "sqrt");
        same(fp.mul_add(f, c, a, b), x.mul_add(y, z), "mul_add");

        // The upper halves have the same mix of exponents, but for the three bits that single precision has less.
        let [a, b, c] = [a, b, c].map(|v| v >> 32);
        let [x, y, z] = [a, b, c].map(|v| f32::from_bits(v as u32));
        let same = |ours: u64, host: f32, what| {
            let ours = f32::from_bits(ours as u32);
            assert!(
                ours.to_bits() == host.to_bits() || ours.is_nan() && host.is_nan(),
                "{what} {a:#x} {b:#x} {c:#x}: {ours:e} and not {host:e}"
            );
        };
        let f = Format::Single;
        same(fp.add(f, a, b), x + y, "add");
        same(fp.mul(f, a, b), x * y, "mul");
        same(fp.div(f, a, b), x / y, "div");
        same(fp.sqrt(f, a), x.sqrt(), "sqrt");
        same(fp.mul_add(f, c, a, b), x.mul_add(y, z), "mul_add");
        let narrow = fp.convert(Format::Double, f, b << 32 | c, Rounding::Even);
        same(narrow, f64::from_bits(b << 32 | c) as f32, "convert");
        let integer = (c as i64).wrapping_mul(a as i64);
        same(fp.of_fixed(f, integer.into(), 0), integer as f32, "of_fixed");
        let to = fp.fixed_of(f, a, 32, 0, false, Rounding::Zero);
        assert_eq!(to as u32 as i32, x as i32, "{x:e} to an integer");

        // A product of two singles is exact in double precision, which says what the other ways to round give.
        let exact = f64::from(x) * f64::from(y);
        if exact.is_finite() && exact.abs() > 1e-300 {
            let near = exact as f32;
            let down = if f64::from(near) > exact { near.next_down() } else { near };
            let up = if f64::from(near) < exact { near.next_up() } else { near };
            same(Float::new(DOWN).mul(f, a, b), down, "mul down");
            same(Float::new(UP).mul(f, a, b), up, "mul up");
            let zero = if exact > 0.0 { down } else { up };
            same(Float::new(UP | DOWN).mul(f, a, b), zero, "mul to zero");
        }
    }
}

/// Every number of half precision, those between two of them, and operations in it. Double precision has more than twice
/// its bits, so that rounding there first changes nothing.
#[test]
fn half_precision_is_double_precision_rounded() {
    let (h, d) = (Format::Half, Format::Double);
    let mut fp = Float::new(0);
    let value = |bits: u64| match (bits >> 10) as i32 {
        0 => bits as f64 * 2_f64.powi(-24),
        exponent => ((bits & 0x3ff | 0x400) as f64) * 2_f64.powi(exponent - 25),
    };
    let mut narrow = |v: f64| fp.convert(d, h, v.to_bits(), Rounding::Even);
    for bits in 0..0x7c00 {
        // What comes after the largest number is 2^16, which stands for infinity.
        let (this, next) = (value(bits), value(bits + 1));
        let middle = f64::midpoint(this, next);
        assert_eq!(narrow(this), bits);
        assert_eq!(narrow(middle.next_down()), bits);
        assert_eq!(narrow(middle), bits + (bits & 1));
        assert_eq!(narrow(middle.next_up()), bits + 1);
        assert_eq!(narrow(-this), bits | 0x8000);
    }
    let mut state = 7;
    let mut fp = Float::new(0);
    for _ in 0..300_000 {
        let [a, b] = [(); 2].map(|()| random(&mut state) >> 20 & 0xffff);
        let [x, y] = [a, b].map(|v| f64::from_bits(fp.convert(h, d, v, Rounding::Even)));
        if (a & 0x7fff) < 0x7c00 {
            assert_eq!(x.abs(), value(a & 0x7fff));
        }
        let results = [
            (fp.add(h, a, b), x + y),
            (fp.sub(h, a, b), x - y),
            (fp.mul(h, a, b), x * y),
            (fp.div(h, a, b), x / y),
            (fp.sqrt(h, a), x.sqrt()),
        ];
        for (ours, host) in results {
            let host = fp.convert(d, h, host.to_bits(), Rounding::Even);
            let nan = |v: u64| v & 0x7fff > 0x7c00;
            assert!(ours == host || nan(ours) && nan(host), "{a:#x} {b:#x}: {ours:#x} {host:#x}");
        }
    }
}

/// The example of FIPS 197, appendix B, with its round keys, and then back.
#[test]
fn aes() {
    let keys: [u128; 11] = [
        0x2b7e151628aed2a6abf7158809cf4f3c,
        0xa0fafe1788542cb123a339392a6c7605,
        0xf2c295f27a96b9435935807a7359f67f,
        0x3d80477d4716fe3e1e237e446d7a883b,
        0xef44a541a8525b7fb671253bdb0bad00,
        0xd4d1c6f87c839d87caf2b8bc11f915bc,
        0x6d88a37a110b3efddbf98641ca0093fd,
        0x4e54f70e5f5fc9f384a64fb24ea6dc4f,
        0xead27321b58dbad2312bf5607f8d292f,
        0xac7766f319fadc2128d12941575c006e,
        0xd014f9a8c9ee2589e13f0cc8b6630ca6,
    ];
    let keys = keys.map(u128::swap_bytes);
    let plain = 0x3243f6a8885a308d313198a2e0370734_u128.swap_bytes();
    let mut t = ThreadContext::default();
    t.v[0] = plain;
    for (n, key) in keys[..10].iter().enumerate() {
        t.v[1] = *key;
        run(&mut t, (0x4e284820, "aese v0.16b, v1.16b"));
        if n < 9 {
            run(&mut t, (0x4e286800, "aesmc v0.16b, v0.16b"));
        }
    }
    t.v[0] ^= keys[10];
    assert_eq!(t.v[0].swap_bytes(), 0x3925841d02dc09fbdc118597196a0b32);
    for (n, key) in keys[1..].iter().rev().enumerate() {
        t.v[1] = *key;
        if n > 0 {
            run(&mut t, (0x4e287821, "aesimc v1.16b, v1.16b"));
        }
        run(&mut t, (0x4e285820, "aesd v0.16b, v1.16b"));
        if n < 9 {
            run(&mut t, (0x4e287800, "aesimc v0.16b, v0.16b"));
        }
    }
    assert_eq!(t.v[0] ^ keys[0], plain);
}

fn four(words: [u32; 4]) -> u128 {
    words.iter().rev().fold(0, |v, &word| v << 32 | u128::from(word))
}

/// "abc" as the one block of a message, and its sums in FIPS 180-4.
const BLOCK: [[u32; 4]; 4] = [[0x6162_6380, 0, 0, 0], [0; 4], [0; 4], [0, 0, 0, 24]];

#[test]
fn sha256() {
    /// The first 32 bits of the fraction of the cube roots of the first 64 primes.
    fn constant(n: usize) -> u32 {
        let prime = |p: &u128| !(2..*p).any(|d| p.is_multiple_of(d));
        let p = (2..).filter(prime).nth(n).unwrap();
        let (mut root, mut step) = (0_u128, 1 << 35);
        while step > 0 {
            if (root + step).pow(3) <= p << 96 {
                root += step;
            }
            step /= 2;
        }
        root as u32
    }
    let first = [0x6a09_e667_u32, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a];
    let second = [0x510e_527f_u32, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19];
    let mut t = ThreadContext::default();
    (t.v[0], t.v[1]) = (four(first), four(second));
    t.v[4..8].copy_from_slice(&BLOCK.map(four));
    for round in 0..16 {
        t.v[2] = t.v[4];
        t.v[3] = four(std::array::from_fn(|n| constant(4 * round + n)));
        run(&mut t, (0x4ea38442, "add v2.4s, v2.4s, v3.4s"));
        t.v[3] = t.v[0];
        run(&mut t, (0x5e024020, "sha256h q0, q1, v2.4s"));
        run(&mut t, (0x5e025061, "sha256h2 q1, q3, v2.4s"));
        run(&mut t, (0x5e2828a4, "sha256su0 v4.4s, v5.4s"));
        run(&mut t, (0x5e0760c4, "sha256su1 v4.4s, v6.4s, v7.4s"));
        t.v[4..8].rotate_left(1);
    }
    (t.v[2], t.v[3]) = (four(first), four(second));
    run(&mut t, (0x4ea28400, "add v0.4s, v0.4s, v2.4s"));
    run(&mut t, (0x4ea38421, "add v1.4s, v1.4s, v3.4s"));
    assert_eq!(t.v[0], four([0xba78_16bf, 0x8f01_cfea, 0x4141_40de, 0x5dae_2223]));
    assert_eq!(t.v[1], four([0xb003_61a3, 0x9617_7a9c, 0xb410_ff61, 0xf200_15ad]));
}

#[test]
fn sha1() {
    let first = four([0x6745_2301, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476]);
    let mut t = ThreadContext::default();
    (t.v[0], t.v[1]) = (first, 0xc3d2_e1f0);
    t.v[4..8].copy_from_slice(&BLOCK.map(four));
    for round in 0..20 {
        t.v[2] = t.v[4];
        t.v[3] = four([[0x5a82_7999, 0x6ed9_eba1, 0x8f1b_bcdc, 0xca62_c1d6][round / 5]; 4]);
        run(&mut t, (0x4ea38442, "add v2.4s, v2.4s, v3.4s"));
        run(&mut t, (0x5e280803, "sha1h s3, s0"));
        match round / 5 {
            0 => run(&mut t, (0x5e020020, "sha1c q0, s1, v2.4s")),
            2 => run(&mut t, (0x5e022020, "sha1m q0, s1, v2.4s")),
            _ => run(&mut t, (0x5e021020, "sha1p q0, s1, v2.4s")),
        }
        t.v[1] = t.v[3];
        run(&mut t, (0x5e0630a4, "sha1su0 v4.4s, v5.4s, v6.4s"));
        run(&mut t, (0x5e2818e4, "sha1su1 v4.4s, v7.4s"));
        t.v[4..8].rotate_left(1);
    }
    t.v[2] = first;
    run(&mut t, (0x4ea28400, "add v0.4s, v0.4s, v2.4s"));
    assert_eq!(t.v[0], four([0xa999_3e36, 0x4706_816a, 0xba3e_2571, 0x7850_c26c]));
    assert_eq!((t.v[1] as u32).wrapping_add(0xc3d2_e1f0), 0x9cd0_d89d);
}
