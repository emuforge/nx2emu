use super::table::*;
use super::*;

/// A small generator, so that a failure can be repeated.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        // SplitMix64.
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn bits(&mut self) -> u128 {
        u128::from(self.next()) << 64 | u128::from(self.next())
    }
}

fn every_form() -> impl Iterator<Item = (&'static Spec, u16, u8)> {
    SPECS.iter().flat_map(|spec| spec.codes().map(move |(code, form)| (spec, code, form)))
}

/// Random values in every field of an instruction, where each has a meaning.
fn generate(random: &mut Random, spec: &Spec, code: u16, form: u8) -> u128 {
    let mut bits = random.bits() & COMMON & !0xfff | u128::from(code);
    for &(start, len, value) in spec.when {
        bits |= u128::from(value) << start & mask(start, len);
    }
    // Bit 91 says how a constant buffer is named, so it comes before the rest.
    for layout in spec.fields {
        if let Kind::Slot(slot, _) = layout.kind {
            match place(slot, form, spec.uniform) {
                Place::Uniform => bits |= mask(91, 1),
                Place::Constant => bits |= random.bits() & mask(91, 1),
                _ => {}
            }
        }
    }
    let fixed = spec.when_mask() | mask(91, 1);
    for layout in spec.fields {
        loop {
            let covered = spec.covers(layout, form, bits) & !fixed;
            bits = bits & !covered | random.bits() & covered;
            if matches!(layout.kind, Kind::Spare(_)) {
                bits = bits & !covered | if random.next() & 1 == 0 { covered } else { 0 };
            }
            if spec.meaningless(layout, form, bits) == 0 {
                break;
            }
        }
    }
    bits
}

#[test]
fn fields_do_not_share_bits() {
    for (spec, code, form) in every_form() {
        for bindless in [0, mask(91, 1)] {
            let mut seen = COMMON;
            for layout in spec.fields {
                // Bit 91 is part of a uniform source, and all the sources of a uniform instruction have it.
                let covered = spec.covers(layout, form, bindless) & !mask(91, 1);
                assert_eq!(seen & covered, 0, "{} {code:#x}: {:?}", spec.name, layout.field);
                seen |= covered;
            }
            assert_eq!(seen & spec.when_mask() & !mask(91, 1), 0, "{} {code:#x}", spec.name);
        }
    }
}

#[test]
fn names_say_which_field() {
    for spec in SPECS {
        let mut seen = Vec::new();
        for layout in spec.fields {
            let names = match layout.kind {
                Kind::Names(names) => names,
                Kind::Flag(ref name) => std::slice::from_ref(name),
                _ => continue,
            };
            for name in names.iter().filter(|&&name| !name.is_empty() && name != BAD) {
                assert!(!seen.contains(name), "{}: {name} has two meanings", spec.name);
                seen.push(*name);
            }
        }
        for (at, layout) in spec.fields.iter().enumerate() {
            let earlier = &spec.fields[..at];
            assert!(
                earlier.iter().all(|e| e.field != layout.field),
                "{}: {:?}",
                spec.name,
                layout.field
            );
        }
    }
}

#[test]
fn text_gives_the_same_bits() {
    let mut random = Random(1);
    for (spec, code, form) in every_form() {
        for _ in 0..200 {
            let bits = generate(&mut random, spec, code, form);
            let instruction = decode(bits).unwrap_or_else(|error| panic!("{code:#x}: {error}"));
            assert_eq!(instruction.name(), spec.name);
            let text = instruction.to_string();
            let again = assemble(&text).unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(again.bits(), bits, "{text}\n{again}");
        }
    }
}

#[test]
fn a_bit_without_meaning_is_named() {
    let mut random = Random(2);
    for (spec, code, form) in every_form() {
        let bits = generate(&mut random, spec, code, form);
        let covered = spec
            .fields
            .iter()
            .fold(COMMON | spec.when_mask(), |all, layout| all | spec.covers(layout, form, bits));
        for at in (0..128).filter(|&at| !bit(covered, at)) {
            let error = decode(bits | 1 << at).expect_err("this bit has no meaning");
            // Bit 91 can also make it another form.
            if at != 91 {
                assert_eq!((error.name, error.unknown), (Some(spec.name), 1 << at));
            }
        }
    }
}

#[test]
fn an_unknown_opcode_is_an_error() {
    let error = decode(0x7fff).unwrap_err();
    assert_eq!((error.name, error.unknown), (None, 0x7fff));
    let error = decode(0x7fff_u128 << 64 | 0x7918).unwrap_err();
    assert_eq!((error.name, error.unknown), (Some("NOP"), 0x7fff << 64));
    // A name without a meaning: the size of a load is 7.
    let good = assemble("LDL.B128 R4, RZ, 0x10").unwrap().bits();
    let error = decode(good | 7 << 73).unwrap_err();
    assert_eq!((error.name, error.unknown), (Some("LDL"), 7 << 73));
}

/// The opcodes that the reference `lower_to_maxwell.h` has a case for.
#[test]
fn everything_that_lichii_lowers_is_known() {
    const OPCODES: &str = include_str!("../../tests/isa/ampere-opcodes.txt");
    let opcodes =
        OPCODES.lines().filter(|line| !line.starts_with('#')).flat_map(str::split_whitespace);
    let mut count = 0;
    for opcode in opcodes {
        let code = usize::from_str_radix(opcode, 16).unwrap();
        assert!(!index()[code].is_empty(), "{opcode}");
        count += 1;
    }
    assert_eq!(count, 265);
}

/// What NAK's own encoder makes of the same instructions. `tests/isa/nak.sh` makes the file.
#[test]
fn the_same_as_nak() {
    const LINES: &str = include_str!("../../tests/isa/nak.txt");
    // Another file of the same kind, for more lines than are kept here.
    let more = std::env::var("NX2_NAK_LINES").map(|path| std::fs::read_to_string(path).unwrap());
    let lines = more.as_deref().unwrap_or(LINES);
    let mut count = 0;
    let mut wrong = std::collections::BTreeMap::new();
    for line in lines.lines().filter(|line| !line.starts_with('#')) {
        let (bits, text) = line.split_once(' ').unwrap();
        let bits = u128::from_str_radix(bits, 16).unwrap();
        let name = text.split(' ').find(|word| !word.starts_with('@')).unwrap_or_default();
        let name = name.split('.').next().unwrap_or_default();
        let ours = decode(bits).map_or_else(|error| error.to_string(), |ours| ours.to_string());
        if ours != text {
            wrong.entry(name).or_insert(format!("{bits:032x}\n  NAK  {text}\n  ours {ours}"));
        }
        let ours = assemble(text).map(|ours| ours.bits());
        if ours != Ok(bits) {
            wrong.entry(name).or_insert(format!("{bits:032x}\n  NAK  {text}\n  ours {ours:x?}"));
        }
        count += 1;
    }
    let wrong: Vec<_> = wrong.into_values().collect();
    assert!(wrong.is_empty(), "{} kinds differ:\n{}", wrong.len(), wrong.join("\n"));
    assert!(count > 500, "{count} lines");
}

#[test]
fn fields_have_their_values() {
    let add =
        assemble("@!P2 IADD3.X R1, P0, PT, -R2, c[0x3][0x1c], ~R4, P1, !PT; stall=5 wr=1 wait=0x3");
    assert!(add.is_err(), "IADD3 has no ~");
    let add =
        assemble("@!P2 IADD3.X R1, P0, PT, -R2, c[0x3][0x1c], R4, P1, !PT; stall=5 wr=1 wait=0x3");
    let add = add.unwrap();
    assert_eq!(add.op(), Op::Iadd3);
    assert_eq!(add.guard(), Predicate { index: 2, negate: true, uniform: false });
    assert_eq!(
        add.source(Field::A),
        Some(Source { value: Value::Register(2), negate: true, absolute: false, part: 0 })
    );
    assert_eq!(add.source(Field::B).unwrap().value, Value::Constant { bank: 3, offset: 0x1c });
    assert_eq!(add.predicate(Field::PredicateIn).unwrap().index, 1);
    assert!(add.flag(Field::Extended) && !add.has(Field::Offset));
    let schedule = add.schedule();
    assert_eq!(
        (schedule.stall, schedule.write, schedule.read, schedule.wait),
        (5, Some(1), None, 3)
    );

    let back = assemble("BRA -0x40, PT").unwrap();
    assert_eq!(back.value(Field::Target), Some(-0x40));
    let load = assemble("LDG.A64.UR64.B64.STRONG_GPU R2, PT, R4, UR6, -0x8, !P3").unwrap();
    assert_eq!(load.value(Field::Offset), Some(-8));
    assert_eq!(load.predicate(Field::PredicateIn).unwrap().index, 3);
    assert_eq!(load.named(Field::Type), Some("B64"));
    assert_eq!(assemble("CSMTEST P0, PT, PT, test=0x5").unwrap().unexplained(), 5 << 32);
}
