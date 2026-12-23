//! Instructions as text, and back.
//!
//! `@!P0 IADD3.X R1, PT, PT, R2, -R3, RZ, P0, !PT; stall=5 wr=1`. All operands are printed. A modifier is printed
//! unless it is at the value that has no name, so that no field is lost: the text gives the same bits again.

use super::table::{Kind, Layout, SPECS, Slot, Spec};
use super::{BAD, Instruction, Place, Source, Value, get, mask, modifier_places, place, raw};
use std::fmt::{self, Write};

fn register(f: &mut impl Write, prefix: &str, number: u8, last: u8, name: &str) -> fmt::Result {
    if number == last { f.write_str(name) } else { write!(f, "{prefix}{number}") }
}

fn hex(f: &mut impl Write, value: i64) -> fmt::Result {
    let sign = if value < 0 { "-" } else { "" };
    write!(f, "{sign}{:#x}", value.unsigned_abs())
}

fn write_source(f: &mut impl Write, source: Source, invert: bool, part: &str) -> fmt::Result {
    if source.negate {
        f.write_char(if invert { '~' } else { '-' })?;
    }
    if source.absolute {
        f.write_char('|')?;
    }
    match source.value {
        Value::Register(number) => register(f, "R", number, 255, "RZ")?,
        Value::Uniform(number) => register(f, "UR", number, 63, "URZ")?,
        Value::Immediate(value) => write!(f, "{value:#x}")?,
        Value::Constant { bank, offset } => write!(f, "c[{bank:#x}][{offset:#x}]")?,
        Value::Bindless { handle, offset } => {
            f.write_str("cx[")?;
            register(f, "UR", handle, 63, "URZ")?;
            write!(f, "][{offset:#x}]")?;
        }
    }
    if !part.is_empty() {
        write!(f, ".{part}")?;
    }
    if source.absolute { f.write_char('|') } else { Ok(()) }
}

/// The second source is in C's place, which its text does not show.
fn in_third_place(spec: &Spec, form: u8) -> bool {
    matches!(form, 2 | 3 | 7)
        && spec.fields.iter().any(|layout| matches!(layout.kind, Kind::Slot(Slot::Either, _)))
}
const THIRD_PLACE: &str = "place=c";

impl Instruction {
    /// An operand's text, or `None` for a field that is a modifier.
    fn operand(&self, layout: &Layout) -> Option<String> {
        let mut text = String::new();
        let written = if let Some(predicate) = self.predicate_of(layout) {
            let (prefix, last) = if predicate.uniform { ("UP", "UPT") } else { ("P", "PT") };
            let not = if predicate.negate { "!" } else { "" };
            text.push_str(not);
            register(&mut text, prefix, predicate.index, 7, last)
        } else if let Some(source) = self.source_of(layout) {
            let (invert, part) = match layout.kind {
                Kind::Slot(_, modifiers) => (
                    modifiers.invert,
                    modifiers.part.map_or("", |names| names[usize::from(source.part)]),
                ),
                _ => (false, ""),
            };
            write_source(&mut text, source, invert, part)
        } else {
            match layout.kind {
                Kind::Barrier => write!(text, "B{}", raw(layout, self.bits)),
                Kind::SignedImm | Kind::Relative => hex(&mut text, self.value_of(layout)),
                _ => return None,
            }
        };
        written.ok().map(|()| text)
    }
}

impl fmt::Display for Instruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let guard = self.guard();
        if !guard.is_true() {
            f.write_str(if guard.negate { "@!" } else { "@" })?;
            let (prefix, last) = if guard.uniform { ("UP", "UPT") } else { ("P", "PT") };
            register(f, prefix, guard.index, 7, last)?;
            f.write_char(' ')?;
        }
        f.write_str(self.spec.name)?;
        for layout in self.spec.fields {
            let value = raw(layout, self.bits);
            let name = match layout.kind {
                Kind::Flag(name) if value != 0 => name,
                Kind::Names(names) => names[value as usize],
                _ => "",
            };
            if !name.is_empty() {
                write!(f, ".{name}")?;
            }
        }
        let mut separator = " ";
        for layout in self.spec.fields {
            let text = match (self.operand(layout), layout.kind) {
                (Some(text), _) => text,
                (None, Kind::Number(key) | Kind::Spare(key) | Kind::Unexplained(key)) => {
                    match raw(layout, self.bits) {
                        0 => continue,
                        value => format!("{key}={value:#x}"),
                    }
                }
                _ => continue,
            };
            write!(f, "{separator}{text}")?;
            separator = ", ";
        }
        if in_third_place(self.spec, self.form) {
            write!(f, "{separator}{THIRD_PLACE}")?;
        }
        let mut separator = "; ";
        for &(key, start, len, default) in SCHEDULE {
            let value = get(self.bits, start, len);
            if value != default {
                write!(f, "{separator}{key}={value:#x}")?;
                separator = " ";
            }
        }
        Ok(())
    }
}

/// The scheduling fields: key, start, length, and the value that is not printed.
const SCHEDULE: &[(&str, u8, u8, u64)] = &[
    ("stall", 105, 4, 0),
    ("yield", 109, 1, 0),
    ("wr", 110, 3, 7),
    ("rd", 113, 3, 7),
    ("wait", 116, 6, 0),
    ("reuse", 122, 4, 0),
];

type Parsed<T> = Result<T, String>;

fn number(text: &str) -> Parsed<i64> {
    let (negative, digits) = text.strip_prefix('-').map_or((false, text), |digits| (true, digits));
    let parsed = match digits.strip_prefix("0x") {
        Some(digits) => i64::from_str_radix(digits, 16),
        None => digits.parse(),
    };
    let value = parsed.map_err(|_| format!("{text:?} is not a number"))?;
    Ok(if negative { -value } else { value })
}

fn numbered(text: &str, prefix: &str, last: u8, name: &str) -> Parsed<u64> {
    if text == name {
        return Ok(u64::from(last));
    }
    text.strip_prefix(prefix)
        .and_then(|digits| digits.parse::<u8>().ok())
        .filter(|&number| number < last)
        .map(u64::from)
        .ok_or_else(|| {
            format!("{text:?} is not one of {prefix}0 to {prefix}{} or {name}", last - 1)
        })
}

/// The two brackets of `c[1][2]`.
fn brackets<'a>(text: &'a str, prefix: &str) -> Parsed<(&'a str, &'a str)> {
    text.strip_prefix(prefix)
        .and_then(|rest| rest.strip_prefix('['))
        .and_then(|rest| rest.strip_suffix(']'))
        .and_then(|rest| rest.split_once("]["))
        .ok_or_else(|| format!("{text:?} is not {prefix}[..][..]"))
}

/// The bits of an instruction that is being put together.
struct Builder(u128);

impl Builder {
    fn put(&mut self, start: u8, len: u8, value: u64) -> Parsed<()> {
        if len < 64 && value >> len != 0 {
            return Err(format!("{value:#x} does not fit in {len} bits"));
        }
        self.0 = self.0 & !mask(start, len) | u128::from(value) << start;
        Ok(())
    }

    fn put_field(&mut self, layout: &Layout, value: u64) -> Parsed<()> {
        let (start, len) = layout.upper;
        let low = value & ((1 << layout.len) - 1);
        self.put(layout.start, layout.len, if len == 0 { value } else { low })?;
        if len == 0 { Ok(()) } else { self.put(start, len, value >> layout.len) }
    }

    fn put_signed(&mut self, layout: &Layout, value: i64) -> Parsed<()> {
        let len = layout.len;
        if value < -(1 << (len - 1)) || value >= 1 << (len - 1) {
            return Err(format!("{value:#x} does not fit in {len} bits with a sign"));
        }
        self.put_field(layout, value as u64 & ((1 << len) - 1))
    }

    fn put_constant(&mut self, text: &str) -> Parsed<()> {
        if let Ok((handle, offset)) = brackets(text, "cx") {
            self.put(32, 6, numbered(handle, "UR", 63, "URZ")?)?;
            self.put(91, 1, 1)?;
            return self.put(38, 16, number(offset)? as u64);
        }
        let (bank, offset) = brackets(text, "c")?;
        self.put(54, 5, number(bank)? as u64)?;
        self.put(38, 16, number(offset)? as u64)
    }

    /// An operand in the place that `layout` gives it.
    fn put_operand(&mut self, spec: &Spec, form: u8, layout: &Layout, text: &str) -> Parsed<()> {
        let predicate = |text: &str, uniform| {
            if uniform { numbered(text, "UP", 7, "UPT") } else { numbered(text, "P", 7, "PT") }
        };
        match layout.kind {
            Kind::Gpr => self.put_field(layout, numbered(text, "R", 255, "RZ")?),
            Kind::Ugpr => self.put_field(layout, numbered(text, "UR", 63, "URZ")?),
            Kind::Pred => self.put_field(layout, predicate(text, false)?),
            Kind::Upred => self.put_field(layout, predicate(text, true)?),
            Kind::PredIn { not } | Kind::UpredIn { not } | Kind::PredReversed { not } => {
                let name = text.strip_prefix('!');
                self.put(not, 1, u64::from(name.is_some()))?;
                let uniform = matches!(layout.kind, Kind::UpredIn { .. });
                let index = predicate(name.unwrap_or(text), uniform)?;
                let reversed = matches!(layout.kind, Kind::PredReversed { .. });
                self.put_field(layout, if reversed { 7 - index } else { index })
            }
            Kind::Barrier => self.put_field(layout, numbered(text, "B", 16, "B16")?),
            Kind::Imm => self.put_field(layout, number(text)? as u64),
            Kind::SignedImm => self.put_signed(layout, number(text)?),
            Kind::Relative => {
                let bytes = number(text)?;
                if bytes % 4 != 0 {
                    return Err(format!("{text} is not a multiple of 4"));
                }
                self.put_signed(layout, bytes / 4)
            }
            Kind::TextureHandle | Kind::Constant => {
                let (bank, offset) = brackets(text, "c")?;
                let (bank, offset) = (number(bank)? as u64, number(offset)? as u64);
                let texture = matches!(layout.kind, Kind::TextureHandle);
                if offset > 0xffff || (texture && offset % 4 != 0) {
                    return Err(format!("{text} has an offset that cannot be encoded"));
                }
                self.put_field(
                    layout,
                    if texture { offset >> 2 | bank << 14 } else { offset | bank << 16 },
                )
            }
            Kind::Slot(slot, modifiers) => {
                let place = place(slot, form, spec.uniform);
                let places = modifier_places(place, &modifiers);
                let mut text = text;
                let mut set = |bit: Option<u8>| match bit {
                    Some(bit) => self.put(bit, 1, 1),
                    None => Err("this source has no such modifier".to_string()),
                };
                let sign = if modifiers.invert { '~' } else { '-' };
                let negates = modifiers.negate || modifiers.invert;
                if place != Place::Immediate
                    && let Some(rest) = text.strip_prefix(sign)
                {
                    set(places.filter(|_| negates).map(|places| places.0))?;
                    text = rest;
                }
                if let Some(rest) = text.strip_prefix('|') {
                    set(places.filter(|_| modifiers.absolute).map(|places| places.1))?;
                    text = rest.strip_suffix('|').ok_or("a | is missing")?;
                }
                if let (Some(names), Some((_, _, part))) = (modifiers.part, places)
                    && let Some((rest, name)) = text.rsplit_once('.')
                {
                    let value = names.iter().position(|&n| n == name && n != BAD);
                    let value =
                        value.ok_or_else(|| format!("{name:?} is not a part of a source"))?;
                    self.put(part, 2, value as u64)?;
                    text = rest;
                }
                let gpr = |text| numbered(text, "R", 255, "RZ");
                let ugpr = |text| numbered(text, "UR", 63, "URZ");
                let start = if place == Place::First { 24 } else { 64 };
                match place {
                    Place::First | Place::Upper if spec.uniform => self.put(start, 6, ugpr(text)?),
                    Place::First | Place::Upper => self.put(start, 8, gpr(text)?),
                    Place::Register => self.put(32, 8, gpr(text)?),
                    Place::Uniform => {
                        self.put(91, 1, 1)?;
                        self.put(32, 6, ugpr(text)?)
                    }
                    Place::Immediate => self.put(32, 32, number(text)? as u64),
                    Place::Constant => self.put_constant(text),
                }
            }
            _ => Err("this is not an operand".to_string()),
        }
    }
}

fn is_operand(kind: Kind) -> bool {
    !matches!(
        kind,
        Kind::Flag(_) | Kind::Names(_) | Kind::Number(_) | Kind::Spare(_) | Kind::Unexplained(_)
    )
}

/// A line of text, taken apart.
struct Line<'a> {
    guard: Option<&'a str>,
    head: &'a str,
    operands: Vec<&'a str>,
    keys: Vec<(&'a str, u64)>,
    schedule: Vec<(&'a str, u64)>,
}

fn pair(text: &str) -> Parsed<(&str, u64)> {
    let (key, value) = text.split_once('=').ok_or_else(|| format!("{text:?} is not key=value"))?;
    Ok((key, number(value)? as u64))
}

impl<'a> Line<'a> {
    fn parse(text: &'a str) -> Parsed<Self> {
        let (code, schedule) = text.split_once(';').unwrap_or((text, ""));
        let mut code = code.trim();
        let mut guard = None;
        if let Some(rest) = code.strip_prefix('@') {
            let (name, rest) = rest.split_once(' ').ok_or("nothing follows the guard")?;
            guard = Some(name);
            code = rest.trim_start();
        }
        let (head, rest) = code.split_once(' ').unwrap_or((code, ""));
        let parts = rest.split(',').map(str::trim).filter(|part| !part.is_empty());
        let (keys, operands): (Vec<_>, Vec<_>) =
            parts.filter(|&part| part != THIRD_PLACE).partition(|part| part.contains('='));
        Ok(Self {
            guard,
            head,
            operands,
            keys: keys.into_iter().map(pair).collect::<Result<_, _>>()?,
            schedule: schedule.split_whitespace().map(pair).collect::<Result<_, _>>()?,
        })
    }

    /// The bits, if this is what `spec` looks like in `form`.
    fn encode(&self, spec: &Spec, code: u16, form: u8, modifiers: &str) -> Parsed<u128> {
        let mut builder = Builder(u128::from(code));
        for &(start, len, value) in spec.when {
            builder.put(start, len, u64::from(value))?;
        }
        let guard = self.guard.unwrap_or(if spec.uniform { "UPT" } else { "PT" });
        let name = guard.strip_prefix('!');
        let (prefix, last) = if spec.uniform { ("UP", "UPT") } else { ("P", "PT") };
        builder.put(12, 3, numbered(name.unwrap_or(guard), prefix, 7, last)?)?;
        builder.put(15, 1, u64::from(name.is_some()))?;

        let mut operands = self.operands.iter();
        for layout in spec.fields.iter().filter(|layout| is_operand(layout.kind)) {
            let text = operands.next().ok_or("an operand is missing")?;
            builder.put_operand(spec, form, layout, text)?;
        }
        if let Some(text) = operands.next() {
            return Err(format!("{text:?} is one operand too many"));
        }
        let mut left: Vec<&str> = modifiers.split('.').filter(|name| !name.is_empty()).collect();
        for layout in spec.fields {
            let mut take = |name: &str| {
                left.iter().position(|&n| n == name).map(|at| left.remove(at)).is_some()
            };
            match layout.kind {
                Kind::Flag(name) => builder.put_field(layout, u64::from(take(name)))?,
                Kind::Names(names) => {
                    let named = |name: &&str| !name.is_empty() && **name != *BAD && take(name);
                    let value = names
                        .iter()
                        .position(named)
                        .or_else(|| names.iter().position(|name| name.is_empty()))
                        .ok_or_else(|| format!("one of {} is missing", names.join(" ")))?;
                    builder.put_field(layout, value as u64)?;
                }
                _ => {}
            }
        }
        if let Some(name) = left.first() {
            return Err(format!("{name:?} is not a modifier of {}", spec.name));
        }
        for &(key, value) in &self.keys {
            let has = |layout: &&Layout| match layout.kind {
                Kind::Number(k) | Kind::Spare(k) | Kind::Unexplained(k) => k == key,
                _ => false,
            };
            let layout = spec.fields.iter().find(has);
            let layout = layout.ok_or_else(|| format!("{} has no {key:?}", spec.name))?;
            builder.put_field(layout, value)?;
        }
        for &(_, start, len, default) in SCHEDULE {
            builder.put(start, len, default)?;
        }
        for &(key, value) in &self.schedule {
            let place = SCHEDULE.iter().find(|place| place.0 == key);
            let &(_, start, len, _) = place.ok_or_else(|| format!("{key:?} is not scheduling"))?;
            builder.put(start, len, value)?;
        }
        Ok(builder.0)
    }
}

/// Makes an instruction from the text that [`Instruction`]'s `Display` writes.
pub fn assemble(text: &str) -> Result<Instruction, String> {
    let line = Line::parse(text)?;
    let third = text.contains(THIRD_PLACE);
    let mut error = None;
    for spec in SPECS {
        let Some(modifiers) = line.head.strip_prefix(spec.name) else { continue };
        if !modifiers.is_empty() && !modifiers.starts_with('.') {
            continue;
        }
        for (code, form) in spec.codes() {
            if third != in_third_place(spec, form) {
                continue;
            }
            match line.encode(spec, code, form, modifiers) {
                Ok(bits) => return super::decode(bits).map_err(|error| error.to_string()),
                Err(why) => error = Some(why),
            }
        }
    }
    let why = error.unwrap_or_else(|| "no instruction has this name".to_string());
    Err(format!("{text}: {why}"))
}
