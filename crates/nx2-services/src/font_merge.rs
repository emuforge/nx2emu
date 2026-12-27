//! TrueType glyph merger for Switch 2 built-in fonts (after the reference `font_merge.cpp`).
//!
//! Switch 2 titles look up controller button icons (`0xE0A0..=0xE0F0`) in the standard font
//! (type 0), whereas Switch 1 places them in the extension font (type 5). This merges simple
//! glyph outlines from a donor TrueType font into a base TrueType font, rescaling coordinates
//! and horizontal metrics when the two fonts use different `unitsPerEm`.

use std::collections::BTreeMap;

fn be16(data: &[u8], offset: usize) -> u16 {
    u16::from_be_bytes([data[offset], data[offset + 1]])
}

fn be_i16(data: &[u8], offset: usize) -> i16 {
    i16::from_be_bytes([data[offset], data[offset + 1]])
}

fn be32(data: &[u8], offset: usize) -> u32 {
    u32::from_be_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]])
}

fn put16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn put_i16(out: &mut Vec<u8>, value: i16) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn put32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn set16(data: &mut [u8], offset: usize, value: u16) {
    data[offset..offset + 2].copy_from_slice(&value.to_be_bytes());
}

fn set32(data: &mut [u8], offset: usize, value: u32) {
    data[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
}

struct Font<'a> {
    tables: BTreeMap<[u8; 4], &'a [u8]>,
}

impl<'a> Font<'a> {
    fn parse(data: &'a [u8]) -> Option<Self> {
        if data.len() < 12 {
            return None;
        }
        let version = be32(data, 0);
        if version != 0x0001_0000 && version != 0x7472_7565 {
            return None;
        }
        let count = usize::from(be16(data, 4));
        if data.len() < 12 + count * 16 {
            return None;
        }
        let mut tables = BTreeMap::new();
        for i in 0..count {
            let entry = 12 + i * 16;
            let tag: [u8; 4] = data[entry..entry + 4].try_into().ok()?;
            let offset = be32(data, entry + 8) as usize;
            let length = be32(data, entry + 12) as usize;
            let end = offset.checked_add(length)?;
            if end > data.len() {
                return None;
            }
            tables.insert(tag, &data[offset..end]);
        }
        Some(Self { tables })
    }

    fn table(&self, tag: &[u8; 4]) -> Option<&'a [u8]> {
        self.tables.get(tag).copied().filter(|t| !t.is_empty())
    }
}

/// Reads the Unicode BMP character map of a font (format 4 subtable, platform 3/1 or 0).
pub(crate) fn read_cmap(cmap: &[u8]) -> Option<BTreeMap<u32, u16>> {
    if cmap.len() < 4 {
        return None;
    }
    let subtables = usize::from(be16(cmap, 2));
    for i in 0..subtables {
        let record = 4 + i * 8;
        if record + 8 > cmap.len() {
            break;
        }
        let platform = be16(cmap, record);
        let encoding = be16(cmap, record + 2);
        let offset = be32(cmap, record + 4) as usize;
        if !((platform == 3 && encoding == 1) || platform == 0)
            || offset + 14 > cmap.len()
            || be16(cmap, offset) != 4
        {
            continue;
        }
        let length = usize::from(be16(cmap, offset + 2));
        if length < 14 || offset + length > cmap.len() {
            return None;
        }
        let sub = &cmap[offset..offset + length];
        let segments = usize::from(be16(sub, 6)) / 2;
        let ends = 14;
        let starts = ends + segments * 2 + 2;
        let deltas = starts + segments * 2;
        let ranges = deltas + segments * 2;
        if ranges + segments * 2 > sub.len() {
            return None;
        }
        let mut map = BTreeMap::new();
        for s in 0..segments {
            let end = u32::from(be16(sub, ends + s * 2));
            let start = u32::from(be16(sub, starts + s * 2));
            let delta = u32::from(be16(sub, deltas + s * 2));
            let range = usize::from(be16(sub, ranges + s * 2));
            for c in start..=end {
                if c == 0xffff {
                    break;
                }
                let glyph = if range == 0 {
                    (c + delta) & 0xffff
                } else {
                    let at = ranges + s * 2 + range + (c - start) as usize * 2;
                    if at + 2 > sub.len() {
                        return None;
                    }
                    let raw = u32::from(be16(sub, at));
                    if raw != 0 { (raw + delta) & 0xffff } else { 0 }
                };
                if glyph != 0 {
                    map.insert(c, glyph as u16);
                }
            }
        }
        return Some(map);
    }
    None
}

/// Writes a format 4 character map as Unicode (0, 3) and Windows (3, 1) subtables sharing data.
fn write_cmap(map: &BTreeMap<u32, u16>) -> Option<Vec<u8>> {
    struct Segment {
        start: u16,
        end: u16,
        first_index: usize,
    }
    let mut segments: Vec<Segment> = Vec::new();
    let mut glyphs: Vec<u16> = Vec::new();
    for (&codepoint, &glyph) in map {
        if codepoint >= 0xffff {
            continue;
        }
        let cp = codepoint as u16;
        match segments.last_mut() {
            Some(last) if u32::from(last.end) + 1 == codepoint => last.end = cp,
            _ => segments.push(Segment { start: cp, end: cp, first_index: glyphs.len() }),
        }
        glyphs.push(glyph);
    }
    segments.push(Segment { start: 0xffff, end: 0xffff, first_index: glyphs.len() });
    let count = segments.len();
    let length = 16 + count * 8 + glyphs.len() * 2;
    if length > 0xffff || count > 0x7fff {
        return None;
    }
    let mut search_range = 2u16;
    let mut entry_selector = 1u16;
    while usize::from(search_range) * 2 <= count * 2 {
        search_range *= 2;
        entry_selector += 1;
    }
    entry_selector -= 1;

    let mut sub = Vec::with_capacity(length);
    put16(&mut sub, 4);
    put16(&mut sub, length as u16);
    put16(&mut sub, 0);
    put16(&mut sub, (count * 2) as u16);
    put16(&mut sub, search_range);
    put16(&mut sub, entry_selector);
    put16(&mut sub, (count * 2) as u16 - search_range);
    for seg in &segments {
        put16(&mut sub, seg.end);
    }
    put16(&mut sub, 0);
    for seg in &segments {
        put16(&mut sub, seg.start);
    }
    for seg in &segments {
        put16(&mut sub, if seg.start == 0xffff { 1 } else { 0 });
    }
    for (i, seg) in segments.iter().enumerate() {
        if seg.start == 0xffff {
            put16(&mut sub, 0);
        } else {
            put16(&mut sub, ((count - i) * 2 + seg.first_index * 2) as u16);
        }
    }
    for glyph in glyphs {
        put16(&mut sub, glyph);
    }

    let mut out = Vec::with_capacity(20 + sub.len());
    put16(&mut out, 0);
    put16(&mut out, 2);
    put16(&mut out, 0);
    put16(&mut out, 3);
    put32(&mut out, 20);
    put16(&mut out, 3);
    put16(&mut out, 1);
    put32(&mut out, 20);
    out.extend_from_slice(&sub);
    Some(out)
}

pub(crate) fn checksum(data: &[u8]) -> u32 {
    let mut sum = 0u32;
    for chunk in data.chunks(4) {
        let mut word = [0u8; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        sum = sum.wrapping_add(u32::from_be_bytes(word));
    }
    sum
}

struct GlyphData {
    outline: Vec<u8>,
    advance: u16,
    lsb: i16,
}

struct GlyphLimits {
    points: u16,
    contours: u16,
    instructions: u16,
}

fn read_glyph<'a>(font: &Font<'a>, id: u16) -> Option<(&'a [u8], u16, i16)> {
    let head = font.table(b"head")?;
    let loca = font.table(b"loca")?;
    let glyf = font.table(b"glyf")?;
    let hhea = font.table(b"hhea")?;
    let hmtx = font.table(b"hmtx")?;
    let maxp = font.table(b"maxp")?;
    if head.len() < 54 || hhea.len() < 36 || maxp.len() < 6 {
        return None;
    }
    let glyphs = usize::from(be16(maxp, 4));
    let long_loca = be16(head, 50) != 0;
    let id_usize = usize::from(id);
    if id_usize >= glyphs || loca.len() < (glyphs + 1) * if long_loca { 4 } else { 2 } {
        return None;
    }
    let location = |index: usize| -> usize {
        if long_loca {
            be32(loca, index * 4) as usize
        } else {
            usize::from(be16(loca, index * 2)) * 2
        }
    };
    let begin = location(id_usize);
    let end = location(id_usize + 1);
    if end < begin || end > glyf.len() || end - begin < 10 {
        return None;
    }
    let metrics = usize::from(be16(hhea, 34));
    if metrics == 0 || hmtx.len() < metrics * 4 {
        return None;
    }
    let (advance, lsb) = if id_usize < metrics {
        (be16(hmtx, id_usize * 4), be_i16(hmtx, id_usize * 4 + 2))
    } else {
        let at = metrics * 4 + (id_usize - metrics) * 2;
        if at + 2 > hmtx.len() {
            return None;
        }
        (be16(hmtx, (metrics - 1) * 4), be_i16(hmtx, at))
    };
    Some((&glyf[begin..end], advance, lsb))
}

fn simple_glyph_limits(outline: &[u8]) -> Option<GlyphLimits> {
    let contours = be_i16(outline, 0);
    if contours <= 0 {
        return None;
    }
    let contour_count = contours as usize;
    if outline.len() < 12 + contour_count * 2 {
        return None;
    }
    let last_end = 10 + (contour_count - 1) * 2;
    let points = be16(outline, last_end).checked_add(1)?;
    let instructions = be16(outline, 10 + contour_count * 2);
    Some(GlyphLimits { points, contours: contour_count as u16, instructions })
}

fn scale_coord(v: i32, base_upm: u16, donor_upm: u16) -> i32 {
    ((i64::from(v) * i64::from(base_upm)) / i64::from(donor_upm)) as i32
}

fn scale_i16(v: i16, base_upm: u16, donor_upm: u16) -> i16 {
    scale_coord(i32::from(v), base_upm, donor_upm).clamp(i32::from(i16::MIN), i32::from(i16::MAX))
        as i16
}

fn scale_u16(v: u16, base_upm: u16, donor_upm: u16) -> u16 {
    ((u64::from(v) * u64::from(base_upm)) / u64::from(donor_upm)).min(u64::from(u16::MAX)) as u16
}

/// Rescales a simple TrueType glyph outline from `donor_upm` to `base_upm`.
fn scale_simple_glyph(outline: &[u8], base_upm: u16, donor_upm: u16) -> Option<Vec<u8>> {
    if base_upm == donor_upm {
        return Some(outline.to_vec());
    }
    let limits = simple_glyph_limits(outline)?;
    let contours = usize::from(limits.contours);
    let points = usize::from(limits.points);
    let instr_len = usize::from(limits.instructions);
    let mut pos = 12 + contours * 2 + instr_len;
    if pos > outline.len() {
        return None;
    }

    let mut flags = Vec::with_capacity(points);
    while flags.len() < points {
        let flag = *outline.get(pos)?;
        pos += 1;
        flags.push(flag);
        if flag & 0x08 != 0 {
            let repeat = usize::from(*outline.get(pos)?);
            pos += 1;
            if flags.len() + repeat > points {
                return None;
            }
            flags.resize(flags.len() + repeat, flag);
        }
    }

    let mut xs = Vec::with_capacity(points);
    let mut x = 0i32;
    for &flag in &flags {
        let dx = if flag & 0x02 != 0 {
            let mag = i32::from(*outline.get(pos)?);
            pos += 1;
            if flag & 0x10 != 0 { mag } else { -mag }
        } else if flag & 0x10 != 0 {
            0
        } else {
            if pos + 2 > outline.len() {
                return None;
            }
            let delta = i32::from(be_i16(outline, pos));
            pos += 2;
            delta
        };
        x += dx;
        xs.push(scale_coord(x, base_upm, donor_upm));
    }

    let mut ys = Vec::with_capacity(points);
    let mut y = 0i32;
    for &flag in &flags {
        let dy = if flag & 0x04 != 0 {
            let mag = i32::from(*outline.get(pos)?);
            pos += 1;
            if flag & 0x20 != 0 { mag } else { -mag }
        } else if flag & 0x20 != 0 {
            0
        } else {
            if pos + 2 > outline.len() {
                return None;
            }
            let delta = i32::from(be_i16(outline, pos));
            pos += 2;
            delta
        };
        y += dy;
        ys.push(scale_coord(y, base_upm, donor_upm));
    }

    let mut out = Vec::with_capacity(outline.len() + points * 2);
    put_i16(&mut out, limits.contours as i16);
    put_i16(&mut out, scale_i16(be_i16(outline, 2), base_upm, donor_upm));
    put_i16(&mut out, scale_i16(be_i16(outline, 4), base_upm, donor_upm));
    put_i16(&mut out, scale_i16(be_i16(outline, 6), base_upm, donor_upm));
    put_i16(&mut out, scale_i16(be_i16(outline, 8), base_upm, donor_upm));
    out.extend_from_slice(&outline[10..10 + contours * 2]);
    // Drop donor hinting instructions when rescaling into a different font's tables.
    put16(&mut out, 0);

    let mut out_flags = Vec::with_capacity(points);
    let mut out_x = Vec::with_capacity(points * 2);
    let mut out_y = Vec::with_capacity(points * 2);
    let mut prev_x = 0i32;
    let mut prev_y = 0i32;
    for i in 0..points {
        let mut f = flags[i] & 0x01;
        let dx = xs[i] - prev_x;
        prev_x = xs[i];
        if dx == 0 {
            f |= 0x10;
        } else if (-255..=255).contains(&dx) {
            f |= 0x02 | if dx > 0 { 0x10 } else { 0 };
            out_x.push(dx.unsigned_abs() as u8);
        } else {
            out_x.extend_from_slice(&(dx as i16).to_be_bytes());
        }
        let dy = ys[i] - prev_y;
        prev_y = ys[i];
        if dy == 0 {
            f |= 0x20;
        } else if (-255..=255).contains(&dy) {
            f |= 0x04 | if dy > 0 { 0x20 } else { 0 };
            out_y.push(dy.unsigned_abs() as u8);
        } else {
            out_y.extend_from_slice(&(dy as i16).to_be_bytes());
        }
        out_flags.push(f);
    }
    out.extend_from_slice(&out_flags);
    out.extend_from_slice(&out_x);
    out.extend_from_slice(&out_y);
    Some(out)
}

fn widen_metrics(
    metrics: &[u8],
    header: &[u8],
    old_glyphs: usize,
    fallback_advance: u16,
    new_values: &[(u16, i16)],
) -> Option<Vec<u8>> {
    let long_count = usize::from(be16(header, 34));
    if long_count == 0 || metrics.len() < long_count * 4 {
        return None;
    }
    let mut out = Vec::with_capacity((old_glyphs + new_values.len()) * 4);
    for i in 0..old_glyphs {
        if i < long_count {
            if (i + 1) * 4 > metrics.len() {
                return None;
            }
            put16(&mut out, be16(metrics, i * 4));
            put16(&mut out, be16(metrics, i * 4 + 2));
        } else {
            let at = long_count * 4 + (i - long_count) * 2;
            if at + 2 > metrics.len() {
                return None;
            }
            put16(&mut out, be16(metrics, (long_count - 1) * 4));
            put16(&mut out, be16(metrics, at));
        }
    }
    for &(advance, side_bearing) in new_values {
        put16(&mut out, if advance != 0 { advance } else { fallback_advance });
        put_i16(&mut out, side_bearing);
    }
    Some(out)
}

/// Copies the simple glyphs for `codepoints` from `donor_data` into `base_data`.
///
/// Returns `None` if either font is invalid or no requested glyphs could be added.
pub(crate) fn merge_glyphs(
    base_data: &[u8],
    donor_data: &[u8],
    codepoints: &[u32],
) -> Option<Vec<u8>> {
    let base = Font::parse(base_data)?;
    let donor = Font::parse(donor_data)?;
    for tag in [b"head", b"maxp", b"loca", b"glyf", b"hhea", b"hmtx", b"cmap"] {
        base.table(tag)?;
        donor.table(tag)?;
    }
    let head = base.table(b"head")?;
    let maxp = base.table(b"maxp")?;
    let hhea = base.table(b"hhea")?;
    let donor_head = donor.table(b"head")?;
    if head.len() < 54 || donor_head.len() < 54 || maxp.len() < 32 || hhea.len() < 36 {
        return None;
    }
    let base_upm = be16(head, 18);
    let donor_upm = be16(donor_head, 18);
    if base_upm == 0 || donor_upm == 0 {
        return None;
    }

    let mut base_map = read_cmap(base.table(b"cmap")?)?;
    let donor_map = read_cmap(donor.table(b"cmap")?)?;

    struct Added {
        codepoint: u32,
        glyph: GlyphData,
        limits: GlyphLimits,
    }
    let mut added = Vec::new();
    for &codepoint in codepoints {
        if codepoint >= 0xffff || base_map.contains_key(&codepoint) {
            continue;
        }
        let Some(&donor_gid) = donor_map.get(&codepoint) else {
            continue;
        };
        let Some((raw_outline, raw_advance, raw_lsb)) = read_glyph(&donor, donor_gid) else {
            continue;
        };
        let Some(outline) = scale_simple_glyph(raw_outline, base_upm, donor_upm) else {
            continue;
        };
        let Some(limits) = simple_glyph_limits(&outline) else {
            continue;
        };
        let advance = scale_u16(raw_advance, base_upm, donor_upm);
        let lsb = scale_i16(raw_lsb, base_upm, donor_upm);
        added.push(Added { codepoint, glyph: GlyphData { outline, advance, lsb }, limits });
    }
    if added.is_empty() {
        return None;
    }

    let old_glyphs = usize::from(be16(maxp, 4));
    let new_glyphs = old_glyphs + added.len();
    if new_glyphs > 0xffff {
        return None;
    }
    let long_loca = be16(head, 50) != 0;
    let old_loca = base.table(b"loca")?;
    if old_loca.len() < (old_glyphs + 1) * if long_loca { 4 } else { 2 } {
        return None;
    }
    let old_glyf = base.table(b"glyf")?;

    let mut glyf = old_glyf.to_vec();
    let mut offsets = Vec::with_capacity(new_glyphs + 1);
    for i in 0..=old_glyphs {
        let off =
            if long_loca { be32(old_loca, i * 4) } else { u32::from(be16(old_loca, i * 2)) * 2 };
        offsets.push(off);
    }
    let even_len = (glyf.len() + 1) & !1;
    glyf.resize(even_len, 0);
    offsets[old_glyphs] = glyf.len() as u32;
    for item in &added {
        glyf.extend_from_slice(&item.glyph.outline);
        let even = (glyf.len() + 1) & !1;
        glyf.resize(even, 0);
        offsets.push(glyf.len() as u32);
    }
    let mut loca = Vec::with_capacity(offsets.len() * 4);
    for off in offsets {
        put32(&mut loca, off);
    }

    let horizontal: Vec<(u16, i16)> =
        added.iter().map(|item| (item.glyph.advance, item.glyph.lsb)).collect();
    let hmtx = widen_metrics(base.table(b"hmtx")?, hhea, old_glyphs, base_upm, &horizontal)?;

    let mut changed: BTreeMap<[u8; 4], Vec<u8>> = BTreeMap::new();
    if let Some(vhea) = base.table(b"vhea") {
        let vmtx_raw = base.table(b"vmtx")?;
        if vhea.len() < 36 {
            return None;
        }
        let vertical = vec![(base_upm, 0i16); added.len()];
        let vmtx = widen_metrics(vmtx_raw, vhea, old_glyphs, base_upm, &vertical)?;
        let mut new_vhea = vhea.to_vec();
        set16(&mut new_vhea, 34, new_glyphs as u16);
        changed.insert(*b"vhea", new_vhea);
        changed.insert(*b"vmtx", vmtx);
    }

    for (idx, item) in added.iter().enumerate() {
        base_map.insert(item.codepoint, (old_glyphs + idx) as u16);
    }
    let cmap = write_cmap(&base_map)?;

    changed.insert(*b"glyf", glyf);
    changed.insert(*b"loca", loca);
    changed.insert(*b"hmtx", hmtx);
    changed.insert(*b"cmap", cmap);

    let mut new_head = head.to_vec();
    set32(&mut new_head, 8, 0);
    set16(&mut new_head, 50, 1); // long loca format
    changed.insert(*b"head", new_head);

    let mut new_maxp = maxp.to_vec();
    set16(&mut new_maxp, 4, new_glyphs as u16);
    let mut max_points = be16(maxp, 6);
    let mut max_contours = be16(maxp, 8);
    let mut max_instructions = be16(maxp, 26);
    for item in &added {
        max_points = max_points.max(item.limits.points);
        max_contours = max_contours.max(item.limits.contours);
        max_instructions = max_instructions.max(item.limits.instructions);
    }
    set16(&mut new_maxp, 6, max_points);
    set16(&mut new_maxp, 8, max_contours);
    set16(&mut new_maxp, 26, max_instructions);
    changed.insert(*b"maxp", new_maxp);

    let mut new_hhea = hhea.to_vec();
    set16(&mut new_hhea, 34, new_glyphs as u16);
    let mut advance_max = be16(hhea, 10);
    for item in &added {
        advance_max = advance_max.max(item.glyph.advance);
    }
    set16(&mut new_hhea, 10, advance_max);
    changed.insert(*b"hhea", new_hhea);

    if let Some(post) = base.table(b"post")
        && post.len() >= 32
    {
        let mut new_post = post[..32].to_vec();
        set32(&mut new_post, 0, 0x0003_0000);
        changed.insert(*b"post", new_post);
    }

    let mut all: BTreeMap<[u8; 4], &[u8]> = base.tables;
    for (tag, data) in &changed {
        all.insert(*tag, data.as_slice());
    }
    let count = all.len();
    let mut search_range = 16u16;
    let mut entry_selector = 0u16;
    while usize::from(search_range) * 2 <= count * 16 {
        search_range *= 2;
        entry_selector += 1;
    }
    let mut out = Vec::new();
    put32(&mut out, 0x0001_0000);
    put16(&mut out, count as u16);
    put16(&mut out, search_range);
    put16(&mut out, entry_selector);
    put16(&mut out, (count * 16) as u16 - search_range);
    let mut data_offset = 12 + count * 16;
    for (tag, data) in &all {
        out.extend_from_slice(tag);
        put32(&mut out, checksum(data));
        put32(&mut out, data_offset as u32);
        put32(&mut out, data.len() as u32);
        data_offset += data.len().next_multiple_of(4);
    }
    let mut head_offset = 0usize;
    for (tag, data) in &all {
        if tag == b"head" {
            head_offset = out.len();
        }
        out.extend_from_slice(data);
        let padded = out.len().next_multiple_of(4);
        out.resize(padded, 0);
    }
    set32(&mut out, head_offset + 8, 0);
    let adjustment = 0xb1b0_afbau32.wrapping_sub(checksum(&out));
    set32(&mut out, head_offset + 8, adjustment);
    Some(out)
}
