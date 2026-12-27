//! The copies and fills of the copy engine, whose registers are those of `clc7b5.h` in open-gpu-doc.
//!
//! They work on bytes: what only images have of them goes to memory first, and images over the destination are loaded again
//! when they are used next. The card does all three when it has the bytes, so nobody waits.
//!
//! With a remap, a length, a width and an origin count pixels, as the upstream reference reads them, and each side has its own size of a
//! pixel.

use nx2_gpu::EngineState;
use nx2_types::GpuVa;

use crate::Inner;
use crate::gpu::Error;
use crate::moves::{self, Part, Rows};
use crate::regs::Regs;
use crate::tiles::Tiles;

/// What the remap does with a pixel.
struct Remap {
    /// Bytes of a component.
    one: usize,
    /// Components of a pixel in the source.
    from: usize,
    /// Where each component of a pixel in the destination comes from.
    to: Vec<From>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum From {
    Source(usize),
    Constant(u32),
    /// It stays as it is.
    Nothing,
}

/// One side of a copy.
struct Side {
    at: GpuVa,
    rows: Rows,
    /// The bytes of a row and the rows that are left from the origin on.
    left: [u32; 2],
}

impl Remap {
    fn read(regs: Regs<'_>) -> Result<Self, String> {
        let how = regs.get(0x708);
        let from = (how >> 20 & 3) as usize + 1;
        let to = (0..=how >> 24 & 3).map(|at| match how >> (4 * at) & 7 {
            source @ 0..=3 if (source as usize) < from => Ok(From::Source(source as usize)),
            4 => Ok(From::Constant(regs.get(0x700))),
            5 => Ok(From::Constant(regs.get(0x704))),
            6 => Ok(From::Nothing),
            _ => Err(format!("with the components {how:#x}")),
        });
        let to = to.collect::<Result<_, _>>()?;
        Ok(Self { one: (how >> 16 & 3) as usize + 1, from, to })
    }

    /// Whether pixels stay as they are.
    fn is_plain(&self) -> bool {
        self.from == self.to.len()
            && self.to.iter().enumerate().all(|(at, from)| *from == From::Source(at))
    }

    /// Bytes of a pixel on both sides.
    fn bytes(&self) -> [u32; 2] {
        [self.from, self.to.len()].map(|parts| (parts * self.one) as u32)
    }

    /// The word that a fill repeats, when it is one.
    fn word(&self) -> Option<u32> {
        let mut pixel = Vec::new();
        for from in &self.to {
            let From::Constant(value) = from else { return None };
            pixel.extend_from_slice(&value.to_le_bytes()[..self.one]);
        }
        let word = [0, 1, 2, 3].map(|at| pixel[at % pixel.len()]);
        let is_all = pixel.iter().enumerate().all(|(at, byte)| *byte == word[at % 4]);
        (is_all && (pixel.len().is_multiple_of(4) || 4 % pixel.len() == 0))
            .then(|| u32::from_le_bytes(word))
    }

    /// A row of pixels.
    fn row(&self, source: &[u8], target: &mut [u8]) {
        let one = self.one;
        for (index, pixel) in target.chunks_exact_mut(self.to.len() * one).enumerate() {
            for (from, out) in self.to.iter().zip(pixel.chunks_exact_mut(one)) {
                match from {
                    From::Source(at) => {
                        out.copy_from_slice(&source[(index * self.from + at) * one..][..one]);
                    }
                    From::Constant(value) => out.copy_from_slice(&value.to_le_bytes()[..one]),
                    From::Nothing => {}
                }
            }
        }
    }
}

impl Side {
    /// `size` has the bytes of a row and the rows that are copied, `one` is a pixel's bytes. `blocks` is where the registers of
    /// an image in blocks begin, and `origin` where its origin is.
    fn read(
        regs: Regs<'_>,
        at: usize,
        (is_linear, pitch): (bool, usize),
        (blocks, origin): (usize, usize),
        size: [u32; 2],
        one: u32,
    ) -> Result<Self, String> {
        let at = regs.address(at);
        if is_linear {
            // Of a single row the pitch does not count.
            let pitch = if size[1] == 1 { size[0] } else { regs.get(pitch) };
            if pitch < size[0] || pitch > i32::MAX as u32 {
                return Err(format!("with rows of {:#x} bytes {pitch:#x} apart", size[0]));
            }
            return Ok(Self { at, rows: Rows::plain(pitch, size[1]), left: size });
        }
        let [block, width, height, depth, layer] =
            [0, 4, 8, 12, 16].map(|at| regs.get(blocks + at));
        let [x, y] = [regs.get(origin), regs.get(origin + 4)];
        let (row, x) = (width.checked_mul(one), x.checked_mul(one));
        let sizes =
            || format!("in an image of {width} x {height} x {depth} with blocks {block:#x}");
        let (Some(row), Some(x)) = (row.filter(|row| *row <= 1 << 24), x) else {
            return Err(sizes());
        };
        // The upstream reference reads no other blocks either.
        if block & 15 != 0 || block >> 4 & 15 > 5 || block >> 8 & 15 > 5 || height > 1 << 16 {
            return Err(sizes());
        }
        if layer >= depth.max(1) {
            return Err(sizes());
        }
        let tiles = Tiles { height: block >> 4 & 15, depth: block >> 8 & 15, ..Tiles::default() };
        let left = [row.saturating_sub(x), height.saturating_sub(y)];
        Ok(Self { at, rows: Rows { tiles, size: [row, height, layer], x, y }, left })
    }
}

impl Inner {
    /// Does the copy that the registers of the copy engine name. `false`, with a line in the log, when it is one that is not
    /// supported.
    pub fn copy(&mut self, state: &dyn EngineState) -> Result<bool, Error> {
        let regs = Regs(state.registers());
        match self.try_copy(state, regs)? {
            Ok(()) => Ok(true),
            Err(why) => {
                // The front end does those from rows to rows.
                if regs.get(0x300) >> 7 & 0b1011 != 0b0011 {
                    self.say(format!("graphics card: a copy {why} is not supported yet"));
                }
                Ok(false)
            }
        }
    }

    fn try_copy(
        &mut self,
        state: &dyn EngineState,
        regs: Regs<'_>,
    ) -> Result<Result<(), String>, Error> {
        let launch = regs.get(0x300);
        if launch >> 12 & 3 != 0 {
            return Ok(Err("of physical addresses".into()));
        }
        let (one, remap) = if launch >> 10 & 1 != 0 {
            match Remap::read(regs) {
                Ok(remap) => (remap.bytes(), Some(remap).filter(|remap| !remap.is_plain())),
                Err(why) => return Ok(Err(why)),
            }
        } else {
            ([1; 2], None)
        };
        let length = regs.get(0x418);
        let rows = if launch >> 9 & 1 != 0 { regs.get(0x41c) } else { 1 };
        if length == 0 || rows == 0 {
            return Ok(Ok(()));
        }
        let [Some(from), Some(to)] = one.map(|one| length.checked_mul(one)) else {
            return Ok(Err(format!("of rows with {length:#x} pixels")));
        };
        let is_linear = [7, 8].map(|bit| launch >> bit & 1 != 0);
        let source =
            Side::read(regs, 0x400, (is_linear[0], 0x410), (0x728, 0x744), [from, rows], one[0]);
        let target =
            Side::read(regs, 0x408, (is_linear[1], 0x414), (0x70c, 0x74c), [to, rows], one[1]);
        let word = remap.as_ref().and_then(Remap::word);
        let is_read = remap
            .as_ref()
            .is_none_or(|remap| remap.to.iter().any(|from| matches!(from, From::Source(_))));
        let target = match target {
            Ok(target) => target,
            Err(why) => return Ok(Err(why)),
        };
        let mut pixels = length.min(target.left[0] / one[1]);
        let mut rows = rows.min(target.left[1]);
        // What a fill does not read can be anything.
        let source = match source {
            Ok(source) if is_read => Some(source),
            Err(why) if is_read => return Ok(Err(why)),
            _ => None,
        };
        if let Some(source) = &source {
            pixels = pixels.min(source.left[0] / one[0]);
            rows = rows.min(source.left[1]);
        }
        if pixels == 0 || rows == 0 {
            // As in the upstream reference, there is nothing outside of an image.
            return Ok(Ok(()));
        }
        if let Some(source) = &source
            && is_linear == [true; 2]
        {
            // The upstream reference moves the bytes of a GOB then. No copy like that was seen so far.
            let is_plain = |at| matches!(state.page_kind(at), 0 | 0xfd);
            if is_plain(source.at) != is_plain(target.at) {
                self.say("graphics card: a guess: a copy of rows between pages with and without blocks keeps their order".into());
            }
        }
        let size = one.map(|one| [pixels * one, rows]);
        // Only the bytes around the rectangle, as an image can say that it is larger than its memory.
        let mut open = |side: &Side, size: [u32; 2]| {
            let (_, span) = side.rows.around(size);
            let place =
                self.place_of(state, GpuVa(side.at.0 + span.start), span.end - span.start)?;
            Some((place, span.start.cast_signed()))
        };
        let Some((to_place, to_start)) = open(&target, size[1]) else {
            return Ok(Err("to somewhere outside of memory".into()));
        };
        let to = Part { place: &to_place, start: -to_start, rows: target.rows };
        let Some(source) = source else {
            return self.fill_bytes(&to, size[1], word, remap.as_ref()).map(Ok);
        };
        let Some((from_place, from_start)) = open(&source, size[0]) else {
            return Ok(Err("from somewhere outside of memory".into()));
        };
        let from = Part { place: &from_place, start: -from_start, rows: source.rows };
        match remap {
            None => self.copy_bytes(&from, &to, size[0])?,
            Some(remap) => {
                self.bring_back_part(&from, size[0])?;
                self.bring_back_part(&to, size[1])?;
                let row = |source: &[u8], target: &mut [u8]| remap.row(source, target);
                let wide = [size[0][0], size[1][0]];
                let (recorder, buffers) = (&mut self.recorder, &mut self.buffers);
                moves::copy_here(recorder, buffers, (Some(&from), &to), (wide, rows), Some(&row))?;
                self.spread();
            }
        }
        Ok(Ok(()))
    }

    /// Fills a rectangle with a word that repeats, or with what a remap without a source makes.
    fn fill_bytes(
        &mut self,
        to: &Part<'_>,
        size: [u32; 2],
        word: Option<u32>,
        remap: Option<&Remap>,
    ) -> Result<(), Error> {
        self.bring_back_part(to, size)?;
        let (recorder, buffers) = (&mut self.recorder, &mut self.buffers);
        if let Some(word) = word
            && to.is_on_card(buffers, size)
            && to.fits(&self.gpu, size)
        {
            moves::fill(recorder, buffers, to, size, word)?;
        } else if let Some(remap) = remap {
            let row = |_: &[u8], target: &mut [u8]| remap.row(&[], target);
            moves::copy_here(recorder, buffers, (None, to), ([0, size[0]], size[1]), Some(&row))?;
        }
        self.spread();
        Ok(())
    }
}
