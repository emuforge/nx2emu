//! Task and mesh programs. The console's write to a stage buffer that the next stage reads. Here that is the task payload and
//! workgroup memory, and what follows the program hands it to Vulkan (`VK_EXT_mesh_shader`). after the reference.

use super::{Id, OUTPUT, Writer, op, put};
use crate::ir::Space;
use crate::{Environment, Error, Stage};

const POSITION: std::ops::RangeInclusive<u8> = 28..=31;
const POINT_SIZE: u8 = 27;
const GENERIC: std::ops::Range<u8> = 32..160;
const PER_PRIMITIVE: u32 = 5271;

/// How the stage buffer is laid out, from the mesh registers and from the headers.
///
/// A task program writes the number of mesh workgroups at byte 4 of its output region, and what else they need behind it. They
/// read that region, but for the first word, which is the workgroup's number. A mesh program writes vertices in groups of 32,
/// where each attribute that the header enables has a line of 32 words, then primitives in the same way. Its map has the
/// number of primitives at byte 3 and from byte 4 a byte for each of their vertices.
#[derive(Clone, Debug, Default)]
pub struct Layout {
    pub threads: u32,
    pub payload_words: u32,
    /// Vertices of a primitive.
    corners: u32,
    vertices: u32,
    primitives: u32,
    /// The attributes that have a line, by their place in bytes divided by 4.
    vertex_lines: Vec<u8>,
    primitive_lines: Vec<u8>,
}

/// A header's output map: PrimitiveId, layer, viewport, point size and position, and then the generic attributes.
fn lines(header: &[u32; 32]) -> Result<Vec<u8>, Error> {
    let bytes: Vec<u8> = header.iter().flat_map(|word| word.to_le_bytes()).collect();
    if u16::from_le_bytes([bytes[72], bytes[73]]) & 0xf7ff != 0 {
        return Err(Error::Other("a mesh program has outputs behind the generic ones".into()));
    }
    let mut lines: Vec<u8> =
        (0..8).filter(|bit| bytes[53] >> bit & 1 == 1).map(|bit| 24 + bit).collect();
    let generic = |place: u8| {
        let at = place - GENERIC.start;
        bytes[54 + usize::from(at / 8)] >> (at % 8) & 1 == 1
    };
    lines.extend(GENERIC.filter(|&place| generic(place)));
    Ok(lines)
}

impl Layout {
    pub fn of(stage: Stage, environment: &mut dyn Environment) -> Result<Self, Error> {
        if !matches!(stage, Stage::Task | Stage::Mesh) {
            return Ok(Self::default());
        }
        let [a, b, task] = environment.mesh();
        let threads = if stage == Stage::Task { task & 0x3f } else { b >> 20 & 0x3f };
        let mut layout = Self {
            threads: threads.max(1),
            payload_words: 32 * (task >> 12 & 0x1ff).max(task >> 22 & 0x1ff).max(1),
            ..Self::default()
        };
        if layout.threads > 128 {
            return Err(Error::Other("a mesh workgroup of more than 128 threads".into()));
        }
        if stage == Stage::Mesh {
            layout.corners = match a & 15 {
                0 => 1,
                1 => 2,
                4 => 3,
                other => return Err(Error::Other(format!("the mesh topology {other}"))),
            };
            (layout.vertices, layout.primitives) = (a >> 4 & 0x1ff, a >> 13 & 0x3ff);
            if !(1..=256).contains(&layout.vertices) || !(1..=256).contains(&layout.primitives) {
                let text = "a mesh workgroup of no or more than 256 vertices or primitives";
                return Err(Error::Other(text.into()));
            }
            layout.vertex_lines = lines(environment.header())?;
            let position = layout.vertex_lines.iter().filter(|line| POSITION.contains(line));
            if !matches!(position.count(), 0 | 4) {
                return Err(Error::Other("a mesh program has a part of a position".into()));
            }
            if let Some(header) = environment.primitive_header() {
                layout.primitive_lines = lines(&header)?;
            }
        }
        Ok(layout)
    }

    /// Execution modes: how many vertices and primitives at most, and what kind.
    pub fn modes(&self) -> [Vec<u32>; 3] {
        let kind = match self.corners {
            1 => 27,
            2 => 5269,
            _ => 5298,
        };
        [vec![26, self.vertices], vec![5270, self.primitives], vec![kind]]
    }

    /// Where the primitives' lines start, in words.
    fn first_primitive(&self) -> u32 {
        self.vertices.div_ceil(32) * 32 * self.vertex_lines.len() as u32
    }

    /// How large a region is, in words. The map has a word for each byte.
    pub fn words_in(&self, space: Space) -> u32 {
        let primitives = self.primitives.div_ceil(32) * 32 * self.primitive_lines.len() as u32;
        match space {
            Space::Payload => self.payload_words,
            Space::Lines => (self.first_primitive() + primitives).max(1),
            _ => 4 + self.corners * self.primitives,
        }
    }

    /// Generic output component masks `(outputs, primitive_outputs)` matching `epilogue()`.
    pub(super) fn generic_outputs(&self) -> (u128, u128) {
        let mut outputs = 0_u128;
        let mut primitive_outputs = 0_u128;
        for &line in &self.vertex_lines {
            if GENERIC.contains(&line) {
                let for_prim = self.primitive_lines.iter().any(|&other| {
                    GENERIC.contains(&other)
                        && (other - GENERIC.start) / 4 == (line - GENERIC.start) / 4
                });
                if !for_prim {
                    outputs |= 1 << (line - GENERIC.start);
                }
            }
        }
        for &line in &self.primitive_lines {
            if GENERIC.contains(&line) {
                let bit = 1 << (line - GENERIC.start);
                outputs |= bit;
                primitive_outputs |= bit;
            }
        }
        (outputs, primitive_outputs)
    }
}

/// The output that a line goes to, and its type. The position's lines go to one output together.
type Target = Option<(Id, Id)>;

impl Writer<'_> {
    /// `EmitMeshPrologue`: zeroes the task mesh-group count (payload word 1) or mesh primitive
    /// count (map word 3) before a barrier so culled workgroups never read undefined memory.
    pub(super) fn prologue(&mut self) {
        let zero = self.number(0);
        let (space, word_idx) = if self.stage == Stage::Task {
            (Space::Payload, self.number(1))
        } else {
            (Space::Map, self.number(3))
        };
        let variable = self.region(space);
        let int = self.int();
        let kind = self.pointer(super::class(space).expect("it is not global"), int);
        let at = self.emit(op::AccessChain, kind, &[variable, word_idx]);
        self.plain(op::Store, &[at, zero]);
        if self.layout.threads > 1 {
            self.wait();
        }
    }

    /// What each lane does behind the program, so that a lane that ended early takes part.
    pub(super) fn epilogue(&mut self) {
        if self.layout.threads > 1 {
            self.wait();
        }
        if self.stage == Stage::Task {
            let int = self.int();
            let (one, most) = (self.number(1), self.number(0xffff));
            let count = self.region_word(Space::Payload, one);
            let count = self.library(int, 38, &[count, most]);
            let payload = self.region(Space::Payload);
            self.plain(op::EmitMeshTasks, &[count, one, one, payload]);
            return;
        }
        let layout = self.layout.clone();
        let int = self.int();
        let (three, vertices, most) =
            (self.number(3), self.number(layout.vertices), self.number(layout.primitives));
        let count = self.region_word(Space::Map, three);
        let count = self.library(int, 38, &[count, most]);
        self.plain(op::SetMeshOutputs, &[vertices, count]);

        let is_generic = |line: &u8| GENERIC.contains(line);
        let for_primitives = |line: &u8| {
            is_generic(line)
                && layout.primitive_lines.iter().any(|other| {
                    is_generic(other) && (other - GENERIC.start) / 4 == (line - GENERIC.start) / 4
                })
        };
        // A location is either a vertex's or a primitive's.
        let mut targets = Vec::new();
        for line in &layout.vertex_lines {
            targets.push(if for_primitives(line) { None } else { self.target(*line, false) });
        }
        let is_point = layout.corners == 1;
        let point_size = (is_point && !layout.vertex_lines.contains(&POINT_SIZE))
            .then(|| self.target(POINT_SIZE, false))
            .flatten();
        let size = self.kinds.point_size.unwrap_or(1.0_f32.to_bits());
        let rescaled_size = point_size.map(|(_, float)| {
            let bits = self.number(size);
            let bits = self.rescaled_point_size(bits);
            self.emit(op::Bitcast, float, &[bits])
        });
        self.each(layout.vertices, vertices, |writer, vertex| {
            if let (Some((variable, float)), Some(size_val)) = (point_size, rescaled_size) {
                let pointer = writer.pointer(OUTPUT, float);
                let at = writer.emit(op::AccessChain, pointer, &[variable, vertex]);
                writer.plain(op::Store, &[at, size_val]);
            }
            writer.lines(vertex, 0, &targets);
        });

        let mut targets = Vec::new();
        for line in &layout.primitive_lines {
            targets.push(self.target(*line, true));
        }
        let several = match layout.corners {
            1 => int,
            corners => self.global(op::TypeVector, &[int, corners]),
        };
        let indices = self.array_out(several, false, (11, 5293 + layout.corners));
        let truth = self.truth();
        // In a block, as glslang has it: spirv-val does not take an array of truths.
        let block = self.id();
        put(&mut self.globals, op::TypeStruct, &[block, truth]);
        put(&mut self.decorations, op::Decorate, &[block, 2]);
        put(&mut self.decorations, op::MemberDecorate, &[block, 0, 11, 5299]);
        put(&mut self.decorations, op::MemberDecorate, &[block, 0, PER_PRIMITIVE]);
        let count = self.number(layout.primitives);
        let blocks = self.global(op::TypeArray, &[block, count]);
        let culled = self.interface(OUTPUT, blocks, &[]);
        self.others.push(culled);
        self.each(layout.primitives, count, |writer, primitive| {
            let (corners, zero) = (writer.number(layout.corners), writer.number(0));
            let first = writer.on_ints(op::IMul, &[primitive, corners]);
            // One that names a vertex that is not there is not drawn.
            let mut outside = writer.global(op::ConstantFalse, &[truth]);
            let mut corners = Vec::new();
            for corner in 0..layout.corners {
                let more = writer.number(4 + corner);
                let place = writer.on_ints(op::IAdd, &[first, more]);
                let index = writer.region_word(Space::Map, place);
                let is_there = writer.on_truths(op::ULessThan, &[index, vertices]);
                let is_not = writer.on_truths(op::LogicalNot, &[is_there]);
                outside = writer.on_truths(op::LogicalOr, &[outside, is_not]);
                corners.push(writer.on_ints(op::Select, &[is_there, index, zero]));
            }
            let all = match corners[..] {
                [one] => one,
                _ => writer.emit(op::CompositeConstruct, several, &corners),
            };
            let places = [vec![indices, primitive], vec![culled, primitive, zero]];
            for (place, (kind, value)) in places.iter().zip([(several, all), (truth, outside)]) {
                let pointer = writer.pointer(OUTPUT, kind);
                let at = writer.emit(op::AccessChain, pointer, place);
                writer.plain(op::Store, &[at, value]);
            }
            writer.lines(primitive, layout.first_primitive(), &targets);
        });
    }

    /// Divides up to `most` elements among the lanes, and runs `what` for those below `count`.
    fn each(&mut self, most: u32, count: Id, mut what: impl FnMut(&mut Self, Id)) {
        let threads = self.layout.threads;
        let lane = self.input(29, None);
        for first in (0..most).step_by(threads as usize) {
            let first = self.number(first);
            let element = self.on_ints(op::IAdd, &[lane, first]);
            let is_there = self.on_truths(op::ULessThan, &[element, count]);
            let (then, merge) = (self.id(), self.id());
            self.plain(op::SelectionMerge, &[merge, 0]);
            self.plain(op::BranchConditional, &[is_there, then, merge]);
            self.start(then);
            what(self, element);
            self.branch(merge);
            self.start(merge);
        }
    }

    fn region_word(&mut self, space: Space, word: Id) -> Id {
        let variable = self.region(space);
        let int = self.int();
        let kind = self.pointer(super::class(space).expect("it is not global"), int);
        let at = self.emit(op::AccessChain, kind, &[variable, word]);
        self.emit(op::Load, int, &[at])
    }

    /// Copies the lines of a vertex or primitive, whose group starts at `base`.
    fn lines(&mut self, element: Id, base: u32, targets: &[Target]) {
        if targets.iter().all(Option::is_none) {
            return;
        }
        let (five, low, size) =
            (self.number(5), self.number(31), self.number(32 * targets.len() as u32));
        let group = self.on_ints(op::ShiftRightLogical, &[element, five]);
        let group = self.on_ints(op::IMul, &[group, size]);
        let slot = self.on_ints(op::BitwiseAnd, &[element, low]);
        let first = self.on_ints(op::IAdd, &[group, slot]);
        let mut values = Vec::new();
        for (line, target) in targets.iter().enumerate() {
            let &Some((_, kind)) = target else { continue };
            let more = self.number(base + 32 * line as u32);
            let word = self.on_ints(op::IAdd, &[first, more]);
            let mut value = self.region_word(Space::Lines, word);
            if kind != self.int() {
                value = self.emit(op::Bitcast, kind, &[value]);
            }
            values.push(value);
        }
        // llvmpipe loses a position that is written by its components.
        let targets: Vec<(Id, Id)> = targets.iter().flatten().copied().collect();
        let mut done = 0;
        while let Some(&(variable, kind)) = targets.get(done) {
            let count = targets[done..].iter().take_while(|target| target.0 == variable).count();
            let (mut kind, mut value) = (kind, values[done]);
            if Some(variable) == self.position_out {
                kind = self.global(op::TypeVector, &[kind, 4]);
                let mut pos = values[done..done + count].to_vec();
                if self.kinds.converts_depth && !self.host.native_ndc && pos.len() == 4 {
                    let float = self.float();
                    let half = self.float_constant(0.5);
                    let sum = self.emit(op::FAdd, float, &[pos[2], pos[3]]);
                    pos[2] = self.emit(op::FMul, float, &[sum, half]);
                }
                value = self.emit(op::CompositeConstruct, kind, &pos);
            }
            let pointer = self.pointer(OUTPUT, kind);
            let at = self.emit(op::AccessChain, pointer, &[variable, element]);
            self.plain(op::Store, &[at, value]);
            done += count;
        }
    }

    /// An output with an element for each vertex or primitive.
    fn array_out(&mut self, of: Id, for_primitives: bool, decoration: (u32, u32)) -> Id {
        let is_index = matches!(decoration, (11, 5294..=5296));
        let layout = &self.layout;
        let count = if for_primitives || is_index { layout.primitives } else { layout.vertices };
        let count = self.number(count);
        let array = self.global(op::TypeArray, &[of, count]);
        let variable = self.interface(OUTPUT, array, &[decoration]);
        if for_primitives {
            put(&mut self.decorations, op::Decorate, &[variable, PER_PRIMITIVE]);
        }
        self.others.push(variable);
        variable
    }

    fn target(&mut self, line: u8, for_primitives: bool) -> Target {
        let (int, float) = (self.int(), self.float());
        if GENERIC.contains(&line) {
            let component = u32::from(line - GENERIC.start);
            self.used[1] |= 1 << component;
            if for_primitives {
                self.for_primitives |= 1 << component;
            }
            let variable = self.array_out(float, for_primitives, (30, component / 4));
            put(&mut self.decorations, op::Decorate, &[variable, 31, component % 4]);
            return Some((variable, float));
        }
        match (line, for_primitives) {
            // PrimitiveId, layer and viewport.
            (24, true) => Some((self.array_out(int, true, (11, 7)), int)),
            (25, true) => Some((self.array_out(int, true, (11, 9)), int)),
            (26, true) => Some((self.array_out(int, true, (11, 10)), int)),
            (POINT_SIZE, false) => Some((self.array_out(float, false, (11, 1)), float)),
            (28..=31, false) => {
                let variable = self.position_out.unwrap_or_else(|| {
                    let four = self.global(op::TypeVector, &[float, 4]);
                    let variable = self.array_out(four, false, (11, 0));
                    self.position_out = Some(variable);
                    variable
                });
                Some((variable, float))
            }
            _ => None,
        }
    }
}
