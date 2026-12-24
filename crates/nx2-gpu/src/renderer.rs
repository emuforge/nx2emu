//! What the front end asks of a renderer.
//!
//! The front end calls it in the order of the command lists, on one thread. Addresses are physical: the front end has
//! done the translation, except where the state or a shader holds graphics addresses. Those the renderer looks up with
//! [`EngineState::translate`].

use std::collections::BTreeMap;
use std::ops::Range;
use std::time::Duration;

use nx2_types::{Fence, GpuVa, PAddr};

use crate::port::Layer;

/// A programmable stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs, reason = "the names say it")]
pub enum ShaderStage {
    Vertex,
    TessellationControl,
    TessellationEvaluation,
    Geometry,
    Fragment,
    Task,
    Mesh,
    Compute,
}

/// Groups of registers that changed since the renderer last took them. One bit each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Dirty(pub u64);

impl Dirty {
    /// Colour and depth targets.
    pub const TARGETS: Self = Self(1);
    /// Viewports, scissors and depth ranges.
    pub const VIEWPORTS: Self = Self(1 << 1);
    /// Blending and colour masks.
    pub const BLEND: Self = Self(1 << 2);
    /// Depth and stencil tests.
    pub const DEPTH_STENCIL: Self = Self(1 << 3);
    /// Culling, fill mode, bias, lines and points.
    pub const RASTERIZER: Self = Self(1 << 4);
    /// Vertex attributes and buffers, and the index buffer.
    pub const VERTEX_INPUT: Self = Self(1 << 5);
    /// Shader programs.
    pub const SHADERS: Self = Self(1 << 6);
    /// Constant buffer bindings.
    pub const CONSTANTS: Self = Self(1 << 7);
    /// Texture and sampler tables.
    pub const DESCRIPTORS: Self = Self(1 << 8);
    /// Samples and their places.
    pub const MULTISAMPLE: Self = Self(1 << 9);
    /// All of them.
    pub const ALL: Self = Self((1 << 10) - 1);

    /// Whether any group of `other` is in this.
    #[must_use]
    pub const fn any(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}

impl std::ops::BitOr for Dirty {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// An address space, and how often its mappings changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Mappings {
    /// The number of the address space. Channels can have different ones.
    pub space: u32,
    /// Goes up with each change.
    pub changes: u64,
}

/// An engine's registers at the time of a call.
pub trait EngineState {
    /// All registers of the class, by method number divided by 4. The meaning is in NVIDIA's class headers.
    fn registers(&self) -> &[u32];
    /// What changed since [`EngineState::take_dirty`] was called.
    fn dirty(&self) -> Dirty;
    /// The same, and nothing counts as changed any more.
    fn take_dirty(&mut self) -> Dirty;
    /// A constant buffer that is bound to a stage: its address and size.
    fn constant_buffer(&self, stage: ShaderStage, slot: u32) -> Option<(GpuVa, u32)>;
    /// Where a graphics address is in memory, and how many bytes go on from there without a break. `None` when it is not
    /// mapped, or is sparse.
    fn translate(&self, at: GpuVa) -> Option<(PAddr, u64)>;
    /// How many bytes from `at` on have no memory, so that a hole takes one step. 0 when there is some at `at`.
    fn gap(&self, at: GpuVa) -> u64 {
        if self.translate(at).is_some() { 0 } else { nx2_types::PAGE_SIZE - at.page_offset() }
    }
    /// The kind of the page that `at` is in.
    fn page_kind(&self, at: GpuVa) -> u8;
    /// The words of root table `table` (0 to 7), or `None` when a list never loaded one. Which stages and groups of constant
    /// buffers see a table is in the registers `SET_ROOT_TABLE_VISIBILITY`.
    fn root_table(&self, table: usize) -> Option<&[u32; 64]> {
        let _ = table;
        None
    }
    /// Which mappings hold now. While this is the same, what [`EngineState::translate`] gave is still true.
    fn mappings(&self) -> Mappings;
}

/// The size of an index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[expect(missing_docs, reason = "the names say it")]
pub enum IndexFormat {
    U8,
    U16,
    U32,
}

/// What a draw takes its vertices from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawKind {
    /// Vertices one after another.
    Array {
        /// The first one.
        first: u32,
        /// How many.
        count: u32,
    },
    /// Through the index buffer that the registers name.
    Indexed {
        /// The first index.
        first: u32,
        /// How many.
        count: u32,
        /// Added to each index.
        base_vertex: i32,
        /// Their size.
        format: IndexFormat,
    },
    /// Task or mesh workgroups.
    Mesh {
        /// The first task.
        first: u32,
        /// How many.
        count: u32,
    },
    /// Indices that came in the command list itself.
    Inline {
        /// Their size.
        format: IndexFormat,
        /// How many.
        count: u32,
    },
}

/// A draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Draw<'a> {
    /// Its vertices.
    pub kind: DrawKind,
    /// The kind of primitive, as the register has it.
    pub topology: u32,
    /// The first instance.
    pub first_instance: u32,
    /// How many instances.
    pub instances: u32,
    /// The indices of [`DrawKind::Inline`].
    pub inline_indices: &'a [u8],
}

/// A clear of the bound targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Clear {
    /// The register: which aspects, colour channels, target and layer.
    pub flags: u32,
    /// How many layers.
    pub layers: u32,
}

/// A compute launch: the 64 words of its QMD.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dispatch<'a> {
    /// The words, with the grid of an indirect launch already filled in.
    pub qmd: &'a [u32],
}

/// A copy of the 2D engine or the copy engine, whose registers have the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Copy2d {
    /// The 2D engine's.
    Blit,
    /// The copy engine's.
    Copy,
}

/// What a query counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueryKind {
    /// The payload itself, once all work before it is done.
    Payload,
    /// Samples that passed the depth test.
    SamplesPassed,
    /// Primitives, by the number of the register's report.
    Primitives(u32),
    /// The time.
    Timestamp,
}

/// A value to write to memory when the work before it is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Query {
    /// What is written.
    pub kind: QueryKind,
    /// Where.
    pub address: PAddr,
    /// The payload of [`QueryKind::Payload`].
    pub payload: u64,
    /// Whether a time follows, 8 bytes behind (a report of 16 bytes).
    pub timestamp: bool,
    /// The payload's size: 4 or 8 bytes.
    pub size: u8,
}

/// A picture that was put together, to look at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Red, green, blue and alpha, a byte each, from the top left.
    pub rgba: Vec<u8>,
}

/// What the command lists write to memory between now and a draw that comes later, as far as it is known.
#[derive(Default)]
pub struct Later {
    words: BTreeMap<u64, u32>,
}

impl Later {
    /// Notes a write. Only whole words count, as this is for guesses.
    pub fn write(&mut self, at: PAddr, data: &[u8]) {
        if at.0.is_multiple_of(4) {
            let words = data.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word));
            self.words.extend((at.0..).step_by(4).zip(words));
        }
    }

    /// Puts what is written over the bytes that memory has from `at` on.
    pub fn over(&self, at: PAddr, out: &mut [u8]) {
        let end = at.0 + out.len() as u64;
        for (&place, word) in self.words.range(at.0..end) {
            if let Some(to) =
                out.get_mut((place - at.0) as usize..).and_then(|out| out.get_mut(..4))
            {
                to.copy_from_slice(&word.to_le_bytes());
            }
        }
    }
}

#[cfg(test)]
#[test]
fn what_is_written_later_goes_over_the_bytes_of_now() {
    let mut later = Later::default();
    later.write(PAddr(8), &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
    later.write(PAddr(12), &[10, 11, 12, 13]);
    later.write(PAddr(17), &[20; 4]);
    let mut bytes = [0; 14];
    later.over(PAddr(4), &mut bytes);
    assert_eq!(bytes, [0, 0, 0, 0, 1, 2, 3, 4, 10, 11, 12, 13, 0, 0]);
}

/// Work that probably comes later.
#[expect(missing_docs, reason = "the names say it")]
pub enum Upcoming<'a> {
    Draw(&'a Draw<'a>),
    Launch(&'a Dispatch<'a>),
}

/// Draws. Called on the front end's thread only.
pub trait Renderer: Send {
    /// Draws with the 3D engine's state.
    fn draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>);
    /// The same, but it can come back without having drawn, with `false`: when it had to wait for something that others
    /// could be prepared beside, see [`Renderer::prepare`]. The draw comes again with [`Renderer::draw`] then, at best
    /// after [`Renderer::wait`].
    fn try_draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>) -> bool {
        self.draw(state, draw);
        true
    }
    /// Waits for what the last [`Renderer::try_draw`] lacked, for `time` at most. Whether it is there.
    fn wait(&mut self, time: Duration) -> bool {
        let _ = time;
        true
    }
    /// Something that probably comes later. A renderer can begin with what takes long. It waits for nothing here, and what
    /// it draws does not depend on this.
    fn prepare(&mut self, state: &dyn EngineState, what: Upcoming<'_>, later: &Later) {
        let _ = (state, what, later);
    }
    /// Clears with the 3D engine's state.
    fn clear(&mut self, state: &mut dyn EngineState, clear: &Clear);
    /// Launches compute work with the compute engine's state.
    fn dispatch(&mut self, state: &mut dyn EngineState, dispatch: &Dispatch<'_>);
    /// Does a copy with the registers of the 2D or the copy engine. When it returns `false`, the front end does it in
    /// guest memory: after a [`Renderer::flush`] of the source and of the destination, as values that are still to be
    /// written there would land on top of it, and before an [`Renderer::invalidate`] of the destination.
    fn copy(&mut self, state: &mut dyn EngineState, copy: Copy2d) -> bool;
    /// The command list writes `data` to memory, in order with the draws. The renderer writes it to guest memory too.
    fn inline_write(&mut self, at: PAddr, data: &[u8]);
    /// Writes a value to memory once all work before it is done.
    fn query(&mut self, query: &Query);
    /// A counter starts at zero again, in order with the draws: a later [`Renderer::query`] of this kind counts from here. A
    /// renderer without counters can leave it out.
    fn reset_counter(&mut self, counter: QueryKind) {
        let _ = counter;
    }
    /// Calls `done` on any thread once all work before it is done and its queries are in memory.
    fn fence(&mut self, done: Box<dyn FnOnce() + Send>);
    /// All work before it is done before any after it starts, and what it wrote is seen.
    fn wait_for_idle(&mut self);
    /// Hands what was recorded to the card now.
    fn submit(&mut self);
    /// Guest memory of the range has what the card wrote, when it returns: results of queries, too. The front end calls it
    /// before a macro reads memory.
    fn flush(&mut self, at: PAddr, size: u64);
    /// Gives the bytes from `at` on as the next commands would see them, without waiting for the card, and lets those come
    /// after all work so far. `false` when only waiting can tell.
    fn latest(&mut self, at: PAddr, out: &mut [u8]) -> bool;
    /// The physical addresses where guest memory does not have what the work so far wrote or will write, in order and apart
    /// from each other. Everywhere else memory can be read as it is.
    fn newer(&mut self) -> Vec<Range<u64>>;
    /// Guest memory of the range was written, not by the processor: copies of it are out of date.
    fn invalidate(&mut self, at: PAddr, size: u64);
    /// Shows a picture. `fences` are reached. `translate` looks up the layers' addresses.
    fn present(
        &mut self,
        layers: &[Layer],
        fences: &[Fence],
        translate: &dyn Fn(&Layer) -> Option<PAddr>,
    );
    /// The last picture shown, read back. For developer programs.
    fn read_frame(&mut self) -> Option<Frame>;
}
