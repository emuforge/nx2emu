//! The graphics processor's front end: address spaces, channels, command lists, macros and engines.
//!
//! The services hand work to a [`GpuPort`]. This crate turns it into calls of a [`Renderer`], which
//! the Vulkan renderer and the [`NullRenderer`] implement. Nothing here knows Vulkan.
#![forbid(unsafe_code)]

mod behind;
pub mod classes;
mod counters;
pub mod device_ranges;
mod front;
pub mod gpu;
pub mod mme;
mod null;
mod port;
pub mod pushbuffer;
pub mod qmd;
mod queued;
mod renderer;
mod replay;
pub mod space;
pub mod sparse_regions;
mod state;
pub mod trace;

pub use counters::Counters;
pub use device_ranges::{DeviceMemory, DeviceRanges};
pub use front::{FrontEnd, Refresh};
pub use null::{Call, NullRenderer};
pub use port::{
    GpuPort, Layer, MapFlags, Present, SYNCPOINTS, SpaceId, SpaceKind, SubmitError, Syncpoints,
    Watcher,
};
pub use queued::Queue;
pub use renderer::{
    Clear, Copy2d, Dirty, Dispatch, Draw, DrawKind, EngineState, Frame, IndexFormat, Later,
    Mappings, Query, QueryKind, Renderer, ShaderStage, Upcoming,
};
pub use replay::{MakeRenderer, Replay, Shown};
pub use sparse_regions::SparseRegions;
pub use trace::{Record, TraceError, TraceReader};
