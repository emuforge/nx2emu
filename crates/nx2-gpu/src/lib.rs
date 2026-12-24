//! The graphics processor's front end: address spaces, channels, command lists, macros and engines.
//!
//! The services hand work to a [`GpuPort`]. This crate turns it into calls of a [`Renderer`], which
//! the Vulkan renderer and the [`NullRenderer`] implement. Nothing here knows Vulkan.
#![forbid(unsafe_code)]

pub mod classes;
pub mod gpu;
pub mod mme;
mod null;
mod port;
pub mod pushbuffer;
pub mod qmd;
mod renderer;
mod replay;
pub mod space;
pub mod trace;

pub use null::{Call, NullRenderer};
pub use port::{
    GpuPort, Layer, MapFlags, Present, SYNCPOINTS, SpaceId, SpaceKind, SubmitError, Syncpoints,
    Watcher,
};
pub use renderer::{
    Clear, Copy2d, Dirty, Dispatch, Draw, DrawKind, EngineState, Frame, IndexFormat, Query,
    QueryKind, Renderer, ShaderStage,
};
pub use replay::{Replay, Shown};
pub use trace::{Record, TraceError, TraceReader};
