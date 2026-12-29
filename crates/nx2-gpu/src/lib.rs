//! The graphics processor's front end: address spaces, channels, command lists, macros and engines.
//!
//! The services hand work to a [`GpuPort`]. This crate turns it into calls of a [`Renderer`], which
//! the Vulkan renderer and the [`NullRenderer`] implement. Nothing here knows Vulkan.
#![forbid(unsafe_code)]

mod behind;
pub mod cache_types;
pub mod classes;
mod control;
mod counters;
pub mod device_ranges;
pub mod dirty_flags;
mod dma_pusher;
pub mod engines;
pub mod formats;
mod front;
pub mod gpu;
pub mod gpu_timestamp;
mod gpu_written_lists;
pub mod invalidation_accumulator;
pub mod list_slots;
mod log;
mod macro_engine;
mod macro_memo;
pub mod memory_manager;
pub mod mme;
pub mod native_qmd;
mod null;
pub mod nx2;
pub mod nx2_fast_draw;
pub mod nx2_render_follower;
pub mod nx2_render_view;
pub mod perf_counters;
mod port;
pub mod present_pacer;
pub mod pushbuffer;
pub mod query_cache;
mod queued;
mod renderer;
mod replay;
pub mod space;
pub mod sparse_regions;
mod split;
mod state;
pub mod textures;
pub mod trace;

pub use counters::Counters;
pub use device_ranges::{DeviceMemory, DeviceRanges};
pub use front::{FrontEnd, Refresh};
pub use null::{Call, NullRenderer};
pub use port::{
    GpuPort, Layer, MapFlags, Present, SYNCPOINTS, SpaceId, SpaceKind, SubmitError, Syncpoints,
    Watcher,
};
pub use present_pacer::{Display, DisplaySettings};
pub use queued::Queue;
pub use renderer::{
    ChannelEngines, Clear, Copy2d, Dirty, Dispatch, Draw, DrawKind, EngineState, FenceFunction,
    Frame, GpuQuery, GpuWrittenList, IndexFormat, Later, Mappings, Query, QueryKind,
    RasterizerDownloadArea, Renderer, ShaderStage, Upcoming, View,
};
pub use replay::{MakeRenderer, Replay, Shown};
pub use sparse_regions::SparseRegions;
pub use trace::{Record, TraceError, TraceReader};
