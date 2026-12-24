//! Pipelines, compiled on several threads, and the driver's own cache of them.
//!
//! A draw is never left out because its pipeline is not there yet: what it would have drawn can be read much later, or stay for
//! good. So whoever records waits. It waits less when the pipelines of later draws are compiled at the same time.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ash::vk;
use nx2_types::QuickMap;

use crate::gpu::{Error, Gpu, Named};
use crate::kept::{self, Kept, Record};
use crate::programs::Shader;
use crate::record::Recorder;

/// The programs of a draw, in the order of their descriptor sets: vertex or mesh, pixel, and task.
pub type Shaders = [Option<Arc<Shader>>; 3];

/// What makes two pipelines the same.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    /// The numbers of the vertex or mesh program, the pixel program and the task program. A compute program is the first.
    pub programs: [Option<u64>; 3],
    pub colours: Vec<vk::Format>,
    pub depth: vk::Format,
    /// One topology for all of its class.
    pub class: vk::PrimitiveTopology,
}

impl Key {
    /// The key of a compute program.
    pub fn launch(shader: &Shader) -> Self {
        Self {
            programs: [Some(shader.id), None, None],
            colours: Vec::new(),
            depth: vk::Format::UNDEFINED,
            class: vk::PrimitiveTopology::default(),
        }
    }
}

/// A pipeline with its layout.
#[derive(Clone, Copy)]
pub struct Pipeline {
    pub handle: vk::Pipeline,
    pub layout: vk::PipelineLayout,
}

/// A pipeline that is made, now or later.
struct Made {
    key: Key,
    shaders: Shaders,
    layout: vk::PipelineLayout,
    /// Somebody makes it, or has.
    is_begun: AtomicBool,
    /// It is among those that the next start makes at once.
    is_kept: AtomicBool,
    result: Mutex<Option<Result<vk::Pipeline, vk::Result>>>,
    ready: Condvar,
}

impl Made {
    fn done(&self, result: Result<vk::Pipeline, vk::Result>) -> Result<Pipeline, Error> {
        let handle = result.map_err(|why| Error::Call("vkCreatePipelines", why))?;
        Ok(Pipeline { handle, layout: self.layout })
    }
}

#[derive(Default)]
struct Jobs {
    list: VecDeque<Arc<Made>>,
    is_closed: bool,
}

/// What the threads share.
struct Shared {
    gpu: Arc<Gpu>,
    cache: vk::PipelineCache,
    file: Option<PathBuf>,
    jobs: Mutex<Jobs>,
    wake: Condvar,
    /// Pipelines, and the nanoseconds that all threads together took for them.
    made: AtomicU64,
    time: AtomicU64,
    /// How many of them the file has.
    saved: AtomicU64,
    last_save: Mutex<Instant>,
}

fn lock<T>(it: &Mutex<T>) -> MutexGuard<'_, T> {
    it.lock().unwrap_or_else(PoisonError::into_inner)
}

/// All pipelines, and the threads that make them.
pub struct Makers {
    shared: Arc<Shared>,
    list: QuickMap<Key, Arc<Made>>,
    threads: Vec<JoinHandle<()>>,
    /// The layout of a set without descriptors, in the place of a program that is not there.
    empty: vk::DescriptorSetLayout,
}

impl Makers {
    /// Starts the threads. `file` has the driver's cache.
    pub fn new(gpu: &Arc<Gpu>, file: Option<PathBuf>) -> Result<Self, Error> {
        let info = vk::DescriptorSetLayoutCreateInfo::default();
        // SAFETY: a plain call.
        let empty = unsafe { gpu.device.create_descriptor_set_layout(&info, None) };
        let empty = empty.named("vkCreateDescriptorSetLayout")?;
        let shared = Arc::new(Shared {
            cache: kept::load_cache(gpu, file.as_deref()),
            gpu: gpu.clone(),
            file,
            jobs: Mutex::default(),
            wake: Condvar::new(),
            made: AtomicU64::new(0),
            time: AtomicU64::new(0),
            saved: AtomicU64::new(0),
            last_save: Mutex::new(Instant::now()),
        });
        // The rest is for the console.
        let all = std::thread::available_parallelism().map_or(1, usize::from);
        let count = (all * 3 / 4).clamp(1, 16);
        let threads = (0..count)
            .filter_map(|_| {
                let shared = shared.clone();
                let thread = std::thread::Builder::new().name("programs".to_owned());
                // With fewer threads, or none, whoever waits makes it.
                thread.spawn(move || shared.work()).ok()
            })
            .collect();
        Ok(Self { shared, list: QuickMap::default(), threads, empty })
    }

    /// The pipeline for a key, once it is there. The key has the numbers of these programs.
    pub fn get(
        &mut self,
        recorder: &mut Recorder,
        kept: &mut Kept,
        key: Key,
        shaders: &Shaders,
    ) -> Result<Pipeline, Error> {
        let made = match self.list.get(&key) {
            Some(made) => made.clone(),
            None => self.begin(key, shaders, true)?,
        };
        if !made.is_kept.load(Ordering::Relaxed) {
            made.is_kept.store(true, Ordering::Relaxed);
            // The program is enough for a launch.
            if !is_launch(shaders) {
                kept.add(&Record::Pipeline(made.key.clone()));
            }
        }
        if let Some(result) = *lock(&made.result) {
            return made.done(result);
        }
        let (start, _making) = (Instant::now(), recorder.gpu.making.begin());
        self.shared.make(&made);
        let mut result = lock(&made.result);
        let result = loop {
            if let Some(result) = *result {
                break result;
            }
            result = made.ready.wait(result).unwrap_or_else(PoisonError::into_inner);
        };
        recorder.given.programs += start.elapsed().as_micros() as u64;
        made.done(result)
    }

    pub fn is_ready(&self, key: &Key) -> bool {
        self.list.get(key).is_some_and(|made| lock(&made.result).is_some())
    }

    /// Lets the threads make a pipeline before all others that they have not begun.
    pub fn next(&mut self, key: &Key, shaders: &Shaders) -> Result<(), Error> {
        let Some(made) = self.list.get(key) else {
            return self.begin(key.clone(), shaders, true).map(drop);
        };
        let mut jobs = lock(&self.shared.jobs);
        if let Some(at) = jobs.list.iter().position(|job| Arc::ptr_eq(job, made)) {
            jobs.list.swap(0, at);
        }
        Ok(())
    }

    /// Waits for a pipeline that was begun, for `time` at most. Whether it is there.
    pub fn wait(&self, recorder: &mut Recorder, key: &Key, time: Duration) -> bool {
        let Some(made) = self.list.get(key) else { return true };
        // Without threads it is made where it is used.
        if self.threads.is_empty() {
            return true;
        }
        let (start, _making) = (Instant::now(), recorder.gpu.making.begin());
        let result = lock(&made.result);
        let result = made.ready.wait_timeout_while(result, time, |result| result.is_none());
        let is_there = result.unwrap_or_else(PoisonError::into_inner).0.is_some();
        recorder.given.programs += start.elapsed().as_micros() as u64;
        is_there
    }

    /// Lets the threads make a pipeline that may be wanted later. `is_kept` says that an earlier start wanted it.
    pub fn soon(&mut self, key: Key, shaders: &Shaders, is_kept: bool) -> Result<(), Error> {
        if !self.list.contains_key(&key) {
            self.begin(key, shaders, false)?.is_kept.store(is_kept, Ordering::Relaxed);
        }
        Ok(())
    }

    /// One that is wanted now goes before those for later.
    fn begin(&mut self, key: Key, shaders: &Shaders, is_urgent: bool) -> Result<Arc<Made>, Error> {
        let gpu = &self.shared.gpu;
        let layouts = shaders.each_ref().map(|it| it.as_ref().map_or(self.empty, |it| it.layout));
        let count = if is_launch(shaders) { 1 } else { 2 + usize::from(shaders[2].is_some()) };
        let by_address = pushed_to(shaders);
        let pushed = [vk::PushConstantRange::default().stage_flags(by_address).size(32)];
        let mut info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts[..count]);
        if !by_address.is_empty() {
            info = info.push_constant_ranges(&pushed);
        }
        // SAFETY: the layouts live as long as the programs, which go last.
        let layout = unsafe { gpu.device.create_pipeline_layout(&info, None) }
            .named("vkCreatePipelineLayout")?;
        let made = Arc::new(Made {
            key: key.clone(),
            shaders: shaders.clone(),
            layout,
            is_begun: AtomicBool::new(false),
            is_kept: AtomicBool::new(false),
            result: Mutex::default(),
            ready: Condvar::new(),
        });
        self.list.insert(key, made.clone());
        let mut jobs = lock(&self.shared.jobs);
        if is_urgent {
            jobs.list.push_front(made.clone());
        } else {
            jobs.list.push_back(made.clone());
        }
        drop(jobs);
        self.shared.wake.notify_one();
        Ok(made)
    }

    /// How many pipelines were made, and the time of all threads together.
    pub fn made(&self) -> (u64, Duration) {
        let of = |count: &AtomicU64| count.load(Ordering::Relaxed);
        (of(&self.shared.made), Duration::from_nanos(of(&self.shared.time)))
    }

    /// Ends the threads, saves the driver's cache and destroys the pipelines. The card is done with them.
    pub fn close(&mut self) {
        let mut jobs = lock(&self.shared.jobs);
        jobs.is_closed = true;
        jobs.list.clear();
        drop(jobs);
        self.shared.wake.notify_all();
        for thread in self.threads.drain(..) {
            // It has said why it panicked.
            let _ = thread.join();
        }
        self.shared.save();
        let device = &self.shared.gpu.device;
        // SAFETY: the caller's word, each is in the list once, and no thread is left that makes one.
        unsafe {
            for (_, made) in self.list.drain() {
                if let Some(Ok(pipeline)) = lock(&made.result).take() {
                    device.destroy_pipeline(pipeline, None);
                }
                device.destroy_pipeline_layout(made.layout, None);
            }
            device.destroy_descriptor_set_layout(self.empty, None);
            device.destroy_pipeline_cache(self.shared.cache, None);
        }
    }
}

impl Shared {
    fn work(&self) {
        /// How often the driver's cache goes to its file.
        const OFTEN: Duration = Duration::from_secs(60);
        let mut jobs = lock(&self.jobs);
        loop {
            if jobs.is_closed {
                return;
            }
            if let Some(made) = jobs.list.pop_front() {
                drop(jobs);
                self.make(&made);
                jobs = lock(&self.jobs);
                continue;
            }
            let is_due = self.made.load(Ordering::Relaxed) != self.saved.load(Ordering::Relaxed);
            if is_due && self.file.is_some() {
                let mut last = lock(&self.last_save);
                if last.elapsed() >= OFTEN {
                    *last = Instant::now();
                    drop((last, jobs));
                    self.save();
                    jobs = lock(&self.jobs);
                    continue;
                }
                drop(last);
                jobs =
                    self.wake.wait_timeout(jobs, OFTEN).unwrap_or_else(PoisonError::into_inner).0;
            } else {
                jobs = self.wake.wait(jobs).unwrap_or_else(PoisonError::into_inner);
            }
        }
    }

    /// Makes one that nobody has begun.
    fn make(&self, made: &Made) {
        if made.is_begun.swap(true, Ordering::Relaxed) {
            return;
        }
        let start = Instant::now();
        let result = if is_launch(&made.shaders) {
            launch(&self.gpu, self.cache, made)
        } else {
            draw(&self.gpu, self.cache, made)
        };
        self.time.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.made.fetch_add(1, Ordering::Relaxed);
        *lock(&made.result) = Some(result);
        made.ready.notify_all();
    }

    fn save(&self) {
        let made = self.made.load(Ordering::Relaxed);
        if self.saved.swap(made, Ordering::Relaxed) != made
            && let Some(file) = &self.file
        {
            kept::save_cache(&self.gpu, self.cache, file);
        }
    }
}

/// The programs of a key.
pub fn numbers(shaders: &Shaders) -> [Option<u64>; 3] {
    shaders.each_ref().map(|shader| shader.as_ref().map(|shader| shader.id))
}

fn is_launch(shaders: &Shaders) -> bool {
    matches!(&shaders[0], Some(it) if it.stage == vk::ShaderStageFlags::COMPUTE)
}

/// The stages that read their buffers by address, for which its table's address is pushed.
pub fn pushed_to(shaders: &Shaders) -> vk::ShaderStageFlags {
    let by_address = shaders.iter().flatten().filter(|shader| shader.first_row.is_some());
    by_address.fold(vk::ShaderStageFlags::empty(), |all, shader| all | shader.stage)
}

/// The pipeline of a compute program.
fn launch(gpu: &Gpu, cache: vk::PipelineCache, made: &Made) -> Result<vk::Pipeline, vk::Result> {
    let Some(shader) = &made.shaders[0] else { return Err(vk::Result::ERROR_UNKNOWN) };
    let mut lanes =
        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(32);
    let mut stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(shader.module)
        .name(c"main");
    if shader.needs_subgroup32 && gpu.host.subgroup32 {
        stage = stage.push_next(&mut lanes);
    }
    let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(made.layout)];
    // SAFETY: the module and the layout are alive, and the card can fix the lanes when it is asked to.
    unsafe { gpu.device.create_compute_pipelines(cache, &info, None) }
        .map(|made| made[0])
        .map_err(|(_, why)| why)
}

/// The pipeline for the programs of a draw.
fn draw(gpu: &Gpu, cache: vk::PipelineCache, made: &Made) -> Result<vk::Pipeline, vk::Result> {
    let Made { key, shaders, layout, .. } = made;
    use vk::DynamicState as D;
    let of_meshes = vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::TASK_EXT;
    let is_mesh = shaders[0].as_ref().is_some_and(|it| of_meshes.contains(it.stage));
    let can_fix_lanes = gpu.meshes.as_ref().is_some_and(|(_, it)| it.host.subgroup32);
    let mut lanes = [vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
        .required_subgroup_size(32); 3];
    let stages: Vec<_> = shaders
        .iter()
        .flatten()
        .zip(&mut lanes)
        .map(|(shader, lanes)| {
            let info = vk::PipelineShaderStageCreateInfo::default()
                .stage(shader.stage)
                .module(shader.module)
                .name(c"main");
            let has_lanes = of_meshes.contains(shader.stage) && shader.needs_subgroup32;
            if has_lanes && can_fix_lanes { info.push_next(lanes) } else { info }
        })
        .collect();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(key.class);
    let mut clip = vk::PipelineViewportDepthClipControlCreateInfoEXT::default();
    let viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1)
        .push_next(&mut clip);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    let samples = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let test = vk::PipelineDepthStencilStateCreateInfo::default();
    let blends = vec![vk::PipelineColorBlendAttachmentState::default(); key.colours.len()];
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
    let mut dynamic = vec![
        D::VIEWPORT,
        D::SCISSOR,
        D::RASTERIZER_DISCARD_ENABLE,
        D::CULL_MODE,
        D::FRONT_FACE,
        D::POLYGON_MODE_EXT,
        D::PROVOKING_VERTEX_MODE_EXT,
        D::DEPTH_CLAMP_ENABLE_EXT,
        D::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT,
        D::DEPTH_BIAS_ENABLE,
        D::DEPTH_BIAS,
        D::DEPTH_TEST_ENABLE,
        D::DEPTH_WRITE_ENABLE,
        D::DEPTH_COMPARE_OP,
        D::STENCIL_TEST_ENABLE,
        D::STENCIL_OP,
        D::STENCIL_COMPARE_MASK,
        D::STENCIL_WRITE_MASK,
        D::STENCIL_REFERENCE,
        D::BLEND_CONSTANTS,
    ];
    if !is_mesh {
        dynamic.extend([D::PRIMITIVE_TOPOLOGY, D::PRIMITIVE_RESTART_ENABLE, D::VERTEX_INPUT_EXT]);
    }
    if !key.colours.is_empty() {
        dynamic.extend([
            D::COLOR_BLEND_ENABLE_EXT,
            D::COLOR_BLEND_EQUATION_EXT,
            D::COLOR_WRITE_MASK_EXT,
        ]);
    }
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let mut rendering =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&key.colours);
    if key.depth != vk::Format::UNDEFINED {
        let aspects = crate::format::aspects(key.depth);
        if aspects.contains(vk::ImageAspectFlags::DEPTH) {
            rendering = rendering.depth_attachment_format(key.depth);
        }
        if aspects.contains(vk::ImageAspectFlags::STENCIL) {
            rendering = rendering.stencil_attachment_format(key.depth);
        }
    }
    let info = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&samples)
        .depth_stencil_state(&test)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic)
        .layout(*layout)
        .push_next(&mut rendering)];
    // SAFETY: the modules and the layout are alive, and the device has all features that the dynamic states need.
    unsafe { gpu.device.create_graphics_pipelines(cache, &info, None) }
        .map(|made| made[0])
        .map_err(|(_, why)| why)
}
