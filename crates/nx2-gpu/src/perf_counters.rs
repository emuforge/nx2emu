//! Per-second engine telemetry counters gated by `NX2EMU_GPU_PROFILE=1`.
//!
//! When `NX2EMU_GPU_PROFILE` is unset (the standard build default), every call site checks a
//! single cached `bool` and does no work. When enabled, counters flush once per second with a
//! UNIX-epoch millisecond stamp so automated benchmark runners can slice settled gameplay windows
//! without boot, menu, or profiler contamination.

use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static ENABLED: LazyLock<bool> = LazyLock::new(|| {
    std::env::var("NX2EMU_GPU_PROFILE")
        .is_ok_and(|value| !value.is_empty() && !value.starts_with('0'))
});

static START: LazyLock<Instant> = LazyLock::new(Instant::now);
static LAST_FLUSH_MS: AtomicU64 = AtomicU64::new(0);

/// Returns whether `NX2EMU_GPU_PROFILE` telemetry is enabled.
#[inline(always)]
#[must_use]
pub fn enabled() -> bool {
    *ENABLED
}

/// Relaxed counter helper.
#[derive(Default)]
pub struct Counter(AtomicU64);

impl Counter {
    /// Creates a zero-initialized counter.
    #[must_use]
    pub const fn new() -> Self {
        Self(AtomicU64::new(0))
    }

    /// Increments the counter by 1.
    #[inline(always)]
    pub fn inc(&self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }

    /// Adds `n` to the counter.
    #[inline(always)]
    pub fn add(&self, n: u64) {
        self.0.fetch_add(n, Ordering::Relaxed);
    }

    /// Atomically reads and resets the counter to 0.
    #[inline]
    pub fn take(&self) -> u64 {
        self.0.swap(0, Ordering::Relaxed)
    }
}

/// `GPURender` `RenderImageCache` eligibility, hit, and miss-reason counters.
pub struct RenderImgCounters {
    /// Total `configure_render_impl` draw calls.
    pub draws: Counter,
    /// `RenderImageCache` hits.
    pub hit: Counter,
    /// `RenderImageCache` misses on eligible draws.
    pub miss: Counter,
    /// Ineligible because the pipeline uses storage images.
    pub inelig_has_images: Counter,
    /// Ineligible because the pipeline uses a separate descriptor set layout.
    pub inelig_sep_set: Counter,
    /// Ineligible because the pipeline has zero image/texture elements.
    pub inelig_zero_tex: Counter,
    /// Ineligible because image element count differs from texture count.
    pub inelig_tex_mismatch: Counter,
    /// Ineligible because `num_image_elements > 32`.
    pub inelig_over32_elems: Counter,
    /// Ineligible because `half.handles.len() > 32`.
    pub inelig_over32_handles: Counter,
    /// Ineligible due to diagnostic probes or texture recording.
    pub inelig_other: Counter,
    /// Miss because the pipeline has not allocated `RenderImageCache` yet.
    pub miss_no_cache: Counter,
    /// Miss because the target cache bucket had no valid ways.
    pub miss_empty_bucket: Counter,
    /// Miss because handle hash, sampler binding mode, or handle count differed.
    pub miss_hash_or_len: Counter,
    /// Miss because `image_view_removal_serial` advanced.
    pub miss_removal_serial: Counter,
    /// Miss because `scale_epoch` changed.
    pub miss_scale_epoch: Counter,
    /// Miss because the graphics image descriptor table key changed.
    pub miss_image_table: Counter,
    /// Miss because the graphics image table change serial advanced.
    pub miss_image_changes: Counter,
    /// Miss because the graphics sampler table key changed.
    pub miss_sampler_table: Counter,
    /// Miss because the graphics sampler table change serial advanced.
    pub miss_sampler_changes: Counter,
    /// Miss because the GPU memory space key changed.
    pub miss_gpu_mem: Counter,
    /// Miss because the full handle slice differed after a hash match.
    pub miss_handles_ne: Counter,
    /// Miss because `graphics_images_match` returned false.
    pub miss_images_match: Counter,
    /// Miss because `graphics_samplers_match` returned false.
    pub miss_samplers_match: Counter,
    /// Miss because `sampled_views_change` returned true after `sampling_change_serial` advanced.
    pub miss_sampling_serial: Counter,
}

impl RenderImgCounters {
    const fn new() -> Self {
        Self {
            draws: Counter::new(),
            hit: Counter::new(),
            miss: Counter::new(),
            inelig_has_images: Counter::new(),
            inelig_sep_set: Counter::new(),
            inelig_zero_tex: Counter::new(),
            inelig_tex_mismatch: Counter::new(),
            inelig_over32_elems: Counter::new(),
            inelig_over32_handles: Counter::new(),
            inelig_other: Counter::new(),
            miss_no_cache: Counter::new(),
            miss_empty_bucket: Counter::new(),
            miss_hash_or_len: Counter::new(),
            miss_removal_serial: Counter::new(),
            miss_scale_epoch: Counter::new(),
            miss_image_table: Counter::new(),
            miss_image_changes: Counter::new(),
            miss_sampler_table: Counter::new(),
            miss_sampler_changes: Counter::new(),
            miss_gpu_mem: Counter::new(),
            miss_handles_ne: Counter::new(),
            miss_images_match: Counter::new(),
            miss_samplers_match: Counter::new(),
            miss_sampling_serial: Counter::new(),
        }
    }
}

/// `GPURender` deferred handles, dynamic state, render targets, and uniform resolver counters.
pub struct RenderMiscCounters {
    /// Draws evaluating deferred texture handles on `GPURender`.
    pub def_handles_calls: Counter,
    /// Deferred-handle draws with at least one inline constant-buffer slice.
    pub def_handles_inline: Counter,
    /// Deferred-handle draws whose resolved handles matched the previous draw on the same pipeline.
    pub def_handles_same_prev: Counter,
    /// Deferred-handle draws served directly from `DeferredHandleCache` without re-evaluating.
    pub def_handles_cache_hit: Counter,
    /// Calls to `RenderUniformResolver::prepare_gpu_page_cache`.
    pub prep_page_calls: Counter,
    /// Calls where `prepare_gpu_page_cache` actually cleared/rebuilt the page cache.
    pub prep_page_rebuilds: Counter,
    /// Calls to `RenderUniformResolver::resolve_deferred_uniforms` with non-empty entries.
    pub ubo_res_draws: Counter,
    /// Total deferred uniform entries resolved on `GPURender`.
    pub ubo_res_entries: Counter,
    /// Calls to `RasterizerVulkan::update_dynamic_states_impl`.
    pub dyn_state_calls: Counter,
    /// `update_dynamic_states_impl` calls that exited via the clean fast-skip path.
    pub dyn_state_fast_skip: Counter,
    /// `update_dynamic_states_impl` calls blocked from fast-skip by mesh (`no_input_assembly`).
    pub dyn_state_mesh_block: Counter,
    /// `update_dynamic_states_impl` calls blocked by primitive topology change.
    pub dyn_state_topo_block: Counter,
    /// `update_dynamic_states_impl` calls blocked by far-plane depth bias handling.
    pub dyn_state_far_block: Counter,
    /// `update_dynamic_states_impl` calls blocked by `stencil_reset`.
    pub dyn_state_stencil_block: Counter,
    /// `update_dynamic_states_impl` calls blocked by color-output mask change.
    pub dyn_state_blend_block: Counter,
    /// `update_dynamic_states_impl` calls blocked by dirty Maxwell3D dynamic-state flags.
    pub dyn_state_dirty_block: Counter,
    /// `update_dynamic_states_impl` calls blocked by `render_targets_dirty`.
    pub dyn_state_rt_dirty_block: Counter,
    /// Calls to `GraphicsPipeline::configure_render_targets`.
    pub rt_cfg_calls: Counter,
    /// `configure_render_targets` calls where `render_targets_dirty` was true.
    pub rt_cfg_dirty: Counter,
}

impl RenderMiscCounters {
    const fn new() -> Self {
        Self {
            def_handles_calls: Counter::new(),
            def_handles_inline: Counter::new(),
            def_handles_same_prev: Counter::new(),
            def_handles_cache_hit: Counter::new(),
            prep_page_calls: Counter::new(),
            prep_page_rebuilds: Counter::new(),
            ubo_res_draws: Counter::new(),
            ubo_res_entries: Counter::new(),
            dyn_state_calls: Counter::new(),
            dyn_state_fast_skip: Counter::new(),
            dyn_state_mesh_block: Counter::new(),
            dyn_state_topo_block: Counter::new(),
            dyn_state_far_block: Counter::new(),
            dyn_state_stencil_block: Counter::new(),
            dyn_state_blend_block: Counter::new(),
            dyn_state_dirty_block: Counter::new(),
            dyn_state_rt_dirty_block: Counter::new(),
            rt_cfg_calls: Counter::new(),
            rt_cfg_dirty: Counter::new(),
        }
    }
}

/// `draws` thread (back/Maxwell3D/BufferCache) counters.
pub struct DrawsCounters {
    /// Non-empty `process_cb_multi_data` calls.
    pub cb_multi_calls: Counter,
    /// Total bytes written through `process_cb_multi_data`.
    pub cb_multi_bytes: Counter,
    /// `process_cb_multi_data` calls handled by `write_bound_constant_buffer`.
    pub cb_multi_fast: Counter,
    /// `process_cb_multi_data` calls that fell back to `process_cb_multi_data_fallback`.
    pub cb_multi_fallback: Counter,
    /// `may_be_gpu_written` calls inside `write_bound_constant_buffer`.
    pub gpu_wr_chk: Counter,
    /// `may_be_gpu_written` calls returning `true`.
    pub gpu_wr_hit: Counter,
    /// Calls to `BufferCache::begin_graphics_uniforms`.
    pub ubo_begin_calls: Counter,
    /// `begin_graphics_uniforms` resets caused by `delta.no_uniform_keeps`.
    pub ubo_begin_reset_no_keeps: Counter,
    /// `begin_graphics_uniforms` resets caused by `sync_serial` changing.
    pub ubo_begin_reset_sync: Counter,
    /// `begin_graphics_uniforms` resets caused by `host_serial` changing.
    pub ubo_begin_reset_host: Counter,
    /// `begin_graphics_uniforms` resets caused by deletions, memory space, or channel changes.
    pub ubo_begin_reset_other: Counter,
    /// `begin_graphics_uniforms` deferred-clean clears caused by `external_cpu_dirty_serial`.
    pub ubo_begin_reset_ext_cpu: Counter,
    /// `begin_graphics_uniforms` deferred-clean clears caused by `frame_tick` advancing.
    pub ubo_begin_reset_frame: Counter,
    /// Deferred UBO binds served by the `DEFERRED_KEEP_BIT` fast keep path.
    pub ubo_bind_keep: Counter,
    /// Deferred UBO binds served by the direct cached-buffer memo path.
    pub ubo_bind_direct_memo: Counter,
    /// Deferred UBO binds served by the zero-copy guest RAM direct path.
    pub ubo_bind_direct_zero_copy: Counter,
    /// Deferred UBO binds copied into `RenderInlineRing`.
    pub ubo_bind_inline_ring: Counter,
    /// Deferred UBO binds that fell through to `bind_host_graphics_uniform_buffer`.
    pub ubo_bind_full: Counter,
    /// Calls to `BufferCache::bind_host_geometry_buffers`.
    pub geom_bind_calls: Counter,
    /// Calls to `BufferCache::synchronize_buffer`.
    pub sync_buf_calls: Counter,
    /// Calls to `maxwell_3d_store_state_registers`.
    pub state_calls: Counter,
    /// Total registers written through `maxwell_3d_store_state_registers`.
    pub state_regs: Counter,
    /// Unlent `nx2_render_view::Writes::pack_into` calls.
    pub pack_calls: Counter,
    /// `pack_into` calls with 0 register words.
    pub pack_w0: Counter,
    /// `pack_into` calls with 1 register word.
    pub pack_w1: Counter,
    /// `pack_into` calls with 2 register words.
    pub pack_w2: Counter,
    /// `pack_into` calls with 3-4 register words.
    pub pack_w3_4: Counter,
    /// `pack_into` calls with 5 or more register words.
    pub pack_w5p: Counter,
}

impl DrawsCounters {
    const fn new() -> Self {
        Self {
            cb_multi_calls: Counter::new(),
            cb_multi_bytes: Counter::new(),
            cb_multi_fast: Counter::new(),
            cb_multi_fallback: Counter::new(),
            gpu_wr_chk: Counter::new(),
            gpu_wr_hit: Counter::new(),
            ubo_begin_calls: Counter::new(),
            ubo_begin_reset_no_keeps: Counter::new(),
            ubo_begin_reset_sync: Counter::new(),
            ubo_begin_reset_host: Counter::new(),
            ubo_begin_reset_other: Counter::new(),
            ubo_begin_reset_ext_cpu: Counter::new(),
            ubo_begin_reset_frame: Counter::new(),
            ubo_bind_keep: Counter::new(),
            ubo_bind_direct_memo: Counter::new(),
            ubo_bind_direct_zero_copy: Counter::new(),
            ubo_bind_inline_ring: Counter::new(),
            ubo_bind_full: Counter::new(),
            geom_bind_calls: Counter::new(),
            sync_buf_calls: Counter::new(),
            state_calls: Counter::new(),
            state_regs: Counter::new(),
            pack_calls: Counter::new(),
            pack_w0: Counter::new(),
            pack_w1: Counter::new(),
            pack_w2: Counter::new(),
            pack_w3_4: Counter::new(),
            pack_w5p: Counter::new(),
        }
    }
}

/// `graphics` thread (front worker spin/poll, 3D fast/slow dispatch, macros) counters.
pub struct FrontCounters {
    /// Total calls to `front::Worker::wait_job_or_word`.
    pub poll_enter: Counter,
    /// Calls that entered the active fast-poll spin loop.
    pub fast_poll_enter: Counter,
    /// Total inner `try_recv` spin iterations executed in fast-poll mode.
    pub spin_iters: Counter,
    /// Fast-poll waits resolved by an arriving job.
    pub woke_job: Counter,
    /// Fast-poll waits resolved by `semaphores.word_stored`.
    pub woke_word: Counter,
    /// Fast-poll waits resolved by a completed pending GPU tick.
    pub woke_tick: Counter,
    /// Fast-poll waits that spun until `poll_end` timeout.
    pub poll_timeout: Counter,
    /// `front_threed_inner` calls handled by the known non-executable state fast path.
    pub threed_fast: Counter,
    /// `front_threed_inner` calls skipped by `front_skips_loop_write`.
    pub threed_loop_skip: Counter,
    /// `front_threed_inner` calls handled by the fast `CONST_BUFFER_DATA` path.
    pub threed_cb_fast: Counter,
    /// `front_threed_inner` calls that fell through to `front_threed_slow`.
    pub threed_slow: Counter,
    /// Calls to `maxwell_3d_process_macro`.
    pub macro_calls: Counter,
}

impl FrontCounters {
    const fn new() -> Self {
        Self {
            poll_enter: Counter::new(),
            fast_poll_enter: Counter::new(),
            spin_iters: Counter::new(),
            woke_job: Counter::new(),
            woke_word: Counter::new(),
            woke_tick: Counter::new(),
            poll_timeout: Counter::new(),
            threed_fast: Counter::new(),
            threed_loop_skip: Counter::new(),
            threed_cb_fast: Counter::new(),
            threed_slow: Counter::new(),
            macro_calls: Counter::new(),
        }
    }
}

/// Per-second thread sleep/wait microsecond budgets across `front`, `draws`, and `GPURender`.
pub struct WaitsCounters {
    /// `graphics` (`front`) sleep time waiting for GPU-written command lists (us).
    pub front_list_us: Counter,
    /// `graphics` (`front`) sleep time waiting for a semaphore value released by draws (us).
    pub front_val_draws_us: Counter,
    /// `graphics` (`front`) sleep time waiting for a semaphore value written by the game (us).
    pub front_val_game_us: Counter,
    /// `graphics` (`front`) sleep time waiting for a syncpoint (us).
    pub front_syncpoint_us: Counter,
    /// `graphics` (`front`) sleep time waiting for picture/present pacing (us).
    pub front_picture_us: Counter,
    /// `graphics` (`front`) sleep time waiting for new guest work (us).
    pub front_work_us: Counter,
    /// `draws` (`back`) sleep time when both front and back sleep and card has pending waits (us).
    pub back_both_wait_us: Counter,
    /// `draws` (`back`) sleep time when both front and back sleep (us).
    pub back_both_us: Counter,
    /// `draws` (`back`) sleep time while front works and card has pending waits (us).
    pub back_front_wait_us: Counter,
    /// `draws` (`back`) sleep time while front works (us).
    pub back_front_us: Counter,
    /// `draws` wait time blocked on full `GPURender` ring or synchronous drain (us).
    pub follower_engine_wait_us: Counter,
    /// Number of `draws` waits on `GPURender`.
    pub follower_engine_wait_cnt: Counter,
    /// `GPURender` wait time blocked on empty ring waiting for `draws` (us).
    pub follower_render_wait_us: Counter,
    /// Number of `GPURender` waits on `draws`.
    pub follower_render_wait_cnt: Counter,
    /// Guest CPU `Reader::read_back` invocations that entered the slow path.
    pub read_back_calls: Counter,
    /// `Reader::read_back` areas that returned `preemtive = true` after draining.
    pub read_back_preempt: Counter,
    /// `Reader::read_back` areas already in-flight (`area.in_flight = true`).
    pub read_back_inflight: Counter,
    /// `Reader::read_back` areas that triggered a new download (`!preemtive && !in_flight`).
    pub read_back_new: Counter,
    /// `submit_read` calls that had to flush an unsubmitted scheduler tick.
    pub read_back_unsub: Counter,
    /// Time guest CPU spent waiting on host GPU in `Reader::read_back` (`card.wait`, us).
    pub read_back_gpu_wait_us: Counter,
    /// Time guest `core 0` spent in `Reader::read_back` `card.wait` (us).
    pub read_back_gpu_c0_us: Counter,
    /// Count of `core 0` `Reader::read_back` `card.wait` calls.
    pub read_back_gpu_c0_cnt: Counter,
    /// Time non-`core 0` guest threads spent in `Reader::read_back` `card.wait` (us).
    pub read_back_gpu_oth_us: Counter,
    /// Count of non-`core 0` `Reader::read_back` `card.wait` calls.
    pub read_back_gpu_oth_cnt: Counter,
    /// Time spent in `Reader::read_back` `card.wait` for unlent (non-drained) ticks (us).
    pub read_back_gpu_unlent_us: Counter,
    /// Time guest CPU spent holding/acquiring renderer lock in `Reader::read_back` (us).
    pub read_back_lock_us: Counter,
    /// `try_read_back_unlent` misses caused by owed GPU list words.
    pub rb_miss_owes: Counter,
    /// `try_read_back_unlent` misses caused by texture page-filter overlap.
    pub rb_miss_tex: Counter,
    /// `try_read_back_unlent` misses caused by pending CPU writes requiring drain.
    pub rb_miss_cpuw: Counter,
    /// `try_read_back_unlent` misses caused by no in-flight read download for the page.
    pub rb_miss_infl: Counter,
    /// `try_read_back_unlent` misses caused by an unsubmitted or overlapping read tick.
    pub rb_miss_unsub: Counter,
    /// `flush_query_results` invocations that waited on GPU fences.
    pub query_flush_calls: Counter,
    /// Time `draws` spent in `flush_query_results` waiting for host GPU fences (us).
    pub query_flush_wait_us: Counter,
    /// `PresentManager::get_render_frame` waits on previous frame's `present_done` tick.
    pub present_wait_cnt: Counter,
    /// Time spent in `PresentManager::get_render_frame` waiting on `present_done` (us).
    pub present_wait_us: Counter,
}

impl WaitsCounters {
    const fn new() -> Self {
        Self {
            front_list_us: Counter::new(),
            front_val_draws_us: Counter::new(),
            front_val_game_us: Counter::new(),
            front_syncpoint_us: Counter::new(),
            front_picture_us: Counter::new(),
            front_work_us: Counter::new(),
            back_both_wait_us: Counter::new(),
            back_both_us: Counter::new(),
            back_front_wait_us: Counter::new(),
            back_front_us: Counter::new(),
            follower_engine_wait_us: Counter::new(),
            follower_engine_wait_cnt: Counter::new(),
            follower_render_wait_us: Counter::new(),
            follower_render_wait_cnt: Counter::new(),
            read_back_calls: Counter::new(),
            read_back_preempt: Counter::new(),
            read_back_inflight: Counter::new(),
            read_back_new: Counter::new(),
            read_back_unsub: Counter::new(),
            read_back_gpu_wait_us: Counter::new(),
            read_back_gpu_c0_us: Counter::new(),
            read_back_gpu_c0_cnt: Counter::new(),
            read_back_gpu_oth_us: Counter::new(),
            read_back_gpu_oth_cnt: Counter::new(),
            read_back_gpu_unlent_us: Counter::new(),
            read_back_lock_us: Counter::new(),
            rb_miss_owes: Counter::new(),
            rb_miss_tex: Counter::new(),
            rb_miss_cpuw: Counter::new(),
            rb_miss_infl: Counter::new(),
            rb_miss_unsub: Counter::new(),
            query_flush_calls: Counter::new(),
            query_flush_wait_us: Counter::new(),
            present_wait_cnt: Counter::new(),
            present_wait_us: Counter::new(),
        }
    }
}

/// Global `RenderImageCache` counters.
pub static RENDER_IMG: RenderImgCounters = RenderImgCounters::new();
/// Global `GPURender` misc counters.
pub static RENDER_MISC: RenderMiscCounters = RenderMiscCounters::new();
/// Global `draws` thread counters.
pub static DRAWS: DrawsCounters = DrawsCounters::new();
/// Global `graphics` thread counters.
pub static FRONT: FrontCounters = FrontCounters::new();
/// Global inter-thread wait-time microsecond counters.
pub static WAITS: WaitsCounters = WaitsCounters::new();

static DYN_DIRTY_BITS: [AtomicU64; 256] = [const { AtomicU64::new(0) }; 256];
static FRONT_SLOW_METHODS: [AtomicU64; 4096] = [const { AtomicU64::new(0) }; 4096];
static PACK_REGS: [AtomicU64; 4096] = [const { AtomicU64::new(0) }; 4096];

/// Records which 3D register was packed into an unlent `nx2_render_view::Packet`.
#[inline]
pub fn note_pack_reg(reg: usize) {
    if reg < PACK_REGS.len() {
        PACK_REGS[reg].fetch_add(1, Ordering::Relaxed);
    }
}

/// Records which dirty-flag bits triggered `update_dynamic_states_impl`.
#[inline]
pub fn note_dyn_dirty_words(words: [u64; 4]) {
    for (w, mut bits) in words.into_iter().enumerate() {
        let base = w * 64;
        while bits != 0 {
            let lane = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            DYN_DIRTY_BITS[base + lane].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records which 3D method fell through to `front_threed_slow`.
#[inline]
pub fn note_front_slow_method(method: usize) {
    if method < FRONT_SLOW_METHODS.len() {
        FRONT_SLOW_METHODS[method].fetch_add(1, Ordering::Relaxed);
    }
}

/// Flushes a 1-second snapshot to stderr if at least 1000 ms have elapsed since the last flush.
///
/// Safe to call periodically from any thread; uses a lock-free CAS on `LAST_FLUSH_MS` so only one
/// caller prints per second.
#[inline]
pub fn maybe_flush() {
    if !enabled() {
        return;
    }
    let elapsed_ms = START.elapsed().as_millis() as u64;
    let prev = LAST_FLUSH_MS.load(Ordering::Relaxed);
    if elapsed_ms.saturating_sub(prev) < 1000 {
        return;
    }
    if LAST_FLUSH_MS
        .compare_exchange(prev, elapsed_ms, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    flush_inner(elapsed_ms);
}

/// Forces an immediate flush of any remaining counts (e.g. on shutdown).
pub fn flush_now() {
    if !enabled() {
        return;
    }
    let elapsed_ms = START.elapsed().as_millis() as u64;
    LAST_FLUSH_MS.store(elapsed_ms, Ordering::Relaxed);
    flush_inner(elapsed_ms);
}

fn flush_inner(elapsed_ms: u64) {
    let epoch_ms = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);

    let ri_draws = RENDER_IMG.draws.take();
    let ri_hit = RENDER_IMG.hit.take();
    let ri_miss = RENDER_IMG.miss.take();
    let ri_in_img = RENDER_IMG.inelig_has_images.take();
    let ri_in_sep = RENDER_IMG.inelig_sep_set.take();
    let ri_in_ztx = RENDER_IMG.inelig_zero_tex.take();
    let ri_in_tmm = RENDER_IMG.inelig_tex_mismatch.take();
    let ri_in_32e = RENDER_IMG.inelig_over32_elems.take();
    let ri_in_32h = RENDER_IMG.inelig_over32_handles.take();
    let ri_in_oth = RENDER_IMG.inelig_other.take();
    let ri_m_nc = RENDER_IMG.miss_no_cache.take();
    let ri_m_emp = RENDER_IMG.miss_empty_bucket.take();
    let ri_m_hl = RENDER_IMG.miss_hash_or_len.take();
    let ri_m_rem = RENDER_IMG.miss_removal_serial.take();
    let ri_m_scl = RENDER_IMG.miss_scale_epoch.take();
    let ri_m_it = RENDER_IMG.miss_image_table.take();
    let ri_m_ic = RENDER_IMG.miss_image_changes.take();
    let ri_m_st = RENDER_IMG.miss_sampler_table.take();
    let ri_m_sc = RENDER_IMG.miss_sampler_changes.take();
    let ri_m_gm = RENDER_IMG.miss_gpu_mem.take();
    let ri_m_hn = RENDER_IMG.miss_handles_ne.take();
    let ri_m_im = RENDER_IMG.miss_images_match.take();
    let ri_m_sm = RENDER_IMG.miss_samplers_match.take();
    let ri_m_ss = RENDER_IMG.miss_sampling_serial.take();

    let rm_dh = RENDER_MISC.def_handles_calls.take();
    let rm_dhi = RENDER_MISC.def_handles_inline.take();
    let rm_dhs = RENDER_MISC.def_handles_same_prev.take();
    let rm_dhc = RENDER_MISC.def_handles_cache_hit.take();
    let rm_pp = RENDER_MISC.prep_page_calls.take();
    let rm_ppr = RENDER_MISC.prep_page_rebuilds.take();
    let rm_urd = RENDER_MISC.ubo_res_draws.take();
    let rm_ure = RENDER_MISC.ubo_res_entries.take();
    let rm_ds = RENDER_MISC.dyn_state_calls.take();
    let rm_ds_skip = RENDER_MISC.dyn_state_fast_skip.take();
    let rm_ds_mesh = RENDER_MISC.dyn_state_mesh_block.take();
    let rm_ds_topo = RENDER_MISC.dyn_state_topo_block.take();
    let rm_ds_far = RENDER_MISC.dyn_state_far_block.take();
    let rm_ds_st = RENDER_MISC.dyn_state_stencil_block.take();
    let rm_ds_bl = RENDER_MISC.dyn_state_blend_block.take();
    let rm_ds_dir = RENDER_MISC.dyn_state_dirty_block.take();
    let rm_ds_rtd = RENDER_MISC.dyn_state_rt_dirty_block.take();
    let rm_rt = RENDER_MISC.rt_cfg_calls.take();
    let rm_rtd = RENDER_MISC.rt_cfg_dirty.take();

    let d_cb = DRAWS.cb_multi_calls.take();
    let d_cbb = DRAWS.cb_multi_bytes.take();
    let d_cbf = DRAWS.cb_multi_fast.take();
    let d_cbfb = DRAWS.cb_multi_fallback.take();
    let d_gwc = DRAWS.gpu_wr_chk.take();
    let d_gwh = DRAWS.gpu_wr_hit.take();
    let d_ub = DRAWS.ubo_begin_calls.take();
    let d_ub_nk = DRAWS.ubo_begin_reset_no_keeps.take();
    let d_ub_sy = DRAWS.ubo_begin_reset_sync.take();
    let d_ub_ho = DRAWS.ubo_begin_reset_host.take();
    let d_ub_ot = DRAWS.ubo_begin_reset_other.take();
    let d_ub_ec = DRAWS.ubo_begin_reset_ext_cpu.take();
    let d_ub_fr = DRAWS.ubo_begin_reset_frame.take();
    let d_uk = DRAWS.ubo_bind_keep.take();
    let d_udm = DRAWS.ubo_bind_direct_memo.take();
    let d_udz = DRAWS.ubo_bind_direct_zero_copy.take();
    let d_uir = DRAWS.ubo_bind_inline_ring.take();
    let d_uf = DRAWS.ubo_bind_full.take();
    let d_gb = DRAWS.geom_bind_calls.take();
    let d_sb = DRAWS.sync_buf_calls.take();
    let d_sc = DRAWS.state_calls.take();
    let d_sr = DRAWS.state_regs.take();
    let d_pc = DRAWS.pack_calls.take();
    let d_p0 = DRAWS.pack_w0.take();
    let d_p1 = DRAWS.pack_w1.take();
    let d_p2 = DRAWS.pack_w2.take();
    let d_p34 = DRAWS.pack_w3_4.take();
    let d_p5p = DRAWS.pack_w5p.take();

    let f_pe = FRONT.poll_enter.take();
    let f_fp = FRONT.fast_poll_enter.take();
    let f_si = FRONT.spin_iters.take();
    let f_wj = FRONT.woke_job.take();
    let f_ww = FRONT.woke_word.take();
    let f_wt = FRONT.woke_tick.take();
    let f_pt = FRONT.poll_timeout.take();
    let f_tf = FRONT.threed_fast.take();
    let f_tl = FRONT.threed_loop_skip.take();
    let f_tc = FRONT.threed_cb_fast.take();
    let f_ts = FRONT.threed_slow.take();
    let f_mc = FRONT.macro_calls.take();

    if (ri_draws | d_cb | d_ub | f_tf | f_pe) == 0 {
        return;
    }

    eprintln!(
        "[NX2_PROF epoch_ms={epoch_ms} up_ms={elapsed_ms}] render_img \
         draws={ri_draws} hit={ri_hit} miss={ri_miss} \
         inelig_img={ri_in_img} inelig_sep={ri_in_sep} inelig_ztex={ri_in_ztx} \
         inelig_tmm={ri_in_tmm} \
         inelig_32e={ri_in_32e} inelig_32h={ri_in_32h} inelig_oth={ri_in_oth} \
         m_nocache={ri_m_nc} m_empty={ri_m_emp} m_hashlen={ri_m_hl} m_rem={ri_m_rem} \
         m_scale={ri_m_scl} m_imgtbl={ri_m_it} m_imgchg={ri_m_ic} m_smptbl={ri_m_st} \
         m_smpchg={ri_m_sc} m_gpumem={ri_m_gm} m_hne={ri_m_hn} m_imgmatch={ri_m_im} \
         m_smpmatch={ri_m_sm} m_sampser={ri_m_ss}"
    );
    eprintln!(
        "[NX2_PROF epoch_ms={epoch_ms} up_ms={elapsed_ms}] render_misc \
         def_h={rm_dh} def_h_inline={rm_dhi} def_h_same_prev={rm_dhs} def_h_hit={rm_dhc} \
         prep_page={rm_pp} prep_rebuilds={rm_ppr} \
         ubo_res_draws={rm_urd} ubo_res_entries={rm_ure} \
         dyn_calls={rm_ds} dyn_skip={rm_ds_skip} dyn_mesh={rm_ds_mesh} dyn_topo={rm_ds_topo} \
         dyn_far={rm_ds_far} dyn_stencil={rm_ds_st} dyn_blend={rm_ds_bl} \
         dyn_dirty={rm_ds_dir} dyn_rt_dirty={rm_ds_rtd} \
         rt_cfg={rm_rt} rt_dirty={rm_rtd}"
    );
    eprintln!(
        "[NX2_PROF epoch_ms={epoch_ms} up_ms={elapsed_ms}] draws \
         cb_multi={d_cb} cb_bytes={d_cbb} cb_fast={d_cbf} cb_fb={d_cbfb} \
         gpu_wr_chk={d_gwc} gpu_wr_hit={d_gwh} \
         ubo_begin={d_ub} ub_nk={d_ub_nk} ub_sync={d_ub_sy} ub_host={d_ub_ho} \
         ub_oth={d_ub_ot} ub_extcpu={d_ub_ec} ub_frame={d_ub_fr} \
         ubo_keep={d_uk} ubo_memo={d_udm} ubo_zcopy={d_udz} ubo_inline={d_uir} ubo_full={d_uf} \
         geom_binds={d_gb} sync_buf={d_sb} state_calls={d_sc} state_regs={d_sr} \
         pack={d_pc} p0={d_p0} p1={d_p1} p2={d_p2} p3_4={d_p34} p5p={d_p5p}"
    );
    let w_fl = WAITS.front_list_us.take();
    let w_fvd = WAITS.front_val_draws_us.take();
    let w_fvg = WAITS.front_val_game_us.take();
    let w_fs = WAITS.front_syncpoint_us.take();
    let w_fp = WAITS.front_picture_us.take();
    let w_fw = WAITS.front_work_us.take();
    let w_bbw = WAITS.back_both_wait_us.take();
    let w_bb = WAITS.back_both_us.take();
    let w_bfw = WAITS.back_front_wait_us.take();
    let w_bf = WAITS.back_front_us.take();
    let w_few = WAITS.follower_engine_wait_us.take();
    let w_fewc = WAITS.follower_engine_wait_cnt.take();
    let w_frw = WAITS.follower_render_wait_us.take();
    let w_frwc = WAITS.follower_render_wait_cnt.take();
    let w_rbc = WAITS.read_back_calls.take();
    let w_rbp = WAITS.read_back_preempt.take();
    let w_rbi = WAITS.read_back_inflight.take();
    let w_rbn = WAITS.read_back_new.take();
    let w_rbu = WAITS.read_back_unsub.take();
    let w_rbg = WAITS.read_back_gpu_wait_us.take();
    let w_rbg0 = WAITS.read_back_gpu_c0_us.take();
    let w_rbg0c = WAITS.read_back_gpu_c0_cnt.take();
    let w_rbgo = WAITS.read_back_gpu_oth_us.take();
    let w_rbgoc = WAITS.read_back_gpu_oth_cnt.take();
    let w_rbgu = WAITS.read_back_gpu_unlent_us.take();
    let w_rbl = WAITS.read_back_lock_us.take();
    let w_rmo = WAITS.rb_miss_owes.take();
    let w_rmt = WAITS.rb_miss_tex.take();
    let w_rmc = WAITS.rb_miss_cpuw.take();
    let w_rmi = WAITS.rb_miss_infl.take();
    let w_rmu = WAITS.rb_miss_unsub.take();
    let w_qfc = WAITS.query_flush_calls.take();
    let w_qfw = WAITS.query_flush_wait_us.take();
    let w_pwc = WAITS.present_wait_cnt.take();
    let w_pw = WAITS.present_wait_us.take();

    eprintln!(
        "[NX2_PROF epoch_ms={epoch_ms} up_ms={elapsed_ms}] front \
         poll_enter={f_pe} fast_poll={f_fp} spin_iters={f_si} \
         woke_job={f_wj} woke_word={f_ww} woke_tick={f_wt} poll_timeout={f_pt} \
         threed_fast={f_tf} threed_loop_skip={f_tl} threed_cb_fast={f_tc} \
         threed_slow={f_ts} macro_calls={f_mc}"
    );
    eprintln!(
        "[NX2_PROF epoch_ms={epoch_ms} up_ms={elapsed_ms}] waits \
         f_list_us={w_fl} f_vdraw_us={w_fvd} f_vgame_us={w_fvg} f_sync_us={w_fs} \
         f_pic_us={w_fp} f_work_us={w_fw} \
         b_both_w_us={w_bbw} b_both_us={w_bb} b_front_w_us={w_bfw} b_front_us={w_bf} \
         fol_eng_us={w_few} fol_eng_cnt={w_fewc} fol_ren_us={w_frw} fol_ren_cnt={w_frwc} \
         rb_cnt={w_rbc} rb_pre={w_rbp} rb_inf={w_rbi} rb_new={w_rbn} rb_unsub={w_rbu} rb_gpu_us={w_rbg} rb_g0_us={w_rbg0} rb_g0_cnt={w_rbg0c} rb_go_us={w_rbgo} rb_go_cnt={w_rbgoc} rb_gu_us={w_rbgu} rb_lock_us={w_rbl} \
         rbm_owes={w_rmo} rbm_tex={w_rmt} rbm_cpuw={w_rmc} rbm_infl={w_rmi} rbm_unsub={w_rmu} \
         qf_cnt={w_qfc} qf_wait_us={w_qfw} pw_cnt={w_pwc} pw_us={w_pw}"
    );

    let mut top_dyn = [(0u64, 0usize); 6];
    for (idx, cell) in DYN_DIRTY_BITS.iter().enumerate() {
        let v = cell.swap(0, Ordering::Relaxed);
        if v > top_dyn[5].0 {
            top_dyn[5] = (v, idx);
            top_dyn.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        }
    }
    let dyn_parts: Vec<String> =
        top_dyn.iter().filter(|(v, _)| *v > 0).map(|(v, i)| format!("b{i}={v}")).collect();
    if !dyn_parts.is_empty() {
        eprintln!(
            "[NX2_PROF epoch_ms={epoch_ms} up_ms={elapsed_ms}] dyn_top {}",
            dyn_parts.join(" ")
        );
    }

    let mut top_slow = [(0u64, 0usize); 6];
    for (idx, cell) in FRONT_SLOW_METHODS.iter().enumerate() {
        let v = cell.swap(0, Ordering::Relaxed);
        if v > top_slow[5].0 {
            top_slow[5] = (v, idx);
            top_slow.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        }
    }
    let slow_parts: Vec<String> =
        top_slow.iter().filter(|(v, _)| *v > 0).map(|(v, i)| format!("m{i:03x}={v}")).collect();
    if !slow_parts.is_empty() {
        eprintln!(
            "[NX2_PROF epoch_ms={epoch_ms} up_ms={elapsed_ms}] front_slow_top {}",
            slow_parts.join(" ")
        );
    }

    let mut top_pack = [(0u64, 0usize); 8];
    for (idx, cell) in PACK_REGS.iter().enumerate() {
        let v = cell.swap(0, Ordering::Relaxed);
        if v > top_pack[7].0 {
            top_pack[7] = (v, idx);
            top_pack.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        }
    }
    let pack_parts: Vec<String> =
        top_pack.iter().filter(|(v, _)| *v > 0).map(|(v, i)| format!("r{i:03x}={v}")).collect();
    if !pack_parts.is_empty() {
        eprintln!(
            "[NX2_PROF epoch_ms={epoch_ms} up_ms={elapsed_ms}] pack_top {}",
            pack_parts.join(" ")
        );
    }
}
