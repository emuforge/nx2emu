//! L3 cache-domain and physical-core thread pinning for GPU and guest CPU threads.
//!
//! Ported from Lichii's `common/core_pinning.cpp` and `common/thread.cpp` (`PlanGpuThreadPinning`
//! and `PinCurrentThread`), extended on Linux to read L3 last-level cache domains from sysfs so
//! multi-CCD CPUs isolate the GPU pipeline and guest cores within a single L3 cache domain.

/// Physical cores of the fastest class needed before GPU pipeline threads are pinned.
pub const MIN_CORES_FOR_GPU_THREAD_PINNING: usize = 6;

/// Physical performance cores needed to give `GPURender` its own dedicated physical core.
pub const MIN_CORES_FOR_DEDICATED_RENDER_THREAD: usize = 8;

/// Physical performance cores needed within a single L3 cache domain before restricting guest CPU
/// and worker threads to that domain on a multi-CCD CPU (3 dedicated GPU cores, 6 guest CPU cores,
/// and 1 worker/video core = 10 physical cores). On 8+8 dual-CCD CPUs (such as Ryzen 9 5950X or
/// 7950X), keeping the 3 GPU threads together in CCD0 while allowing guest cores onto all 13
/// remaining physical cores matches Lichii's Linux behavior and avoids cramming 6 guest cores,
/// VulkanWorker, and video decode onto 5 physical cores.
pub const MIN_CORES_FOR_SINGLE_DOMAIN_GUEST: usize = 10;

/// Physical cores on a uniform SMT CPU (4 cores, 8 logical threads) where only the GPU back thread
/// gets a dedicated physical core while all other roles share the remaining three cores.
pub const CORES_FOR_GPU_BACK_CORE_PINNING: usize = 4;

/// One logical processor as reported by the host OS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogicalProcessor {
    /// OS logical CPU identifier passed to `sched_setaffinity`.
    pub id: u32,
    /// Physical core identifier, shared by SMT siblings of the same core.
    pub core: u32,
    /// Relative core speed class; higher is faster, equal on symmetric CPUs.
    pub efficiency_class: u8,
    /// Last-level (L3) cache domain identifier, shared by cores on the same CCD/cluster.
    pub cache_domain: u32,
}

/// Planned logical CPU masks for each emulator thread role.
///
/// Empty masks mean pinning is skipped for that role on the current host.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PinningPlan {
    /// Total physical performance cores available to the process.
    pub performance_cores: usize,
    /// Physical performance cores in the chosen L3 cache domain.
    pub domain_cores: usize,
    /// Logical CPUs for the GPU front (`graphics`) thread.
    pub front: Vec<u32>,
    /// Logical CPUs for the GPU back (`draws`) thread.
    pub back: Vec<u32>,
    /// Logical CPUs for the GPU render (`GPURender`) thread.
    pub render: Vec<u32>,
    /// Logical CPUs for guest CPU cores and GPU worker threads (`VulkanWorker`).
    pub guest: Vec<u32>,
    /// Whether a multi-CCD CPU was narrowed to a single L3 cache domain.
    pub single_cache_domain: bool,
    /// Whether `GPURender` received its own dedicated physical core.
    pub render_core_dedicated: bool,
    /// Whether the 4-core SMT plan is active (dedicated physical core for GPU back only).
    pub back_core_reserved: bool,
}

/// Parses a Linux sysfs CPU list such as `"0-7,16-23"` or `"0,16"` into logical CPU IDs in order.
///
/// Returns an empty vector if the list is empty or malformed.
#[must_use]
pub fn parse_cpu_list(list: &str) -> Vec<u32> {
    let trimmed = list.trim_end_matches(['\n', '\r', ' ', '\t']);
    if trimmed.is_empty() {
        return Vec::new();
    }
    let mut cpus = Vec::new();
    for range in trimmed.split(',') {
        let (first, last) = match range.split_once('-') {
            Some((a, b)) => (a, b),
            None => (range, range),
        };
        let (Ok(first), Ok(last)) = (first.parse::<u32>(), last.parse::<u32>()) else {
            return Vec::new();
        };
        if last < first || last - first >= 4096 {
            return Vec::new();
        }
        for cpu in first..=last {
            cpus.push(cpu);
        }
    }
    cpus
}

/// Computes the GPU and guest CPU thread pinning plan from discovered host processors.
///
/// Follows Lichii's `PlanGpuThreadPinning`:
/// - Core 0 of the chosen domain is avoided for dedicated GPU threads because it handles most OS
///   interrupts; GPU front, back, and (with 8+ P-cores) render take cores 1, 2, and 3, keeping
///   their SMT siblings exclusive so no other emulator thread shares their physical core.
/// - On multi-CCD CPUs, GPU front, back, and render are always placed together in the largest L3
///   cache domain (tie-breaking to CCD0) so `split::ring` and `RenderFollower` avoid cross-CCD
///   traffic. Guest cores and GPU workers stay off those dedicated GPU cores and their SMT
///   siblings, and are only narrowed to the single L3 domain when that domain has at least
///   [`MIN_CORES_FOR_SINGLE_DOMAIN_GUEST`] (10) physical performance cores (so 6 guest cores plus
///   VulkanWorker/video decode are never crammed onto 5 physical cores on 8+8 dual-CCD CPUs,
///   matching Lichii's Linux policy).
/// - On 4-core / 8-thread uniform SMT CPUs, GPU back gets physical core 1 and the remaining roles
///   share the other three cores.
/// - On smaller or non-SMT 4-core CPUs, returns an empty plan (no-op).
#[must_use]
pub fn plan_gpu_thread_pinning(processors: &[LogicalProcessor]) -> PinningPlan {
    let mut plan = PinningPlan::default();
    let Some(fastest) = processors.iter().map(|p| p.efficiency_class).max() else {
        return plan;
    };

    let mut cores: Vec<u32> =
        processors.iter().filter(|p| p.efficiency_class == fastest).map(|p| p.core).collect();
    cores.sort_unstable();
    cores.dedup();
    plan.performance_cores = cores.len();
    plan.domain_cores = cores.len();

    if cores.len() == CORES_FOR_GPU_BACK_CORE_PINNING {
        let uniform = processors.iter().all(|p| p.efficiency_class == fastest);
        let smt =
            cores.iter().all(|&core| processors.iter().filter(|p| p.core == core).count() == 2);
        if !uniform || !smt {
            return plan;
        }
        let back_core = cores[1];
        for p in processors {
            if p.core == back_core {
                plan.back.push(p.id);
            } else {
                plan.front.push(p.id);
                plan.render.push(p.id);
                plan.guest.push(p.id);
            }
        }
        plan.back_core_reserved = true;
        return plan;
    }

    if cores.len() < MIN_CORES_FOR_GPU_THREAD_PINNING {
        return plan;
    }

    let mut domains: Vec<u32> = processors
        .iter()
        .filter(|p| p.efficiency_class == fastest)
        .map(|p| p.cache_domain)
        .collect();
    domains.sort_unstable();
    domains.dedup();

    let mut restrict_domain = false;
    let mut chosen_domain = 0u32;
    let mut best_domain_cores: Vec<u32> = Vec::new();
    if domains.len() >= 2 {
        for domain in domains {
            let mut domain_cores: Vec<u32> = processors
                .iter()
                .filter(|p| p.efficiency_class == fastest && p.cache_domain == domain)
                .map(|p| p.core)
                .collect();
            domain_cores.sort_unstable();
            domain_cores.dedup();
            // Prefer the domain with the most physical cores, tie-breaking by lowest domain ID.
            if domain_cores.len() > best_domain_cores.len() {
                best_domain_cores = domain_cores;
                chosen_domain = domain;
            }
        }
        if best_domain_cores.len() >= MIN_CORES_FOR_SINGLE_DOMAIN_GUEST {
            cores = best_domain_cores.clone();
            plan.domain_cores = cores.len();
            plan.single_cache_domain = true;
            restrict_domain = true;
        }
    }

    let dedicate_render = cores.len() >= MIN_CORES_FOR_DEDICATED_RENDER_THREAD;
    let min_gpu_cores = if dedicate_render { 4 } else { 3 };
    let gpu_cores = if !restrict_domain && best_domain_cores.len() >= min_gpu_cores {
        &best_domain_cores
    } else {
        &cores
    };

    let front_core = gpu_cores[1];
    let back_core = gpu_cores[2];
    let render_core = dedicate_render.then(|| gpu_cores[3]);
    plan.render_core_dedicated = dedicate_render;

    for p in processors {
        if p.efficiency_class != fastest {
            continue;
        }
        if restrict_domain && p.cache_domain != chosen_domain {
            continue;
        }
        if p.core == front_core {
            plan.front.push(p.id);
        } else if p.core == back_core {
            plan.back.push(p.id);
        } else if render_core == Some(p.core) {
            plan.render.push(p.id);
        } else {
            plan.guest.push(p.id);
        }
    }
    if !dedicate_render {
        plan.render = plan.guest.clone();
    }
    plan
}

/// Pins the current thread to the dedicated GPU front (`graphics`) physical core on the primary
/// L3 cache domain.
pub fn pin_gpu_front() {
    #[cfg(target_os = "linux")]
    linux::apply(|plan| &plan.front);
}

/// Pins the current thread to the dedicated GPU back (`draws`) physical core on the primary L3
/// cache domain.
pub fn pin_gpu_back() {
    #[cfg(target_os = "linux")]
    linux::apply(|plan| &plan.back);
}

/// Pins the current thread to the dedicated `GPURender` physical core on the primary L3 cache
/// domain (or shares the guest mask on CPUs with fewer than 8 performance cores).
pub fn pin_gpu_render() {
    #[cfg(target_os = "linux")]
    linux::apply(|plan| &plan.render);
}

/// Pins the current `VulkanWorker` thread off the dedicated GPU physical cores, matching Lichii's
/// `vk_scheduler.cpp` (`PinnedRole::GuestCore`).
pub fn pin_vulkan_worker() {
    #[cfg(target_os = "linux")]
    linux::apply(|plan| &plan.guest);
}

/// Pins a guest CPU core thread off the dedicated GPU physical cores and their SMT siblings,
/// staying inside the primary L3 cache domain on 8+ core CCDs (matching Lichii's `cpu_manager.cpp`).
pub fn pin_cpu_core(core_index: usize) {
    let _ = core_index;
    #[cfg(target_os = "linux")]
    linux::apply(|plan| &plan.guest);
}

#[cfg(target_os = "linux")]
mod linux {
    use std::fs;
    use std::sync::OnceLock;

    use rustix::thread::{CpuSet, sched_getaffinity, sched_setaffinity};

    use super::{LogicalProcessor, PinningPlan, parse_cpu_list, plan_gpu_thread_pinning};

    static PLAN: OnceLock<PinningPlan> = OnceLock::new();

    fn read_u32(path: &str) -> Option<u32> {
        fs::read_to_string(path).ok()?.trim().parse::<u32>().ok()
    }

    fn read_cpu_list_file(path: &str) -> Vec<u32> {
        fs::read_to_string(path).map(|text| parse_cpu_list(&text)).unwrap_or_default()
    }

    fn read_physical_core_id(cpu: usize) -> Option<u32> {
        let siblings = read_cpu_list_file(&format!(
            "/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
        ));
        if let Some(&min_sibling) = siblings.iter().min() {
            return Some(min_sibling);
        }
        let core = read_u32(&format!("/sys/devices/system/cpu/cpu{cpu}/topology/core_id"))?;
        let pkg =
            read_u32(&format!("/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id"))?;
        Some((pkg << 16) | core)
    }

    fn read_l3_cache_domain(cpu: usize) -> u32 {
        let idx3_level = read_u32(&format!("/sys/devices/system/cpu/cpu{cpu}/cache/index3/level"));
        if idx3_level == Some(3) || idx3_level.is_none() {
            let list = read_cpu_list_file(&format!(
                "/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list"
            ));
            if let Some(&min_cpu) = list.iter().min() {
                return min_cpu;
            }
        }
        for index in 0..8 {
            if index == 3 {
                continue;
            }
            if read_u32(&format!("/sys/devices/system/cpu/cpu{cpu}/cache/index{index}/level"))
                == Some(3)
            {
                let list = read_cpu_list_file(&format!(
                    "/sys/devices/system/cpu/cpu{cpu}/cache/index{index}/shared_cpu_list"
                ));
                if let Some(&min_cpu) = list.iter().min() {
                    return min_cpu;
                }
            }
        }
        0
    }

    pub(super) fn discover_processors() -> Vec<LogicalProcessor> {
        let Ok(allowed) = sched_getaffinity(None) else {
            return Vec::new();
        };
        let mut efficiency = CpuSet::new();
        for cpu in read_cpu_list_file("/sys/devices/cpu_atom/cpus") {
            let idx = cpu as usize;
            if idx < CpuSet::MAX_CPU {
                efficiency.set(idx);
            }
        }

        let mut processors = Vec::new();
        for cpu in 0..CpuSet::MAX_CPU {
            if !allowed.is_set(cpu) {
                continue;
            }
            let Some(core) = read_physical_core_id(cpu) else {
                return Vec::new();
            };
            let cache_domain = read_l3_cache_domain(cpu);
            let capacity = read_u32(&format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity"))
                .unwrap_or(if efficiency.is_set(cpu) { 512 } else { 1024 });
            processors.push(LogicalProcessor {
                id: cpu as u32,
                core,
                efficiency_class: (capacity.min(1024) >> 3) as u8,
                cache_domain,
            });
        }
        processors
    }

    fn pinning_plan() -> &'static PinningPlan {
        PLAN.get_or_init(|| plan_gpu_thread_pinning(&discover_processors()))
    }

    pub(super) fn apply(select: impl FnOnce(&PinningPlan) -> &[u32]) {
        let cpus = select(pinning_plan());
        if cpus.is_empty() {
            return;
        }
        let mut set = CpuSet::new();
        let mut any = false;
        for &cpu in cpus {
            let idx = cpu as usize;
            if idx < CpuSet::MAX_CPU {
                set.set(idx);
                any = true;
            }
        }
        if any {
            let _ = sched_setaffinity(None, &set);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symmetric_smt(cores_per_ccd: u32, ccds: u32) -> Vec<LogicalProcessor> {
        let total_cores = cores_per_ccd * ccds;
        let mut procs = Vec::new();
        for c in 0..total_cores {
            let domain = (c / cores_per_ccd) * cores_per_ccd;
            procs.push(LogicalProcessor {
                id: c,
                core: c,
                efficiency_class: 128,
                cache_domain: domain,
            });
        }
        for c in 0..total_cores {
            let domain = (c / cores_per_ccd) * cores_per_ccd;
            procs.push(LogicalProcessor {
                id: total_cores + c,
                core: c,
                efficiency_class: 128,
                cache_domain: domain,
            });
        }
        procs
    }

    #[test]
    fn parse_cpu_list_handles_ranges_singles_and_invalid_input() {
        assert_eq!(parse_cpu_list("0-3,8,10-11\n"), vec![0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(parse_cpu_list("0,16"), vec![0, 16]);
        assert_eq!(
            parse_cpu_list("0-7,16-23"),
            vec![0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23]
        );
        assert!(parse_cpu_list("").is_empty());
        assert!(parse_cpu_list("5-2").is_empty());
        assert!(parse_cpu_list("0-a").is_empty());
    }

    #[test]
    fn dual_ccd_16_core_pins_gpu_on_ccd0_and_guest_across_remaining_13_cores() {
        let plan = plan_gpu_thread_pinning(&symmetric_smt(8, 2));
        assert!(!plan.single_cache_domain);
        assert!(plan.render_core_dedicated);
        assert_eq!(plan.performance_cores, 16);
        assert_eq!(plan.domain_cores, 16);
        assert_eq!(plan.front, vec![1, 17]);
        assert_eq!(plan.back, vec![2, 18]);
        assert_eq!(plan.render, vec![3, 19]);
        // 13 remaining physical cores * 2 SMT siblings = 26 logical CPUs (matching Lichii Linux).
        assert_eq!(plan.guest.len(), 26);
        assert!(plan.guest.contains(&0));
        assert!(plan.guest.contains(&8));
        assert!(plan.guest.contains(&24));
        // Guest CPUs never overlap any dedicated GPU core or its SMT sibling.
        for gpu in [&plan.front, &plan.back, &plan.render] {
            for cpu in gpu {
                assert!(!plan.guest.contains(cpu));
            }
        }
    }

    #[test]
    fn dual_ccd_24_core_narrows_all_roles_to_ccd0_when_domain_has_10_plus_cores() {
        let plan = plan_gpu_thread_pinning(&symmetric_smt(12, 2));
        assert!(plan.single_cache_domain);
        assert!(plan.render_core_dedicated);
        assert_eq!(plan.performance_cores, 24);
        assert_eq!(plan.domain_cores, 12);
        assert_eq!(plan.front, vec![1, 25]);
        assert_eq!(plan.back, vec![2, 26]);
        assert_eq!(plan.render, vec![3, 27]);
        // 9 remaining physical cores in CCD0 * 2 SMT siblings = 18 logical CPUs.
        assert_eq!(plan.guest.len(), 18);
        assert!(!plan.guest.contains(&12));
        for gpu in [&plan.front, &plan.back, &plan.render] {
            for cpu in gpu {
                assert!(!plan.guest.contains(cpu));
            }
        }
    }

    #[test]
    fn dual_ccd_12_core_keeps_gpu_on_ccd0_and_guest_across_both_ccds() {
        let plan = plan_gpu_thread_pinning(&symmetric_smt(6, 2));
        assert!(!plan.single_cache_domain);
        assert!(plan.render_core_dedicated);
        assert_eq!(plan.front, vec![1, 13]);
        assert_eq!(plan.back, vec![2, 14]);
        assert_eq!(plan.render, vec![3, 15]);
        assert_eq!(plan.guest.len(), 18); // 9 remaining cores * 2 SMT threads
        assert!(plan.guest.contains(&6)); // CCD1 is available to guest cores
        assert!(!plan.guest.contains(&1));
        assert!(!plan.guest.contains(&13));
    }

    #[test]
    fn single_ccd_6_core_dedicates_front_and_back_and_shares_render_with_guest() {
        let plan = plan_gpu_thread_pinning(&symmetric_smt(6, 1));
        assert!(!plan.single_cache_domain);
        assert!(!plan.render_core_dedicated);
        assert_eq!(plan.front, vec![1, 7]);
        assert_eq!(plan.back, vec![2, 8]);
        assert_eq!(plan.render, plan.guest);
        assert_eq!(plan.guest, vec![0, 3, 4, 5, 6, 9, 10, 11]);
    }

    #[test]
    fn four_core_smt_reserves_back_core_and_smaller_cpus_are_noop() {
        let smt4 = plan_gpu_thread_pinning(&symmetric_smt(4, 1));
        assert!(smt4.back_core_reserved);
        assert_eq!(smt4.back, vec![1, 5]);
        assert_eq!(smt4.guest, vec![0, 2, 3, 4, 6, 7]);

        let nosmt4: Vec<LogicalProcessor> = (0..4)
            .map(|c| LogicalProcessor { id: c, core: c, efficiency_class: 128, cache_domain: 0 })
            .collect();
        let plan_nosmt4 = plan_gpu_thread_pinning(&nosmt4);
        assert!(
            plan_nosmt4.front.is_empty()
                && plan_nosmt4.back.is_empty()
                && plan_nosmt4.guest.is_empty()
        );

        let dual = plan_gpu_thread_pinning(&symmetric_smt(2, 1));
        assert!(dual.front.is_empty() && dual.back.is_empty() && dual.guest.is_empty());
    }

    #[test]
    fn hybrid_cpu_pins_only_to_performance_cores() {
        let mut procs = symmetric_smt(8, 1); // 8 P-cores (ids 0..15)
        for e in 0..8 {
            procs.push(LogicalProcessor {
                id: 16 + e,
                core: 8 + e,
                efficiency_class: 64,
                cache_domain: 0,
            });
        }
        let plan = plan_gpu_thread_pinning(&procs);
        assert!(plan.render_core_dedicated);
        assert_eq!(plan.front, vec![1, 9]);
        assert_eq!(plan.back, vec![2, 10]);
        assert_eq!(plan.render, vec![3, 11]);
        assert!(plan.guest.iter().all(|&id| id < 16));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_sysfs_discovery_produces_disjoint_plan_when_enough_cores() {
        let procs = linux::discover_processors();
        assert!(!procs.is_empty());
        let plan = plan_gpu_thread_pinning(&procs);
        if plan.performance_cores >= MIN_CORES_FOR_GPU_THREAD_PINNING {
            assert!(!plan.front.is_empty());
            assert!(!plan.back.is_empty());
            assert!(!plan.guest.is_empty());
            for cpu in &plan.front {
                assert!(!plan.back.contains(cpu));
                assert!(!plan.guest.contains(cpu));
            }
            for cpu in &plan.back {
                assert!(!plan.guest.contains(cpu));
            }
            if plan.render_core_dedicated {
                assert!(!plan.render.is_empty());
                for cpu in &plan.render {
                    assert!(!plan.front.contains(cpu));
                    assert!(!plan.back.contains(cpu));
                    assert!(!plan.guest.contains(cpu));
                }
            }
        }
    }
}
