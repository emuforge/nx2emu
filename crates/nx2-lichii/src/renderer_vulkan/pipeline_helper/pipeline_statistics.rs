//! `video_core/renderer_vulkan/pipeline_statistics` (.h and .cpp) of Lichii.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use std::sync::{Mutex, PoisonError};

use ash::vk;

use crate::shader_environment::log::log_info;
use crate::vulkan_common::vulkan_device::Device;

fn get_uint64(statistic: &vk::PipelineExecutableStatisticKHR<'_>) -> u64 {
    // SAFETY: the format says which member the driver wrote.
    unsafe {
        match statistic.format {
            vk::PipelineExecutableStatisticFormatKHR::INT64 => statistic.value.i64 as u64,
            vk::PipelineExecutableStatisticFormatKHR::UINT64 => statistic.value.u64,
            vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => statistic.value.f64 as u64,
            _ => 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Stats {
    code_size: u64,
    register_count: u64,
    sgpr_count: u64,
    vgpr_count: u64,
    branches_count: u64,
    basic_block_count: u64,
}

#[derive(Default)]
pub struct PipelineStatistics {
    collected_stats: Mutex<Vec<Stats>>,
}

impl PipelineStatistics {
    #[must_use]
    pub fn new(_device: &Device) -> Self {
        Self::default()
    }

    pub fn collect(&self, device: &Device, pipeline: vk::Pipeline) {
        let logical = device.get_logical();
        let properties =
            logical.get_pipeline_executable_properties_khr(pipeline).unwrap_or_default();
        for executable in 0..properties.len() as u32 {
            let statistics =
                logical
                    .get_pipeline_executable_statistics_khr(pipeline, executable)
                    .unwrap_or_default();
            if statistics.is_empty() {
                continue;
            }
            let mut stage_stats = Stats::default();
            for statistic in &statistics {
                let name = statistic.name_as_c_str().map_or(&b""[..], std::ffi::CStr::to_bytes);
                let value = match name {
                    b"Binary Size" | b"Code size" | b"Instruction Count" => {
                        &mut stage_stats.code_size
                    }
                    b"Register Count" => &mut stage_stats.register_count,
                    b"SGPRs" | b"numUsedSgprs" => &mut stage_stats.sgpr_count,
                    b"VGPRs" | b"numUsedVgprs" => &mut stage_stats.vgpr_count,
                    b"Branches" => &mut stage_stats.branches_count,
                    b"Basic Block Count" => &mut stage_stats.basic_block_count,
                    _ => continue,
                };
                *value = get_uint64(statistic);
            }
            self.collected_stats
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(stage_stats);
        }
    }

    pub fn report(&self) {
        let mut total = Stats::default();
        let num = {
            let collected = self.collected_stats.lock().unwrap_or_else(PoisonError::into_inner);
            for stats in &*collected {
                total.code_size += stats.code_size;
                total.register_count += stats.register_count;
                total.sgpr_count += stats.sgpr_count;
                total.vgpr_count += stats.vgpr_count;
                total.branches_count += stats.branches_count;
                total.basic_block_count += stats.basic_block_count;
            }
            collected.len() as f64
        };
        let report: String = [
            ("Code size:      ", total.code_size),
            ("Register count: ", total.register_count),
            ("SGPRs:          ", total.sgpr_count),
            ("VGPRs:          ", total.vgpr_count),
            ("Branches count: ", total.branches_count),
            ("Basic blocks:   ", total.basic_block_count),
        ]
        .into_iter()
        .filter(|(_, value)| *value > 0)
        .map(|(name, value)| format!("{name}{:9.3}\n", value as f64 / num))
        .collect();
        log_info!(
            "\nAverage pipeline statistics\n==========================================\n{report}\n"
        );
    }
}
