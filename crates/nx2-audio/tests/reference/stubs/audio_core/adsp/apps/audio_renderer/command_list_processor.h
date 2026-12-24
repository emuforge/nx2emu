// What a command sees of the mixer.
#pragma once
#include <span>
#include <string>
#include "common/common_types.h"
#include "common/logging.h"
#include "core/memory.h"
namespace AudioCore::ADSP::AudioRenderer {
class CommandListProcessor {
public:
    Core::Memory::Memory* memory{};
    std::span<s32> mix_buffers;
    u32 buffer_count{};
    u32 sample_count{};
    u32 target_sample_rate{};
};
} // namespace AudioCore::ADSP::AudioRenderer
