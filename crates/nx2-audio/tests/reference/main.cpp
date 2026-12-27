// Runs the reference's own formulas on made-up data, and prints each case with its numbers and what came out.
// `expected.txt` is what it printed, and `src/tests.rs` runs the same cases.
#include <bit>
#include <cstdio>
#include <map>
#include "audio_core/adsp/apps/audio_renderer/command_list_processor.h"
#include "audio_core/renderer/command/data_source/decode.h"
#include "audio_core/renderer/command/effect/biquad_filter.h"
#include "audio_core/renderer/command/effect/compressor.h"
#include "audio_core/renderer/command/effect/delay.h"
#include "audio_core/renderer/command/effect/i3dl2_reverb.h"
#include "audio_core/renderer/command/effect/light_limiter.h"
#include "audio_core/renderer/command/effect/reverb.h"
#include "audio_core/renderer/command/mix/depop_for_mix_buffers.h"
#include "audio_core/renderer/command/mix/mix_ramp.h"
#include "audio_core/renderer/command/mix/volume_ramp.h"
#include "audio_core/renderer/command/resample/downmix_6ch_to_2ch.h"
#include "audio_core/renderer/command/resample/upsample.h"
#include "audio_core/renderer/upsampler/upsampler_info.h"

using namespace AudioCore;
using namespace AudioCore::Renderer;
using ADSP::AudioRenderer::CommandListProcessor;
using Core::Memory::Memory;

constexpr u32 N = 240;

struct Noise {
    u32 x{1};
    s16 next() { x = x * 1103515245 + 12345; return static_cast<s16>(x >> 16); }
};

struct Sum {
    u64 hash{0xcbf29ce484222325};
    std::vector<s32> first;
    void add(s32 v) {
        for (int i = 0; i < 4; i++) { hash = (hash ^ (static_cast<u32>(v) >> (i * 8) & 0xff)) * 0x100000001b3; }
        if (v != 0 && first.size() < 4) { first.push_back(v); }
    }
    void print(const char* name, const std::vector<u32>& numbers) {
        std::printf("%s", name);
        for (u32 n : numbers) { std::printf(" %x", n); }
        std::printf(" = %016llx", static_cast<unsigned long long>(hash));
        for (s32 v : first) { std::printf(" %d", v); }
        std::printf("\n");
    }
};

u32 f(float v) { return std::bit_cast<u32>(v); }
u32 q(double v) { return static_cast<u32>(static_cast<s32>(v * 16384)); }

struct Wave { u32 start, end, loop, ends; s32 loops; u32 again[2], context; };

void voice(u32 format, u32 quality, u32 rate, u32 target, float pitch, u32 channels, u32 channel, u32 flags, u32 frames, std::vector<Wave> waves) {
    std::vector<u32> numbers{format, quality, rate, target, f(pitch), channels, channel, flags, frames, static_cast<u32>(waves.size())};
    for (auto& w : waves) { numbers.insert(numbers.end(), {w.start, w.end, w.loop, w.ends, static_cast<u32>(w.loops), w.again[0], w.again[1], w.context}); }
    Memory memory;
    Noise noise;
    for (u32 i = 0; i < 0x40000; i += 4) {
        const s16 a = noise.next(), b = noise.next();
        if (format == 5) {
            const float v = a / 30000.0f;
            std::memcpy(&memory.data[i], &v, 4);
        } else {
            std::memcpy(&memory.data[i], &a, 2);
            std::memcpy(&memory.data[i + 2], &b, 2);
            if (format == 6 && i % 8 == 0) { memory.data[i] &= 0x79; }
        }
    }
    for (u32 i = 0; i < 16; i++) { const s16 v = noise.next() / 16; std::memcpy(&memory.data[0x40000 + i * 2], &v, 2); }
    for (u32 i = 0; i < 4; i++) { const s16 v[3]{static_cast<s16>(0x10 * i + 3), noise.next(), noise.next()}; std::memcpy(&memory.data[0x50000 + i * 16], v, 6); }
    VoiceState state{};
    std::array<WaveBufferVersion2, 4> buffers{};
    for (u32 i = 0; i < waves.size(); i++) {
        auto& w = waves[i];
        buffers[i] = {.buffer = Memory::BASE + i * 0x10000, .context = w.context ? Memory::BASE + 0x50000 + i * 16 : 0, .buffer_size = 0x10000, .context_size = 6,
            .start_offset = w.start, .end_offset = w.end, .loop_start_offset = w.again[0], .loop_end_offset = w.again[1], .loop_count = w.loops, .loop = w.loop != 0, .stream_ended = w.ends != 0};
        state.wave_buffer_valid[i] = true;
    }
    Sum result;
    const u32 count = target / 200;
    for (u32 n = 0; n < frames; n++) {
        std::vector<s32> out(count);
        DecodeFromWaveBuffers(memory, {.sample_format = static_cast<SampleFormat>(format), .output = out, .voice_state = &state, .wave_buffers = buffers, .channel = static_cast<s8>(channel),
            .channel_count = static_cast<s8>(channels), .src_quality = static_cast<SrcQuality>(quality), .pitch = pitch, .source_sample_rate = rate, .target_sample_rate = target, .sample_count = count,
            .data_address = Memory::BASE + 0x40000, .data_size = 32, .IsVoicePlayedSampleCountResetAtLoopPointSupported = (flags & 1) != 0, .IsVoicePitchAndSrcSkippedSupported = (flags & 2) != 0});
        for (s32 v : out) { result.add(v); }
        result.add(static_cast<s32>(state.played_sample_count));
        result.add(static_cast<s32>(state.wave_buffers_consumed));
    }
    result.print("voice", numbers);
}

struct Mixer {
    std::vector<s32> lines;
    CommandListProcessor processor;
    Noise noise;
    explicit Mixer(u32 count, u32 samples = N) : lines(count * samples) { processor = {.memory = nullptr, .mix_buffers = lines, .buffer_count = count, .sample_count = samples, .target_sample_rate = 48000}; }
    void fill(u32 shift = 0) { for (s32& v : lines) { v = noise.next() * (1 << shift); } }
};

template <class Command>
void ramp(const char* name, u32 precision, float before, float volume) {
    Mixer mixer{2};
    mixer.fill(3);
    s32 last{};
    Command command{};
    command.precision = precision;
    command.input_index = 0;
    command.output_index = 1;
    command.prev_volume = before;
    command.volume = volume;
    if constexpr (requires { command.previous_sample; }) { command.previous_sample = reinterpret_cast<u64>(&last); } else { command.output_index = 0; }
    command.Process(mixer.processor);
    Sum result;
    for (s32 v : mixer.lines) { result.add(v); }
    result.add(last);
    result.print(name, {precision, f(before), f(volume)});
}

void filter(u32 way, std::array<float, 5> w) {
    Mixer mixer{1};
    VoiceState::BiquadFilterState state{};
    BiquadFilterCommand command{};
    const auto cut = [](float v) { return static_cast<s16>(std::clamp(v * 16384.0f, -32768.0f, 32767.0f)); };
    command.biquad.b = {cut(w[0]), cut(w[1]), cut(w[2])};
    command.biquad.a = {cut(w[3]), cut(w[4])};
    command.biquad_float.numerator = {w[0], w[1], w[2]};
    command.biquad_float.denominator = {w[3], w[4]};
    command.state = reinterpret_cast<u64>(&state);
    command.use_float_processing = way > 0;
    command.use_float_coefficients = way > 1;
    Sum result;
    for (int n = 0; n < 4; n++) {
        mixer.fill(2);
        command.Process(mixer.processor);
        for (s32 v : mixer.lines) { result.add(v); }
    }
    result.print("filter", {way, f(w[0]), f(w[1]), f(w[2]), f(w[3]), f(w[4])});
}

using Numbers = std::map<u32, u32>;

template <class Command, class State>
void effect(u32 kind, u32 channels, u32 state_at, u32 frames, Numbers begin, Numbers change) {
    std::array<u32, 40> numbers{};
    for (u32 i = 0; i < 6; i++) { reinterpret_cast<u8*>(numbers.data())[i] = i; reinterpret_cast<u8*>(numbers.data())[i + 6] = i; }
    numbers[3] = channels << 16 | 6;
    const auto put = [&](Numbers& from) { for (auto [at, v] : from) { if (at % 4) { reinterpret_cast<u8*>(numbers.data())[at] = v; } else { numbers[at / 4] = v; } } };
    put(begin);
    std::vector<u32> said{kind, frames};
    said.insert(said.end(), numbers.begin(), numbers.end());
    Mixer mixer{6};
    State state{};
    LightLimiterInfo::StatisticsInternal measured{};
    Command command{};
    for (u32 i = 0; i < channels; i++) { command.inputs[i] = i; command.outputs[i] = i; }
    command.state = reinterpret_cast<u64>(&state);
    command.effect_enabled = true;
    if constexpr (requires { command.long_size_pre_delay_supported; }) { command.long_size_pre_delay_supported = true; }
    if constexpr (requires { command.result_state; }) { command.result_state = reinterpret_cast<u64>(&measured); }
    Sum result;
    for (u32 n = 0; n < frames; n++) {
        if (n == 10) {
            put(change);
            said.insert(said.end(), numbers.begin(), numbers.end());
        }
        std::memcpy(&command.parameter, numbers.data(), sizeof(command.parameter));
        reinterpret_cast<u8*>(&command.parameter)[state_at] = n == 0 ? 0 : n == 10 ? 1 : 2;
        if constexpr (requires { command.parameter.statistics_reset_required; }) { command.parameter.statistics_reset_required = n == 0; }
        if (n < 6) { mixer.fill(kind == 9 ? 0 : 1); } else { std::ranges::fill(mixer.lines, 0); }
        command.Process(mixer.processor);
        for (u32 i = 0; i < channels * N; i++) { result.add(mixer.lines[i]); }
    }
    if constexpr (requires { command.result_state; }) {
        for (u32 i = 0; i < channels; i++) { result.add(f(measured.channel_max_sample[i])); result.add(f(measured.channel_compression_gain_min[i])); }
    }
    result.print("effect", said);
}

void sinks() {
    for (u32 count : {40u, 80u, 160u}) {
        Mixer mixer{1, count};
        UpsamplerInfo info{};
        std::vector<s32> out(N);
        std::array<s16, 6> inputs{};
        info.sample_count = N;
        info.input_count = 1;
        UpsampleCommand command{};
        command.samples_buffer = reinterpret_cast<u64>(out.data());
        command.inputs = reinterpret_cast<u64>(inputs.data());
        command.buffer_count = 1;
        command.source_sample_count = count;
        command.upsampler_info = reinterpret_cast<u64>(&info);
        Sum result;
        for (int n = 0; n < 4; n++) {
            mixer.fill(1);
            command.Process(mixer.processor);
            for (s32 v : out) { result.add(v); }
        }
        result.print("upsample", {count});
    }
    Mixer mixer{6};
    mixer.fill(2);
    DownMix6chTo2chCommand command{};
    command.inputs = command.outputs = {0, 1, 2, 3, 4, 5};
    const std::array<float, 4> w{1.0f, 0.707f, 0.251f, 0.707f};
    for (int i = 0; i < 4; i++) { command.down_mix_coeff[i] = w[i]; }
    command.Process(mixer.processor);
    Sum result;
    for (s32 v : mixer.lines) { result.add(v); }
    result.print("fold", {f(w[0]), f(w[1]), f(w[2]), f(w[3])});
    for (float decay : {0.96218872f, 0.94369507f}) {
        for (s32 left : {30000, -12345}) {
            Mixer mixer{1};
            mixer.fill();
            s32 buffer = left;
            DepopForMixBuffersCommand command{};
            command.input = 0;
            command.count = 1;
            command.decay = decay;
            command.depop_buffer = reinterpret_cast<u64>(&buffer);
            command.Process(mixer.processor);
            Sum result;
            for (s32 v : mixer.lines) { result.add(v); }
            result.add(buffer);
            result.print("fade", {f(decay), static_cast<u32>(left)});
        }
    }
}

int main() {
    const Wave once{0, 2000, 0, 0, 0, {0, 0}, 0}, end{100, 1500, 0, 1, 0, {0, 0}, 0};
    const Wave twice{20, 700, 1, 0, 2, {100, 400}, 1}, forever{3, 1000, 1, 0, -1, {33, 777}, 1};
    for (u32 quality : {0u, 1u, 2u}) {
        for (auto [rate, pitch] : {std::pair{48000u, 1.0f}, {32000u, 1.0f}, {48000u, 1.2f}, {44100u, 1.7f}, {11025u, 0.333f}}) {
            voice(2, quality, rate, 48000, pitch, 1, 0, 0, 24, {once, end});
        }
        voice(6, quality, 32000, 48000, 1.1f, 1, 0, 0, 40, {twice, once, forever});
        voice(6, quality, 48000, 32000, 1.0f, 1, 0, 1, 40, {end, forever});
    }
    voice(2, 0, 48000, 48000, 1.0f, 2, 1, 1, 30, {twice, end});
    voice(5, 0, 48000, 48000, 1.0f, 1, 0, 0, 30, {twice, end});
    voice(5, 1, 44100, 48000, 1.0f, 4, 3, 0, 30, {once, forever});
    voice(2, 0, 48000, 48000, 1.0f, 1, 0, 2, 12, {once});
    for (u32 precision : {15u, 23u}) {
        for (auto [a, b] : {std::pair{0.0f, 1.0f}, {0.5f, 0.5f}, {1.0f, 0.3f}, {0.123f, 0.0f}, {1.0f, 1.0f}, {2.5f, 2.4f}}) {
            ramp<MixRampCommand>("mix", precision, a, b);
            ramp<VolumeRampCommand>("volume", precision, a, b);
        }
    }
    for (u32 way : {0u, 1u, 2u}) {
        filter(way, {0.1f, 0.2f, 0.1f, 1.2f, -0.5f});
        filter(way, {0.9f, -1.7f, 0.9f, 1.6f, -0.8f});
    }
    for (u32 channels : {1u, 2u, 4u, 6u}) {
        effect<DelayCommand, DelayInfo::State>(3, channels, 0x34, 40, {{0x10, 100}, {0x14, 20}, {0x18, q(48000)}, {0x1c, q(0.8)}, {0x20, q(0.6)}, {0x24, q(0.5)}, {0x28, q(0.9)}, {0x2c, q(0.3)}, {0x30, q(0.4)}}, {{0x20, q(0.3)}, {0x2c, q(0.1)}});
        effect<ReverbCommand, ReverbInfo::State>(4, channels, 0x40, 60, {{0x10, q(48)}, {0x14, 1}, {0x18, q(0.7)}, {0x1c, q(10)}, {0x20, 1}, {0x24, q(0.8)}, {0x28, q(2.5)}, {0x2c, q(0.6)}, {0x30, q(0.5)}, {0x34, q(0.7)}, {0x38, q(0.8)}, {0x3c, q(0.9)}}, {{0x14, 3}, {0x20, 3}, {0x28, q(1.5)}});
        effect<I3dl2ReverbCommand, I3dl2ReverbInfo::State>(5, channels, 0x48, 60, {{0x14, 48000}, {0x18, f(-600)}, {0x1c, f(5000)}, {0x20, f(1.8f)}, {0x24, f(0.6f)}, {0x28, f(-500)}, {0x2c, f(-900)}, {0x30, f(200)}, {0x34, f(100)}, {0x38, f(0.007f)}, {0x3c, f(0.011f)}, {0x40, f(100)}, {0x44, f(0.8f)}}, {{0x20, f(1.0f)}, {0x40, f(60)}, {0x18, f(0)}});
        for (u32 mode : {0u, 1u}) {
            effect<LightLimiterVersion2Command, LightLimiterInfo::State>(7, channels, 0x40, 16, {{0x10, 48000}, {0x24, f(0.05f)}, {0x28, f(0.002f)}, {0x2c, f(0.4f)}, {0x30, f(1.3f)}, {0x34, f(0.95f)}, {0x38, 72}, {0x3c, 96}, {0x41, 1}, {0x43, mode}}, {});
        }
        effect<CompressorCommand, CompressorInfo::State>(9, channels, 0x34, 16, {{0x10, 48000}, {0x14, f(70)}, {0x18, f(4)}, {0x24, f(0.01f)}, {0x28, f(0.05f)}, {0x2c, f(0.001f)}, {0x30, f(1.5f)}, {0x35, 1}}, {{0x18, f(2)}});
    }
    sinks();
}
