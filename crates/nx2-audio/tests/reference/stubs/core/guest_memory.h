#pragma once
#include "core/memory.h"
namespace Core::Memory {
enum class GuestMemoryFlags { UnsafeRead };
// Ends with zeros, as the upstream reference asks for less ADPCM than it reads.
template <typename T, GuestMemoryFlags>
class CpuGuestMemory {
public:
    CpuGuestMemory(Memory& memory, u64 at, u64 count) : samples(count + 64) {
        const u64 rest = Memory::BASE + memory.data.size() - at;
        memory.ReadBlockUnsafe(at, samples.data(), std::min(rest, samples.size() * sizeof(T)));
    }
    T& operator[](u64 at) { return samples[at]; }
    T* data() { return samples.data(); }
private:
    std::vector<T> samples;
};
} // namespace Core::Memory
