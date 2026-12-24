// Guest memory as one array that begins at `BASE`.
#pragma once
#include <cstring>
#include <vector>
#include "common/common_types.h"
namespace Core::Memory {
class Memory {
public:
    static constexpr u64 BASE = 0x10000;
    std::vector<u8> data = std::vector<u8>(1 << 20);
    void ReadBlockUnsafe(u64 at, void* out, u64 size) { std::memcpy(out, &data[at - BASE], size); }
    void WriteBlockUnsafe(u64 at, const void* in, u64 size) { std::memcpy(&data[at - BASE], in, size); }
};
} // namespace Core::Memory
