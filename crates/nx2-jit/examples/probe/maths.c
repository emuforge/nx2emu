// Work for the probe, with single-precision floats and vectors: matrices, lengths, bounds, colors and calls by pointer.
// tools: clang-19 --target=aarch64-none-elf -O2 -ffreestanding -fno-math-errno -c maths.c,
//        ld.lld-19 -Ttext=0x1000 --section-start=.rodata=0x1480 -e work, llvm-objcopy-19 -O binary -j .text -j .rodata
#include <arm_neon.h>
typedef unsigned long long u64;
typedef unsigned int u32;

struct Body { float place[4]; float speed[4]; u32 kind; u32 color; };

static __attribute__((noinline)) void product(float32x4_t *to, const float32x4_t *a, const float32x4_t *b) {
    for (int n = 0; n < 4; n++) {
        float32x4_t row = vmulq_laneq_f32(a[0], b[n], 0);
        row = vfmaq_laneq_f32(row, a[1], b[n], 1);
        row = vfmaq_laneq_f32(row, a[2], b[n], 2);
        to[n] = vfmaq_laneq_f32(row, a[3], b[n], 3);
    }
}

static __attribute__((noinline)) float length(const float *v) {
    return __builtin_sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

static __attribute__((noinline)) void turn(float32x4_t *to, float angle) {
    float square = angle * angle;
    float sine = angle * (1.0f - square * (0.16666667f - square * 0.008333333f));
    float cosine = 1.0f - square * (0.5f - square * 0.041666668f);
    float all[16] = {cosine, sine, 0, 0, -sine, cosine, 0, 0, 0, 0, 1, 0, 0.01f, 0.02f, 0.03f, 1};
    for (int n = 0; n < 4; n++) to[n] = vld1q_f32(all + 4 * n);
}

static __attribute__((noinline)) void fall(struct Body *body) {
    body->speed[1] -= 0.1f;
    if (body->place[1] < 0) {
        body->place[1] = -body->place[1];
        body->speed[1] *= -0.8f;
    }
}

static __attribute__((noinline)) void pull(struct Body *body) {
    float away = length(body->place);
    if (away > 1.0f) {
        float by = 0.05f / away;
        for (int n = 0; n < 3; n++) body->speed[n] -= body->place[n] * by;
    }
}

static __attribute__((noinline)) void slow(struct Body *body) {
    vst1q_f32(body->speed, vmulq_n_f32(vld1q_f32(body->speed), 0.99f));
}

__attribute__((section(".text.first"))) void work(u64 *memory, u64 rounds) {
    // Small numbers as zero.
    __asm__ volatile("msr fpcr, %0" : : "r"(1ull << 24));
    struct Body *bodies = (struct Body *)(memory + 0x40);
    void (**moves)(struct Body *) = (void (**)(struct Body *))(memory + 0x10);
    moves[0] = fall;
    moves[1] = pull;
    moves[2] = slow;
    moves[3] = pull;
    for (int n = 0; n < 48; n++) {
        struct Body *body = &bodies[n];
        for (int m = 0; m < 3; m++) {
            body->place[m] = (float)((n * 7 + m * 13) % 32) - 11.0f;
            body->speed[m] = (float)((n * 5 + m * 3) % 16) * 0.125f - 1.0f;
        }
        body->place[3] = 1.0f;
        body->speed[3] = 0;
        body->kind = n % 4;
    }
    u64 sum = 0;
    float32x4_t view[4], step[4], next[4];
    turn(view, 0.3f);
    for (u64 round = 0; round < rounds; round++) {
        turn(step, (float)(round & 63) * 0.01f);
        product(next, view, step);
        float32x4_t low = vdupq_n_f32(1e9f), high = vdupq_n_f32(-1e9f);
        for (int n = 0; n < 48; n++) {
            struct Body *body = &bodies[n];
            moves[body->kind](body);
            float32x4_t place = vfmaq_n_f32(vld1q_f32(body->place), vld1q_f32(body->speed), 0.016f);
            vst1q_f32(body->place, vsetq_lane_f32(1.0f, place, 3));
            float32x4_t seen = vmulq_laneq_f32(next[0], place, 0);
            seen = vfmaq_laneq_f32(seen, next[1], place, 1);
            seen = vfmaq_laneq_f32(seen, next[2], place, 2);
            seen = vaddq_f32(seen, next[3]);
            low = vminq_f32(low, seen);
            high = vmaxq_f32(high, seen);
            uint16x4_t color = vqmovn_u32(vcvtq_u32_f32(vmulq_n_f32(vabsq_f32(seen), 16.0f)));
            uint8x8_t bytes = vqmovn_u16(vcombine_u16(color, color));
            body->color = vget_lane_u32(vreinterpret_u32_u8(bytes), 0);
            sum = sum * 31 + body->color;
        }
        sum += vaddvq_u32(vreinterpretq_u32_f32(vsubq_f32(high, low)));
        memory[1] = sum;
    }
    __builtin_trap();
}
