// Work for the probe, with integers only: bits, bytes, a list, a sort, calls and divisions.
// tools: clang-19 --target=aarch64-none-elf -O2 -ffreestanding -mgeneral-regs-only -fno-jump-tables -fno-vectorize
//        -fno-slp-vectorize -c work.c, ld.lld-19 -Ttext=0x1000 -e work, llvm-objcopy-19 -O binary -j .text
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned char u8;

struct Node { struct Node *next; u64 key; };

static __attribute__((noinline)) u64 check_sum(const u8 *data, u64 size) {
    u32 sum = ~0u;
    for (u64 n = 0; n < size; n++) {
        sum ^= data[n];
        for (int bit = 0; bit < 8; bit++) sum = sum >> 1 ^ (0xedb88320u & -(sum & 1));
    }
    return ~sum;
}

static __attribute__((noinline)) u64 bits(u64 x) {
    u64 sum = 0;
    while (x) {
        sum += __builtin_ctzll(x) * 3 + (x >> 7 & 0x1f);
        x &= x - 1;
    }
    return sum;
}

static __attribute__((noinline)) void sort(u32 *all, long count) {
    for (long n = 1; n < count; n++) {
        u32 now = all[n];
        long at = n;
        for (; at > 0 && all[at - 1] > now; at--) all[at] = all[at - 1];
        all[at] = now;
    }
}

static __attribute__((noinline)) u64 walk(const struct Node *node, u64 wanted) {
    u64 steps = 0;
    for (; node && node->key != wanted; node = node->next) steps++;
    return steps;
}

static __attribute__((noinline)) u64 calls(u64 n) {
    return n < 2 ? n : calls(n - 1) + calls(n - 2);
}

static __attribute__((noinline)) u64 text(char *out, u64 value) {
    u64 length = 0;
    do {
        out[length++] = '0' + value % 10;
        value /= 10;
    } while (value);
    return length;
}

__attribute__((section(".text.first"))) void work(u64 *memory, u64 rounds) {
    u64 random = 0x9e3779b97f4a7c15, sum = 0;
    struct Node *nodes = (struct Node *)(memory + 0x100);
    u32 *numbers = (u32 *)(memory + 0x400);
    for (u64 n = 0; n < 64; n++) {
        u64 to = n * 37 % 64;
        nodes[to].key = n;
        nodes[to].next = n < 63 ? &nodes[(n + 1) * 37 % 64] : 0;
    }
    for (u64 round = 0; round < rounds; round++) {
        for (u64 n = 0; n < 64; n++) {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            numbers[n] = random >> 20;
            sum += bits(random);
        }
        sum += check_sum((u8 *)numbers, 256);
        sort(numbers, 64);
        sum += walk(nodes, random & 63) + calls(12) + text((char *)memory + 64, random);
        memory[1] = sum;
    }
    __builtin_trap();
}
