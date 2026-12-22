#include <cstdint>
#include <pthread.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {

constexpr uint64_t pac_field_mask = 0x007F000000000000ULL;
constexpr unsigned pac_bit_shift = 48;
constexpr unsigned extension_bit_shift = 55;
constexpr int advice_dont_dump = 16;

struct KeyPair {
    uint64_t low;
    uint64_t high;
};

struct SecretKeyVault {
    KeyPair instruction_a;
    KeyPair instruction_b;
    KeyPair data_a;
    KeyPair data_b;
    KeyPair generic_a;
};

pthread_once_t vault_init_once = PTHREAD_ONCE_INIT;
const SecretKeyVault* secret_key_vault = nullptr;

void initialize_key_vault() {
    long raw_page_size = sysconf(_SC_PAGESIZE);
    size_t page_size = (raw_page_size > 0) ? static_cast<size_t>(raw_page_size) : 4096U;
    size_t total_size = page_size * 3U;

    void* guarded_region = mmap(nullptr, total_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (guarded_region == MAP_FAILED) {
        __builtin_trap();
    }

    auto* vault_page = static_cast<uint8_t*>(guarded_region) + page_size;
    if (mprotect(vault_page, page_size, PROT_READ | PROT_WRITE) != 0) {
        __builtin_trap();
    }

    auto* writable_vault = reinterpret_cast<SecretKeyVault*>(vault_page);
    arc4random_buf(writable_vault, sizeof(SecretKeyVault));

    madvise(vault_page, page_size, advice_dont_dump);
    if (mprotect(vault_page, page_size, PROT_READ) != 0) {
        __builtin_trap();
    }

    __atomic_store_n(&secret_key_vault, writable_vault, __ATOMIC_RELEASE);
}

inline const SecretKeyVault* get_key_vault() {
    const SecretKeyVault* vault = __atomic_load_n(&secret_key_vault, __ATOMIC_ACQUIRE);
    if (vault == nullptr) {
        pthread_once(&vault_init_once, initialize_key_vault);
        vault = __atomic_load_n(&secret_key_vault, __ATOMIC_ACQUIRE);
    }
    return vault;
}

inline uint64_t rotate_left(uint64_t value, unsigned shift) {
    return (value << shift) | (value >> (64U - shift));
}

inline uint64_t mix_round(uint64_t state, uint64_t input) {
    state ^= input;
    state *= 0xBF58476D1CE4E5B9ULL;
    state = rotate_left(state, 27U);
    state ^= state >> 31U;
    state *= 0x94D049BB133111EBULL;
    return state;
}

inline uint64_t compute_pac_hash(uint64_t canonical_pointer, uint64_t modifier, const KeyPair& key) {
    uint64_t state = key.low ^ 0x9E3779B97F4A7C15ULL;
    state = mix_round(state, canonical_pointer);
    state = mix_round(state, modifier ^ key.high);
    state = mix_round(state, rotate_left(canonical_pointer, 19U) ^ key.low);
    state = mix_round(state, rotate_left(modifier, 37U) ^ key.high);
    state ^= state >> 29U;
    return state;
}

inline uint64_t get_canonical_fill(uint64_t pointer) {
    uint64_t extension_bit = (pointer >> extension_bit_shift) & 1ULL;
    return extension_bit ? pac_field_mask : 0ULL;
}

inline uint64_t sign_pointer(uint64_t pointer, uint64_t modifier, const KeyPair& key) {
    uint64_t canonical_fill = get_canonical_fill(pointer);
    bool is_canonical = ((pointer & pac_field_mask) == canonical_fill);
    uint64_t canonical_pointer = (pointer & ~pac_field_mask) | canonical_fill;

    uint64_t digest = compute_pac_hash(canonical_pointer, modifier, key);
    uint64_t pac_bits = (digest >> 57U) & 0x7FULL;
    if (!is_canonical) {
        pac_bits ^= 0x40ULL;
    }

    return (pointer & ~pac_field_mask) | (pac_bits << pac_bit_shift);
}

inline uint64_t authenticate_pointer(uint64_t pointer, uint64_t modifier, const KeyPair& key, uint64_t error_code) {
    uint64_t canonical_fill = get_canonical_fill(pointer);
    uint64_t canonical_pointer = (pointer & ~pac_field_mask) | canonical_fill;

    uint64_t digest = compute_pac_hash(canonical_pointer, modifier, key);
    uint64_t expected_pac = (digest >> 57U) & 0x7FULL;
    uint64_t stored_pac = (pointer & pac_field_mask) >> pac_bit_shift;

    if (stored_pac == expected_pac) {
        return canonical_pointer;
    }

    uint64_t poisoned_fill = canonical_fill ^ (error_code << 53U);
    return (pointer & ~pac_field_mask) | poisoned_fill;
}

inline uint64_t strip_pointer(uint64_t pointer) {
    uint64_t canonical_fill = get_canonical_fill(pointer);
    return (pointer & ~pac_field_mask) | canonical_fill;
}

}

extern "C" {

uint64_t PACIA(uint64_t pointer, uint64_t modifier) {
    return sign_pointer(pointer, modifier, get_key_vault()->instruction_a);
}

uint64_t PACIB(uint64_t pointer, uint64_t modifier) {
    return sign_pointer(pointer, modifier, get_key_vault()->instruction_b);
}

uint64_t PACDA(uint64_t pointer, uint64_t modifier) {
    return sign_pointer(pointer, modifier, get_key_vault()->data_a);
}

uint64_t PACDB(uint64_t pointer, uint64_t modifier) {
    return sign_pointer(pointer, modifier, get_key_vault()->data_b);
}

uint64_t PACIZA(uint64_t pointer) {
    return sign_pointer(pointer, 0ULL, get_key_vault()->instruction_a);
}

uint64_t PACIZB(uint64_t pointer) {
    return sign_pointer(pointer, 0ULL, get_key_vault()->instruction_b);
}

uint64_t PACDZA(uint64_t pointer) {
    return sign_pointer(pointer, 0ULL, get_key_vault()->data_a);
}

uint64_t PACDZB(uint64_t pointer) {
    return sign_pointer(pointer, 0ULL, get_key_vault()->data_b);
}

uint64_t PACGA(uint64_t first_input, uint64_t second_input) {
    uint64_t digest = compute_pac_hash(first_input, second_input, get_key_vault()->generic_a);
    return digest & 0xFFFFFFFF00000000ULL;
}

uint64_t AUTIA(uint64_t pointer, uint64_t modifier) {
    return authenticate_pointer(pointer, modifier, get_key_vault()->instruction_a, 1ULL);
}

uint64_t AUTIB(uint64_t pointer, uint64_t modifier) {
    return authenticate_pointer(pointer, modifier, get_key_vault()->instruction_b, 2ULL);
}

uint64_t AUTDA(uint64_t pointer, uint64_t modifier) {
    return authenticate_pointer(pointer, modifier, get_key_vault()->data_a, 1ULL);
}

uint64_t AUTDB(uint64_t pointer, uint64_t modifier) {
    return authenticate_pointer(pointer, modifier, get_key_vault()->data_b, 2ULL);
}

uint64_t AUTIZA(uint64_t pointer) {
    return authenticate_pointer(pointer, 0ULL, get_key_vault()->instruction_a, 1ULL);
}

uint64_t AUTIZB(uint64_t pointer) {
    return authenticate_pointer(pointer, 0ULL, get_key_vault()->instruction_b, 2ULL);
}

uint64_t AUTDZA(uint64_t pointer) {
    return authenticate_pointer(pointer, 0ULL, get_key_vault()->data_a, 1ULL);
}

uint64_t AUTDZB(uint64_t pointer) {
    return authenticate_pointer(pointer, 0ULL, get_key_vault()->data_b, 2ULL);
}

uint64_t XPACI(uint64_t pointer) {
    return strip_pointer(pointer);
}

uint64_t XPACD(uint64_t pointer) {
    return strip_pointer(pointer);
}

}