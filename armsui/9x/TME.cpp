#include <cstdint>
#include <cstring>

namespace {

constexpr size_t stripe_count = 4096U;
constexpr size_t stripe_shift = 6U;
constexpr size_t max_read_entries = 1024U;
constexpr size_t max_write_entries = 512U;
constexpr uint32_t max_nesting_depth = 16U;

constexpr uint64_t lock_bit = 1ULL << 63U;
constexpr uint64_t invalid_version = lock_bit;

constexpr uint64_t status_retry = 1ULL << 15U;
constexpr uint64_t status_cancel = 1ULL << 16U;
constexpr uint64_t status_conflict = 1ULL << 17U;
constexpr uint64_t status_size_exceeded = 1ULL << 18U;
constexpr uint64_t status_nesting_exceeded = 1ULL << 19U;

struct alignas(64) StripeEntry {
    uint64_t value;
};

struct TransactionCheckpoint {
    uint64_t general_registers[12];
    uint64_t stack_pointer;
    uint64_t alignment_padding;
    uint64_t float_registers[8];
};

struct ReadEntry {
    uint32_t stripe_index;
    uint64_t version;
};

struct WriteEntry {
    uintptr_t address;
    uint8_t data[8];
    uint8_t byte_size;
};

struct TransactionContext {
    TransactionCheckpoint checkpoint;
    uint64_t snapshot_version;
    uint32_t nesting_depth;
    size_t read_count;
    size_t write_count;
    ReadEntry read_entries[max_read_entries];
    WriteEntry write_entries[max_write_entries];
};

StripeEntry stripe_table[stripe_count];
uint64_t global_version_clock = 0ULL;
thread_local TransactionContext thread_context = {};

inline uint32_t compute_stripe_index(uintptr_t address) {
    return static_cast<uint32_t>((address >> stripe_shift) & (stripe_count - 1U));
}

inline void release_acquired_locks(size_t acquired_count, const uint32_t* write_stripes, const uint64_t* saved_versions) {
    for (size_t index = 0; index < acquired_count; ++index) {
        __atomic_store_n(&stripe_table[write_stripes[index]].value, saved_versions[index], __ATOMIC_RELEASE);
    }
}

inline uint64_t find_saved_version(uint32_t stripe_index, size_t acquired_count, const uint32_t* write_stripes, const uint64_t* saved_versions) {
    for (size_t index = 0; index < acquired_count; ++index) {
        if (write_stripes[index] == stripe_index) {
            return saved_versions[index];
        }
    }
    return invalid_version;
}

}

extern "C" __attribute__((naked, visibility("hidden"))) void tme_restore_checkpoint(const TransactionCheckpoint* checkpoint, uint64_t status) {
    asm volatile(
        "ldp x19, x20, [x0, #0]\n"
        "ldp x21, x22, [x0, #16]\n"
        "ldp x23, x24, [x0, #32]\n"
        "ldp x25, x26, [x0, #48]\n"
        "ldp x27, x28, [x0, #64]\n"
        "ldp x29, x30, [x0, #80]\n"
        "ldr x9, [x0, #96]\n"
        "mov sp, x9\n"
        "ldp d8, d9, [x0, #112]\n"
        "ldp d10, d11, [x0, #128]\n"
        "ldp d12, d13, [x0, #144]\n"
        "ldp d14, d15, [x0, #160]\n"
        "mov x0, x1\n"
        "ret\n"
    );
}

namespace {

[[noreturn]] inline void abort_transaction(uint64_t status) {
    thread_context.nesting_depth = 0U;
    thread_context.read_count = 0U;
    thread_context.write_count = 0U;
    tme_restore_checkpoint(&thread_context.checkpoint, status);
    __builtin_unreachable();
}

inline void record_read_stripe(uint32_t stripe_index, uint64_t version) {
    for (size_t index = 0; index < thread_context.read_count; ++index) {
        if (thread_context.read_entries[index].stripe_index == stripe_index) {
            if (thread_context.read_entries[index].version != version) {
                abort_transaction(status_conflict | status_retry);
            }
            return;
        }
    }
    if (thread_context.read_count >= max_read_entries) {
        abort_transaction(status_size_exceeded);
    }
    thread_context.read_entries[thread_context.read_count++] = {stripe_index, version};
}

inline uint64_t transactional_read(const void* address, uint8_t byte_size) {
    if (thread_context.nesting_depth == 0U) {
        uint64_t direct_value = 0ULL;
        std::memcpy(&direct_value, address, byte_size);
        return direct_value;
    }

    uintptr_t start_address = reinterpret_cast<uintptr_t>(address);
    uintptr_t end_address = start_address + byte_size - 1U;
    uint32_t first_stripe = compute_stripe_index(start_address);
    uint32_t second_stripe = compute_stripe_index(end_address);

    uint64_t first_pre_version = __atomic_load_n(&stripe_table[first_stripe].value, __ATOMIC_ACQUIRE);
    if ((first_pre_version & lock_bit) != 0ULL || first_pre_version > thread_context.snapshot_version) {
        abort_transaction(status_conflict | status_retry);
    }

    uint64_t second_pre_version = first_pre_version;
    if (second_stripe != first_stripe) {
        second_pre_version = __atomic_load_n(&stripe_table[second_stripe].value, __ATOMIC_ACQUIRE);
        if ((second_pre_version & lock_bit) != 0ULL || second_pre_version > thread_context.snapshot_version) {
            abort_transaction(status_conflict | status_retry);
        }
    }

    uint8_t buffer[8] = {};
    asm volatile("" ::: "memory");
    std::memcpy(buffer, address, byte_size);
    asm volatile("" ::: "memory");

    uint64_t first_post_version = __atomic_load_n(&stripe_table[first_stripe].value, __ATOMIC_ACQUIRE);
    if (first_post_version != first_pre_version) {
        abort_transaction(status_conflict | status_retry);
    }
    if (second_stripe != first_stripe) {
        uint64_t second_post_version = __atomic_load_n(&stripe_table[second_stripe].value, __ATOMIC_ACQUIRE);
        if (second_post_version != second_pre_version) {
            abort_transaction(status_conflict | status_retry);
        }
    }

    record_read_stripe(first_stripe, first_pre_version);
    if (second_stripe != first_stripe) {
        record_read_stripe(second_stripe, second_pre_version);
    }

    for (size_t write_index = 0; write_index < thread_context.write_count; ++write_index) {
        const WriteEntry& entry = thread_context.write_entries[write_index];
        uintptr_t entry_start = entry.address;
        uintptr_t entry_end = entry_start + entry.byte_size;
        uintptr_t read_end = start_address + byte_size;
        uintptr_t overlap_start = (start_address > entry_start) ? start_address : entry_start;
        uintptr_t overlap_end = (read_end < entry_end) ? read_end : entry_end;
        if (overlap_start < overlap_end) {
            size_t overlap_length = static_cast<size_t>(overlap_end - overlap_start);
            size_t destination_offset = static_cast<size_t>(overlap_start - start_address);
            size_t source_offset = static_cast<size_t>(overlap_start - entry_start);
            std::memcpy(&buffer[destination_offset], &entry.data[source_offset], overlap_length);
        }
    }

    uint64_t result_value = 0ULL;
    std::memcpy(&result_value, buffer, byte_size);
    return result_value;
}

inline void transactional_write(void* address, uint64_t value, uint8_t byte_size) {
    if (thread_context.nesting_depth == 0U) {
        std::memcpy(address, &value, byte_size);
        return;
    }

    if (thread_context.write_count >= max_write_entries) {
        abort_transaction(status_size_exceeded);
    }

    WriteEntry& entry = thread_context.write_entries[thread_context.write_count++];
    entry.address = reinterpret_cast<uintptr_t>(address);
    entry.byte_size = byte_size;
    std::memcpy(entry.data, &value, byte_size);
}

}

extern "C" __attribute__((used, visibility("hidden"))) uint64_t tme_begin_transaction(const TransactionCheckpoint* checkpoint) {
    if (thread_context.nesting_depth == 0U) {
        thread_context.checkpoint = *checkpoint;
        thread_context.read_count = 0U;
        thread_context.write_count = 0U;
        thread_context.snapshot_version = __atomic_load_n(&global_version_clock, __ATOMIC_ACQUIRE);
        thread_context.nesting_depth = 1U;
        return 0ULL;
    }

    if (thread_context.nesting_depth >= max_nesting_depth) {
        abort_transaction(status_nesting_exceeded);
    }

    ++thread_context.nesting_depth;
    return 0ULL;
}

extern "C" {

__attribute__((naked)) uint64_t TSTART() {
    asm volatile(
        "sub sp, sp, #176\n"
        "stp x19, x20, [sp, #0]\n"
        "stp x21, x22, [sp, #16]\n"
        "stp x23, x24, [sp, #32]\n"
        "stp x25, x26, [sp, #48]\n"
        "stp x27, x28, [sp, #64]\n"
        "stp x29, x30, [sp, #80]\n"
        "add x9, sp, #176\n"
        "str x9, [sp, #96]\n"
        "stp d8, d9, [sp, #112]\n"
        "stp d10, d11, [sp, #128]\n"
        "stp d12, d13, [sp, #144]\n"
        "stp d14, d15, [sp, #160]\n"
        "mov x0, sp\n"
        "bl tme_begin_transaction\n"
        "ldp x29, x30, [sp, #80]\n"
        "add sp, sp, #176\n"
        "ret\n"
    );
}

void TCOMMIT() {
    if (thread_context.nesting_depth == 0U) {
        return;
    }
    if (thread_context.nesting_depth > 1U) {
        --thread_context.nesting_depth;
        return;
    }

    if (thread_context.write_count == 0U) {
        thread_context.nesting_depth = 0U;
        thread_context.read_count = 0U;
        return;
    }
    uint32_t write_stripes[max_write_entries * 2U];
    size_t raw_stripe_count = 0U;

    for (size_t index = 0; index < thread_context.write_count; ++index) {
        const WriteEntry& entry = thread_context.write_entries[index];
        uint32_t first_stripe = compute_stripe_index(entry.address);
        uint32_t second_stripe = compute_stripe_index(entry.address + entry.byte_size - 1U);
        write_stripes[raw_stripe_count++] = first_stripe;
        if (second_stripe != first_stripe) {
            write_stripes[raw_stripe_count++] = second_stripe;
        }
    }

    for (size_t index = 1; index < raw_stripe_count; ++index) {
        uint32_t key = write_stripes[index];
        size_t position = index;
        while (position > 0U && write_stripes[position - 1U] > key) {
            write_stripes[position] = write_stripes[position - 1U];
            --position;
        }
        write_stripes[position] = key;
    }

    size_t unique_stripe_count = 0U;
    for (size_t index = 0; index < raw_stripe_count; ++index) {
        if (unique_stripe_count == 0U || write_stripes[index] != write_stripes[unique_stripe_count - 1U]) {
            write_stripes[unique_stripe_count++] = write_stripes[index];
        }
    }
    uint64_t saved_versions[max_write_entries * 2U];
    size_t acquired_count = 0U;

    for (size_t index = 0; index < unique_stripe_count; ++index) {
        uint32_t stripe_index = write_stripes[index];
        uint64_t expected = __atomic_load_n(&stripe_table[stripe_index].value, __ATOMIC_RELAXED);
        if ((expected & lock_bit) != 0ULL) {
            release_acquired_locks(acquired_count, write_stripes, saved_versions);
            abort_transaction(status_conflict | status_retry);
        }
        uint64_t locked_value = expected | lock_bit;
        if (!__atomic_compare_exchange_n(&stripe_table[stripe_index].value, &expected, locked_value, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            release_acquired_locks(acquired_count, write_stripes, saved_versions);
            abort_transaction(status_conflict | status_retry);
        }
        saved_versions[acquired_count++] = expected;
    }
    uint64_t commit_version = __atomic_add_fetch(&global_version_clock, 1ULL, __ATOMIC_ACQ_REL) & ~lock_bit;

    for (size_t index = 0; index < thread_context.read_count; ++index) {
        uint32_t stripe_index = thread_context.read_entries[index].stripe_index;
        uint64_t expected_version = thread_context.read_entries[index].version;
        uint64_t locked_old_version = find_saved_version(stripe_index, acquired_count, write_stripes, saved_versions);
        if (locked_old_version != invalid_version) {
            if (locked_old_version != expected_version) {
                release_acquired_locks(acquired_count, write_stripes, saved_versions);
                abort_transaction(status_conflict | status_retry);
            }
        } else {
            uint64_t current = __atomic_load_n(&stripe_table[stripe_index].value, __ATOMIC_ACQUIRE);
            if ((current & lock_bit) != 0ULL || current != expected_version) {
                release_acquired_locks(acquired_count, write_stripes, saved_versions);
                abort_transaction(status_conflict | status_retry);
            }
        }
    }

    for (size_t index = 0; index < thread_context.write_count; ++index) {
        const WriteEntry& entry = thread_context.write_entries[index];
        std::memcpy(reinterpret_cast<void*>(entry.address), entry.data, entry.byte_size);
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);

    for (size_t index = 0; index < acquired_count; ++index) {
        __atomic_store_n(&stripe_table[write_stripes[index]].value, commit_version, __ATOMIC_RELEASE);
    }

    thread_context.nesting_depth = 0U;
    thread_context.read_count = 0U;
    thread_context.write_count = 0U;
}

void TCANCEL(uint16_t reason) {
    if (thread_context.nesting_depth == 0U) {
        return;
    }
    uint64_t retry_bit = ((reason & 0x8000U) != 0U) ? status_retry : 0ULL;
    abort_transaction(status_cancel | retry_bit | static_cast<uint64_t>(reason & 0x7FFFU));
}

uint32_t TTEST() {
    return thread_context.nesting_depth;
}

uint8_t TX_READ_B(const void* address) {
    return static_cast<uint8_t>(transactional_read(address, 1U));
}

uint16_t TX_READ_H(const void* address) {
    return static_cast<uint16_t>(transactional_read(address, 2U));
}

uint32_t TX_READ_W(const void* address) {
    return static_cast<uint32_t>(transactional_read(address, 4U));
}

uint64_t TX_READ_X(const void* address) {
    return transactional_read(address, 8U);
}

void TX_WRITE_B(void* address, uint8_t value) {
    transactional_write(address, static_cast<uint64_t>(value), 1U);
}

void TX_WRITE_H(void* address, uint16_t value) {
    transactional_write(address, static_cast<uint64_t>(value), 2U);
}

void TX_WRITE_W(void* address, uint32_t value) {
    transactional_write(address, static_cast<uint64_t>(value), 4U);
}

void TX_WRITE_X(void* address, uint64_t value) {
    transactional_write(address, value, 8U);
}

}