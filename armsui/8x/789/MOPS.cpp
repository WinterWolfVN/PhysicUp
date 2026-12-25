#include <cstddef>
#include <cstdint>

namespace {

typedef uint64_t UnalignedUint64 __attribute__((aligned(1)));
typedef uint32_t UnalignedUint32 __attribute__((aligned(1)));
typedef uint16_t UnalignedUint16 __attribute__((aligned(1)));

inline void copy_forward_small(uint8_t* destination, const uint8_t* source, size_t byte_count) {
    if (byte_count >= 8) {
        *reinterpret_cast<UnalignedUint64*>(destination) = *reinterpret_cast<const UnalignedUint64*>(source);
        destination += 8;
        source += 8;
        byte_count -= 8;
    }
    if (byte_count >= 4) {
        *reinterpret_cast<UnalignedUint32*>(destination) = *reinterpret_cast<const UnalignedUint32*>(source);
        destination += 4;
        source += 4;
        byte_count -= 4;
    }
    if (byte_count >= 2) {
        *reinterpret_cast<UnalignedUint16*>(destination) = *reinterpret_cast<const UnalignedUint16*>(source);
        destination += 2;
        source += 2;
        byte_count -= 2;
    }
    if (byte_count >= 1) {
        *destination = *source;
    }
}

inline void copy_backward_small(uint8_t* destination, const uint8_t* source, size_t byte_count) {
    while (byte_count > 0) {
        --byte_count;
        destination[byte_count] = source[byte_count];
    }
}

inline void fill_small(uint8_t* destination, size_t byte_count, uint8_t fill_byte) {
    const uint64_t pattern_64 = static_cast<uint64_t>(fill_byte) * 0x0101010101010101ULL;
    if (byte_count >= 8) {
        *reinterpret_cast<UnalignedUint64*>(destination) = pattern_64;
        destination += 8;
        byte_count -= 8;
    }
    if (byte_count >= 4) {
        *reinterpret_cast<UnalignedUint32*>(destination) = static_cast<uint32_t>(pattern_64);
        destination += 4;
        byte_count -= 4;
    }
    if (byte_count >= 2) {
        *reinterpret_cast<UnalignedUint16*>(destination) = static_cast<uint16_t>(pattern_64);
        destination += 2;
        byte_count -= 2;
    }
    if (byte_count >= 1) {
        *destination = fill_byte;
    }
}

inline bool should_copy_backward(const uint8_t* destination, const uint8_t* source, size_t byte_count) {
    const uintptr_t destination_address = reinterpret_cast<uintptr_t>(destination);
    const uintptr_t source_address = reinterpret_cast<uintptr_t>(source);
    return destination_address > source_address && (destination_address - source_address) < byte_count;
}

}

extern "C" {

void CPYFP(uint8_t** destination_cursor, const uint8_t** source_cursor, size_t* remaining_bytes) {
    size_t count = *remaining_bytes;
    if (count == 0) {
        return;
    }
    uint8_t* destination = *destination_cursor;
    const uint8_t* source = *source_cursor;
    if (destination == source) {
        *destination_cursor = destination + count;
        *source_cursor = source + count;
        *remaining_bytes = 0;
        return;
    }
    size_t alignment_bytes = (16 - (reinterpret_cast<uintptr_t>(destination) & 15)) & 15;
    if (alignment_bytes > count) {
        alignment_bytes = count;
    }
    if (alignment_bytes > 0) {
        copy_forward_small(destination, source, alignment_bytes);
        *destination_cursor = destination + alignment_bytes;
        *source_cursor = source + alignment_bytes;
        *remaining_bytes = count - alignment_bytes;
    }
}

void CPYFM(uint8_t** destination_cursor, const uint8_t** source_cursor, size_t* remaining_bytes) {
    size_t count = *remaining_bytes;
    if (count < 8) {
        return;
    }
    uint8_t* destination = *destination_cursor;
    const uint8_t* source = *source_cursor;
    while (count >= 32) {
        const uint64_t chunk_zero = *reinterpret_cast<const UnalignedUint64*>(source);
        const uint64_t chunk_one = *reinterpret_cast<const UnalignedUint64*>(source + 8);
        const uint64_t chunk_two = *reinterpret_cast<const UnalignedUint64*>(source + 16);
        const uint64_t chunk_three = *reinterpret_cast<const UnalignedUint64*>(source + 24);
        *reinterpret_cast<UnalignedUint64*>(destination) = chunk_zero;
        *reinterpret_cast<UnalignedUint64*>(destination + 8) = chunk_one;
        *reinterpret_cast<UnalignedUint64*>(destination + 16) = chunk_two;
        *reinterpret_cast<UnalignedUint64*>(destination + 24) = chunk_three;
        destination += 32;
        source += 32;
        count -= 32;
    }
    while (count >= 8) {
        *reinterpret_cast<UnalignedUint64*>(destination) = *reinterpret_cast<const UnalignedUint64*>(source);
        destination += 8;
        source += 8;
        count -= 8;
    }
    *destination_cursor = destination;
    *source_cursor = source;
    *remaining_bytes = count;
}

void CPYFE(uint8_t** destination_cursor, const uint8_t** source_cursor, size_t* remaining_bytes) {
    size_t count = *remaining_bytes;
    if (count == 0) {
        return;
    }
    uint8_t* destination = *destination_cursor;
    const uint8_t* source = *source_cursor;
    while (count >= 8) {
        *reinterpret_cast<UnalignedUint64*>(destination) = *reinterpret_cast<const UnalignedUint64*>(source);
        destination += 8;
        source += 8;
        count -= 8;
    }
    if (count > 0) {
        copy_forward_small(destination, source, count);
        destination += count;
        source += count;
    }
    *destination_cursor = destination;
    *source_cursor = source;
    *remaining_bytes = 0;
}

void CPYP(uint8_t** destination_cursor, const uint8_t** source_cursor, size_t* remaining_bytes) {
    size_t count = *remaining_bytes;
    if (count == 0) {
        return;
    }
    uint8_t* destination = *destination_cursor;
    const uint8_t* source = *source_cursor;
    if (destination == source) {
        *destination_cursor = destination + count;
        *source_cursor = source + count;
        *remaining_bytes = 0;
        return;
    }
    if (!should_copy_backward(destination, source, count)) {
        CPYFP(destination_cursor, source_cursor, remaining_bytes);
        return;
    }
    size_t alignment_bytes = (reinterpret_cast<uintptr_t>(destination) + count) & 15;
    if (alignment_bytes > count) {
        alignment_bytes = count;
    }
    if (alignment_bytes > 0) {
        const size_t offset = count - alignment_bytes;
        copy_backward_small(destination + offset, source + offset, alignment_bytes);
        *remaining_bytes = offset;
    }
}

void CPYM(uint8_t** destination_cursor, const uint8_t** source_cursor, size_t* remaining_bytes) {
    size_t count = *remaining_bytes;
    if (count < 8) {
        return;
    }
    uint8_t* destination = *destination_cursor;
    const uint8_t* source = *source_cursor;
    if (!should_copy_backward(destination, source, count)) {
        CPYFM(destination_cursor, source_cursor, remaining_bytes);
        return;
    }
    while (count >= 32) {
        count -= 32;
        const uint64_t chunk_zero = *reinterpret_cast<const UnalignedUint64*>(source + count);
        const uint64_t chunk_one = *reinterpret_cast<const UnalignedUint64*>(source + count + 8);
        const uint64_t chunk_two = *reinterpret_cast<const UnalignedUint64*>(source + count + 16);
        const uint64_t chunk_three = *reinterpret_cast<const UnalignedUint64*>(source + count + 24);
        *reinterpret_cast<UnalignedUint64*>(destination + count) = chunk_zero;
        *reinterpret_cast<UnalignedUint64*>(destination + count + 8) = chunk_one;
        *reinterpret_cast<UnalignedUint64*>(destination + count + 16) = chunk_two;
        *reinterpret_cast<UnalignedUint64*>(destination + count + 24) = chunk_three;
    }
    while (count >= 8) {
        count -= 8;
        *reinterpret_cast<UnalignedUint64*>(destination + count) = *reinterpret_cast<const UnalignedUint64*>(source + count);
    }
    *remaining_bytes = count;
}

void CPYE(uint8_t** destination_cursor, const uint8_t** source_cursor, size_t* remaining_bytes) {
    size_t count = *remaining_bytes;
    if (count == 0) {
        return;
    }
    uint8_t* destination = *destination_cursor;
    const uint8_t* source = *source_cursor;
    if (!should_copy_backward(destination, source, count)) {
        CPYFE(destination_cursor, source_cursor, remaining_bytes);
        return;
    }
    while (count >= 8) {
        count -= 8;
        *reinterpret_cast<UnalignedUint64*>(destination + count) = *reinterpret_cast<const UnalignedUint64*>(source + count);
    }
    if (count > 0) {
        copy_backward_small(destination, source, count);
    }
    *remaining_bytes = 0;
}

void SETP(uint8_t** destination_cursor, size_t* remaining_bytes, uint8_t fill_byte) {
    size_t count = *remaining_bytes;
    if (count == 0) {
        return;
    }
    uint8_t* destination = *destination_cursor;
    size_t alignment_bytes = (16 - (reinterpret_cast<uintptr_t>(destination) & 15)) & 15;
    if (alignment_bytes > count) {
        alignment_bytes = count;
    }
    if (alignment_bytes > 0) {
        fill_small(destination, alignment_bytes, fill_byte);
        *destination_cursor = destination + alignment_bytes;
        *remaining_bytes = count - alignment_bytes;
    }
}

void SETM(uint8_t** destination_cursor, size_t* remaining_bytes, uint8_t fill_byte) {
    size_t count = *remaining_bytes;
    if (count < 8) {
        return;
    }
    uint8_t* destination = *destination_cursor;
    const uint64_t pattern_64 = static_cast<uint64_t>(fill_byte) * 0x0101010101010101ULL;
    while (count >= 32) {
        *reinterpret_cast<UnalignedUint64*>(destination) = pattern_64;
        *reinterpret_cast<UnalignedUint64*>(destination + 8) = pattern_64;
        *reinterpret_cast<UnalignedUint64*>(destination + 16) = pattern_64;
        *reinterpret_cast<UnalignedUint64*>(destination + 24) = pattern_64;
        destination += 32;
        count -= 32;
    }
    while (count >= 8) {
        *reinterpret_cast<UnalignedUint64*>(destination) = pattern_64;
        destination += 8;
        count -= 8;
    }
    *destination_cursor = destination;
    *remaining_bytes = count;
}

void SETE(uint8_t** destination_cursor, size_t* remaining_bytes, uint8_t fill_byte) {
    size_t count = *remaining_bytes;
    if (count == 0) {
        return;
    }
    uint8_t* destination = *destination_cursor;
    while (count >= 8) {
        *reinterpret_cast<UnalignedUint64*>(destination) = static_cast<uint64_t>(fill_byte) * 0x0101010101010101ULL;
        destination += 8;
        count -= 8;
    }
    if (count > 0) {
        fill_small(destination, count, fill_byte);
        destination += count;
    }
    *destination_cursor = destination;
    *remaining_bytes = 0;
}

}