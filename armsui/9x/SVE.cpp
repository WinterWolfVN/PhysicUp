#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#include <unistd.h>

namespace {

thread_local uint8x16_t first_fault_register = {
    0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU,
    0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU
};

inline uintptr_t get_system_page_size() {
    static uintptr_t cached_page_size = 0;
    if (cached_page_size == 0) {
        long raw_page_size = sysconf(_SC_PAGESIZE);
        cached_page_size = (raw_page_size > 0) ? static_cast<uintptr_t>(raw_page_size) : 4096U;
    }
    return cached_page_size;
}

template <typename ElementType>
inline uint8x16_t build_while_less_mask(uint64_t active_limit) {
    constexpr uint64_t lane_count = 16U / sizeof(ElementType);
    alignas(16) uint8_t mask_bytes[16] = {};
    for (uint64_t lane_index = 0; lane_index < lane_count; ++lane_index) {
        uint8_t lane_fill = (lane_index < active_limit) ? 0xFFU : 0x00U;
        std::memset(&mask_bytes[lane_index * sizeof(ElementType)], lane_fill, sizeof(ElementType));
    }
    return vld1q_u8(mask_bytes);
}

template <typename ElementType>
inline uint8x16_t build_while_less_equal_mask(uint64_t max_offset) {
    constexpr uint64_t lane_count = 16U / sizeof(ElementType);
    alignas(16) uint8_t mask_bytes[16] = {};
    for (uint64_t lane_index = 0; lane_index < lane_count; ++lane_index) {
        uint8_t lane_fill = (lane_index <= max_offset) ? 0xFFU : 0x00U;
        std::memset(&mask_bytes[lane_index * sizeof(ElementType)], lane_fill, sizeof(ElementType));
    }
    return vld1q_u8(mask_bytes);
}

template <typename ElementType>
inline uint64_t count_active_lanes(uint8x16_t predicate) {
    constexpr uint64_t lane_count = 16U / sizeof(ElementType);
    alignas(16) uint8_t mask_bytes[16];
    vst1q_u8(mask_bytes, predicate);
    uint64_t active_count = 0;
    for (uint64_t lane_index = 0; lane_index < lane_count; ++lane_index) {
        if (mask_bytes[lane_index * sizeof(ElementType)] != 0U) {
            ++active_count;
        }
    }
    return active_count;
}

template <typename ElementType>
inline void load_predicated_lanes(uint8x16_t predicate, const void* base_address, ElementType* output_lanes) {
    constexpr uint64_t lane_count = 16U / sizeof(ElementType);
    alignas(16) uint8_t mask_bytes[16];
    vst1q_u8(mask_bytes, predicate);
    const auto* source_bytes = static_cast<const uint8_t*>(base_address);
    for (uint64_t lane_index = 0; lane_index < lane_count; ++lane_index) {
        if (mask_bytes[lane_index * sizeof(ElementType)] != 0U) {
            std::memcpy(&output_lanes[lane_index], source_bytes + lane_index * sizeof(ElementType), sizeof(ElementType));
        } else {
            output_lanes[lane_index] = 0;
        }
    }
}

template <typename ElementType>
inline void store_predicated_lanes(uint8x16_t predicate, void* base_address, const ElementType* input_lanes) {
    constexpr uint64_t lane_count = 16U / sizeof(ElementType);
    alignas(16) uint8_t mask_bytes[16];
    vst1q_u8(mask_bytes, predicate);
    auto* destination_bytes = static_cast<uint8_t*>(base_address);
    for (uint64_t lane_index = 0; lane_index < lane_count; ++lane_index) {
        if (mask_bytes[lane_index * sizeof(ElementType)] != 0U) {
            std::memcpy(destination_bytes + lane_index * sizeof(ElementType), &input_lanes[lane_index], sizeof(ElementType));
        }
    }
}

template <typename ElementType>
inline void load_first_faulting_lanes(uint8x16_t predicate, const void* base_address, ElementType* output_lanes) {
    constexpr uint64_t lane_count = 16U / sizeof(ElementType);
    uint8x16_t combined_mask = vandq_u8(predicate, first_fault_register);
    alignas(16) uint8_t mask_bytes[16];
    alignas(16) uint8_t ffr_bytes[16];
    vst1q_u8(mask_bytes, combined_mask);
    vst1q_u8(ffr_bytes, first_fault_register);

    for (uint64_t lane_index = 0; lane_index < lane_count; ++lane_index) {
        output_lanes[lane_index] = 0;
    }

    uint64_t first_active_lane = lane_count;
    for (uint64_t lane_index = 0; lane_index < lane_count; ++lane_index) {
        if (mask_bytes[lane_index * sizeof(ElementType)] != 0U) {
            first_active_lane = lane_index;
            break;
        }
    }

    if (first_active_lane == lane_count) {
        return;
    }

    const auto* source_bytes = static_cast<const uint8_t*>(base_address);
    uintptr_t page_mask = ~(get_system_page_size() - 1U);
    const uint8_t* first_address = source_bytes + first_active_lane * sizeof(ElementType);
    std::memcpy(&output_lanes[first_active_lane], first_address, sizeof(ElementType));
    uintptr_t allowed_page = reinterpret_cast<uintptr_t>(first_address) & page_mask;

    for (uint64_t lane_index = first_active_lane + 1U; lane_index < lane_count; ++lane_index) {
        if (mask_bytes[lane_index * sizeof(ElementType)] == 0U) {
            continue;
        }
        uintptr_t element_start = reinterpret_cast<uintptr_t>(source_bytes + lane_index * sizeof(ElementType));
        uintptr_t element_end = element_start + sizeof(ElementType) - 1U;
        if ((element_start & page_mask) != allowed_page || (element_end & page_mask) != allowed_page) {
            uint64_t fault_byte_offset = lane_index * sizeof(ElementType);
            std::memset(&ffr_bytes[fault_byte_offset], 0, 16U - fault_byte_offset);
            first_fault_register = vld1q_u8(ffr_bytes);
            break;
        }
        std::memcpy(&output_lanes[lane_index], reinterpret_cast<const void*>(element_start), sizeof(ElementType));
    }
}

}

extern "C" {

uint64_t CNTB() {
    return 16ULL;
}

uint64_t CNTH() {
    return 8ULL;
}

uint64_t CNTW() {
    return 4ULL;
}

uint64_t CNTD() {
    return 2ULL;
}

uint8x16_t PTRUE_B() {
    return vdupq_n_u8(0xFFU);
}

uint8x16_t PTRUE_H() {
    return vdupq_n_u8(0xFFU);
}

uint8x16_t PTRUE_W() {
    return vdupq_n_u8(0xFFU);
}

uint8x16_t PTRUE_D() {
    return vdupq_n_u8(0xFFU);
}

uint8x16_t PFALSE() {
    return vdupq_n_u8(0x00U);
}

uint8x16_t WHILELT_B(int64_t start_index, int64_t limit_index) {
    uint64_t limit = (start_index < limit_index) ? (static_cast<uint64_t>(limit_index) - static_cast<uint64_t>(start_index)) : 0ULL;
    return build_while_less_mask<uint8_t>(limit);
}

uint8x16_t WHILELT_H(int64_t start_index, int64_t limit_index) {
    uint64_t limit = (start_index < limit_index) ? (static_cast<uint64_t>(limit_index) - static_cast<uint64_t>(start_index)) : 0ULL;
    return build_while_less_mask<uint16_t>(limit);
}

uint8x16_t WHILELT_W(int64_t start_index, int64_t limit_index) {
    uint64_t limit = (start_index < limit_index) ? (static_cast<uint64_t>(limit_index) - static_cast<uint64_t>(start_index)) : 0ULL;
    return build_while_less_mask<uint32_t>(limit);
}

uint8x16_t WHILELT_D(int64_t start_index, int64_t limit_index) {
    uint64_t limit = (start_index < limit_index) ? (static_cast<uint64_t>(limit_index) - static_cast<uint64_t>(start_index)) : 0ULL;
    return build_while_less_mask<uint64_t>(limit);
}

uint8x16_t WHILELE_B(int64_t start_index, int64_t limit_index) {
    if (start_index > limit_index) {
        return PFALSE();
    }
    return build_while_less_equal_mask<uint8_t>(static_cast<uint64_t>(limit_index) - static_cast<uint64_t>(start_index));
}

uint8x16_t WHILELE_H(int64_t start_index, int64_t limit_index) {
    if (start_index > limit_index) {
        return PFALSE();
    }
    return build_while_less_equal_mask<uint16_t>(static_cast<uint64_t>(limit_index) - static_cast<uint64_t>(start_index));
}

uint8x16_t WHILELE_W(int64_t start_index, int64_t limit_index) {
    if (start_index > limit_index) {
        return PFALSE();
    }
    return build_while_less_equal_mask<uint32_t>(static_cast<uint64_t>(limit_index) - static_cast<uint64_t>(start_index));
}

uint8x16_t WHILELE_D(int64_t start_index, int64_t limit_index) {
    if (start_index > limit_index) {
        return PFALSE();
    }
    return build_while_less_equal_mask<uint64_t>(static_cast<uint64_t>(limit_index) - static_cast<uint64_t>(start_index));
}

uint8x16_t WHILELO_B(uint64_t start_index, uint64_t limit_index) {
    uint64_t limit = (start_index < limit_index) ? (limit_index - start_index) : 0ULL;
    return build_while_less_mask<uint8_t>(limit);
}

uint8x16_t WHILELO_H(uint64_t start_index, uint64_t limit_index) {
    uint64_t limit = (start_index < limit_index) ? (limit_index - start_index) : 0ULL;
    return build_while_less_mask<uint16_t>(limit);
}

uint8x16_t WHILELO_W(uint64_t start_index, uint64_t limit_index) {
    uint64_t limit = (start_index < limit_index) ? (limit_index - start_index) : 0ULL;
    return build_while_less_mask<uint32_t>(limit);
}

uint8x16_t WHILELO_D(uint64_t start_index, uint64_t limit_index) {
    uint64_t limit = (start_index < limit_index) ? (limit_index - start_index) : 0ULL;
    return build_while_less_mask<uint64_t>(limit);
}

uint8x16_t WHILELS_B(uint64_t start_index, uint64_t limit_index) {
    if (start_index > limit_index) {
        return PFALSE();
    }
    return build_while_less_equal_mask<uint8_t>(limit_index - start_index);
}

uint8x16_t WHILELS_H(uint64_t start_index, uint64_t limit_index) {
    if (start_index > limit_index) {
        return PFALSE();
    }
    return build_while_less_equal_mask<uint16_t>(limit_index - start_index);
}

uint8x16_t WHILELS_W(uint64_t start_index, uint64_t limit_index) {
    if (start_index > limit_index) {
        return PFALSE();
    }
    return build_while_less_equal_mask<uint32_t>(limit_index - start_index);
}

uint8x16_t WHILELS_D(uint64_t start_index, uint64_t limit_index) {
    if (start_index > limit_index) {
        return PFALSE();
    }
    return build_while_less_equal_mask<uint64_t>(limit_index - start_index);
}

uint64_t CNTP_B(uint8x16_t predicate) {
    return count_active_lanes<uint8_t>(predicate);
}

uint64_t CNTP_H(uint8x16_t predicate) {
    return count_active_lanes<uint16_t>(predicate);
}

uint64_t CNTP_W(uint8x16_t predicate) {
    return count_active_lanes<uint32_t>(predicate);
}

uint64_t CNTP_D(uint8x16_t predicate) {
    return count_active_lanes<uint64_t>(predicate);
}

void SETFFR() {
    first_fault_register = vdupq_n_u8(0xFFU);
}

uint8x16_t RDFFR() {
    return first_fault_register;
}

void WRFFR(uint8x16_t predicate) {
    first_fault_register = predicate;
}

int8x16_t DUP_B(int8_t scalar_value) {
    return vdupq_n_s8(scalar_value);
}

int16x8_t DUP_H(int16_t scalar_value) {
    return vdupq_n_s16(scalar_value);
}

int32x4_t DUP_W(int32_t scalar_value) {
    return vdupq_n_s32(scalar_value);
}

int64x2_t DUP_D(int64_t scalar_value) {
    return vdupq_n_s64(scalar_value);
}

float32x4_t FDUP_S(float scalar_value) {
    return vdupq_n_f32(scalar_value);
}

float64x2_t FDUP_D(double scalar_value) {
    return vdupq_n_f64(scalar_value);
}

int8x16_t INDEX_B(int8_t start_value, int8_t step_value) {
    alignas(16) int8_t result_lanes[16];
    for (int lane_index = 0; lane_index < 16; ++lane_index) {
        result_lanes[lane_index] = static_cast<int8_t>(start_value + lane_index * step_value);
    }
    return vld1q_s8(result_lanes);
}

int16x8_t INDEX_H(int16_t start_value, int16_t step_value) {
    alignas(16) int16_t result_lanes[8];
    for (int lane_index = 0; lane_index < 8; ++lane_index) {
        result_lanes[lane_index] = static_cast<int16_t>(start_value + lane_index * step_value);
    }
    return vld1q_s16(result_lanes);
}

int32x4_t INDEX_W(int32_t start_value, int32_t step_value) {
    alignas(16) int32_t result_lanes[4];
    for (int lane_index = 0; lane_index < 4; ++lane_index) {
        result_lanes[lane_index] = start_value + lane_index * step_value;
    }
    return vld1q_s32(result_lanes);
}

int64x2_t INDEX_D(int64_t start_value, int64_t step_value) {
    alignas(16) int64_t result_lanes[2] = {start_value, start_value + step_value};
    return vld1q_s64(result_lanes);
}

uint8x16_t LD1B(uint8x16_t predicate, const void* base_address) {
    if (vminvq_u8(predicate) == 0xFFU) {
        return vld1q_u8(static_cast<const uint8_t*>(base_address));
    }
    alignas(16) uint8_t result_lanes[16];
    load_predicated_lanes<uint8_t>(predicate, base_address, result_lanes);
    return vld1q_u8(result_lanes);
}

uint16x8_t LD1H(uint8x16_t predicate, const void* base_address) {
    if (vminvq_u8(predicate) == 0xFFU) {
        return vld1q_u16(static_cast<const uint16_t*>(base_address));
    }
    alignas(16) uint16_t result_lanes[8];
    load_predicated_lanes<uint16_t>(predicate, base_address, result_lanes);
    return vld1q_u16(result_lanes);
}

uint32x4_t LD1W(uint8x16_t predicate, const void* base_address) {
    if (vminvq_u8(predicate) == 0xFFU) {
        return vld1q_u32(static_cast<const uint32_t*>(base_address));
    }
    alignas(16) uint32_t result_lanes[4];
    load_predicated_lanes<uint32_t>(predicate, base_address, result_lanes);
    return vld1q_u32(result_lanes);
}

uint64x2_t LD1D(uint8x16_t predicate, const void* base_address) {
    if (vminvq_u8(predicate) == 0xFFU) {
        return vld1q_u64(static_cast<const uint64_t*>(base_address));
    }
    alignas(16) uint64_t result_lanes[2];
    load_predicated_lanes<uint64_t>(predicate, base_address, result_lanes);
    return vld1q_u64(result_lanes);
}

void ST1B(uint8x16_t predicate, void* base_address, uint8x16_t source_vector) {
    if (vminvq_u8(predicate) == 0xFFU) {
        vst1q_u8(static_cast<uint8_t*>(base_address), source_vector);
        return;
    }
    alignas(16) uint8_t source_lanes[16];
    vst1q_u8(source_lanes, source_vector);
    store_predicated_lanes<uint8_t>(predicate, base_address, source_lanes);
}

void ST1H(uint8x16_t predicate, void* base_address, uint16x8_t source_vector) {
    if (vminvq_u8(predicate) == 0xFFU) {
        vst1q_u16(static_cast<uint16_t*>(base_address), source_vector);
        return;
    }
    alignas(16) uint16_t source_lanes[8];
    vst1q_u16(source_lanes, source_vector);
    store_predicated_lanes<uint16_t>(predicate, base_address, source_lanes);
}

void ST1W(uint8x16_t predicate, void* base_address, uint32x4_t source_vector) {
    if (vminvq_u8(predicate) == 0xFFU) {
        vst1q_u32(static_cast<uint32_t*>(base_address), source_vector);
        return;
    }
    alignas(16) uint32_t source_lanes[4];
    vst1q_u32(source_lanes, source_vector);
    store_predicated_lanes<uint32_t>(predicate, base_address, source_lanes);
}

void ST1D(uint8x16_t predicate, void* base_address, uint64x2_t source_vector) {
    if (vminvq_u8(predicate) == 0xFFU) {
        vst1q_u64(static_cast<uint64_t*>(base_address), source_vector);
        return;
    }
    alignas(16) uint64_t source_lanes[2];
    vst1q_u64(source_lanes, source_vector);
    store_predicated_lanes<uint64_t>(predicate, base_address, source_lanes);
}

uint8x16_t LDFF1B(uint8x16_t predicate, const void* base_address) {
    alignas(16) uint8_t result_lanes[16];
    load_first_faulting_lanes<uint8_t>(predicate, base_address, result_lanes);
    return vld1q_u8(result_lanes);
}

uint16x8_t LDFF1H(uint8x16_t predicate, const void* base_address) {
    alignas(16) uint16_t result_lanes[8];
    load_first_faulting_lanes<uint16_t>(predicate, base_address, result_lanes);
    return vld1q_u16(result_lanes);
}

uint32x4_t LDFF1W(uint8x16_t predicate, const void* base_address) {
    alignas(16) uint32_t result_lanes[4];
    load_first_faulting_lanes<uint32_t>(predicate, base_address, result_lanes);
    return vld1q_u32(result_lanes);
}

uint64x2_t LDFF1D(uint8x16_t predicate, const void* base_address) {
    alignas(16) uint64_t result_lanes[2];
    load_first_faulting_lanes<uint64_t>(predicate, base_address, result_lanes);
    return vld1q_u64(result_lanes);
}

int8x16_t ADD_B(uint8x16_t predicate, int8x16_t first_vector, int8x16_t second_vector) {
    return vbslq_s8(predicate, vaddq_s8(first_vector, second_vector), first_vector);
}

int16x8_t ADD_H(uint8x16_t predicate, int16x8_t first_vector, int16x8_t second_vector) {
    return vbslq_s16(vreinterpretq_u16_u8(predicate), vaddq_s16(first_vector, second_vector), first_vector);
}

int32x4_t ADD_W(uint8x16_t predicate, int32x4_t first_vector, int32x4_t second_vector) {
    return vbslq_s32(vreinterpretq_u32_u8(predicate), vaddq_s32(first_vector, second_vector), first_vector);
}

int64x2_t ADD_D(uint8x16_t predicate, int64x2_t first_vector, int64x2_t second_vector) {
    return vbslq_s64(vreinterpretq_u64_u8(predicate), vaddq_s64(first_vector, second_vector), first_vector);
}

int8x16_t SUB_B(uint8x16_t predicate, int8x16_t first_vector, int8x16_t second_vector) {
    return vbslq_s8(predicate, vsubq_s8(first_vector, second_vector), first_vector);
}

int16x8_t SUB_H(uint8x16_t predicate, int16x8_t first_vector, int16x8_t second_vector) {
    return vbslq_s16(vreinterpretq_u16_u8(predicate), vsubq_s16(first_vector, second_vector), first_vector);
}

int32x4_t SUB_W(uint8x16_t predicate, int32x4_t first_vector, int32x4_t second_vector) {
    return vbslq_s32(vreinterpretq_u32_u8(predicate), vsubq_s32(first_vector, second_vector), first_vector);
}

int64x2_t SUB_D(uint8x16_t predicate, int64x2_t first_vector, int64x2_t second_vector) {
    return vbslq_s64(vreinterpretq_u64_u8(predicate), vsubq_s64(first_vector, second_vector), first_vector);
}

int8x16_t MUL_B(uint8x16_t predicate, int8x16_t first_vector, int8x16_t second_vector) {
    return vbslq_s8(predicate, vmulq_s8(first_vector, second_vector), first_vector);
}

int16x8_t MUL_H(uint8x16_t predicate, int16x8_t first_vector, int16x8_t second_vector) {
    return vbslq_s16(vreinterpretq_u16_u8(predicate), vmulq_s16(first_vector, second_vector), first_vector);
}

int32x4_t MUL_W(uint8x16_t predicate, int32x4_t first_vector, int32x4_t second_vector) {
    return vbslq_s32(vreinterpretq_u32_u8(predicate), vmulq_s32(first_vector, second_vector), first_vector);
}

int64x2_t MUL_D(uint8x16_t predicate, int64x2_t first_vector, int64x2_t second_vector) {
    int64_t lane_zero = vgetq_lane_s64(first_vector, 0) * vgetq_lane_s64(second_vector, 0);
    int64_t lane_one = vgetq_lane_s64(first_vector, 1) * vgetq_lane_s64(second_vector, 1);
    int64x2_t product = {lane_zero, lane_one};
    return vbslq_s64(vreinterpretq_u64_u8(predicate), product, first_vector);
}

int8x16_t MLA_B(uint8x16_t predicate, int8x16_t accumulator_vector, int8x16_t first_vector, int8x16_t second_vector) {
    return vbslq_s8(predicate, vmlaq_s8(accumulator_vector, first_vector, second_vector), accumulator_vector);
}

int16x8_t MLA_H(uint8x16_t predicate, int16x8_t accumulator_vector, int16x8_t first_vector, int16x8_t second_vector) {
    return vbslq_s16(vreinterpretq_u16_u8(predicate), vmlaq_s16(accumulator_vector, first_vector, second_vector), accumulator_vector);
}

int32x4_t MLA_W(uint8x16_t predicate, int32x4_t accumulator_vector, int32x4_t first_vector, int32x4_t second_vector) {
    return vbslq_s32(vreinterpretq_u32_u8(predicate), vmlaq_s32(accumulator_vector, first_vector, second_vector), accumulator_vector);
}

int64x2_t MLA_D(uint8x16_t predicate, int64x2_t accumulator_vector, int64x2_t first_vector, int64x2_t second_vector) {
    int64_t lane_zero = vgetq_lane_s64(accumulator_vector, 0) + vgetq_lane_s64(first_vector, 0) * vgetq_lane_s64(second_vector, 0);
    int64_t lane_one = vgetq_lane_s64(accumulator_vector, 1) + vgetq_lane_s64(first_vector, 1) * vgetq_lane_s64(second_vector, 1);
    int64x2_t sum_vector = {lane_zero, lane_one};
    return vbslq_s64(vreinterpretq_u64_u8(predicate), sum_vector, accumulator_vector);
}

float32x4_t FADD_S(uint8x16_t predicate, float32x4_t first_vector, float32x4_t second_vector) {
    return vbslq_f32(vreinterpretq_u32_u8(predicate), vaddq_f32(first_vector, second_vector), first_vector);
}

float64x2_t FADD_D(uint8x16_t predicate, float64x2_t first_vector, float64x2_t second_vector) {
    return vbslq_f64(vreinterpretq_u64_u8(predicate), vaddq_f64(first_vector, second_vector), first_vector);
}

float32x4_t FSUB_S(uint8x16_t predicate, float32x4_t first_vector, float32x4_t second_vector) {
    return vbslq_f32(vreinterpretq_u32_u8(predicate), vsubq_f32(first_vector, second_vector), first_vector);
}

float64x2_t FSUB_D(uint8x16_t predicate, float64x2_t first_vector, float64x2_t second_vector) {
    return vbslq_f64(vreinterpretq_u64_u8(predicate), vsubq_f64(first_vector, second_vector), first_vector);
}

float32x4_t FMUL_S(uint8x16_t predicate, float32x4_t first_vector, float32x4_t second_vector) {
    return vbslq_f32(vreinterpretq_u32_u8(predicate), vmulq_f32(first_vector, second_vector), first_vector);
}

float64x2_t FMUL_D(uint8x16_t predicate, float64x2_t first_vector, float64x2_t second_vector) {
    return vbslq_f64(vreinterpretq_u64_u8(predicate), vmulq_f64(first_vector, second_vector), first_vector);
}

float32x4_t FMLA_S(uint8x16_t predicate, float32x4_t accumulator_vector, float32x4_t first_vector, float32x4_t second_vector) {
    return vbslq_f32(vreinterpretq_u32_u8(predicate), vfmaq_f32(accumulator_vector, first_vector, second_vector), accumulator_vector);
}

float64x2_t FMLA_D(uint8x16_t predicate, float64x2_t accumulator_vector, float64x2_t first_vector, float64x2_t second_vector) {
    return vbslq_f64(vreinterpretq_u64_u8(predicate), vfmaq_f64(accumulator_vector, first_vector, second_vector), accumulator_vector);
}

uint8x16_t SEL_B(uint8x16_t predicate, uint8x16_t first_vector, uint8x16_t second_vector) {
    return vbslq_u8(predicate, first_vector, second_vector);
}

uint16x8_t SEL_H(uint8x16_t predicate, uint16x8_t first_vector, uint16x8_t second_vector) {
    return vbslq_u16(vreinterpretq_u16_u8(predicate), first_vector, second_vector);
}

uint32x4_t SEL_W(uint8x16_t predicate, uint32x4_t first_vector, uint32x4_t second_vector) {
    return vbslq_u32(vreinterpretq_u32_u8(predicate), first_vector, second_vector);
}

uint64x2_t SEL_D(uint8x16_t predicate, uint64x2_t first_vector, uint64x2_t second_vector) {
    return vbslq_u64(vreinterpretq_u64_u8(predicate), first_vector, second_vector);
}

uint64_t UADDV_B(uint8x16_t predicate, uint8x16_t source_vector) {
    uint8x16_t masked_vector = vandq_u8(source_vector, predicate);
    return static_cast<uint64_t>(vaddlvq_u8(masked_vector));
}

uint64_t UADDV_H(uint8x16_t predicate, uint16x8_t source_vector) {
    uint16x8_t masked_vector = vandq_u16(source_vector, vreinterpretq_u16_u8(predicate));
    return static_cast<uint64_t>(vaddlvq_u16(masked_vector));
}

uint64_t UADDV_W(uint8x16_t predicate, uint32x4_t source_vector) {
    uint32x4_t masked_vector = vandq_u32(source_vector, vreinterpretq_u32_u8(predicate));
    return vaddlvq_u32(masked_vector);
}

uint64_t UADDV_D(uint8x16_t predicate, uint64x2_t source_vector) {
    uint64x2_t masked_vector = vandq_u64(source_vector, vreinterpretq_u64_u8(predicate));
    return vaddvq_u64(masked_vector);
}

int64_t SADDV_B(uint8x16_t predicate, int8x16_t source_vector) {
    int8x16_t masked_vector = vandq_s8(source_vector, vreinterpretq_s8_u8(predicate));
    return static_cast<int64_t>(vaddlvq_s8(masked_vector));
}

int64_t SADDV_H(uint8x16_t predicate, int16x8_t source_vector) {
    int16x8_t masked_vector = vandq_s16(source_vector, vreinterpretq_s16_u8(predicate));
    return static_cast<int64_t>(vaddlvq_s16(masked_vector));
}

int64_t SADDV_W(uint8x16_t predicate, int32x4_t source_vector) {
    int32x4_t masked_vector = vandq_s32(source_vector, vreinterpretq_s32_u8(predicate));
    return vaddlvq_s32(masked_vector);
}

float FADDV_S(uint8x16_t predicate, float32x4_t source_vector) {
    float32x4_t zero_vector = vdupq_n_f32(0.0f);
    float32x4_t masked_vector = vbslq_f32(vreinterpretq_u32_u8(predicate), source_vector, zero_vector);
    return vaddvq_f32(masked_vector);
}

double FADDV_D(uint8x16_t predicate, float64x2_t source_vector) {
    float64x2_t zero_vector = vdupq_n_f64(0.0);
    float64x2_t masked_vector = vbslq_f64(vreinterpretq_u64_u8(predicate), source_vector, zero_vector);
    return vaddvq_f64(masked_vector);
}

}