#include <arm_neon.h>
#include <cstdint>
#include <cstring>

namespace {

constexpr uint64_t streaming_mode_bit = 1ULL << 0U;
constexpr uint64_t za_storage_bit = 1ULL << 1U;

struct alignas(16) StreamingMatrixState {
    uint8_t za_rows[16][16];
    uint8_t zt0_table[64];
    uint64_t control_register;
};

thread_local StreamingMatrixState streaming_state = {};

inline void clear_za_and_zt0() {
    std::memset(streaming_state.za_rows, 0, sizeof(streaming_state.za_rows));
    std::memset(streaming_state.zt0_table, 0, sizeof(streaming_state.zt0_table));
}

inline uint8x16_t build_element_predicate_bytes(uint8x16_t predicate, uint32_t element_size, uint32_t lane_index) {
    uint8_t lane_bytes[16];
    vst1q_u8(lane_bytes, predicate);
    uint8_t active = lane_bytes[lane_index * element_size];
    return vdupq_n_u8(active != 0U ? 0xFFU : 0x00U);
}

inline bool is_predicate_lane_active(uint8x16_t predicate, uint32_t element_size, uint32_t lane_index) {
    uint8_t lane_bytes[16];
    vst1q_u8(lane_bytes, predicate);
    return lane_bytes[lane_index * element_size] != 0U;
}

template <typename ElementType>
inline uint8x16_t load_horizontal_slice(uint8x16_t predicate, uint32_t physical_row, uint32_t element_offset, const void* base_address) {
    constexpr uint32_t lane_count = 16U / sizeof(ElementType);
    uint8_t mask_bytes[16];
    vst1q_u8(mask_bytes, predicate);
    const auto* source_bytes = static_cast<const uint8_t*>(base_address);
    for (uint32_t lane_index = 0; lane_index < lane_count; ++lane_index) {
        if (mask_bytes[lane_index * sizeof(ElementType)] != 0U) {
            uint32_t target_lane = (lane_index + element_offset) % lane_count;
            std::memcpy(&streaming_state.za_rows[physical_row][target_lane * sizeof(ElementType)],
                        source_bytes + lane_index * sizeof(ElementType),
                        sizeof(ElementType));
        }
    }
    return vld1q_u8(streaming_state.za_rows[physical_row]);
}

template <typename ElementType>
inline void load_horizontal_to_za(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, const void* base_address) {
    constexpr uint32_t tile_count = sizeof(ElementType);
    constexpr uint32_t slice_count = 16U / tile_count;
    uint32_t bounded_tile = tile_index & (tile_count - 1U);
    uint32_t bounded_slice = slice_index & (slice_count - 1U);
    uint32_t physical_row = bounded_slice * tile_count + bounded_tile;
    uint8_t mask_bytes[16];
    vst1q_u8(mask_bytes, predicate);
    const auto* source_bytes = static_cast<const uint8_t*>(base_address);
    for (uint32_t lane_index = 0; lane_index < slice_count; ++lane_index) {
        if (mask_bytes[lane_index * sizeof(ElementType)] != 0U) {
            std::memcpy(&streaming_state.za_rows[physical_row][lane_index * sizeof(ElementType)],
                        source_bytes + lane_index * sizeof(ElementType),
                        sizeof(ElementType));
        }
    }
}

template <typename ElementType>
inline void load_vertical_to_za(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, const void* base_address) {
    constexpr uint32_t tile_count = sizeof(ElementType);
    constexpr uint32_t slice_count = 16U / tile_count;
    uint32_t bounded_tile = tile_index & (tile_count - 1U);
    uint32_t bounded_column = slice_index & (slice_count - 1U);
    uint8_t mask_bytes[16];
    vst1q_u8(mask_bytes, predicate);
    const auto* source_bytes = static_cast<const uint8_t*>(base_address);
    for (uint32_t lane_index = 0; lane_index < slice_count; ++lane_index) {
        if (mask_bytes[lane_index * sizeof(ElementType)] != 0U) {
            uint32_t physical_row = lane_index * tile_count + bounded_tile;
            std::memcpy(&streaming_state.za_rows[physical_row][bounded_column * sizeof(ElementType)],
                        source_bytes + lane_index * sizeof(ElementType),
                        sizeof(ElementType));
        }
    }
}

template <typename ElementType>
inline void store_horizontal_from_za(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, void* base_address) {
    constexpr uint32_t tile_count = sizeof(ElementType);
    constexpr uint32_t slice_count = 16U / tile_count;
    uint32_t bounded_tile = tile_index & (tile_count - 1U);
    uint32_t bounded_slice = slice_index & (slice_count - 1U);
    uint32_t physical_row = bounded_slice * tile_count + bounded_tile;
    uint8_t mask_bytes[16];
    vst1q_u8(mask_bytes, predicate);
    auto* destination_bytes = static_cast<uint8_t*>(base_address);
    for (uint32_t lane_index = 0; lane_index < slice_count; ++lane_index) {
        if (mask_bytes[lane_index * sizeof(ElementType)] != 0U) {
            std::memcpy(destination_bytes + lane_index * sizeof(ElementType),
                        &streaming_state.za_rows[physical_row][lane_index * sizeof(ElementType)],
                        sizeof(ElementType));
        }
    }
}

template <typename ElementType>
inline void store_vertical_from_za(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, void* base_address) {
    constexpr uint32_t tile_count = sizeof(ElementType);
    constexpr uint32_t slice_count = 16U / tile_count;
    uint32_t bounded_tile = tile_index & (tile_count - 1U);
    uint32_t bounded_column = slice_index & (slice_count - 1U);
    uint8_t mask_bytes[16];
    vst1q_u8(mask_bytes, predicate);
    auto* destination_bytes = static_cast<uint8_t*>(base_address);
    for (uint32_t lane_index = 0; lane_index < slice_count; ++lane_index) {
        if (mask_bytes[lane_index * sizeof(ElementType)] != 0U) {
            uint32_t physical_row = lane_index * tile_count + bounded_tile;
            std::memcpy(destination_bytes + lane_index * sizeof(ElementType),
                        &streaming_state.za_rows[physical_row][bounded_column * sizeof(ElementType)],
                        sizeof(ElementType));
        }
    }
}

template <typename ElementType>
inline uint8x16_t move_from_za_horizontal(uint8x16_t destination_fallback, uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index) {
    constexpr uint32_t tile_count = sizeof(ElementType);
    constexpr uint32_t slice_count = 16U / tile_count;
    uint32_t bounded_tile = tile_index & (tile_count - 1U);
    uint32_t bounded_slice = slice_index & (slice_count - 1U);
    uint32_t physical_row = bounded_slice * tile_count + bounded_tile;
    uint8x16_t row_vector = vld1q_u8(streaming_state.za_rows[physical_row]);
    return vbslq_u8(predicate, row_vector, destination_fallback);
}

template <typename ElementType>
inline uint8x16_t move_from_za_vertical(uint8x16_t destination_fallback, uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index) {
    constexpr uint32_t tile_count = sizeof(ElementType);
    constexpr uint32_t slice_count = 16U / tile_count;
    uint32_t bounded_tile = tile_index & (tile_count - 1U);
    uint32_t bounded_column = slice_index & (slice_count - 1U);
    alignas(16) uint8_t column_bytes[16];
    for (uint32_t lane_index = 0; lane_index < slice_count; ++lane_index) {
        uint32_t physical_row = lane_index * tile_count + bounded_tile;
        std::memcpy(&column_bytes[lane_index * sizeof(ElementType)],
                    &streaming_state.za_rows[physical_row][bounded_column * sizeof(ElementType)],
                    sizeof(ElementType));
    }
    uint8x16_t column_vector = vld1q_u8(column_bytes);
    return vbslq_u8(predicate, column_vector, destination_fallback);
}

inline uint8x16x4_t load_zt0_table_registers() {
    uint8x16x4_t table_registers;
    table_registers.val[0] = vld1q_u8(&streaming_state.zt0_table[0]);
    table_registers.val[1] = vld1q_u8(&streaming_state.zt0_table[16]);
    table_registers.val[2] = vld1q_u8(&streaming_state.zt0_table[32]);
    table_registers.val[3] = vld1q_u8(&streaming_state.zt0_table[48]);
    return table_registers;
}

}

extern "C" {

void SMSTART() {
    if ((streaming_state.control_register & za_storage_bit) == 0ULL) {
        clear_za_and_zt0();
    }
    streaming_state.control_register |= (streaming_mode_bit | za_storage_bit);
}

void SMSTART_SM() {
    streaming_state.control_register |= streaming_mode_bit;
}

void SMSTART_ZA() {
    if ((streaming_state.control_register & za_storage_bit) == 0ULL) {
        clear_za_and_zt0();
    }
    streaming_state.control_register |= za_storage_bit;
}

void SMSTOP() {
    streaming_state.control_register &= ~(streaming_mode_bit | za_storage_bit);
    clear_za_and_zt0();
}

void SMSTOP_SM() {
    streaming_state.control_register &= ~streaming_mode_bit;
}

void SMSTOP_ZA() {
    streaming_state.control_register &= ~za_storage_bit;
    clear_za_and_zt0();
}

uint64_t RDSVCR() {
    return streaming_state.control_register;
}

void ZERO(uint8_t tile_mask) {
    for (uint32_t tile_index = 0; tile_index < 8U; ++tile_index) {
        if ((tile_mask & (1U << tile_index)) != 0U) {
            std::memset(streaming_state.za_rows[tile_index], 0, 16U);
            std::memset(streaming_state.za_rows[tile_index + 8U], 0, 16U);
        }
    }
}

void ZERO_ZT0() {
    std::memset(streaming_state.zt0_table, 0, sizeof(streaming_state.zt0_table));
}

void LDR_ZA(uint32_t row_index, const void* base_address) {
    uint32_t bounded_row = row_index & 15U;
    std::memcpy(streaming_state.za_rows[bounded_row], base_address, 16U);
}

void STR_ZA(uint32_t row_index, void* base_address) {
    uint32_t bounded_row = row_index & 15U;
    std::memcpy(base_address, streaming_state.za_rows[bounded_row], 16U);
}

void LDR_ZT0(const void* base_address) {
    std::memcpy(streaming_state.zt0_table, base_address, sizeof(streaming_state.zt0_table));
}

void STR_ZT0(void* base_address) {
    std::memcpy(base_address, streaming_state.zt0_table, sizeof(streaming_state.zt0_table));
}

void LD1B_H(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, const void* base_address) {
    load_horizontal_to_za<uint8_t>(predicate, tile_index, slice_index, base_address);
}

void LD1H_H(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, const void* base_address) {
    load_horizontal_to_za<uint16_t>(predicate, tile_index, slice_index, base_address);
}

void LD1W_H(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, const void* base_address) {
    load_horizontal_to_za<uint32_t>(predicate, tile_index, slice_index, base_address);
}

void LD1D_H(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, const void* base_address) {
    load_horizontal_to_za<uint64_t>(predicate, tile_index, slice_index, base_address);
}

void LD1B_V(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, const void* base_address) {
    load_vertical_to_za<uint8_t>(predicate, tile_index, slice_index, base_address);
}

void LD1H_V(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, const void* base_address) {
    load_vertical_to_za<uint16_t>(predicate, tile_index, slice_index, base_address);
}

void LD1W_V(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, const void* base_address) {
    load_vertical_to_za<uint32_t>(predicate, tile_index, slice_index, base_address);
}

void LD1D_V(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, const void* base_address) {
    load_vertical_to_za<uint64_t>(predicate, tile_index, slice_index, base_address);
}

void ST1B_H(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, void* base_address) {
    store_horizontal_from_za<uint8_t>(predicate, tile_index, slice_index, base_address);
}

void ST1H_H(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, void* base_address) {
    store_horizontal_from_za<uint16_t>(predicate, tile_index, slice_index, base_address);
}

void ST1W_H(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, void* base_address) {
    store_horizontal_from_za<uint32_t>(predicate, tile_index, slice_index, base_address);
}

void ST1D_H(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, void* base_address) {
    store_horizontal_from_za<uint64_t>(predicate, tile_index, slice_index, base_address);
}

void ST1B_V(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, void* base_address) {
    store_vertical_from_za<uint8_t>(predicate, tile_index, slice_index, base_address);
}

void ST1H_V(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, void* base_address) {
    store_vertical_from_za<uint16_t>(predicate, tile_index, slice_index, base_address);
}

void ST1W_V(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, void* base_address) {
    store_vertical_from_za<uint32_t>(predicate, tile_index, slice_index, base_address);
}

void ST1D_V(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, void* base_address) {
    store_vertical_from_za<uint64_t>(predicate, tile_index, slice_index, base_address);
}

void MOVA_H_TO_ZA_B(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, uint8x16_t source_vector) {
    alignas(16) uint8_t source_bytes[16];
    vst1q_u8(source_bytes, source_vector);
    load_horizontal_to_za<uint8_t>(predicate, tile_index, slice_index, source_bytes);
}

void MOVA_H_TO_ZA_H(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, uint16x8_t source_vector) {
    alignas(16) uint16_t source_lanes[8];
    vst1q_u16(source_lanes, source_vector);
    load_horizontal_to_za<uint16_t>(predicate, tile_index, slice_index, source_lanes);
}

void MOVA_H_TO_ZA_W(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, uint32x4_t source_vector) {
    alignas(16) uint32_t source_lanes[4];
    vst1q_u32(source_lanes, source_vector);
    load_horizontal_to_za<uint32_t>(predicate, tile_index, slice_index, source_lanes);
}

void MOVA_H_TO_ZA_D(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, uint64x2_t source_vector) {
    alignas(16) uint64_t source_lanes[2];
    vst1q_u64(source_lanes, source_vector);
    load_horizontal_to_za<uint64_t>(predicate, tile_index, slice_index, source_lanes);
}

void MOVA_V_TO_ZA_B(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, uint8x16_t source_vector) {
    alignas(16) uint8_t source_bytes[16];
    vst1q_u8(source_bytes, source_vector);
    load_vertical_to_za<uint8_t>(predicate, tile_index, slice_index, source_bytes);
}

void MOVA_V_TO_ZA_H(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, uint16x8_t source_vector) {
    alignas(16) uint16_t source_lanes[8];
    vst1q_u16(source_lanes, source_vector);
    load_vertical_to_za<uint16_t>(predicate, tile_index, slice_index, source_lanes);
}

void MOVA_V_TO_ZA_W(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, uint32x4_t source_vector) {
    alignas(16) uint32_t source_lanes[4];
    vst1q_u32(source_lanes, source_vector);
    load_vertical_to_za<uint32_t>(predicate, tile_index, slice_index, source_lanes);
}

void MOVA_V_TO_ZA_D(uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index, uint64x2_t source_vector) {
    alignas(16) uint64_t source_lanes[2];
    vst1q_u64(source_lanes, source_vector);
    load_vertical_to_za<uint64_t>(predicate, tile_index, slice_index, source_lanes);
}

uint8x16_t MOVA_H_FROM_ZA_B(uint8x16_t destination_fallback, uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index) {
    return move_from_za_horizontal<uint8_t>(destination_fallback, predicate, tile_index, slice_index);
}

uint16x8_t MOVA_H_FROM_ZA_H(uint16x8_t destination_fallback, uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index) {
    return vreinterpretq_u16_u8(move_from_za_horizontal<uint16_t>(vreinterpretq_u8_u16(destination_fallback), predicate, tile_index, slice_index));
}

uint32x4_t MOVA_H_FROM_ZA_W(uint32x4_t destination_fallback, uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index) {
    return vreinterpretq_u32_u8(move_from_za_horizontal<uint32_t>(vreinterpretq_u8_u32(destination_fallback), predicate, tile_index, slice_index));
}

uint64x2_t MOVA_H_FROM_ZA_D(uint64x2_t destination_fallback, uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index) {
    return vreinterpretq_u64_u8(move_from_za_horizontal<uint64_t>(vreinterpretq_u8_u64(destination_fallback), predicate, tile_index, slice_index));
}

uint8x16_t MOVA_V_FROM_ZA_B(uint8x16_t destination_fallback, uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index) {
    return move_from_za_vertical<uint8_t>(destination_fallback, predicate, tile_index, slice_index);
}

uint16x8_t MOVA_V_FROM_ZA_H(uint16x8_t destination_fallback, uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index) {
    return vreinterpretq_u16_u8(move_from_za_vertical<uint16_t>(vreinterpretq_u8_u16(destination_fallback), predicate, tile_index, slice_index));
}

uint32x4_t MOVA_V_FROM_ZA_W(uint32x4_t destination_fallback, uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index) {
    return vreinterpretq_u32_u8(move_from_za_vertical<uint32_t>(vreinterpretq_u8_u32(destination_fallback), predicate, tile_index, slice_index));
}

uint64x2_t MOVA_V_FROM_ZA_D(uint64x2_t destination_fallback, uint8x16_t predicate, uint32_t tile_index, uint32_t slice_index) {
    return vreinterpretq_u64_u8(move_from_za_vertical<uint64_t>(vreinterpretq_u8_u64(destination_fallback), predicate, tile_index, slice_index));
}

void FMOPA_S(uint32_t tile_index, uint8x16_t row_predicate, uint8x16_t column_predicate, float32x4_t row_vector, float32x4_t column_vector) {
    uint32_t bounded_tile = tile_index & 3U;
    uint32x4_t column_mask = vreinterpretq_u32_u8(column_predicate);
    alignas(16) float row_lanes[4];
    vst1q_f32(row_lanes, row_vector);

    for (uint32_t row_index = 0; row_index < 4U; ++row_index) {
        if (!is_predicate_lane_active(row_predicate, 4U, row_index)) {
            continue;
        }
        uint32_t physical_row = row_index * 4U + bounded_tile;
        float32x4_t current_row = vreinterpretq_f32_u8(vld1q_u8(streaming_state.za_rows[physical_row]));
        float32x4_t broadcast_row = vdupq_n_f32(row_lanes[row_index]);
        float32x4_t updated_row = vfmaq_f32(current_row, broadcast_row, column_vector);
        float32x4_t blended_row = vbslq_f32(column_mask, updated_row, current_row);
        vst1q_u8(streaming_state.za_rows[physical_row], vreinterpretq_u8_f32(blended_row));
    }
}

void FMOPS_S(uint32_t tile_index, uint8x16_t row_predicate, uint8x16_t column_predicate, float32x4_t row_vector, float32x4_t column_vector) {
    uint32_t bounded_tile = tile_index & 3U;
    uint32x4_t column_mask = vreinterpretq_u32_u8(column_predicate);
    alignas(16) float row_lanes[4];
    vst1q_f32(row_lanes, row_vector);

    for (uint32_t row_index = 0; row_index < 4U; ++row_index) {
        if (!is_predicate_lane_active(row_predicate, 4U, row_index)) {
            continue;
        }
        uint32_t physical_row = row_index * 4U + bounded_tile;
        float32x4_t current_row = vreinterpretq_f32_u8(vld1q_u8(streaming_state.za_rows[physical_row]));
        float32x4_t broadcast_row = vdupq_n_f32(row_lanes[row_index]);
        float32x4_t updated_row = vfmsq_f32(current_row, broadcast_row, column_vector);
        float32x4_t blended_row = vbslq_f32(column_mask, updated_row, current_row);
        vst1q_u8(streaming_state.za_rows[physical_row], vreinterpretq_u8_f32(blended_row));
    }
}

void FMOPA_D(uint32_t tile_index, uint8x16_t row_predicate, uint8x16_t column_predicate, float64x2_t row_vector, float64x2_t column_vector) {
    uint32_t bounded_tile = tile_index & 7U;
    uint64x2_t column_mask = vreinterpretq_u64_u8(column_predicate);
    alignas(16) double row_lanes[2];
    vst1q_f64(row_lanes, row_vector);

    for (uint32_t row_index = 0; row_index < 2U; ++row_index) {
        if (!is_predicate_lane_active(row_predicate, 8U, row_index)) {
            continue;
        }
        uint32_t physical_row = row_index * 8U + bounded_tile;
        float64x2_t current_row = vreinterpretq_f64_u8(vld1q_u8(streaming_state.za_rows[physical_row]));
        float64x2_t broadcast_row = vdupq_n_f64(row_lanes[row_index]);
        float64x2_t updated_row = vfmaq_f64(current_row, broadcast_row, column_vector);
        float64x2_t blended_row = vbslq_f64(column_mask, updated_row, current_row);
        vst1q_u8(streaming_state.za_rows[physical_row], vreinterpretq_u8_f64(blended_row));
    }
}

void FMOPS_D(uint32_t tile_index, uint8x16_t row_predicate, uint8x16_t column_predicate, float64x2_t row_vector, float64x2_t column_vector) {
    uint32_t bounded_tile = tile_index & 7U;
    uint64x2_t column_mask = vreinterpretq_u64_u8(column_predicate);
    alignas(16) double row_lanes[2];
    vst1q_f64(row_lanes, row_vector);

    for (uint32_t row_index = 0; row_index < 2U; ++row_index) {
        if (!is_predicate_lane_active(row_predicate, 8U, row_index)) {
            continue;
        }
        uint32_t physical_row = row_index * 8U + bounded_tile;
        float64x2_t current_row = vreinterpretq_f64_u8(vld1q_u8(streaming_state.za_rows[physical_row]));
        float64x2_t broadcast_row = vdupq_n_f64(row_lanes[row_index]);
        float64x2_t updated_row = vfmsq_f64(current_row, broadcast_row, column_vector);
        float64x2_t blended_row = vbslq_f64(column_mask, updated_row, current_row);
        vst1q_u8(streaming_state.za_rows[physical_row], vreinterpretq_u8_f64(blended_row));
    }
}

void SMOPA_S(uint32_t tile_index, uint8x16_t row_predicate, uint8x16_t column_predicate, int8x16_t row_vector, int8x16_t column_vector) {
    uint32_t bounded_tile = tile_index & 3U;
    alignas(16) int8_t row_bytes[16];
    alignas(16) int8_t column_bytes[16];
    vst1q_s8(row_bytes, row_vector);
    vst1q_s8(column_bytes, column_vector);

    for (uint32_t row_index = 0; row_index < 4U; ++row_index) {
        if (!is_predicate_lane_active(row_predicate, 4U, row_index)) {
            continue;
        }
        uint32_t physical_row = row_index * 4U + bounded_tile;
        alignas(16) int32_t accumulator_lanes[4];
        std::memcpy(accumulator_lanes, streaming_state.za_rows[physical_row], 16U);
        for (uint32_t column_index = 0; column_index < 4U; ++column_index) {
            if (!is_predicate_lane_active(column_predicate, 4U, column_index)) {
                continue;
            }
            int32_t dot_sum = 0;
            for (uint32_t inner_index = 0; inner_index < 4U; ++inner_index) {
                dot_sum += static_cast<int32_t>(row_bytes[row_index * 4U + inner_index]) *
                           static_cast<int32_t>(column_bytes[column_index * 4U + inner_index]);
            }
            accumulator_lanes[column_index] += dot_sum;
        }
        std::memcpy(streaming_state.za_rows[physical_row], accumulator_lanes, 16U);
    }
}

void UMOPA_S(uint32_t tile_index, uint8x16_t row_predicate, uint8x16_t column_predicate, uint8x16_t row_vector, uint8x16_t column_vector) {
    uint32_t bounded_tile = tile_index & 3U;
    alignas(16) uint8_t row_bytes[16];
    alignas(16) uint8_t column_bytes[16];
    vst1q_u8(row_bytes, row_vector);
    vst1q_u8(column_bytes, column_vector);

    for (uint32_t row_index = 0; row_index < 4U; ++row_index) {
        if (!is_predicate_lane_active(row_predicate, 4U, row_index)) {
            continue;
        }
        uint32_t physical_row = row_index * 4U + bounded_tile;
        alignas(16) uint32_t accumulator_lanes[4];
        std::memcpy(accumulator_lanes, streaming_state.za_rows[physical_row], 16U);
        for (uint32_t column_index = 0; column_index < 4U; ++column_index) {
            if (!is_predicate_lane_active(column_predicate, 4U, column_index)) {
                continue;
            }
            uint32_t dot_sum = 0;
            for (uint32_t inner_index = 0; inner_index < 4U; ++inner_index) {
                dot_sum += static_cast<uint32_t>(row_bytes[row_index * 4U + inner_index]) *
                           static_cast<uint32_t>(column_bytes[column_index * 4U + inner_index]);
            }
            accumulator_lanes[column_index] += dot_sum;
        }
        std::memcpy(streaming_state.za_rows[physical_row], accumulator_lanes, 16U);
    }
}

uint8x16_t LUTI2_B(uint8x16_t packed_indices, uint32_t part_index) {
    uint32_t bounded_part = part_index & 3U;
    alignas(16) uint8_t packed_bytes[16];
    alignas(16) uint8_t lookup_offsets[16];
    vst1q_u8(packed_bytes, packed_indices);
    uint32_t base_byte = bounded_part * 4U;
    for (uint32_t lane_index = 0; lane_index < 16U; ++lane_index) {
        uint8_t byte_value = packed_bytes[base_byte + (lane_index >> 2U)];
        uint8_t shift_amount = static_cast<uint8_t>((lane_index & 3U) * 2U);
        lookup_offsets[lane_index] = static_cast<uint8_t>((byte_value >> shift_amount) & 0x03U);
    }
    return vqtbl4q_u8(load_zt0_table_registers(), vld1q_u8(lookup_offsets));
}

uint16x8_t LUTI2_H(uint8x16_t packed_indices, uint32_t part_index) {
    uint32_t bounded_part = part_index & 7U;
    alignas(16) uint8_t packed_bytes[16];
    alignas(16) uint8_t lookup_offsets[16];
    vst1q_u8(packed_bytes, packed_indices);
    uint32_t base_byte = bounded_part * 2U;
    for (uint32_t lane_index = 0; lane_index < 8U; ++lane_index) {
        uint8_t byte_value = packed_bytes[base_byte + (lane_index >> 2U)];
        uint8_t shift_amount = static_cast<uint8_t>((lane_index & 3U) * 2U);
        uint8_t element_index = static_cast<uint8_t>((byte_value >> shift_amount) & 0x03U);
        lookup_offsets[lane_index * 2U] = static_cast<uint8_t>(element_index * 2U);
        lookup_offsets[lane_index * 2U + 1U] = static_cast<uint8_t>(element_index * 2U + 1U);
    }
    return vreinterpretq_u16_u8(vqtbl4q_u8(load_zt0_table_registers(), vld1q_u8(lookup_offsets)));
}

uint32x4_t LUTI2_W(uint8x16_t packed_indices, uint32_t part_index) {
    uint32_t bounded_part = part_index & 15U;
    alignas(16) uint8_t packed_bytes[16];
    alignas(16) uint8_t lookup_offsets[16];
    vst1q_u8(packed_bytes, packed_indices);
    uint8_t byte_value = packed_bytes[bounded_part];
    for (uint32_t lane_index = 0; lane_index < 4U; ++lane_index) {
        uint8_t element_index = static_cast<uint8_t>((byte_value >> (lane_index * 2U)) & 0x03U);
        for (uint32_t byte_offset = 0; byte_offset < 4U; ++byte_offset) {
            lookup_offsets[lane_index * 4U + byte_offset] = static_cast<uint8_t>(element_index * 4U + byte_offset);
        }
    }
    return vreinterpretq_u32_u8(vqtbl4q_u8(load_zt0_table_registers(), vld1q_u8(lookup_offsets)));
}

uint8x16_t LUTI4_B(uint8x16_t packed_indices, uint32_t part_index) {
    uint32_t bounded_part = part_index & 1U;
    alignas(16) uint8_t packed_bytes[16];
    alignas(16) uint8_t lookup_offsets[16];
    vst1q_u8(packed_bytes, packed_indices);
    uint32_t base_byte = bounded_part * 8U;
    for (uint32_t lane_index = 0; lane_index < 16U; ++lane_index) {
        uint8_t byte_value = packed_bytes[base_byte + (lane_index >> 1U)];
        uint8_t shift_amount = static_cast<uint8_t>((lane_index & 1U) * 4U);
        lookup_offsets[lane_index] = static_cast<uint8_t>((byte_value >> shift_amount) & 0x0FU);
    }
    return vqtbl4q_u8(load_zt0_table_registers(), vld1q_u8(lookup_offsets));
}

uint16x8_t LUTI4_H(uint8x16_t packed_indices, uint32_t part_index) {
    uint32_t bounded_part = part_index & 3U;
    alignas(16) uint8_t packed_bytes[16];
    alignas(16) uint8_t lookup_offsets[16];
    vst1q_u8(packed_bytes, packed_indices);
    uint32_t base_byte = bounded_part * 4U;
    for (uint32_t lane_index = 0; lane_index < 8U; ++lane_index) {
        uint8_t byte_value = packed_bytes[base_byte + (lane_index >> 1U)];
        uint8_t shift_amount = static_cast<uint8_t>((lane_index & 1U) * 4U);
        uint8_t element_index = static_cast<uint8_t>((byte_value >> shift_amount) & 0x0FU);
        lookup_offsets[lane_index * 2U] = static_cast<uint8_t>(element_index * 2U);
        lookup_offsets[lane_index * 2U + 1U] = static_cast<uint8_t>(element_index * 2U + 1U);
    }
    return vreinterpretq_u16_u8(vqtbl4q_u8(load_zt0_table_registers(), vld1q_u8(lookup_offsets)));
}

uint32x4_t LUTI4_W(uint8x16_t packed_indices, uint32_t part_index) {
    uint32_t bounded_part = part_index & 7U;
    alignas(16) uint8_t packed_bytes[16];
    alignas(16) uint8_t lookup_offsets[16];
    vst1q_u8(packed_bytes, packed_indices);
    uint32_t base_byte = bounded_part * 2U;
    for (uint32_t lane_index = 0; lane_index < 4U; ++lane_index) {
        uint8_t byte_value = packed_bytes[base_byte + (lane_index >> 1U)];
        uint8_t shift_amount = static_cast<uint8_t>((lane_index & 1U) * 4U);
        uint8_t element_index = static_cast<uint8_t>((byte_value >> shift_amount) & 0x0FU);
        for (uint32_t byte_offset = 0; byte_offset < 4U; ++byte_offset) {
            lookup_offsets[lane_index * 4U + byte_offset] = static_cast<uint8_t>(element_index * 4U + byte_offset);
        }
    }
    return vreinterpretq_u32_u8(vqtbl4q_u8(load_zt0_table_registers(), vld1q_u8(lookup_offsets)));
}

}