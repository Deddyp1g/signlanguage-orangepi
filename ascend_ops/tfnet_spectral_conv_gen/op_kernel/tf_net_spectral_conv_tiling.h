#ifndef TF_NET_SPECTRAL_CONV_KERNEL_TILING_H
#define TF_NET_SPECTRAL_CONV_KERNEL_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)
struct TFNetSpectralConvTilingData {
    uint32_t spectrum_offset_bytes = 0;
    uint32_t pool1_offset_bytes = 0;
};
#pragma pack()

#if defined(__CCE_AICORE__) || defined(__NPU_TILING__)
inline __aicore__ void InitTFNetSpectralConvTilingData(
    const __gm__ uint8_t* tiling, TFNetSpectralConvTilingData* const_data)
{
    const __gm__ uint32_t* source = reinterpret_cast<const __gm__ uint32_t*>(tiling);
    uint32_t* destination = reinterpret_cast<uint32_t*>(const_data);
    for (uint32_t index = 0; index < sizeof(TFNetSpectralConvTilingData) / sizeof(uint32_t); ++index) {
        destination[index] = source[index];
    }
}
#else
inline void InitTFNetSpectralConvTilingData(
    uint8_t* tiling, TFNetSpectralConvTilingData* const_data)
{
    const uint32_t* source = reinterpret_cast<const uint32_t*>(tiling);
    uint32_t* destination = reinterpret_cast<uint32_t*>(const_data);
    for (uint32_t index = 0; index < sizeof(TFNetSpectralConvTilingData) / sizeof(uint32_t); ++index) {
        destination[index] = source[index];
    }
}
#endif

#undef GET_TILING_DATA
#define GET_TILING_DATA(tiling_data, tiling_arg) \
    TFNetSpectralConvTilingData tiling_data; \
    InitTFNetSpectralConvTilingData(tiling_arg, &tiling_data)

#endif
