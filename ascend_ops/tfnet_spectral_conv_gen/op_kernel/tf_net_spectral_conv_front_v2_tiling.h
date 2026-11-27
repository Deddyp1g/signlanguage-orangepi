#ifndef TF_NET_SPECTRAL_CONV_FRONT_V2_KERNEL_TILING_H
#define TF_NET_SPECTRAL_CONV_FRONT_V2_KERNEL_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)
// ATC prepends a host-generated TFNetSpectralConvFrontV2TilingData class.
// Use a distinct kernel-side view to avoid a JIT redefinition.
struct TFNetSpectralConvFrontV2KernelTilingData {
    uint32_t block_count = 4U;
};
#pragma pack()

#if defined(__CCE_AICORE__) || defined(__NPU_TILING__)
inline __aicore__ void InitTFNetSpectralConvFrontV2KernelTilingData(
    const __gm__ uint8_t* tiling, TFNetSpectralConvFrontV2KernelTilingData* const_data)
{
    const __gm__ uint32_t* source = reinterpret_cast<const __gm__ uint32_t*>(tiling);
    const_data->block_count = source[0];
}
#else
inline void InitTFNetSpectralConvFrontV2KernelTilingData(
    uint8_t* tiling, TFNetSpectralConvFrontV2KernelTilingData* const_data)
{
    const uint32_t* source = reinterpret_cast<const uint32_t*>(tiling);
    const_data->block_count = source[0];
}
#endif

#undef GET_TILING_DATA
#define GET_TILING_DATA(tiling_data, tiling_arg) \
    TFNetSpectralConvFrontV2KernelTilingData tiling_data; \
    InitTFNetSpectralConvFrontV2KernelTilingData(tiling_arg, &tiling_data)

#endif  // TF_NET_SPECTRAL_CONV_FRONT_V2_KERNEL_TILING_H
