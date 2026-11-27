#ifndef TF_NET_SPECTRAL_CONV_FRONT_V6_KERNEL_TILING_H
#define TF_NET_SPECTRAL_CONV_FRONT_V6_KERNEL_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)
struct TFNetSpectralConvFrontV6KernelTilingData {
    uint32_t block_count = 4U;
};
#pragma pack()

#endif  // TF_NET_SPECTRAL_CONV_FRONT_V6_KERNEL_TILING_H
