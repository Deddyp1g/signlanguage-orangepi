#ifndef TF_NET_SPECTRAL_CONV_FRONT_V5_KERNEL_TILING_H
#define TF_NET_SPECTRAL_CONV_FRONT_V5_KERNEL_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

#pragma pack(1)
struct TFNetSpectralConvFrontV5KernelTilingData {
    uint32_t block_count = 8U;
};
#pragma pack()

#endif  // TF_NET_SPECTRAL_CONV_FRONT_V5_KERNEL_TILING_H
