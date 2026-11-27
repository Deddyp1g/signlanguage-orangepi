#ifndef TF_NET_SPECTRAL_CONV_FRONT_V3_TILING_H
#define TF_NET_SPECTRAL_CONV_FRONT_V3_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TFNetSpectralConvFrontV3TilingData)
  TILING_DATA_FIELD_DEF(uint32_t, block_count);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(TFNetSpectralConvFrontV3, TFNetSpectralConvFrontV3TilingData)
}  // namespace optiling

#endif  // TF_NET_SPECTRAL_CONV_FRONT_V3_TILING_H
