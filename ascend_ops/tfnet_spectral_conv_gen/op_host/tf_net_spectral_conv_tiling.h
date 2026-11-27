#ifndef TF_NET_SPECTRAL_CONV_TILING_H
#define TF_NET_SPECTRAL_CONV_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(TFNetSpectralConvTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, spectrum_offset_bytes);
  TILING_DATA_FIELD_DEF(uint32_t, pool1_offset_bytes);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(TFNetSpectralConv, TFNetSpectralConvTilingData)
}  // namespace optiling

#endif  // TF_NET_SPECTRAL_CONV_TILING_H
