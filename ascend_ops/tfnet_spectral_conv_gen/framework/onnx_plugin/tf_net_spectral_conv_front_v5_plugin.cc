#include "register/register.h"

namespace domi {
Status ParseParamTFNetSpectralConvFrontV5(const ge::Operator& opSrc, ge::Operator& opDest)
{
    (void)opSrc;
    (void)opDest;
    return SUCCESS;
}

REGISTER_CUSTOM_OP("TFNetSpectralConvFrontV5")
    .FrameworkType(ONNX)
    .OriginOpType({"customize::1::TFNetSpectralConvFrontV5",
                   "ai.onnx::17::TFNetSpectralConvFrontV5"})
    .ParseParamsByOperatorFn(ParseParamTFNetSpectralConvFrontV5)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
