#include "register/register.h"

namespace domi {
Status ParseParamTFNetSpectralConvFrontV3(const ge::Operator& opSrc, ge::Operator& opDest)
{
    (void)opSrc;
    (void)opDest;
    return SUCCESS;
}

REGISTER_CUSTOM_OP("TFNetSpectralConvFrontV3")
    .FrameworkType(ONNX)
    .OriginOpType({"customize::1::TFNetSpectralConvFrontV3",
                   "ai.onnx::17::TFNetSpectralConvFrontV3"})
    .ParseParamsByOperatorFn(ParseParamTFNetSpectralConvFrontV3)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
