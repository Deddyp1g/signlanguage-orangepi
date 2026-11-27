#include "register/register.h"

namespace domi {
Status ParseParamTFNetSpectralConvFrontV6(const ge::Operator& opSrc, ge::Operator& opDest)
{
    (void)opSrc;
    (void)opDest;
    return SUCCESS;
}

REGISTER_CUSTOM_OP("TFNetSpectralConvFrontV6")
    .FrameworkType(ONNX)
    .OriginOpType({"customize::1::TFNetSpectralConvFrontV6",
                   "ai.onnx::17::TFNetSpectralConvFrontV6"})
    .ParseParamsByOperatorFn(ParseParamTFNetSpectralConvFrontV6)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
