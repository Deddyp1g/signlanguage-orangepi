#include "register/register.h"

namespace domi {
Status ParseParamTFNetSpectralConvFrontV4(const ge::Operator& opSrc, ge::Operator& opDest)
{
    (void)opSrc;
    (void)opDest;
    return SUCCESS;
}

REGISTER_CUSTOM_OP("TFNetSpectralConvFrontV4")
    .FrameworkType(ONNX)
    .OriginOpType({"customize::1::TFNetSpectralConvFrontV4",
                   "ai.onnx::17::TFNetSpectralConvFrontV4"})
    .ParseParamsByOperatorFn(ParseParamTFNetSpectralConvFrontV4)
    .ImplyType(ImplyType::TVM);
}  // namespace domi
