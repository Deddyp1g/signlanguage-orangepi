#include "tf_net_spectral_conv_front_v2_tiling.h"
#include "register/op_def_registry.h"

#include <cstddef>
#include <cstdint>

namespace {
constexpr int64_t kWindowsShape[] = {1, 64, 1296};
constexpr int64_t kWeightShape[] = {1296, 1024};
constexpr uint32_t kBlockCount = 4U;

template <typename ShapeT, size_t N>
bool MatchesShape(const ShapeT& shape, const int64_t (&expected)[N])
{
    if (shape.GetDimNum() != N) {
        return false;
    }
    for (size_t index = 0; index < N; ++index) {
        if (shape.GetDim(index) != expected[index]) {
            return false;
        }
    }
    return true;
}

template <typename ContextT, typename ShapeGetterT>
bool ValidateInputShapes(ContextT* context, ShapeGetterT getShape)
{
    const auto* windows = getShape(context, 0);
    const auto* weight = getShape(context, 1);
    return windows != nullptr && weight != nullptr
        && MatchesShape(*windows, kWindowsShape)
        && MatchesShape(*weight, kWeightShape);
}

struct TilingShapeGetter {
    const gert::Shape* operator()(gert::TilingContext* context, size_t index) const
    {
        const gert::StorageShape* input = context->GetInputShape(index);
        return input == nullptr ? nullptr : &input->GetStorageShape();
    }
};

struct InferShapeGetter {
    const gert::Shape* operator()(gert::InferShapeContext* context, size_t index) const
    {
        return context->GetInputShape(index);
    }
};
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (context == nullptr || !ValidateInputShapes(context, TilingShapeGetter())) {
        return ge::GRAPH_FAILED;
    }
    TFNetSpectralConvFrontV2TilingData tiling;
    tiling.set_block_count(kBlockCount);
    gert::TilingData* raw_tiling = context->GetRawTilingData();
    if (raw_tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(raw_tiling->GetData(), raw_tiling->GetCapacity());
    raw_tiling->SetDataSize(tiling.GetDataSize());
    size_t* workspace_sizes = context->GetWorkspaceSizes(1);
    if (workspace_sizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace_sizes[0] = 0;
    return context->SetBlockDim(kBlockCount);
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr || !ValidateInputShapes(context, InferShapeGetter())) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* output = context->GetOutputShape(0);
    if (output == nullptr) {
        return ge::GRAPH_FAILED;
    }
    output->SetDimNum(3);
    output->SetDim(0, 1);
    output->SetDim(1, 64);
    output->SetDim(2, 1024);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return ge::GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class TFNetSpectralConvFrontV2 : public OpDef {
public:
    explicit TFNetSpectralConvFrontV2(const char* name) : OpDef(name)
    {
        this->Input("windows")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend310b");
    }
};

OP_ADD(TFNetSpectralConvFrontV2);
}  // namespace ops
