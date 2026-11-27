#include "tf_net_spectral_conv_tiling.h"
#include "register/op_def_registry.h"

#include <cstddef>
#include <cstdint>

namespace {
constexpr int64_t kFeaturesShape[] = {1, 512, 64};
constexpr int64_t kConv1WeightShape[] = {1024, 257, 5};
constexpr int64_t kConv1BiasShape[] = {1024};
constexpr int64_t kConv2WeightShape[] = {1024, 1024, 5};
constexpr int64_t kConv2BiasShape[] = {1024};
constexpr uint32_t kSpectrumElements = 257U * 64U;
constexpr uint32_t kPool1Elements = 1024U * 30U;
constexpr uint32_t kWorkspaceAlignmentBytes = 512U;

constexpr uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return ((value + alignment - 1U) / alignment) * alignment;
}

constexpr uint32_t kSpectrumOffsetBytes = 0U;
constexpr uint32_t kPool1OffsetBytes =
    AlignUp(kSpectrumElements * static_cast<uint32_t>(sizeof(float)), kWorkspaceAlignmentBytes);
constexpr uint32_t kWorkspaceBytes =
    kPool1OffsetBytes + kPool1Elements * static_cast<uint32_t>(sizeof(float));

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

const int64_t* const kExpectedInputShapes[] = {
    kFeaturesShape,
    kConv1WeightShape,
    kConv1BiasShape,
    kConv2WeightShape,
    kConv2BiasShape,
};
constexpr size_t kExpectedInputRanks[] = {3U, 3U, 1U, 3U, 1U};

template <typename ContextT, typename ShapeGetterT>
bool ValidateInputShapes(ContextT* context, ShapeGetterT getShape)
{
    for (size_t index = 0; index < sizeof(kExpectedInputRanks) / sizeof(kExpectedInputRanks[0]); ++index) {
        const auto* shape = getShape(context, index);
        if (shape == nullptr || shape->GetDimNum() != kExpectedInputRanks[index]) {
            return false;
        }
        for (size_t dim = 0; dim < kExpectedInputRanks[index]; ++dim) {
            if (shape->GetDim(dim) != kExpectedInputShapes[index][dim]) {
                return false;
            }
        }
    }
    return true;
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

    TFNetSpectralConvTilingData tiling;
    tiling.set_spectrum_offset_bytes(kSpectrumOffsetBytes);
    tiling.set_pool1_offset_bytes(kPool1OffsetBytes);

    gert::TilingData* raw_tiling = context->GetRawTilingData();
    if (raw_tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(raw_tiling->GetData(), raw_tiling->GetCapacity());
    raw_tiling->SetDataSize(tiling.GetDataSize());
    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaceSizes[0] = kWorkspaceBytes;

    // One block owns both convolution stages. This is the deliberately simple,
    // race-free baseline; later tilings may split work after adding stage kernels.
    return context->SetBlockDim(1);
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
    output->SetDim(1, 1024);
    output->SetDim(2, 13);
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
class TFNetSpectralConv : public OpDef {
public:
    explicit TFNetSpectralConv(const char* name) : OpDef(name)
    {
        this->Input("features")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("conv1_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("conv1_bias")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("conv2_weight")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("conv2_bias")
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

OP_ADD(TFNetSpectralConv);
}  // namespace ops
