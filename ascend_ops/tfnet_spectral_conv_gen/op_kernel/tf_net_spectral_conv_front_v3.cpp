#include "kernel_operator.h"
#include "tf_net_spectral_conv_front_v3_tiling.h"

using namespace AscendC;

namespace {
constexpr uint32_t kM = 64U;
constexpr uint32_t kK = 1296U;
constexpr uint32_t kN = 1024U;
constexpr uint32_t kBlockCount = 4U;
constexpr uint32_t kTileN = 256U;
constexpr uint32_t kTileK = 64U;
constexpr uint32_t kCubeBlock = 16U;
constexpr uint32_t kFullKIterations = kK / kTileK;
constexpr uint32_t kTailK = kK % kTileK;
}

class KernelTfNetSpectralConvFrontV3 {
public:
    __aicore__ inline void Init(GM_ADDR windows, GM_ADDR weight, GM_ADDR output)
    {
        windowsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(windows), kM * kK);
        const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
        weightGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(weight) + block * kTileN, kK * kN);
        outputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ half*>(output) + block * kTileN, kM * kN);

        pipe_.InitBuffer(a1Buffer_, kM * kTileK * sizeof(half));
        pipe_.InitBuffer(b1Buffer_, kTileK * kTileN * sizeof(half));
        pipe_.InitBuffer(a2Buffer_, kM * kTileK * sizeof(half));
        pipe_.InitBuffer(b2Buffer_, kTileK * kTileN * sizeof(half));
        pipe_.InitBuffer(cBuffer_, kM * kTileN * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const auto mToMte1 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::M_MTE1));
        for (uint32_t k_iter = 0; k_iter < kFullKIterations; ++k_iter) {
            ProcessTile(k_iter * kTileK, kTileK, k_iter == 0U, mToMte1);
        }
        if (kTailK != 0U) {
            ProcessTile(kFullKIterations * kTileK, kTailK, false, mToMte1);
        }

        LocalTensor<float> cLocal = cBuffer_.Get<float>();
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

        FixpipeParamsV220 fixpipeParams;
        fixpipeParams.nSize = kTileN;
        fixpipeParams.mSize = kM;
        fixpipeParams.srcStride = kM;
        // CFG_ROW_MAJOR is NZ->ND here; dstStride is measured in elements.
        fixpipeParams.dstStride = kN;
        fixpipeParams.quantPre = QuantMode_t::F322F16;
        fixpipeParams.deqScalar = 0;
        fixpipeParams.ndNum = 1;
        fixpipeParams.srcNdStride = 0;
        fixpipeParams.dstNdStride = 0;
        Fixpipe(outputGm_, cLocal, fixpipeParams);
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void ProcessTile(uint32_t kOffset, uint32_t tileK, bool initC,
                                      event_t mToMte1)
    {
        LocalTensor<half> a1Local = a1Buffer_.Get<half>();
        LocalTensor<half> b1Local = b1Buffer_.Get<half>();
        LocalTensor<half> a2Local = a2Buffer_.Get<half>();
        LocalTensor<half> b2Local = b2Buffer_.Get<half>();
        LocalTensor<float> cLocal = cBuffer_.Get<float>();
        const uint16_t tileK16 = static_cast<uint16_t>(tileK);
        DataCopy(a1Local, windowsGm_[kOffset],
                 Nd2NzParams{1, static_cast<uint16_t>(kM), tileK16, 0, kK,
                             static_cast<uint16_t>(kM), 1, 0});
        DataCopy(b1Local, weightGm_[kOffset * kN],
                 Nd2NzParams{1, tileK16, kTileN, 0, kN, tileK16, 1, 0});
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

        // DAV-M300 V1 LoadData consumes 16x16 NZ fractals. Load all M/K
        // fractals explicitly for the 64-wide tile; the tail uses one K block.
        for (uint32_t m_iter = 0; m_iter < kM / kCubeBlock; ++m_iter) {
            LoadData2DParams aLoadParams;
            aLoadParams.startIndex = 0;
            aLoadParams.repeatTimes = tileK / kCubeBlock;
            aLoadParams.srcStride = kM / kCubeBlock;
            aLoadParams.dstGap = 0;
            aLoadParams.ifTranspose = false;
            aLoadParams.sid = 0;
            aLoadParams.addrMode = 0;
            LoadData(a2Local[m_iter * tileK * kCubeBlock],
                     a1Local[m_iter * (512U / sizeof(half))], aLoadParams);
        }
        for (uint32_t k_iter = 0; k_iter < tileK / kCubeBlock; ++k_iter) {
            LoadData2DParams bLoadParams;
            bLoadParams.startIndex = 0;
            bLoadParams.repeatTimes = kTileN / kCubeBlock;
            bLoadParams.srcStride = tileK / kCubeBlock;
            bLoadParams.dstGap = 0;
            bLoadParams.ifTranspose = true;
            bLoadParams.sid = 0;
            bLoadParams.addrMode = 0;
            LoadData(b2Local[k_iter * kTileN * kCubeBlock],
                     b1Local[k_iter * (512U / sizeof(half))], bLoadParams);
        }

        // Retire L1 reads before overwriting the tile, and L0 writes before MMAD.
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

        MmadParams params;
        params.m = kM;
        params.n = kTileN;
        params.k = tileK;
        params.cmatrixSource = false;
        params.cmatrixInitVal = initC;
        params.unitFlag = 0;
        Mmad(cLocal, a2Local, b2Local, params);

        SetFlag<HardEvent::M_MTE1>(mToMte1);
        WaitFlag<HardEvent::M_MTE1>(mToMte1);
    }

    GlobalTensor<half> windowsGm_;
    GlobalTensor<half> weightGm_;
    GlobalTensor<half> outputGm_;
    TPipe pipe_;
    TBuf<TPosition::A1> a1Buffer_;
    TBuf<TPosition::B1> b1Buffer_;
    TBuf<TPosition::A2> a2Buffer_;
    TBuf<TPosition::B2> b2Buffer_;
    TBuf<TPosition::CO1> cBuffer_;
};

extern "C" __global__ __aicore__ void tf_net_spectral_conv_front_v3(
    GM_ADDR windows, GM_ADDR weight, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    if (GetBlockIdx() >= kBlockCount) {
        return;
    }
    KernelTfNetSpectralConvFrontV3 kernel;
    kernel.Init(windows, weight, output);
    kernel.Process();
}
