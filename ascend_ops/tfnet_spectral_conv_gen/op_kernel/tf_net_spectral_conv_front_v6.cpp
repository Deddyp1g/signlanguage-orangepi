#include "kernel_operator.h"
#include "tf_net_spectral_conv_front_v6_tiling.h"

using namespace AscendC;

namespace {
constexpr uint32_t kM = 64U;
constexpr uint32_t kK = 1296U;
constexpr uint32_t kN = 1024U;
constexpr uint32_t kBlockCount = 4U;
constexpr uint32_t kTileN = 256U;
constexpr uint32_t kTileK = 128U;
constexpr uint32_t kCubeBlock = 16U;
constexpr uint32_t kFullKIterations = kK / kTileK;
constexpr uint32_t kTailK = kK % kTileK;
constexpr uint32_t kTileCount = kFullKIterations + (kTailK == 0U ? 0U : 1U);
}

class KernelTfNetSpectralConvFrontV6 {
public:
    __aicore__ inline void Init(GM_ADDR windows, GM_ADDR weight, GM_ADDR output)
    {
        windowsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(windows), kM * kK);
        const uint32_t block = static_cast<uint32_t>(GetBlockIdx());
        weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight) + block * kTileN,
                                   kK * kN);
        outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output) + block * kTileN,
                                   kM * kN);

        pipe_.InitBuffer(a1Buffer0_, kM * kTileK * sizeof(half));
        pipe_.InitBuffer(b1Buffer0_, kTileK * kTileN * sizeof(half));
        pipe_.InitBuffer(a1Buffer1_, kM * kTileK * sizeof(half));
        pipe_.InitBuffer(b1Buffer1_, kTileK * kTileN * sizeof(half));
        pipe_.InitBuffer(a2Buffer_, kM * kTileK * sizeof(half));
        pipe_.InitBuffer(b2Buffer_, kTileK * kTileN * sizeof(half));
        pipe_.InitBuffer(cBuffer_, kM * kTileN * sizeof(float));

        mte2ToMte1_[0] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
        mte2ToMte1_[1] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE1>());
        mte1ToMte2_[0] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
        mte1ToMte2_[1] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE1_MTE2>());
        mToMte1_ = static_cast<event_t>(pipe_.FetchEventID(HardEvent::M_MTE1));
    }

    __aicore__ inline void Process()
    {
        PrefetchTile(0U, TileLength(0U), 0U);
        WaitMte2ToMte1(0U);

        for (uint32_t tile = 0U; tile < kTileCount; ++tile) {
            const uint32_t currentSlot = tile & 1U;
            const uint32_t nextTile = tile + 1U;
            const bool hasNext = nextTile < kTileCount;
            const uint32_t nextSlot = nextTile & 1U;

            if (hasNext) {
                PrefetchTile(nextTile * kTileK, TileLength(nextTile), nextSlot);
            }

            ProcessCurrentTile(TileLength(tile), tile == 0U, currentSlot);

            // The next ND->NZ transfer is queued before the current MMAD. Its
            // completion is consumed only after MMAD, allowing MTE2 and Cube
            // work to overlap while each slot retains a distinct event ID.
            if (hasNext) {
                WaitMte2ToMte1(nextSlot);
            }
        }

        LocalTensor<float> cLocal = cBuffer_.Get<float>();
        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

        FixpipeParamsV220 fixpipeParams;
        fixpipeParams.nSize = kTileN;
        fixpipeParams.mSize = kM;
        fixpipeParams.srcStride = kM;
        fixpipeParams.dstStride = kN;
        fixpipeParams.quantPre = QuantMode_t::F322F16;
        fixpipeParams.deqScalar = 0;
        fixpipeParams.ndNum = 1;
        fixpipeParams.srcNdStride = 0;
        fixpipeParams.dstNdStride = 0;
        Fixpipe(outputGm_, cLocal, fixpipeParams);
        PipeBarrier<PIPE_ALL>();

        pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(mte2ToMte1_[0]);
        pipe_.ReleaseEventID<HardEvent::MTE2_MTE1>(mte2ToMte1_[1]);
        pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(mte1ToMte2_[0]);
        pipe_.ReleaseEventID<HardEvent::MTE1_MTE2>(mte1ToMte2_[1]);
    }

private:
    __aicore__ inline uint32_t TileLength(uint32_t tile) const
    {
        return tile < kFullKIterations ? kTileK : kTailK;
    }

    __aicore__ inline LocalTensor<half> A1(uint32_t slot)
    {
        return slot == 0U ? a1Buffer0_.Get<half>() : a1Buffer1_.Get<half>();
    }

    __aicore__ inline LocalTensor<half> B1(uint32_t slot)
    {
        return slot == 0U ? b1Buffer0_.Get<half>() : b1Buffer1_.Get<half>();
    }

    __aicore__ inline void PrefetchTile(uint32_t kOffset, uint32_t tileK, uint32_t slot)
    {
        LocalTensor<half> a1Local = A1(slot);
        LocalTensor<half> b1Local = B1(slot);
        const uint16_t tileK16 = static_cast<uint16_t>(tileK);
        DataCopy(a1Local, windowsGm_[kOffset],
                 Nd2NzParams{1, static_cast<uint16_t>(kM), tileK16, 0, kK,
                              static_cast<uint16_t>(kM), 1, 0});
        DataCopy(b1Local, weightGm_[kOffset * kN],
                 Nd2NzParams{1, tileK16, kTileN, 0, kN, tileK16, 1, 0});
    }

    __aicore__ inline void WaitMte2ToMte1(uint32_t slot)
    {
        SetFlag<HardEvent::MTE2_MTE1>(mte2ToMte1_[slot]);
        WaitFlag<HardEvent::MTE2_MTE1>(mte2ToMte1_[slot]);
    }

    __aicore__ inline void ProcessCurrentTile(uint32_t tileK, bool initC, uint32_t slot)
    {
        LocalTensor<half> a1Local = A1(slot);
        LocalTensor<half> b1Local = B1(slot);
        LocalTensor<half> a2Local = a2Buffer_.Get<half>();
        LocalTensor<half> b2Local = b2Buffer_.Get<half>();
        LocalTensor<float> cLocal = cBuffer_.Get<float>();
        const uint16_t tileK16 = static_cast<uint16_t>(tileK);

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

        SetFlag<HardEvent::MTE1_MTE2>(mte1ToMte2_[slot]);
        WaitFlag<HardEvent::MTE1_MTE2>(mte1ToMte2_[slot]);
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

        SetFlag<HardEvent::M_MTE1>(mToMte1_);
        WaitFlag<HardEvent::M_MTE1>(mToMte1_);
    }

    GlobalTensor<half> windowsGm_;
    GlobalTensor<half> weightGm_;
    GlobalTensor<half> outputGm_;
    TPipe pipe_;
    TBuf<TPosition::A1> a1Buffer0_;
    TBuf<TPosition::B1> b1Buffer0_;
    TBuf<TPosition::A1> a1Buffer1_;
    TBuf<TPosition::B1> b1Buffer1_;
    TBuf<TPosition::A2> a2Buffer_;
    TBuf<TPosition::B2> b2Buffer_;
    TBuf<TPosition::CO1> cBuffer_;
    event_t mte2ToMte1_[2];
    event_t mte1ToMte2_[2];
    event_t mToMte1_;
};

extern "C" __global__ __aicore__ void tf_net_spectral_conv_front_v6(
    GM_ADDR windows, GM_ADDR weight, GM_ADDR output, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    (void)tiling;
    if (GetBlockIdx() >= kBlockCount) {
        return;
    }
    KernelTfNetSpectralConvFrontV6 kernel;
    kernel.Init(windows, weight, output);
    kernel.Process();
}
