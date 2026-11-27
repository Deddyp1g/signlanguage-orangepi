#include "kernel_operator.h"
#include "tf_net_spectral_conv_front_v2_tiling.h"

using namespace AscendC;

namespace {
constexpr uint32_t kM = 64U;
constexpr uint32_t kK = 1296U;
constexpr uint32_t kN = 1024U;
constexpr uint32_t kBlockCount = 4U;
constexpr uint32_t kTileN = 256U;
constexpr uint32_t kTileK = 16U;
constexpr uint32_t kCubeBlock = 16U;
}

class KernelTfNetSpectralConvFrontV2 {
public:
    __aicore__ inline KernelTfNetSpectralConvFrontV2() {}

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
        LocalTensor<half> a1Local = a1Buffer_.Get<half>();
        LocalTensor<half> b1Local = b1Buffer_.Get<half>();
        LocalTensor<half> a2Local = a2Buffer_.Get<half>();
        LocalTensor<half> b2Local = b2Buffer_.Get<half>();
        LocalTensor<float> cLocal = cBuffer_.Get<float>();
        // DAV-M300 TPipe owns M_MTE1 events 0/1/2 and waits for them on
        // destruction. Do not consume its startup flags in our L0 fence.
        const auto mToMte1 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::M_MTE1));

        for (uint32_t k_iter = 0; k_iter < kK / kTileK; ++k_iter) {
            DataCopy(a1Local, windowsGm_[k_iter * kTileK],
                     Nd2NzParams{1, kM, kTileK, 0, kK, kM, 1, 0});
            DataCopy(b1Local, weightGm_[k_iter * kTileK * kN],
                     Nd2NzParams{1, kTileK, kTileN, 0, kN, kTileK, 1, 0});
            SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);

            // Ascend310B1 / DAV-M300 supports the V1 L1-to-L0 LoadData contract.
            // Each repeat loads one 16x16 NZ fractal from the contiguous A tile.
            LoadData2DParams aLoadParams;
            aLoadParams.startIndex = 0;
            aLoadParams.repeatTimes = kM / kCubeBlock;
            aLoadParams.srcStride = 1;
            aLoadParams.dstGap = 0;
            aLoadParams.ifTranspose = false;
            aLoadParams.sid = 0;
            aLoadParams.addrMode = 0;
            LoadData(a2Local, a1Local, aLoadParams);

            // B is sixteen contiguous NZ fractals; Mmad consumes the transpose.
            LoadData2DParams bLoadParams;
            bLoadParams.startIndex = 0;
            bLoadParams.repeatTimes = kTileN / kCubeBlock;
            bLoadParams.srcStride = 1;
            bLoadParams.dstGap = 0;
            bLoadParams.ifTranspose = true;
            bLoadParams.sid = 0;
            bLoadParams.addrMode = 0;
            LoadData(b2Local, b1Local, bLoadParams);

            // Do not overwrite the single-buffered L1 tiles until both loads retire.
            SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);

            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);

            MmadParams mmadParams;
            mmadParams.m = kM;
            mmadParams.n = kTileN;
            mmadParams.k = kTileK;
            mmadParams.cmatrixSource = false;
            mmadParams.cmatrixInitVal = (k_iter == 0);
            // Use the explicit M_MTE1 / M_FIX fences consistently. Enabling
            // MMAD unit flags alone while Fixpipe uses zero is not a pair.
            // Unit-flag pipelining needs its own matched producer/consumer test.
            mmadParams.unitFlag = 0;
            Mmad(cLocal, a2Local, b2Local, mmadParams);

            // Mmad consumes L0A/L0B asynchronously; fence before LoadData reuses them.
            SetFlag<HardEvent::M_MTE1>(mToMte1);
            WaitFlag<HardEvent::M_MTE1>(mToMte1);
        }

        SetFlag<HardEvent::M_FIX>(EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(EVENT_ID0);

        FixpipeParamsV220 fixpipeParams;
        fixpipeParams.nSize = kTileN;
        fixpipeParams.mSize = kM;
        fixpipeParams.srcStride = kM;
        // Default CFG_ROW_MAJOR enables NZ2ND: dstStride is the ND row width
        // in elements. Only CFG_NZ uses 32-byte units (CANN 8.2 API contract).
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

extern "C" __global__ __aicore__ void tf_net_spectral_conv_front_v2(
    GM_ADDR windows, GM_ADDR weight, GM_ADDR output,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    // All dimensions and the 4-way N split are compile-time constants. Some
    // static ATC wrappers pass a null tiling pointer, so do not dereference it.
    (void)tiling;
    if (GetBlockIdx() >= kBlockCount) {
        return;
    }
    KernelTfNetSpectralConvFrontV2 kernel;
    kernel.Init(windows, weight, output);
    kernel.Process();
}
