#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kFftSize = 512;
constexpr uint32_t kInputTime = 64;
constexpr uint32_t kSpectrumChannels = 257;
constexpr uint32_t kConv1Channels = 1024;
constexpr uint32_t kConv1Kernel = 5;
constexpr uint32_t kConv1Time = 60;
constexpr uint32_t kPool1Time = 30;
constexpr uint32_t kConv2Channels = 1024;
constexpr uint32_t kConv2Kernel = 5;
constexpr uint32_t kConv2Time = 26;
constexpr uint32_t kOutputTime = 13;
constexpr uint32_t kFftStages = 9;

// Parameter contract: conv1_weight is frequency-mirror-folded to 257 bins;
// both convolution weights/biases must also have eval BatchNorm folded in.
// The kernel applies the ReLU and 2x max-pool after each convolution.

__aicore__ inline uint32_t ReverseNineBits(uint32_t value)
{
    uint32_t reversed = 0;
    for (uint32_t bit = 0; bit < kFftStages; ++bit) {
        reversed = (reversed << 1U) | (value & 1U);
        value >>= 1U;
    }
    return reversed;
}

__aicore__ inline float StageRootReal(uint32_t stage)
{
    switch (stage) {
        case 0: return -1.0F;
        case 1: return 0.0F;
        case 2: return 0.7071067811865475F;
        case 3: return 0.9238795325112867F;
        case 4: return 0.9807852804032304F;
        case 5: return 0.9951847266721969F;
        case 6: return 0.9987954562051724F;
        case 7: return 0.9996988186962042F;
        default: return 0.9999247018391445F;
    }
}

__aicore__ inline float StageRootImag(uint32_t stage)
{
    switch (stage) {
        case 0: return 0.0F;
        case 1: return -1.0F;
        case 2: return -0.7071067811865475F;
        case 3: return -0.3826834323650898F;
        case 4: return -0.1950903220161283F;
        case 5: return -0.0980171403295606F;
        case 6: return -0.0490676743274180F;
        case 7: return -0.0245412285229123F;
        default: return -0.0122715382857199F;
    }
}

__aicore__ inline float PositivePart(float value)
{
    return value > 0.0F ? value : 0.0F;
}
}  // namespace

class KernelTfNetSpectralConv {
public:
    __aicore__ inline KernelTfNetSpectralConv() {}

    __aicore__ inline void Init(GM_ADDR features, GM_ADDR conv1Weight, GM_ADDR conv1Bias,
                                GM_ADDR conv2Weight, GM_ADDR conv2Bias, GM_ADDR output,
                                GM_ADDR workspace, uint32_t spectrumOffsetBytes,
                                uint32_t pool1OffsetBytes)
    {
        featuresGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(features), kFftSize * kInputTime);
        conv1WeightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(conv1Weight),
                                       kConv1Channels * kSpectrumChannels * kConv1Kernel);
        conv1BiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(conv1Bias), kConv1Channels);
        conv2WeightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(conv2Weight),
                                       kConv2Channels * kConv2Channels * kConv2Kernel);
        conv2BiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(conv2Bias), kConv2Channels);
        outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output),
                                  kConv2Channels * kOutputTime);

        __gm__ uint8_t* workspaceBytes = reinterpret_cast<__gm__ uint8_t*>(workspace);
        spectrumGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(workspaceBytes + spectrumOffsetBytes),
            kSpectrumChannels * kInputTime);
        pool1Gm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(workspaceBytes + pool1OffsetBytes),
            kConv1Channels * kPool1Time);

        pipe_.InitBuffer(fftBuffer_, 2U * kFftSize * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        const LocalTensor<float> fft = fftBuffer_.Get<float>();
        ComputeRealSpectrum(fft);
        ComputeConv1AndPool();
        ComputeConv2AndPool();
    }

private:
    __aicore__ inline void ComputeRealSpectrum(const LocalTensor<float>& fft)
    {
        for (uint32_t time = 0; time < kInputTime; ++time) {
            // In-place radix-2 decimation-in-time FFT. Bit reversal makes the
            // scalar butterfly stages contiguous and avoids a second scratch buffer.
            for (uint32_t index = 0; index < kFftSize; ++index) {
                const uint32_t source = ReverseNineBits(index);
                fft.SetValue(index, static_cast<float>(featuresGm_.GetValue(source * kInputTime + time)));
                fft.SetValue(kFftSize + index, 0.0F);
            }

            for (uint32_t stage = 0; stage < kFftStages; ++stage) {
                const uint32_t span = 1U << (stage + 1U);
                const uint32_t halfSpan = span >> 1U;
                const float rootReal = StageRootReal(stage);
                const float rootImag = StageRootImag(stage);
                for (uint32_t base = 0; base < kFftSize; base += span) {
                    float twiddleReal = 1.0F;
                    float twiddleImag = 0.0F;
                    for (uint32_t offset = 0; offset < halfSpan; ++offset) {
                        const uint32_t evenIndex = base + offset;
                        const uint32_t oddIndex = evenIndex + halfSpan;
                        const float evenReal = fft.GetValue(evenIndex);
                        const float evenImag = fft.GetValue(kFftSize + evenIndex);
                        const float oddReal = fft.GetValue(oddIndex);
                        const float oddImag = fft.GetValue(kFftSize + oddIndex);

                        const float productReal = twiddleReal * oddReal - twiddleImag * oddImag;
                        const float productImag = twiddleReal * oddImag + twiddleImag * oddReal;
                        fft.SetValue(evenIndex, evenReal + productReal);
                        fft.SetValue(kFftSize + evenIndex, evenImag + productImag);
                        fft.SetValue(oddIndex, evenReal - productReal);
                        fft.SetValue(kFftSize + oddIndex, evenImag - productImag);

                        const float nextTwiddleReal = twiddleReal * rootReal - twiddleImag * rootImag;
                        twiddleImag = twiddleReal * rootImag + twiddleImag * rootReal;
                        twiddleReal = nextTwiddleReal;
                    }
                }
            }

            for (uint32_t frequency = 0; frequency < kSpectrumChannels; ++frequency) {
                const float real = fft.GetValue(frequency) / 512.0F;
                const float imag = fft.GetValue(kFftSize + frequency) / 512.0F;
                fft.SetValue(frequency, real * real + imag * imag);
            }
            AscendC::Sqrt(fft, fft, static_cast<int32_t>(kSpectrumChannels));
            for (uint32_t frequency = 0; frequency < kSpectrumChannels; ++frequency) {
                spectrumGm_.SetValue(frequency * kInputTime + time, fft.GetValue(frequency));
            }
        }
    }

    __aicore__ inline float Conv1At(uint32_t outputChannel, uint32_t outputTime)
    {
        float sum = static_cast<float>(conv1BiasGm_.GetValue(outputChannel));
        for (uint32_t inputChannel = 0; inputChannel < kSpectrumChannels; ++inputChannel) {
            for (uint32_t kernel = 0; kernel < kConv1Kernel; ++kernel) {
                const uint32_t inputTime = outputTime + kernel;
                const uint32_t weightIndex =
                    (outputChannel * kSpectrumChannels + inputChannel) * kConv1Kernel + kernel;
                const float activation = spectrumGm_.GetValue(inputChannel * kInputTime + inputTime);
                const float weight = static_cast<float>(conv1WeightGm_.GetValue(weightIndex));
                sum += activation * weight;
            }
        }
        return sum;
    }

    __aicore__ inline void ComputeConv1AndPool()
    {
        for (uint32_t outputChannel = 0; outputChannel < kConv1Channels; ++outputChannel) {
            for (uint32_t pooledTime = 0; pooledTime < kPool1Time; ++pooledTime) {
                const uint32_t convTime = pooledTime * 2U;
                const float first = PositivePart(Conv1At(outputChannel, convTime));
                const float second = PositivePart(Conv1At(outputChannel, convTime + 1U));
                pool1Gm_.SetValue(outputChannel * kPool1Time + pooledTime,
                                  first > second ? first : second);
            }
        }
    }

    __aicore__ inline float Conv2At(uint32_t outputChannel, uint32_t outputTime)
    {
        float sum = static_cast<float>(conv2BiasGm_.GetValue(outputChannel));
        for (uint32_t inputChannel = 0; inputChannel < kConv2Channels; ++inputChannel) {
            for (uint32_t kernel = 0; kernel < kConv2Kernel; ++kernel) {
                const uint32_t inputTime = outputTime + kernel;
                const uint32_t weightIndex =
                    (outputChannel * kConv2Channels + inputChannel) * kConv2Kernel + kernel;
                const float activation = pool1Gm_.GetValue(inputChannel * kPool1Time + inputTime);
                const float weight = static_cast<float>(conv2WeightGm_.GetValue(weightIndex));
                sum += activation * weight;
            }
        }
        return sum;
    }

    __aicore__ inline void ComputeConv2AndPool()
    {
        for (uint32_t outputChannel = 0; outputChannel < kConv2Channels; ++outputChannel) {
            for (uint32_t outputTime = 0; outputTime < kOutputTime; ++outputTime) {
                const uint32_t convTime = outputTime * 2U;
                const float first = PositivePart(Conv2At(outputChannel, convTime));
                const float second = PositivePart(Conv2At(outputChannel, convTime + 1U));
                outputGm_.SetValue(outputChannel * kOutputTime + outputTime,
                                   static_cast<half>(first > second ? first : second));
            }
        }
    }

    GlobalTensor<half> featuresGm_;
    GlobalTensor<half> conv1WeightGm_;
    GlobalTensor<half> conv1BiasGm_;
    GlobalTensor<half> conv2WeightGm_;
    GlobalTensor<half> conv2BiasGm_;
    GlobalTensor<float> spectrumGm_;
    GlobalTensor<float> pool1Gm_;
    GlobalTensor<half> outputGm_;
    TPipe pipe_;
    TBuf<TPosition::VECCALC> fftBuffer_;
};

extern "C" __global__ __aicore__ void tf_net_spectral_conv(
    GM_ADDR features, GM_ADDR conv1_weight, GM_ADDR conv1_bias,
    GM_ADDR conv2_weight, GM_ADDR conv2_bias, GM_ADDR output,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    KernelTfNetSpectralConv kernel;
    kernel.Init(features, conv1_weight, conv1_bias, conv2_weight, conv2_bias,
                output, workspace, tiling_data.spectrum_offset_bytes,
                tiling_data.pool1_offset_bytes);
    kernel.Process();
}
