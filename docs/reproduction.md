# 复现指南

## 板端准备

记录环境为 Orange Pi AI Pro（Ascend 310B1）、Ubuntu 22.04.5 aarch64、Python 3.10.12。盘古服务使用 CANN 8.2.RC1、匹配的 NNAL 8.2.RC1 和 ATB Models 2.2T10。使用厂商提供的驱动、工具链和同架构的 Python 包。执行 `npu-smi info` 检查设备可用。`.om` 产物需要匹配实际板卡和 CANN 版本。

| 用途 | 放置位置或来源 |
| --- | --- |
| TFNet 词表 | `TFNET/vocab.pkl`，需与 TFNet 权重使用同一个词表，只加载受信任来源的 pickle |
| TFNet NPU 主干 | `npu_models/tfnet_backbone_64.om` |
| TFNet 分段时序模型 | `npu_models/segments/board_om/` 下的 `tfnet_temporal_normal_64.om`、`tfnet_temporal_spectral_64.om` 和 `tfnet_temporal_fusion_64.om` |
| 情绪、人脸检测 | `npu_models/emotion_resnet18.om`、`npu_models/yolov8n_face.om` |
| 盘古 | `models/llm/pangu_runtime/` 或 `PANGU_MODEL_PATH`，准备 ATB 兼容模型目录 |
| Piper | 以 `piper_tts_candidate_20261011/config.example.json` 为模板，设置模型目录后保存为同目录的 `config.json` |

[`scripts/`](../scripts/) 保留了模型导出、ATC 转换和设备自检入口。使用 `--help` 查看 Python 导出工具的输入规格。TFNet 导出需要上游源码、相匹配的训练检查点和词表，生成的模型须与词表顺序一致。表情模型的实验检查点和原板端 `.om` 未获可公开的分发来源。

## 启动与检查

在板上仓库根目录运行。为 API 和 Piper 准备 Python 3.10 环境，安装 `requirements.txt` 中适用于板卡的依赖和同平台的 `sherpa-onnx==1.13.8`。盘古使用已安装厂商 ATB Python 包的环境。命令中的尖括号表示各机器的安装位置。

```bash
export SIGNVERSION2_APP_DIR="$PWD"
export SIGNVERSION2_ROOT="$PWD"
find scripts piper_tts_candidate_20261011 -name '*.sh' -exec chmod +x {} +
```

依次在独立终端启动服务，等待各服务就绪：

```bash
# 盘古
export SIGNVERSION2_ROOT="$PWD"
export SIGNVERSION2_PYTHON='<atb-venv>/bin/python'
export SIGNVERSION2_CANN_HOME='<cann>/ascend-toolkit'
export PANGU_NNAL_INSTALL='<nnal>/atb'
export PANGU_ATB_HOME='<atb-models>'
export PANGU_MODEL_PATH='<pangu-model-directory>'
bash scripts/run_pangu_service.sh
```

```bash
# Piper，config.json 须通过其中的模型摘要校验
PYTHON_BIN="$PWD/.venv/bin/python" bash piper_tts_candidate_20261011/start_piper_candidate_20261011.sh
```

```bash
# API 与前端
export SIGNVERSION2_APP_DIR="$PWD"
export SIGNVERSION2_PYTHON="$PWD/.venv/bin/python"
export REWRITE_PROVIDER=local TTS_PROVIDER=local
export LOCAL_TTS_URL=http://127.0.0.1:18013/v1 LOCAL_TTS_RESPONSE_FORMAT=wav
bash scripts/run_api_service.sh
```

服务默认监听回环地址。在板端浏览器打开 `http://127.0.0.1:5002/camera`。使用有权处理的本地视频执行 `python board_e2e_acceptance.py sample.mp4 --output board-result.json`，需要 FFmpeg。另可用 `python tools/frontend_enter_acceptance.py sample.mp4` 执行浏览器验收，需要 Playwright 与 Chromium。生成的验收文件可能含字幕和音频引用，应保存在本地。

## 权重与数据来源

- TFNet 上游版本 `ee7cb6a253a711e8f3699a1e8e0943179268060c`。参见 [代码](https://github.com/woshisad159/TFNet/tree/ee7cb6a253a711e8f3699a1e8e0943179268060c) 和 [CE-CSL 论文](https://arxiv.org/abs/2409.11960)。按上游使用条件获取，仓库中保留项目自己的接入代码。
- openPangu-Embedded-1B-V1.1 历史来源版本 `6e1ea8c39750a556d3fb9f74ec1aa0925884b4f9`。基座 `model.safetensors` 的 SHA-256 为 `65e70c8ed758083a0735a5e1c8d82be3ebcaa71436fc9d02ea5593640e68896c`。参见 [历史模型来源](https://huggingface.co/FreedomIntelligence/openPangu-Embedded-1B-V1.1/tree/6e1ea8c39750a556d3fb9f74ec1aa0925884b4f9)。板端量化与加载格式须适配 ATB。
- Piper 的上游发布包为 [vits-piper-zh_CN-xiao_ya-medium-int8](https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-zh_CN-xiao_ya-medium-int8.tar.bz2)。下载后核对 `config.example.json` 中的 ONNX 摘要。按发布包中的模型与数据许可使用。

## 训练与历史实验

CUDA 路径见 `requirements-training-cuda.txt`。用 `python -m training.pangu_lora.prep --help` 查看数据准备、审查及源码适配参数，用 `python -m training.pangu_lora.train --help` 查看训练配置。训练使用经审查的准备集、经过校验的 openPangu 源码副本和明确的输出目录。使用 `python -m training.pangu_lora.paired_evaluation --help` 运行自有数据的配对评测。

历史板端 CTC 对照为 100 条回放输入，p50 618.90 → 176.88 ms。LoRA 历史 100 条 TFNet 输入的协议合法率为 0% → 100%，参考译文准确率为 9% → 8%。约 5.44 s 的全链路时间计至开始播音，使用导入素材和预合成音频复用。这些数值需要对应的冻结输入、权重、工具链与计时边界。公开仓库未包含真实录制、冻结样本和历史专用检查点，公开合成测试不报告这些历史数值。

自定义算子的 host、kernel 和 ONNX plugin 源码在 `ascend_ops/`。构建时使用与目标版本匹配的 CANN 算子工程模板，复制对应版本的三个源码组件，再用本仓库导出脚本生成对照图。原始算子构建产物与测量日志为外部输入。首发公开版尚未在全新板卡环境完成安装验证。

无硬件、无权重的回归检查以 README 和 CI 列出的两条命令为准。完整历史测试目录还包含使用专用检查点、冻结数据和早期服务接口的测试。首发整理时，抽查这些测试得到 134 项通过、19 项失败，失败包括资产缺失与旧版服务协议断言。
