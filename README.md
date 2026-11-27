# 香橙派离线手语语音表达系统

本项目在 Orange Pi AI Pro 上运行连续手语识别、情绪识别、受约束的中文改写和语音合成。TFNet 和情绪识别使用 Ascend NPU，openPangu 通过 ATB 提供本地改写服务，Piper 在 CPU 上合成中文语音。Piper 通过语速、音高和增益参数处理情绪表达。

## 在普通电脑上复现

使用 Python 3.11，在仓库根目录运行：

```bash
python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-smoke.txt
python -m scripts.reproduce_smoke
python -m pytest -q tests/test_signcore.py
```

第一条验证命令检查 CTC 重复词与剪枝行为，并输出固定种子的 48 条文本样本摘要。第二条运行 CTC、词错误率、置信度与候选结构测试。两条均使用合成输入，无需加速卡、凭据、视频或模型权重。

## 板端部署与实验

- [复现步骤、模型清单与指标口径](docs/reproduction.md)
- `signcore/` 维护 CTC 解码和证据结构，`signserver/` 提供 API、候选校验和服务调用。
- `TFNET/infer.py` 和 `tfnet_npu_backend.py` 接入识别模型，`emotion_recognizer.py` 接入表情及人脸检测模型。
- `pangu_npu_server.py` 提供板端改写，`piper_tts_candidate_20261011/` 提供离线语音合成。
- `training/pangu_lora/` 包含数据准备、LoRA 训练和配对评测工具，`ascend_ops/` 包含自定义算子实现。

源码许可与第三方资源请见 [LICENSE](LICENSE) 和 [THIRD_PARTY.md](THIRD_PARTY.md)。
