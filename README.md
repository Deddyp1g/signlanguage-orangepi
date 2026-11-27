# 基于 CSLR 语义补全和情绪识别的手语实时语音表达系统

本项目是电子科技大学校级大创项目。

系统在 Orange Pi AI Pro 上将一段连续手语视频转换成中文字幕和语音。网页支持用摄像头录制，也可以导入本地视频。录制模式下，按住 Enter 或映射为 Enter 的 USB 脚踏开始采集，松开后提交处理。系统用 TFNet 识别手语词序，再根据已有候选整理成便于阅读和听懂的中文句子。面部表情识别为语音提供语气参数。

## 系统怎么工作

```mermaid
flowchart TD
    A["摄像头录制或导入视频"] --> B["TFNet 连续手语识别 · 昇腾 NPU"]
    A --> C["面部表情识别 · 昇腾 NPU"]
    B --> D["CTC 解码 · CPU"]
    D --> E["盘古受约束改写 · 昇腾 NPU"]
    E --> F["校验候选与关键事实"]
    F --> G["显示中文字幕"]
    F --> H["Piper 离线合成 · CPU"]
    C -->|情绪与韵律参数| H
    H --> I["扬声器播报"]
```

- **手语识别。** TFNet 通过昇腾 ACL 执行视觉推理，CPU 上的 CTC 前缀束搜索生成候选词序。解码器复用同一时间步的类别排序结果。
- **中文改写。** `openPangu-Embedded-1B-V1.1` 通过 ATB 提供本地推理。服务用候选词序约束改写，校验对象、否定和数字等关键信息，再决定字幕更新和语音播放。
- **情绪与语音。** 人脸检测和表情推理在 NPU 上运行。Piper 在 CPU 上离线合成，按中性、开心、悲伤和愤怒四档调整语速、音高和增益。
- **前后端交互。** 浏览器将视频帧提交给 FastAPI，按任务编号查询识别和合成状态，在页面上更新字幕与音频。

## 代码在哪里

| 目录或文件 | 内容 |
| --- | --- |
| [`signcore/`](signcore/) 与 [`signserver/`](signserver/) | CTC 解码、候选证据、API、改写校验与任务编排 |
| [`TFNET/infer.py`](TFNET/infer.py) 与 [`emotion_recognizer.py`](emotion_recognizer.py) | 连续手语、面部表情与人脸检测的板端接入 |
| [`pangu_npu_server.py`](pangu_npu_server.py) 与 [`piper_tts_candidate_20261011/`](piper_tts_candidate_20261011/) | 盘古推理服务与 Piper 语音服务 |
| [`templates/`](templates/) 与 [`static/`](static/) | 摄像头交互、字幕显示与音频播放界面 |
| [`training/pangu_lora/`](training/pangu_lora/) | 盘古 LoRA 的数据准备、训练与配对评测工具 |
| [`ascend_ops/`](ascend_ops/) | TFNet 投影算子实验的 AscendC 实现与 ONNX 插件 |
| [`scripts/`](scripts/) | 模型导出、ATC 转换及服务启动脚本 |

## 快速验证与板端部署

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

运行完整系统需要 Orange Pi AI Pro、匹配的昇腾运行环境和模型文件。启动服务后，在板端浏览器打开 `http://127.0.0.1:5002/camera`。模型清单、启动命令和板端验证步骤见[复现指南](docs/reproduction.md)。

## 许可证

源码许可与第三方资源请见 [LICENSE](LICENSE) 和 [THIRD_PARTY.md](THIRD_PARTY.md)。
