#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
情绪识别模块
封装了表情识别功能，基于ResNet18和YOLO人脸检测
"""

import os
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from collections import Counter
from device_policy import DevicePolicyError, require_npu_capabilities
from npu_runtime import try_create_om_session

# 可选依赖：OpenCV / YOLO
try:
    import cv2
except ImportError:
    cv2 = None
    print("[WARN] 未安装 opencv-python，无法画框或使用摄像头。")

class EmotionRecognizer:
    # 定义情绪类别
    CLASS_NAMES = [
        "愤怒",
        "厌恶",
        "恐惧",
        "开心",
        "中性",
        "悲伤",
        "惊讶"
    ]

    IMG_SIZE = 224

    def __init__(self, ckpt_path=None, yolo_weights_path=None, emotion_om_path=None, yolo_om_path=None):
        """
        初始化情绪识别器

        Args:
            ckpt_path: 表情识别模型权重路径
            yolo_weights_path: YOLO人脸检测权重路径
        """
        self._readiness = require_npu_capabilities(("emotion", "face"))
        # 仅用于图像预处理和向 OM 传递 host tensor，不代表 CPU 模型后端。
        self.host_device = torch.device("cpu")

        if emotion_om_path is None:
            emotion_om_path = os.getenv("SIGNVERSION2_EMOTION_OM", "")
        if yolo_om_path is None:
            yolo_om_path = os.getenv("SIGNVERSION2_YOLO_OM", "")

        self.emotion_om = try_create_om_session(emotion_om_path)
        self.yolo_om = try_create_om_session(yolo_om_path)

        # 当前部署入口只接受 OM 后端；不存在 CPU 模型或 YOLO fallback。
        self.emotion_model = None
        self.yolo_model = None

        # 获取图像转换
        self.infer_transform = self._get_infer_transform()

    def _load_emotion_model(self, ckpt_path):
        """
        加载表情识别模型
        """
        raise DevicePolicyError({
            "status": "unsupported_cpu",
            "reason": "部署禁止加载 Torch 情绪模型；请先提供经过验收的情绪 OM。",
            "source": "emotion_recognizer",
        })

    def _load_yolo(self, weights_path):
        """
        加载YOLO人脸检测模型
        """
        raise DevicePolicyError({
            "status": "unsupported_cpu",
            "reason": "部署禁止加载 Torch/YOLO 人脸模型；请先提供经过验收的人脸 OM。",
            "source": "emotion_recognizer",
        })

    def _get_infer_transform(self):
        """
        获取图像预处理转换
        """
        return transforms.Compose([
            transforms.Resize((self.IMG_SIZE, self.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def _detect_face_yolo(self, frame_bgr, conf_thres=0.4):
        """
        使用YOLO检测人脸
        """
        if self.yolo_om is None:
            raise DevicePolicyError({
                "status": "unsupported_partial_npu",
                "reason": "人脸检测 OM 不可用，拒绝执行 YOLO/CPU fallback。",
                "source": "emotion_recognizer",
            })
        return self._detect_face_yolo_om(frame_bgr, conf_thres=conf_thres)

    def _detect_face_yolo_om(self, frame_bgr, conf_thres=0.4):
        h, w = frame_bgr.shape[:2]
        img_rgb = frame_bgr[:, :, ::-1]
        resized = cv2.resize(img_rgb, (640, 640)) if cv2 is not None else np.array(Image.fromarray(img_rgb).resize((640, 640)))
        inp = np.ascontiguousarray(resized.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)

        output = self.yolo_om.infer(inp).reshape(1, 20, 8400)[0]
        confs = output[4]
        best_idx = int(np.argmax(confs))
        best_conf = float(confs[best_idx])
        if best_conf < conf_thres:
            return None

        cx, cy, bw, bh = output[:4, best_idx]
        x1 = (cx - bw / 2.0) * w / 640.0
        y1 = (cy - bh / 2.0) * h / 640.0
        x2 = (cx + bw / 2.0) * w / 640.0
        y2 = (cy + bh / 2.0) * h / 640.0

        x1 = int(max(0, min(w - 1, x1)))
        y1 = int(max(0, min(h - 1, y1)))
        x2 = int(max(0, min(w, x2)))
        y2 = int(max(0, min(h, y2)))
        if x2 <= x1 or y2 <= y1:
            return None
        return x1, y1, x2, y2

    def _predict_single_image(self, image):
        """
        处理单张图片的情绪识别
        """
        if self.yolo_om is None or self.emotion_om is None:
            raise DevicePolicyError({
                "status": "unsupported_partial_npu",
                "reason": "情绪识别要求人脸检测和情绪分类 OM 均可用，拒绝执行 CPU fallback。",
                "source": "emotion_recognizer",
            })

        img_rgb = image.copy()
        h, w = img_rgb.shape[:2]

        # Gradio 传进来是 RGB，YOLO 用 BGR
        if cv2 is not None:
            frame_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        else:
            frame_bgr = img_rgb[:, :, ::-1]

        # 1) YOLO 人脸框
        x1 = y1 = 0
        x2 = w
        y2 = h

        detector_enabled = self.yolo_om is not None or self.yolo_model is not None
        if detector_enabled:
            bbox = self._detect_face_yolo(frame_bgr, conf_thres=0.4)
            if bbox is None:
                return "未知", 0.0, {}
            x1, y1, x2, y2 = bbox
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

        # YOLO 没找到就中心裁剪
        if x2 <= x1 or y2 <= y1:
            size = min(h, w)
            cy, cx = h // 2, w // 2
            y1 = max(cy - size // 2, 0)
            x1 = max(cx - size // 2, 0)
            y2 = min(y1 + size, h)
            x2 = min(x1 + size, w)

        face_roi_bgr = frame_bgr[y1:y2, x1:x2]

        if cv2 is not None:
            face_rgb = cv2.cvtColor(face_roi_bgr, cv2.COLOR_BGR2RGB)
        else:
            face_rgb = face_roi_bgr[:, :, ::-1]

        pil_img = Image.fromarray(face_rgb)
        inp = self.infer_transform(pil_img).unsqueeze(0).to(self.host_device)

        if self.emotion_om is not None:
            logits_np = self.emotion_om.infer(inp.cpu().numpy())
            logits_np = np.asarray(logits_np).reshape(1, -1)
            logits_np = logits_np - logits_np.max(axis=1, keepdims=True)
            probs = np.exp(logits_np) / np.exp(logits_np).sum(axis=1, keepdims=True)
            probs = probs[0]
        else:
            raise DevicePolicyError({
                "status": "unsupported_partial_npu",
                "reason": "情绪分类 OM 不可用，拒绝执行 Torch/CPU 模型 fallback。",
                "source": "emotion_recognizer",
            })

        probs = probs.astype(float)

        top_idx = int(probs.argmax())

        top_label = self.CLASS_NAMES[top_idx]
        top_prob = float(probs[top_idx])

        return top_label, top_prob, {self.CLASS_NAMES[i]: float(probs[i]) for i in range(len(self.CLASS_NAMES))}

    def recognize_from_image(self, image_or_dir):
        """
        从单张图片或图片文件夹识别情绪

        Args:
            image_or_dir: PIL Image对象、numpy数组或包含jpg格式图片的文件夹路径

        Returns:
            tuple: (情绪标签, 置信度, 所有情绪概率字典) - 单张图片
            dict: {文件名: (情绪标签, 置信度, 所有情绪概率字典)} - 文件夹
        """
        try:
            # 检查是否为文件夹路径
            if isinstance(image_or_dir, str) and os.path.isdir(image_or_dir):
                # 处理文件夹中的所有jpg图片
                results = {}
                jpg_files = [f for f in os.listdir(image_or_dir) if f.lower().endswith('.jpg')]

                if not jpg_files:
                    raise ValueError(f"文件夹 {image_or_dir} 中没有找到 jpg 图片")

                for jpg_file in jpg_files:
                    file_path = os.path.join(image_or_dir, jpg_file)
                    try:
                        # 打开图片文件
                        img = Image.open(file_path)
                        # 调用单张图片识别函数
                        emotion, confidence, probs = self.recognize_from_image(img)
                        results[jpg_file] = (emotion, confidence, probs)
                    except Exception as exc:
                        raise RuntimeError(f"处理图片 {jpg_file} 失败: {exc}") from exc

                return results

            # 转换PIL Image到numpy数组
            if isinstance(image_or_dir, Image.Image):
                img_array = np.array(image_or_dir)
                # 确保是RGB格式
                if len(img_array.shape) == 2:
                    img_array = np.stack([img_array, img_array, img_array], axis=-1)
                elif img_array.shape[2] == 4:
                    img_array = img_array[:, :, :3]
            elif isinstance(image_or_dir, np.ndarray):
                img_array = image_or_dir
                # 确保是RGB格式
                if len(img_array.shape) == 2:
                    img_array = np.stack([img_array, img_array, img_array], axis=-1)
                elif img_array.shape[2] == 4:
                    img_array = img_array[:, :, :3]
            else:
                raise TypeError(f"不支持的类型: {type(image_or_dir)}")

            return self._predict_single_image(img_array)

        except (TypeError, ValueError):
            raise
        except Exception as exc:
            raise RuntimeError(f"情绪识别失败: {exc}") from exc

    def recognize_from_images(self, images):
        """
        从多张图片识别情绪，返回最常见的情绪

        Args:
            images: 图片对象列表

        Returns:
            str: 最常见的情绪标签
        """
        if not images:
            raise ValueError("没有可用于情绪识别的图片")

        all_labels = []

        # 处理每张图片
        for img in images:
            label, _, _ = self.recognize_from_image(img)
            all_labels.append(label)

        # 计算众数作为汇总结果
        if all_labels:
            counter = Counter(all_labels)
            most_common = counter.most_common(1)
            return most_common[0][0]
        raise RuntimeError("情绪识别没有产生结果")

    def warmup(self):
        """Execute each configured backend once so readiness reflects real inference."""
        if self.yolo_om is not None and hasattr(self.yolo_om, "warmup"):
            self.yolo_om.warmup()
        if self.emotion_om is not None and hasattr(self.emotion_om, "warmup"):
            self.emotion_om.warmup()
        self._predict_single_image(np.zeros((self.IMG_SIZE, self.IMG_SIZE, 3), dtype=np.uint8))
        return {"ready": True, "face_detector": self.yolo_om is not None or self.yolo_model is not None,
                "emotion_classifier": self.emotion_om is not None or self.emotion_model is not None}

    def close(self):
        closed = set()
        for model in (self.emotion_om, self.yolo_om, self.emotion_model, self.yolo_model):
            if model is None or id(model) in closed:
                continue
            closed.add(id(model))
            close = getattr(model, "close", None)
            if close:
                close()
        self.emotion_om = self.yolo_om = self.emotion_model = self.yolo_model = None

# 测试代码
if __name__ == "__main__":
    recognizer = EmotionRecognizer()
    print("情绪识别器初始化完成，可以开始使用了。")
