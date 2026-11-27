"""Profile model stages in the isolated staging deployment."""

from io import BytesIO
from pathlib import Path
import os
import time

from PIL import Image

from emotion_recognizer import EmotionRecognizer
from TFNET.infer import get_engine


ROOT = Path(__file__).resolve().parents[1]


def frame():
    stream = BytesIO()
    Image.new("RGB", (256, 256), "white").save(stream, "JPEG", quality=85)
    return stream.getvalue()


def main():
    root = ROOT
    emotion = EmotionRecognizer(
        ckpt_path=str(root / "model" / "resnet18_best.pth"),
        yolo_weights_path=str(root / "model" / "yolov8n-face.pt"),
        emotion_om_path=str(root / "npu_models" / "emotion_resnet18.om"),
        yolo_om_path=str(root / "npu_models" / "yolov8n_face.om"),
    )
    sign = get_engine()
    frames = [frame() for _ in range(52)]
    images = [Image.open(BytesIO(raw)).convert("RGB") for raw in frames]
    try:
        for count in (1, 4, 52):
            start = time.perf_counter()
            emotion.recognize_from_images(images[:count])
            print("emotion", count, round(time.perf_counter() - start, 4))
        start = time.perf_counter()
        result = sign.predict_image_bytes_detailed(frames)
        print("sign", len(frames), round(time.perf_counter() - start, 4), "tokens", len(result["tokens"]))
    finally:
        emotion.close()
        sign.close()


if __name__ == "__main__":
    main()
