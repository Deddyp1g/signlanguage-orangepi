"""Measure the isolated staging pipeline on the real board."""

from io import BytesIO
from pathlib import Path
import os
import time

from PIL import Image

from signserver.config import Settings
from signserver.pipeline import TranslationPipeline


def frame():
    stream = BytesIO()
    Image.new("RGB", (256, 256), "white").save(stream, "JPEG", quality=85)
    return stream.getvalue()


def main():
    os.environ.setdefault("SIGNVERSION2_TFNET_BACKEND", "segmented")
    os.environ.setdefault(
        "SIGNVERSION2_TFNET_OM_DIR",
        str(Path(os.getenv("SIGNVERSION2_ASSET_DIR", str(Path(__file__).resolve().parents[1])))
            / "npu_models" / "segments" / "board_om"),
    )
    settings = Settings.from_env(os.environ)
    pipeline = TranslationPipeline(settings)
    frames = [frame() for _ in range(settings.max_frames)]
    try:
        start = time.perf_counter()
        result = pipeline.run(frames, {})
        elapsed = time.perf_counter() - start
        print("pipeline_seconds", round(elapsed, 4))
        print("inference_seconds", result.get("timings", {}).get("inference"))
        print("recognized_text", result.get("recognized_text"))
        print("token_count", len(result.get("tokens", [])))
        print("confidence_method", result.get("confidence_method"))
        print("health", pipeline.health())
    finally:
        import asyncio
        asyncio.run(pipeline.close())


if __name__ == "__main__":
    main()
