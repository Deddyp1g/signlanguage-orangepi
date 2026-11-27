"""Run isolated staging checks on a real Ascend board."""

from pathlib import Path
import os

import numpy as np

from npu_runtime import AscendOmSession


ROOT = Path(__file__).resolve().parents[1]
def model_paths():
    models = ROOT / "npu_models"
    paths = [
        models / "emotion_resnet18.om",
        models / "yolov8n_face.om",
        models / "tfnet_backbone_64.om",
    ]
    backend = os.getenv("SIGNVERSION2_TFNET_BACKEND", "segmented").strip().lower()
    if backend == "segmented":
        segment_om = Path(
            os.getenv("SIGNVERSION2_TFNET_OM_DIR", str(models / "segments" / "board_om"))
        )
        paths.extend([
            segment_om / "tfnet_temporal_normal_64.om",
            segment_om / "tfnet_temporal_spectral_v2_custom.om",
            segment_om / "tfnet_temporal_fusion_64.om",
        ])
    elif backend == "monolithic":
        paths.append(models / "tfnet_temporal_64.om")
    else:
        raise ValueError("SIGNVERSION2_TFNET_BACKEND must be segmented or monolithic")
    return tuple(paths)


def main():
    os.environ["SIGNVERSION2_REQUIRE_NPU"] = "1"
    sessions = []
    try:
        for path in model_paths():
            session = AscendOmSession(path)
            sessions.append((path, session))
        for path, session in sessions:
            status = session.warmup()
            print(path.name, "input", session.input_shapes, "output", session.output_shapes, "status", status)
    finally:
        for _path, session in reversed(sessions):
            session.close()


if __name__ == "__main__":
    main()
