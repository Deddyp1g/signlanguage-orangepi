import pickle
import tempfile
import threading
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from device_policy import DevicePolicyError, require_tfnet_deployment
from tfnet_npu_backend import TFNetNpuBackend, TFNetSegmentedNpuBackend


BASE_DIR = Path(__file__).resolve().parent
VOCAB_PATH = BASE_DIR / "vocab.pkl"

IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}
VIDEO_EXTENSIONS = {"mp4", "avi", "mov"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
LEFT_PAD = 6
TOTAL_STRIDE = 4
MAX_CTC_EVIDENCE_ELEMENTS = 500_000
MAX_CTC_EVIDENCE_VOCABULARY = 16_384


_engine = None
_engine_lock = threading.Lock()
_predict_lock = threading.Lock()


class SignLanguageRecognizer:
    def __init__(self):
        require_tfnet_deployment()
        if not VOCAB_PATH.exists():
            raise FileNotFoundError(f"找不到词表文件: {VOCAB_PATH}")

        with VOCAB_PATH.open("rb") as f:
            self.word2idx, self.word_set_num, _idx2word = pickle.load(f)

        self.id_to_word = {
            idx: word for word, idx in self.word2idx.items() if idx != 0
        }
        self.npu_backend = self._create_npu_backend()
        self.backbone_om_temp = 64
        self.model = None
        self._last_npu_timings = {}

    @staticmethod
    def _create_npu_backend():
        root = BASE_DIR.parent / "npu_models"
        device_id = int(os.getenv("SIGNVERSION2_NPU_DEVICE", "0"))
        backend_kind = os.getenv("SIGNVERSION2_TFNET_BACKEND", "monolithic").strip().lower()
        backbone_path = os.getenv(
            "SIGNVERSION2_TFNET_BACKBONE_OM",
            str(root / "tfnet_backbone_64.om"),
        )
        if backend_kind == "segmented":
            segmented_root = Path(
                os.getenv("SIGNVERSION2_TFNET_OM_DIR", str(root / "segments" / "board_om"))
            )
            normal_path = os.getenv(
                "SIGNVERSION2_TFNET_NORMAL_TEMPORAL_OM",
                str(segmented_root / "tfnet_temporal_normal_64.om"),
            )
            spectral_path = os.getenv(
                "SIGNVERSION2_TFNET_SPECTRAL_TEMPORAL_OM",
                str(segmented_root / "tfnet_temporal_spectral_64.om"),
            )
            fusion_path = os.getenv(
                "SIGNVERSION2_TFNET_FUSION_OM",
                str(segmented_root / "tfnet_temporal_fusion_64.om"),
            )
            return TFNetSegmentedNpuBackend.from_paths(
                backbone_path, normal_path, spectral_path, fusion_path, device_id=device_id
            )
        if backend_kind != "monolithic":
            raise ValueError(
                "SIGNVERSION2_TFNET_BACKEND must be 'monolithic' or 'segmented'"
            )
        temporal_path = os.getenv(
            "SIGNVERSION2_TFNET_TEMPORAL_OM",
            str(root / "tfnet_temporal_64.om"),
        )
        return TFNetNpuBackend.from_paths(backbone_path, temporal_path, device_id=device_id)

    def predict(self, files):
        frames = self._read_frames(files)
        video = self._preprocess(frames)
        data, data_len = self._collate_single(video)

        with _predict_lock:
            log_probs, lgt = self._infer_npu(data)
            return self._max_decode(log_probs, lgt)

    def predict_image_bytes(self, image_bytes_list):
        return self.predict_image_bytes_detailed(image_bytes_list)["text"]

    def predict_image_bytes_detailed(self, image_bytes_list):
        frames = []
        for raw_bytes in image_bytes_list:
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if image is None:
                print(f"无法解码图片")
                continue
            frames.append(self._prepare_frame(image))

        if not frames:
            raise ValueError("没有可用于推理的图片")

        return self._predict_prepared_frames_detailed(frames)

    def predict_image_arrays_detailed(self, image_arrays):
        """Run TFNET from RGB arrays decoded by the caller.

        The API pipeline also needs the same frames for emotion recognition.
        Accepting those decoded arrays avoids a second JPEG decode while
        keeping the original TFNET preprocessing and NPU path unchanged.
        """
        frames = []
        for image in image_arrays:
            frames.append(self._prepare_rgb_frame(image))

        if not frames:
            raise ValueError("没有可用于推理的图片")

        return self._predict_prepared_frames_detailed(frames)

    def _predict_prepared_frames_detailed(self, frames):

        video = self._preprocess(frames)
        data, data_len = self._collate_single(video)

        with _predict_lock:
            log_probs, lgt = self._infer_npu(data)
            return self._decode_detailed(log_probs, lgt)

    def _read_frames(self, files):
        frames = []
        for file in sorted(files, key=lambda item: item.filename.lower()):
            ext = file.filename.rsplit(".", 1)[1].lower()
            if ext in VIDEO_EXTENSIONS:
                frames.extend(self._read_video_frames(file, ext))
            else:
                frames.append(self._read_image_frame(file))

        if not frames:
            raise ValueError("没有可用于推理的图片")
        return frames

    def _read_image_frame(self, file):
        raw = file.read()
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"无法读取图片: {file.filename}")
        return self._prepare_frame(image)

    def _read_video_frames(self, file, ext):
        raw = file.read()
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as temp_file:
                temp_file.write(raw)
                temp_path = Path(temp_file.name)

            capture = cv2.VideoCapture(str(temp_path))
            video_frames = []
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    video_frames.append(self._prepare_frame(frame))
            finally:
                capture.release()

            if not video_frames:
                raise ValueError(f"无法读取视频帧: {file.filename}")
            return video_frames
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink()

    def _prepare_frame(self, image):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return cv2.resize(image, (256, 256))

    @staticmethod
    def _prepare_rgb_frame(image):
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] not in (3, 4):
            raise ValueError(f"RGB frame must have shape [H,W,3|4], got {image.shape}")
        if image.dtype != np.uint8:
            raise TypeError(f"RGB frame dtype must be uint8, got {image.dtype}")
        if image.shape[2] == 4:
            image = image[:, :, :3]
        if image.shape[:2] != (256, 256):
            image = cv2.resize(image, (256, 256))
        return np.ascontiguousarray(image)

    def _preprocess(self, frames):
        cropped = []
        for image in frames:
            height, width, _channels = image.shape
            crop_h = min(224, height)
            crop_w = min(224, width)
            top = int(round((height - crop_h) / 2.0))
            left = int(round((width - crop_w) / 2.0))
            cropped.append(image[top:top + crop_h, left:left + crop_w])

        video = np.stack(cropped).transpose((0, 3, 1, 2))
        video = torch.from_numpy(video).float()
        return video / 127.5 - 1

    def _collate_single(self, video):
        if self.npu_backend is not None:
            target_video_len = self.backbone_om_temp - 2 * LEFT_PAD
            if target_video_len <= 0 or target_video_len % TOTAL_STRIDE != 0:
                raise ValueError(
                    f"SIGNVERSION2_TFNET_BACKBONE_TEMP must be greater than {2 * LEFT_PAD} "
                    f"and leave a multiple of {TOTAL_STRIDE} after left/right padding"
                )
            video = self._resample_video(video, target_video_len)

        video_len = video.shape[0]
        aligned_len = int(np.ceil(video_len / TOTAL_STRIDE)) * TOTAL_STRIDE
        right_pad = aligned_len - video_len + LEFT_PAD
        padded = torch.cat(
            (
                video[0][None].expand(LEFT_PAD, -1, -1, -1),
                video,
                video[-1][None].expand(right_pad, -1, -1, -1),
            ),
            dim=0,
        )
        data_len = [torch.LongTensor([aligned_len + 2 * LEFT_PAD])]
        return padded.unsqueeze(0), data_len

    def _resample_video(self, video, target_len):
        if video.shape[0] == target_len:
            return video
        indices = np.linspace(0, video.shape[0] - 1, target_len).round().astype(np.int64)
        return video[torch.from_numpy(indices)]

    def _infer_npu(self, data):
        if self.npu_backend is None:
            raise DevicePolicyError({
                "status": "unsupported_partial_npu",
                "reason": "TFNET 全链路 NPU 后端未创建，拒绝 CPU 神经网络推理。",
                "source": "TFNET.infer",
            })
        frames = data.detach().cpu().numpy().astype(np.float32, copy=False)
        timed_infer = getattr(self.npu_backend, "infer_with_timings", None)
        if callable(timed_infer):
            logits, stage_timings = timed_infer(frames)
            self._last_npu_timings = {
                str(key): round(float(value), 3)
                for key, value in dict(stage_timings).items()
                if isinstance(value, (int, float))
            }
        else:
            logits = self.npu_backend.infer(frames)
            self._last_npu_timings = {}
        # Log-softmax and CTC decoding are post-processing, not neural-network
        # inference; keep the existing decoder contract [time, batch, vocab].
        log_probs = torch.log_softmax(torch.from_numpy(logits), dim=-1).permute(1, 0, 2)
        lgt = torch.tensor([logits.shape[1]], dtype=torch.long)
        return log_probs, lgt

    def _max_decode(self, log_probs, lgt):
        self._validate_logits(log_probs, lgt)
        nn_output = log_probs.permute(1, 0, 2)
        index_list = torch.argmax(nn_output, dim=2)
        length = int(lgt[0].item())
        raw = index_list[0][:length].detach().cpu().tolist()

        collapsed = []
        previous = None
        for gloss_id in raw:
            if gloss_id != previous:
                collapsed.append(gloss_id)
                previous = gloss_id

        filtered = [gloss_id for gloss_id in collapsed if gloss_id != 0]
        return "".join(self.id_to_word[int(gloss_id)] for gloss_id in filtered)

    @staticmethod
    def _validate_logits(log_probs, lgt):
        if not torch.isfinite(log_probs).all():
            raise ValueError("logits contain non-finite values")
        if log_probs.ndim != 3 or not lgt.numel():
            raise ValueError("invalid logits shape")

    def _decode_detailed(self, log_probs, lgt):
        self._validate_logits(log_probs, lgt)
        scores = log_probs.permute(1, 0, 2)[0]
        length = int(lgt[0].item())
        if length < 1 or length > scores.shape[0]:
            raise ValueError("invalid sequence length")
        probabilities = torch.softmax(scores[:length], dim=-1)
        ids = torch.argmax(probabilities, dim=-1).detach().cpu().tolist()
        tokens = []
        start = 0
        while start < length:
            end = start + 1
            while end < length and ids[end] == ids[start]:
                end += 1
            gloss_id = int(ids[start])
            if gloss_id != 0 and gloss_id in self.id_to_word:
                posterior = probabilities[start:end].mean(dim=0)
                alternatives = []
                for candidate_id in torch.argsort(posterior, descending=True).detach().cpu().tolist():
                    candidate_id = int(candidate_id)
                    if candidate_id == gloss_id or candidate_id == 0 or candidate_id not in self.id_to_word:
                        continue
                    alternatives.append({"text": self.id_to_word[candidate_id], "confidence": round(float(posterior[candidate_id].item()), 6)})
                    if len(alternatives) == 3:
                        break
                tokens.append({"text": self.id_to_word[gloss_id], "confidence": round(float(posterior[gloss_id].item()), 6),
                               "alternatives": alternatives, "start_step": start, "end_step": end})
            start = end
        result = {"text": "".join(token["text"] for token in tokens), "tokens": tokens,
                  "confidence_method": "ctc_token_posterior_uncalibrated",
                  "uncalibrated": True}
        if self._last_npu_timings:
            result["_npu_stage_timing"] = dict(self._last_npu_timings)
        try:
            result["_ctc_evidence"] = self._build_ctc_evidence(scores[:length], length)
        except ValueError as exc:
            # A public greedy subtitle remains available even when its bounded,
            # deferred evidence cannot be retained safely.
            result["_ctc_evidence_status"] = str(exc)
        return result

    def _build_ctc_evidence(self, scores, length):
        if scores.ndim != 2 or length < 1 or length > scores.shape[0]:
            raise ValueError("invalid CTC evidence shape")
        time_steps, vocabulary_size = scores.shape
        if vocabulary_size < 1 or vocabulary_size > MAX_CTC_EVIDENCE_VOCABULARY:
            raise ValueError("CTC vocabulary exceeds the temporary evidence bound")
        if time_steps * vocabulary_size > MAX_CTC_EVIDENCE_ELEMENTS:
            raise ValueError("CTC evidence exceeds the temporary size bound")
        vocabulary = []
        for token_id in range(vocabulary_size):
            if token_id == 0:
                vocabulary.append("<blank>")
                continue
            if token_id not in self.id_to_word:
                raise ValueError("CTC vocabulary is incomplete")
            vocabulary.append(str(self.id_to_word[token_id]))
        return {
            "log_probs": scores.detach().cpu().tolist(),
            "input_length": int(length),
            "blank_id": 0,
            "vocabulary": vocabulary,
        }

    def close(self):
        if self.npu_backend is not None:
            self.npu_backend.close()
            self.npu_backend = None
        global _engine
        with _engine_lock:
            if _engine is self:
                _engine = None


def get_engine():
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = SignLanguageRecognizer()
    return _engine
