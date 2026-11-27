"""Normalize controller emotion labels to the local TTS profile names."""

from __future__ import annotations


_ALIASES = {
    "normal": "normal",
    "neutral": "normal",
    "中性": "normal",
    "平静": "normal",
    "happy": "happy",
    "开心": "happy",
    "高兴": "happy",
    "快乐": "happy",
    "sad": "sad",
    "悲伤": "sad",
    "伤心": "sad",
    "难过": "sad",
    "angry": "angry",
    "愤怒": "angry",
    "生气": "angry",
}


def normalize_emotion(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return _ALIASES.get(value.strip().lower(), "")
