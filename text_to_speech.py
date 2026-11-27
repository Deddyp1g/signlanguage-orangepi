"""Synchronous compatibility shim around the shared async provider service."""
import asyncio
import os
from pathlib import Path

from signserver.providers import ProviderService
from signserver.voices import (EMOTION_WEIGHTS, GENDER_BASE_PARAMS, VOICE_ID_NAME,
                               VOICE_LIBRARY, calculate_tts_params, get_available_voices,
                               resolve_voice)


class TextToSpeech:
    VOICE_ID_NAME = VOICE_ID_NAME
    VOICE_LIBRARY = VOICE_LIBRARY
    GENDER_BASE_PARAMS = GENDER_BASE_PARAMS
    EMOTION_WEIGHTS = EMOTION_WEIGHTS

    def __init__(self, app_id=None, api_key=None, secret_key=None, *, transport=None):
        self._credentials = {"BAIDU_APP_ID": app_id or os.getenv("BAIDU_APP_ID", ""),
                             "BAIDU_API_KEY": api_key or os.getenv("BAIDU_API_KEY", ""),
                             "BAIDU_SECRET_KEY": secret_key or os.getenv("BAIDU_SECRET_KEY", "")}
        self._transport = transport

    def generate_sentence(self, words, emotion="中性"):
        if isinstance(words, str):
            words = [x for x in words.replace(",", " ").replace("，", " ").split() if x]
        words = list(words or [])
        return "请输入有效的关键词" if not words else " ".join(str(x) for x in words)

    def get_voice_id(self, gender, library, voice_name=None):
        return resolve_voice(gender, library, voice_name)

    def calculate_tts_params(self, emotion, gender):
        return calculate_tts_params(emotion, gender)

    def get_available_voices(self, gender, library):
        return get_available_voices(gender, library)

    def synthesize_simple(self, text, save_path, emotion="中性", gender="中性",
                          library="大模型音库（超拟人）", voice_name=None):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("不能在正在运行的事件循环中同步调用 synthesize_simple，请使用 ProviderService")
        env = dict(self._credentials)
        if all(self._credentials.values()):
            env["SIGNVERSION2_TTS_PROVIDER"] = "baidu"
        service = asyncio.run(ProviderService.from_env(env, transport=self._transport))

        async def run():
            try:
                result = await service.enrich(
                    {"generated_sentence": text, "recognized_text": text, "tokens": [],
                     "confidence_method": "uncalibrated"},
                    {"emotion": emotion, "gender": gender, "voice_library": library, "voice": voice_name},
                    Path(save_path).parent)
                if result.get("audio_error"):
                    raise RuntimeError("语音合成失败: " + result["audio_error"])
                generated = Path(save_path).parent / result["audio_filename"]
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                if generated != Path(save_path):
                    os.replace(generated, save_path)
                return str(save_path)
            finally:
                await service.close()

        return asyncio.run(run())
