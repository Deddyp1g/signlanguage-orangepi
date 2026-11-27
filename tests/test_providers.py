"""Exercise real provider parsing/deadlines with a fake HTTP boundary only."""
import asyncio
import copy
import importlib
import json
import time
from pathlib import Path
from urllib.parse import parse_qs, unquote_plus
from uuid import UUID

import httpx
import pytest


BASIC = "基础音库（5万次/天）"
BAIDU = {"BAIDU_APP_ID": "test-app", "BAIDU_API_KEY": "test-key",
         "BAIDU_SECRET_KEY": "test-secret"}
LOCAL = {"SIGNVERSION2_REWRITE_PROVIDER": "local",
         "LOCAL_LLM_URL": "http://127.0.0.1:8001/v1",
         "LOCAL_LLM_MODEL": "sign-lora-v1", "LOCAL_LORA_ADAPTER": "adapter-v1"}
MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" * 20


def providers():
    try:
        return importlib.import_module("signserver.providers")
    except ModuleNotFoundError as exc:
        pytest.fail(f"Provider implementation is missing: {exc.name}")


def result(**extra):
    return {"generated_sentence": "我 去 学校", "recognized_text": "我 去 学校",
            "combined_emotion": "中性", "keywords": ["我", "去", "学校"],
            "tokens": [{"text": "学校", "confidence": .9, "alternatives": [],
                        "start_step": 1, "end_step": 3}],
            "confidence_method": "uncalibrated", **extra}


def no_network(request):
    raise AssertionError(f"Unexpected request to {request.url.host}")


async def make(env=None, handler=no_network, **kwargs):
    service = await providers().ProviderService.from_env(
        {} if env is None else env, transport=httpx.MockTransport(handler), **kwargs)
    await service.start()
    return service


def token():
    return httpx.Response(200, json={"access_token": "cached-token", "expires_in": 3600,
                                    "scope": "audio_tts_post"})


def audio():
    return httpx.Response(200, content=MP3, headers={"content-type": "audio/mp3"})


def test_voice_table_is_pure_preserved_and_returns_fresh_data():
    from signserver.voices import VOICE_ID_NAME, get_available_voices, calculate_tts_params
    assert len(VOICE_ID_NAME) == 57
    voices = get_available_voices("女", BASIC)
    assert voices == [{"id": 0, "name": "度小美", "description": "标准女主播 | 资讯场景"},
                      {"id": 4, "name": "度丫丫", "description": "童声 | 小说场景"}]
    voices[0]["name"] = "changed"
    assert get_available_voices("女", BASIC)[0]["name"] == "度小美"
    assert calculate_tts_params("兴奋", "男") == {"spd": 7, "vol": 8, "pit": 5}


@pytest.mark.asyncio
async def test_disabled_keeps_local_result_and_reports_missing_credentials(tmp_path):
    service = await make()
    original = result()
    before = copy.deepcopy(original)
    out = await service.enrich(original, {}, tmp_path)
    await service.close()
    assert original == before and out is not original
    assert out["generated_sentence"] == before["generated_sentence"]
    assert out["recognized_text"] == before["recognized_text"]
    assert out["tokens"] == before["tokens"]
    assert out["audio_url"] is None and out["audio_filename"] is None
    assert "未配置" in out["audio_error"] and "文字" in out["audio_error"]
    assert out["rewrite_status"] == "disabled"
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_baidu_double_encoding_exact_voice_atomic_output_and_cache(tmp_path):
    requests = []
    def handler(request):
        requests.append(request)
        assert request.url.scheme == "https" and not request.url.query
        form = parse_qs(request.content.decode())
        if request.url.host == "aip.baidubce.com":
            assert form == {"grant_type": ["client_credentials"], "client_id": ["test-key"],
                            "client_secret": ["test-secret"]}
            return token()
        assert request.url == "https://tsn.baidu.com/text2audio"
        assert unquote_plus(form["tex"][0]) == "1+1=2 我 & 你"
        assert {k: form[k] for k in ("cuid", "ctp", "lan", "aue", "per")} == {
            "cuid": ["signversion2"], "ctp": ["1"], "lan": ["zh"], "aue": ["3"], "per": ["4"]}
        assert all(request.extensions["timeout"][k] > 0 for k in ("connect", "read", "write", "pool"))
        return audio()
    service = await make(BAIDU, handler)
    for _ in range(2):
        out = await service.enrich(result(generated_sentence="1+1=2 我 & 你"),
                                   {"gender": "女", "voice_library": BASIC, "voice": "4"}, tmp_path)
        assert out["audio_error"] is None
        name = out["audio_filename"]
        assert str(UUID(name[6:-4])) == name[6:-4]
        assert out["audio_url"] == "/download/" + name
        assert (tmp_path / name).read_bytes() == MP3
    await service.close()
    assert len(requests) == 3
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.asyncio
async def test_concurrent_token_refresh_is_single_flight(tmp_path):
    calls = 0
    async def handler(request):
        nonlocal calls
        if request.url.host == "aip.baidubce.com":
            calls += 1
            await asyncio.sleep(.02)
            return token()
        return audio()
    service = await make(BAIDU, handler)
    outputs = await asyncio.gather(*(service.enrich(result(), {}, tmp_path) for _ in range(8)))
    await service.close()
    assert calls == 1 and all(o["audio_error"] is None for o in outputs)
    assert len({o["audio_filename"] for o in outputs}) == 8


@pytest.mark.asyncio
async def test_token_expiry_refreshes_with_margin(tmp_path):
    now, calls = [0.0], []
    def handler(request):
        if request.url.host == "aip.baidubce.com":
            calls.append(1)
            return token()
        return audio()
    service = await make(BAIDU, handler, clock=lambda: now[0])
    await service.enrich(result(), {}, tmp_path)
    now[0] = 3590
    await service.enrich(result(), {}, tmp_path)
    await service.close()
    assert len(calls) == 2


@pytest.mark.parametrize("voice", ["999999", "4156", "小", True, 4.0])
@pytest.mark.asyncio
async def test_invalid_voice_never_silently_falls_back(voice, tmp_path):
    service = await make(BAIDU)
    out = await service.enrich(result(), {"gender": "女", "voice_library": BASIC, "voice": voice}, tmp_path)
    await service.close()
    assert "音色" in out["audio_error"] and out["audio_url"] is None


@pytest.mark.parametrize("reply", [
    httpx.Response(200, json={"err_no": 500, "err_msg": "test-secret cached-token"}),
    httpx.Response(200, content=b'{"err_no":500}', headers={"content-type": "audio/mp3"}),
    httpx.Response(200, content=b"", headers={"content-type": "audio/mp3"}),
    httpx.Response(200, content=b"not audio", headers={"content-type": "text/html"}),
    httpx.Response(200, content=b"garbage", headers={"content-type": "audio/mp3"}),
    httpx.Response(302, headers={"location": "https://untrusted.invalid/stolen"}),
    httpx.Response(403, json={"error": "test-secret"}),
])
@pytest.mark.asyncio
async def test_bad_audio_responses_never_create_files_or_leak_secrets(reply, tmp_path, caplog):
    def handler(request):
        return token() if request.url.host == "aip.baidubce.com" else reply
    service = await make(BAIDU, handler)
    out = await service.enrich(result(), {}, tmp_path)
    await service.close()
    assert out["audio_error"] and out["audio_url"] is None
    assert "test-secret" not in str(out) + caplog.text
    assert "cached-token" not in str(out) + caplog.text
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("payload", [{"error": "invalid_client", "error_description": "test-secret"},
                                     {"access_token": "secret"}, [],
                                     {"access_token": "secret", "expires_in": "nan"}])
@pytest.mark.asyncio
async def test_bad_token_response_is_safe(payload, tmp_path):
    service = await make(BAIDU, lambda r: httpx.Response(200, json=payload))
    out = await service.enrich(result(), {}, tmp_path)
    await service.close()
    assert out["audio_error"] and "test-secret" not in str(out)
    assert not list(tmp_path.iterdir())


class EndlessAudio(httpx.AsyncByteStream):
    def __init__(self, delay=0):
        self.delay, self.closed, self.chunks = delay, False, 0
    async def __aiter__(self):
        while True:
            await asyncio.sleep(self.delay)
            self.chunks += 1
            yield MP3
    async def aclose(self):
        self.closed = True


@pytest.mark.parametrize("delay,limit,expected", [(0, 256, "上限"), (.02, 2**20, "超时")])
@pytest.mark.asyncio
async def test_infinite_stream_has_size_and_wall_clock_bounds(delay, limit, expected, tmp_path):
    stream = EndlessAudio(delay)
    def handler(request):
        return token() if request.url.host == "aip.baidubce.com" else httpx.Response(
            200, stream=stream, headers={"content-type": "audio/mp3"})
    service = await make(BAIDU, handler, max_response_bytes=limit, deadline=.08, tts_deadline=.2)
    start = time.monotonic()
    out = await service.enrich(result(), {}, tmp_path)
    await service.close()
    assert time.monotonic() - start < .6
    assert expected in out["audio_error"] and stream.closed
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
async def test_http_timeout_is_sanitized_and_cancellation_propagates(tmp_path):
    async def handler(request):
        raise httpx.ReadTimeout("test-secret", request=request)
    service = await make(BAIDU, handler)
    out = await service.enrich(result(), {}, tmp_path)
    assert "超时" in out["audio_error"] and "test-secret" not in str(out)
    await service.close()
    entered = asyncio.Event()
    async def block(request):
        entered.set()
        await asyncio.sleep(10)
    service = await make(BAIDU, block)
    task = asyncio.create_task(service.enrich(result(), {}, tmp_path))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await service.close()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("text", ["", "字" * 512, "🙂"])
@pytest.mark.asyncio
async def test_baidu_text_limits_are_checked_before_network(text, tmp_path):
    service = await make(BAIDU)
    out = await service.enrich(result(generated_sentence=text), {}, tmp_path)
    await service.close()
    assert out["audio_error"] and out["audio_url"] is None


@pytest.mark.asyncio
async def test_local_rewrite_protocol_preserves_raw_tokens_and_lora_metadata(tmp_path):
    sent = []
    def handler(request):
        assert request.url == "http://127.0.0.1:8001/v1/chat/completions"
        assert "authorization" not in request.headers
        body = json.loads(request.content)
        sent.append(body)
        assert body["model"] == "sign-lora-v1" and body["stream"] is False
        assert body["max_tokens"] <= 256 and "lora_adapter" not in body
        prompt = body["messages"][0]["content"]
        assert all(word in prompt for word in ("未知", "人名", "数字", "uncalibrated", "歧义"))
        data = json.loads(body["messages"][1]["content"])
        assert data["tokens"] == result()["tokens"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "我去学校。"}, "finish_reason": "stop"}]})
    service = await make(LOCAL, handler)
    original = result()
    out = await service.enrich(original, {"local_llm_url": "https://untrusted.invalid"}, tmp_path)
    await service.close()
    assert len(sent) == 1 and out["generated_sentence"] == "我去学校。"
    assert out["recognized_text"] == original["recognized_text"] == "我 去 学校"
    assert original["generated_sentence"] == "我 去 学校"
    assert out["rewrite_metadata"]["lora_adapter"] == "adapter-v1"
    assert out["rewrite_status"] == "succeeded"


@pytest.mark.asyncio
async def test_rewrite_deadline_preserves_original_and_tts_still_runs(tmp_path):
    async def handler(request):
        if request.url.host == "127.0.0.1":
            await asyncio.sleep(10)
        return token() if request.url.host == "aip.baidubce.com" else audio()
    service = await make({**BAIDU, **LOCAL}, handler, rewrite_deadline=.03)
    out = await service.enrich(result(), {}, tmp_path)
    await service.close()
    assert out["generated_sentence"] == "我 去 学校"
    assert "超时" in out["rewrite_error"] and out["audio_error"] is None


@pytest.mark.parametrize("content", ["", "今天张三买了100个苹果", None, ["学校"]])
@pytest.mark.asyncio
async def test_invalid_or_invented_numeric_rewrite_falls_back(content, tmp_path):
    service = await make(LOCAL, lambda r: httpx.Response(200, json={
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}]}))
    out = await service.enrich(result(), {}, tmp_path)
    await service.close()
    assert out["generated_sentence"] == "我 去 学校" and out["rewrite_error"]


@pytest.mark.asyncio
async def test_ambiguous_uncalibrated_tokens_are_not_promoted_to_facts(tmp_path):
    service = await make(LOCAL)
    original = result(tokens=[{"text": "学校", "confidence": .35,
                              "alternatives": [{"text": "医院", "confidence": .34}],
                              "start_step": 1, "end_step": 3}])
    out = await service.enrich(original, {}, tmp_path)
    await service.close()
    assert out["recognized_text"] == original["recognized_text"]
    assert out["generated_sentence"] == original["generated_sentence"]
    assert out["rewrite_status"] == "uncertain" and "未知" in out["rewrite_error"]
    assert out["confidence_method"] == "uncalibrated"


@pytest.mark.parametrize("url", ["http://192.0.2.2:8000/v1", "https://evil.invalid/v1",
                                 "file:///models", "http://user:pw@localhost:8000/v1",
                                 "http://localhost:8000/v1?target=evil", "http://localhost:8000/v1#x"])
@pytest.mark.asyncio
async def test_local_endpoint_must_be_admin_configured_trusted_host(url):
    with pytest.raises(ValueError, match="本地|地址|端点"):
        await make({**LOCAL, "LOCAL_LLM_URL": url})


@pytest.mark.asyncio
async def test_local_tts_uses_fixed_model_voice_map_and_mp3(tmp_path):
    def handler(request):
        assert request.url == "http://localhost:8002/v1/audio/speech"
        assert json.loads(request.content) == {"model": "local-tts-v1", "voice": "xiaomei",
                                              "input": "我 去 学校", "response_format": "mp3"}
        return httpx.Response(200, content=MP3, headers={"content-type": "audio/mpeg"})
    env = {"SIGNVERSION2_TTS_PROVIDER": "local", "LOCAL_TTS_URL": "http://localhost:8002/v1",
           "LOCAL_TTS_MODEL": "local-tts-v1", "LOCAL_TTS_VOICE": "default",
           "LOCAL_TTS_VOICE_MAP": '{"0":"xiaomei"}'}
    service = await make(env, handler)
    out = await service.enrich(result(), {"voice": 0, "gender": "女", "voice_library": BASIC,
                                         "model": "untrusted", "url": "https://evil.invalid"}, tmp_path)
    assert out["audio_error"] is None
    out = await service.enrich(result(), {"voice": 4, "gender": "女", "voice_library": BASIC}, tmp_path)
    assert "映射" in out["audio_error"]
    await service.close()


@pytest.mark.asyncio
async def test_sync_compatibility_explicitly_rejects_running_event_loop(tmp_path):
    from text_to_speech import TextToSpeech
    tts = TextToSpeech()
    assert tts.generate_sentence(["我", "去", "学校"]) == "我 去 学校"
    with pytest.raises(RuntimeError, match="事件循环"):
        tts.synthesize_simple("你好", str(tmp_path / "compat.mp3"))


def test_sync_compatibility_uses_same_rest_adapter_and_raises_on_failure(tmp_path, monkeypatch):
    from text_to_speech import TextToSpeech
    for key in ("BAIDU_APP_ID", "BAIDU_API_KEY", "BAIDU_SECRET_KEY", "SIGNVERSION2_TTS_PROVIDER"):
        monkeypatch.delenv(key, raising=False)
    def handler(request):
        return token() if request.url.host == "aip.baidubce.com" else audio()
    tts = TextToSpeech("test-app", "test-key", "test-secret", transport=httpx.MockTransport(handler))
    path = tmp_path / "compat.mp3"
    assert tts.synthesize_simple("你好", str(path), gender="女", library=BASIC, voice_name="0") == str(path)
    assert path.read_bytes() == MP3
    with pytest.raises(RuntimeError, match="未配置"):
        TextToSpeech().synthesize_simple("你好", str(tmp_path / "absent.mp3"))


@pytest.mark.asyncio
async def test_huawei_opt_in_and_failure_keeps_original(tmp_path):
    def handler(request):
        assert request.url == "https://api.modelarts-maas.com/v2/chat/completions"
        assert request.headers["authorization"] == "Bearer test-huawei-key"
        return httpx.Response(500, text="test-huawei-key")
    service = await make({"HUAWEI_API_KEY": "test-huawei-key"}, no_network)
    assert (await service.enrich(result(), {}, tmp_path))["rewrite_status"] == "disabled"
    await service.close()
    service = await make({"SIGNVERSION2_ENABLE_REWRITE": "1", "HUAWEI_API_KEY": "test-huawei-key"}, handler)
    out = await service.enrich(result(), {}, tmp_path)
    await service.close()
    assert out["generated_sentence"] == "我 去 学校" and out["rewrite_error"]
    assert "test-huawei-key" not in str(out)


@pytest.mark.asyncio
async def test_lifecycle_is_idempotent_and_closed_service_fails_locally(tmp_path):
    service = await make()
    await service.start()
    await service.close()
    await service.close()
    out = await service.enrich(result(), {}, tmp_path)
    assert out["audio_url"] is None and "关闭" in out["audio_error"]
