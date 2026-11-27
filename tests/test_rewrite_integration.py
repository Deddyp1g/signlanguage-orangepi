import asyncio
import copy
import json
import math
from functools import wraps
from types import SimpleNamespace

import httpx
import pytest


def async_test(function):
    @wraps(function)
    def runner(*args, **kwargs):
        return asyncio.run(function(*args, **kwargs))
    return runner


def candidate(*gloss, rank=0):
    return {
        "id": rank,
        "gloss": list(gloss),
        "score": -0.25 - rank,
        "score_kind": "ctc_log_score",
        "token_ids": list(range(1, len(gloss) + 1)),
    }


def evidence():
    return {
        "log_probs": [
            [math.log(0.05), math.log(0.90), math.log(0.05)],
            [math.log(0.05), math.log(0.05), math.log(0.90)],
            [math.log(0.90), math.log(0.05), math.log(0.05)],
        ],
        "input_length": 3,
        "blank_id": 0,
        "vocabulary": ["<blank>", "我", "去"],
    }


def result(**extra):
    return {
        "recognized_text": "我 去",
        "generated_sentence": "我 去",
        "tokens": [{"text": "我", "confidence": 0.4, "start_step": 0, "end_step": 1}],
        "confidence_method": "ctc_token_posterior_uncalibrated",
        **extra,
    }


class CaptureProvider:
    rewrite_provider = "disabled"
    tts_provider = "disabled"
    local_lora_adapter = None

    def __init__(self):
        self.calls = []

    async def enrich(self, value, options, audio_dir):
        self.calls.append(copy.deepcopy(value))
        return value


def pipeline_for_provider(provider):
    from signserver.pipeline import TranslationPipeline

    pipeline = TranslationPipeline.__new__(TranslationPipeline)
    pipeline.settings = SimpleNamespace(
        candidate_beam_width=10,
        candidate_top_n=3,
        candidate_token_prune_top_k=32,
    )
    pipeline.providers = provider
    return pipeline


def test_detailed_decode_preserves_greedy_fields_and_keeps_bounded_private_evidence():
    from TFNET.infer import SignLanguageRecognizer
    import torch

    engine = SignLanguageRecognizer.__new__(SignLanguageRecognizer)
    engine.id_to_word = {1: "我", 2: "去"}
    logits = torch.tensor(
        [[[0.0, 4.0, 0.0]], [[0.0, 0.0, 4.0]], [[4.0, 0.0, 0.0]]]
    )

    decoded = engine._decode_detailed(torch.log_softmax(logits, dim=-1), torch.tensor([3]))

    assert decoded["text"] == "我去"
    assert decoded["tokens"]
    assert decoded["confidence_method"] == "ctc_token_posterior_uncalibrated"
    assert decoded["uncalibrated"] is True
    private = decoded["_ctc_evidence"]
    assert private["input_length"] == 3
    assert private["vocabulary"] == ["<blank>", "我", "去"]
    assert len(private["log_probs"]) == 3


@async_test
async def test_enhancement_runs_ctc_beam_once_and_never_returns_private_matrix():
    provider = CaptureProvider()
    pipeline = pipeline_for_provider(provider)

    output = await pipeline.enrich(
        result(_ctc_evidence=evidence()), {}, "/tmp/unused-audio-dir"
    )

    assert len(provider.calls) == 1
    sent = provider.calls[0]
    assert sent["candidate_status"] == "ok"
    assert [row["id"] for row in sent["candidates"]] == [0, 1, 2]
    assert all(set(row) == {"id", "gloss", "score", "score_kind", "token_ids"} for row in sent["candidates"])
    assert "_ctc_evidence" not in sent
    assert "log_probs" not in json.dumps(sent, ensure_ascii=False)
    assert '"vocabulary":' not in json.dumps(sent, ensure_ascii=False)


@async_test
async def test_empty_ctc_path_is_hold_and_never_calls_rewrite_provider():
    provider = CaptureProvider()
    pipeline = pipeline_for_provider(provider)
    no_path = {**evidence(), "input_length": 1, "log_probs": [[-math.inf, -math.inf, -math.inf]]}

    output = await pipeline.enrich(result(_ctc_evidence=no_path), {}, "/tmp/unused-audio-dir")

    assert provider.calls == []
    assert output["candidate_status"] == "no_valid_path"
    assert output["rewrite_action"] == "hold"
    assert output["rewrite_status"] == "hold_no_evidence"
    assert output["generated_sentence"] == output["recognized_text"]
    assert output["audio_url"] is None


def test_rewrite_contract_rejects_bad_ids_uncertainty_and_extra_fields():
    from signserver.rewrite_contract import RewriteContractError, validate_rewrite_response

    rows = [candidate("我", "去", "学校")]
    for payload in (
        {"a": "rewrite", "h": 9, "u": [], "t": "我去学校。"},
        {"a": "rewrite", "h": 0, "u": [3], "t": "我去学校。"},
        {"a": "rewrite", "h": 0, "u": [], "t": "我去学校。", "x": 1},
        {"a": "hold", "h": 0, "u": [], "t": "不能悄悄采用"},
    ):
        with pytest.raises(RewriteContractError):
            validate_rewrite_response(payload, rows, "我 去 学校")


@async_test
async def test_low_confidence_sends_compact_candidates_and_structured_rewrite():
    sent = []

    def handler(request):
        payload = json.loads(request.content)
        sent.append(payload)
        body = json.loads(payload["messages"][1]["content"])
        assert set(body) == {"recognized_text", "candidates", "uncertain_gloss_indices"}
        assert body["uncertain_gloss_indices"] == [0]
        assert "log_probs" not in payload["messages"][1]["content"]
        assert "vocabulary" not in payload["messages"][1]["content"]
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"a":"rewrite","h":0,"u":[],"t":"我去学校。"}'}}]},
        )

    from signserver.providers import ProviderService

    service = await ProviderService.from_env(
        {
            "SIGNVERSION2_REWRITE_PROVIDER": "local",
            "LOCAL_LLM_URL": "http://127.0.0.1:8001/v1",
            "LOCAL_LLM_MODEL": "test-model",
        },
        transport=httpx.MockTransport(handler),
    )
    output = await service.enrich(
        result(
            candidate_status="ok",
            candidates=[candidate("我", "去", "学校")],
            candidate_config={"beam_width": 10, "top_n": 3},
        ),
        {},
        "/tmp/unused-audio-dir",
    )
    await service.close()

    assert len(sent) == 1
    assert output["generated_sentence"] == "我去学校。"
    assert output["rewrite_action"] == "rewrite"
    assert output["rewrite_verified"] is True


@async_test
@pytest.mark.parametrize(
    "text",
    ["我有5个苹果不卖。", "我有3个苹果卖。", "我有3个苹果张三不卖。"],
)
async def test_validated_rewrite_preserves_numbers_negation_and_entities(text):
    from signserver.providers import ProviderService

    def handler(request):
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"a": "rewrite", "h": 0, "u": [], "t": text}, ensure_ascii=False)}}]},
        )

    service = await ProviderService.from_env(
        {
            "SIGNVERSION2_REWRITE_PROVIDER": "local",
            "LOCAL_LLM_URL": "http://127.0.0.1:8001/v1",
        },
        transport=httpx.MockTransport(handler),
    )
    output = await service.enrich(
        result(
            recognized_text="我有3个苹果不卖",
            generated_sentence="我有3个苹果不卖",
            candidate_status="ok",
            candidates=[candidate("我", "有", "3", "个", "苹果", "不卖")],
        ),
        {},
        "/tmp/unused-audio-dir",
    )
    await service.close()

    assert output["generated_sentence"] == "我有3个苹果不卖"
    assert output["rewrite_action"] == "hold"
    assert output["rewrite_verified"] is False
    assert output["audio_url"] is None


@async_test
async def test_unstructured_provider_text_is_explicitly_rejected():
    from signserver.providers import ProviderService

    service = await ProviderService.from_env(
        {
            "SIGNVERSION2_REWRITE_PROVIDER": "local",
            "LOCAL_LLM_URL": "http://127.0.0.1:8001/v1",
        },
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={"choices": [{"message": {"content": "我去学校。"}}]},
            )
        ),
    )
    output = await service.enrich(
        result(candidate_status="ok", candidates=[candidate("我", "去", "学校")]),
        {},
        "/tmp/unused-audio-dir",
    )
    await service.close()

    assert output["generated_sentence"] == output["recognized_text"]
    assert output["rewrite_status"] == "rejected_unstructured"
    assert output["rewrite_action"] == "hold"


@async_test
async def test_no_evidence_is_hold_and_tts_never_receives_unverified_text():
    requests = []

    def handler(request):
        requests.append(request.url.path)
        raise AssertionError("no provider call is allowed without evidence")

    from signserver.providers import ProviderService

    service = await ProviderService.from_env(
        {
            "SIGNVERSION2_REWRITE_PROVIDER": "local",
            "SIGNVERSION2_TTS_PROVIDER": "local",
            "LOCAL_LLM_URL": "http://127.0.0.1:8001/v1",
            "LOCAL_TTS_URL": "http://127.0.0.1:8002/v1",
            "LOCAL_TTS_VOICE_MAP": '{"0":"xiaomei"}',
        },
        transport=httpx.MockTransport(handler),
    )
    output = await service.enrich(
        result(candidate_status="no_evidence", candidates=[]),
        {"voice": 0, "gender": "女", "voice_library": ""},
        "/tmp/unused-audio-dir",
    )
    await service.close()

    assert requests == []
    assert output["rewrite_action"] == "hold"
    assert output["rewrite_status"] == "hold_no_evidence"
    assert output["audio_url"] is None


@async_test
async def test_job_enhancement_isolated_and_does_not_block_next_recognition(tmp_path):
    from signserver.jobs import JobManager

    started = {}
    release = {}

    class Pipeline:
        def run(self, frames, options):
            label = frames[0].decode()
            return result(recognized_text=label, generated_sentence=label)

        async def enrich(self, value, options, audio_dir):
            label = value["recognized_text"]
            started[label] = asyncio.Event()
            release[label] = asyncio.Event()
            started[label].set()
            await release[label].wait()
            return {**value, "generated_sentence": "增强-" + label, "rewrite_action": "rewrite"}

    manager = JobManager(Pipeline(), queue_size=2, timeout=2, enhancement_timeout=2, audio_dir=tmp_path)
    await manager.start()
    try:
        first = await manager.submit(["旧".encode()], {})
        for _ in range(100):
            if "旧" in started:
                break
            await asyncio.sleep(0.01)
        await asyncio.wait_for(started["旧"].wait(), 1)
        second = await manager.submit(["新".encode()], {})
        for _ in range(100):
            job = manager.get(second)
            if job and job.stage == "speech" and "新" in started:
                break
            await asyncio.sleep(0.01)
        assert manager.get(first).stage == "speech"
        assert manager.get(second).result["generated_sentence"] == "新"

        release["新"].set()
        for _ in range(100):
            if manager.get(second).status == "succeeded":
                break
            await asyncio.sleep(0.01)
        assert manager.get(second).result["generated_sentence"] == "增强-新"

        release["旧"].set()
        for _ in range(100):
            if manager.get(first).status == "succeeded":
                break
            await asyncio.sleep(0.01)
        assert manager.get(first).result["generated_sentence"] == "增强-旧"
        assert manager.get(second).result["generated_sentence"] == "增强-新"
    finally:
        release.get("旧", asyncio.Event()).set()
        release.get("新", asyncio.Event()).set()
        await manager.close()


@async_test
async def test_enhancement_timeout_keeps_original_and_clears_private_evidence(tmp_path):
    from signserver.jobs import JobManager

    class Pipeline:
        def run(self, frames, options):
            return result(_ctc_evidence=evidence())

        async def enrich(self, value, options, audio_dir):
            await asyncio.sleep(1)
            return {**value, "generated_sentence": "不应发布"}

    manager = JobManager(Pipeline(), queue_size=1, timeout=2, enhancement_timeout=0.01, audio_dir=tmp_path)
    await manager.start()
    try:
        job_id = await manager.submit([b"frame"], {})
        for _ in range(100):
            job = manager.get(job_id)
            if job and job.status == "succeeded":
                break
            await asyncio.sleep(0.01)
        job = manager.get(job_id)
        assert job.result["generated_sentence"] == job.result["recognized_text"]
        assert job.result["rewrite_action"] == "hold"
        assert "_ctc_evidence" not in job.result
        assert JobManager.serialize(job)["result"]["generated_sentence"] == job.result["recognized_text"]
    finally:
        await manager.close()


def test_job_serialization_never_exposes_private_evidence():
    from signserver.jobs import Job, JobManager

    job = Job("job", [], {}, result=result(_ctc_evidence=evidence()))
    public = JobManager.serialize(job)
    assert "_ctc_evidence" not in public["result"]
    assert "log_probs" not in json.dumps(public, ensure_ascii=False)
    assert "vocabulary" not in json.dumps(public, ensure_ascii=False)


def test_candidate_defaults_are_bounded_and_keep_npu_fail_closed():
    from signserver.config import Settings

    settings = Settings.from_env({})
    assert (settings.candidate_beam_width, settings.candidate_top_n, settings.candidate_token_prune_top_k) == (10, 3, 32)
    with pytest.raises(ValueError):
        Settings.from_env({"SIGNVERSION2_CANDIDATE_TOP_N": "17"})
    with pytest.raises(ValueError, match="unsupported_cpu"):
        Settings.from_env({"SIGNVERSION2_USE_NPU": "0"})
