"""Fail-closed acceptance, with explicit gaps in the current API's evidence.

Only the live runner submits a job. Importing this module performs no I/O.
Readiness/catalog/configuration are observations, not per-job execution receipts.
The current API cannot certify the full chain; see runtime_provenance in reports.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import subprocess
import time
from pathlib import Path
from urllib.parse import urljoin, urlsplit


OPENPANGU_MODEL = "openPangu-Embedded-1B-V1.1"
EMOTIONS = {"愤怒", "厌恶", "恐惧", "开心", "中性", "悲伤", "惊讶"}
NPU_COMPONENTS = ("tfnet", "emotion", "face")
MAX_AUDIO_BYTES = 16 * 1024 * 1024
AUDIO_RATE = 16000
AUDIO_FRAME_SAMPLES = 320
REQUIRED_CHECKS = {"task", "recognition", "npu", "openpangu", "rewrite", "emotion", "audio", "runtime_provenance"}


def _evidence(status, reason, **details):
    value = {"status": status, "reason": reason}
    value.update(details)
    return value


def combine_evidence(items, reason):
    statuses = [item.get("status", "unverified") if isinstance(item, dict) else "unverified" for item in items]
    if "fail" in statuses:
        status = "fail"
    elif not statuses or any(status != "pass" for status in statuses):
        status = "unverified"
    else:
        status = "pass"
    return _evidence(status, reason, evidence=items)


def assess_local_rewrite(result):
    if not isinstance(result, dict):
        return _evidence("unverified", "任务结果缺失，无法验证改写来源")
    metadata = result.get("rewrite_metadata")
    provider = metadata.get("provider") if isinstance(metadata, dict) else None
    model = metadata.get("model") if isinstance(metadata, dict) else None

    if provider is not None and provider != "local":
        return _evidence("fail", "改写提供方不是本地服务", provider=provider)
    if result.get("rewrite_status") == "disabled":
        return _evidence("fail", "rewrite_status=disabled；rewrite_verified 不能证明 OpenPangu 实推")
    if result.get("rewrite_verified") is False or result.get("rewrite_action") == "hold":
        return _evidence("fail", "改写被拒绝或保留原字幕")
    if result.get("rewrite_status") not in (None, "succeeded"):
        return _evidence("fail", "改写未成功", rewrite_status=result.get("rewrite_status"))
    if model is not None and model != OPENPANGU_MODEL:
        return _evidence("fail", "改写模型不是指定的 openPangu", model=model)

    missing = []
    if provider is None:
        missing.append("rewrite_metadata.provider")
    if model is None:
        missing.append("rewrite_metadata.model")
    if result.get("rewrite_verified") is not True:
        missing.append("rewrite_verified=true")
    if result.get("rewrite_status") != "succeeded":
        missing.append("rewrite_status=succeeded")
    if result.get("rewrite_action") not in ("keep", "rewrite"):
        missing.append("rewrite_action=keep|rewrite")
    candidates = result.get("candidates")
    selected = result.get("rewrite_candidate_id")
    if result.get("candidate_status") != "ok" or not isinstance(candidates, list) or not candidates:
        missing.append("candidate_status=ok and candidates")
    elif selected is None:
        missing.append("rewrite_candidate_id")
    elif (type(selected) is not int or not any(
            isinstance(row, dict) and type(row.get("id")) is int and row["id"] == selected
            for row in candidates)):
        return _evidence("fail", "改写选择的候选 ID 不属于本次候选")
    if not isinstance(result.get("generated_sentence"), str) or not result["generated_sentence"].strip():
        missing.append("generated_sentence")
    if missing:
        return _evidence("unverified", "缺少本地 OpenPangu 实际改写证据", missing=missing)
    return _evidence("pass", "API 报告本地 OpenPangu 的已验证 keep/rewrite 决策；模型名来自配置",
                     provider=provider, model=model, action=result["rewrite_action"],
                     configured_lora_adapter=metadata.get("lora_adapter"))


def assess_completed_job(job, expected_job_id):
    if not isinstance(job, dict) or not isinstance(expected_job_id, str) or not expected_job_id:
        return _evidence("unverified", "缺少本次提交的 job 上下文")
    if job.get("job_id") is None:
        return _evidence("unverified", "job 响应缺少 job_id")
    if job["job_id"] != expected_job_id:
        return _evidence("fail", "返回的 job_id 与本次提交不一致")
    if job.get("status") == "failed" or job.get("error"):
        return _evidence("fail", "job 报告失败", error=job.get("error"))
    if job.get("status") != "succeeded" or job.get("stage") != "complete":
        return _evidence("unverified", "job 尚未 succeeded/complete")
    result = job.get("result")
    if not isinstance(result, dict) or result.get("status") != "success":
        return _evidence("unverified", "缺少 pipeline 的 success 结果")
    return _evidence("pass", "本次提交的 job 成功完成", job_id=expected_job_id)


def assess_emotion(result, *, job=None, expected_job_id=None, npu_snapshots=None):
    """Trust the reviewed pipeline call path, never the label or warmup alone.

run() calls recognize_from_images; a detected neutral face is a legitimate class.
No-face returns 未知. The API exposes no per-frame probabilities or provenance.
This is a pipeline-contract check, not hardware attestation (reported separately).
"""
    if not isinstance(result, dict) or "combined_emotion" not in result:
        return _evidence("unverified", "API 未返回 combined_emotion")
    label = result.get("combined_emotion")
    if not isinstance(label, str) or not label.strip():
        return _evidence("unverified", "情绪标签为空或类型无效")
    if label == "未知":
        return _evidence("unverified", "识别器没有有效人脸情绪分类证据", label=label)
    if label not in EMOTIONS:
        return _evidence("fail", "情绪标签不属于识别器类别", label=label)
    if isinstance(job, dict) and job.get("result") != result:
        return _evidence("fail", "情绪结果与本次 job 的实际返回不一致", label=label)
    checks = [assess_completed_job(job, expected_job_id), assess_npu(npu_snapshots)]
    timings = result.get("timings")
    elapsed = timings.get("inference") if isinstance(timings, dict) else None
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
        checks.append(_evidence("unverified", "缺少本次 pipeline 推理耗时"))
    checked = combine_evidence(checks, "已审阅的 NPU-only pipeline 在本次成功 job 中返回情绪，包括真实中性")
    checked.update(label=label, evidence_basis="reviewed_pipeline_contract",
                   limitation="API 未公开逐帧概率或独立的模型执行回执")
    return checked


def _assess_one_npu_snapshot(payload):
    if not isinstance(payload, dict):
        return _evidence("unverified", "NPU 状态响应缺失或格式无效")
    readiness = payload.get("readiness")
    models = payload.get("models")
    if not isinstance(readiness, dict):
        return _evidence("unverified", "缺少受信 readiness 报告")

    problems = []
    missing = []
    if payload.get("ready") is False:
        problems.append("API ready=false")
    elif payload.get("ready") is not True:
        missing.append("API ready=true")
    if payload.get("use_npu") is False:
        problems.append("API 报告 use_npu=false")
    elif payload.get("use_npu") is not True:
        missing.append("use_npu=true")

    state = readiness.get("status")
    if state != "ready":
        if isinstance(state, str) and state.startswith("unsupported"):
            problems.append("readiness.status=" + state)
        else:
            missing.append("readiness.status=ready")
    compute = readiness.get("compute")
    if compute == "cpu":
        problems.append("readiness.compute=cpu")
    elif compute != "npu":
        missing.append("readiness.compute=npu")
    source = readiness.get("source")
    if source == "not_probed":
        missing.append("readiness.source")
    elif source != "npu-smi+om-assets":
        if source is None:
            missing.append("readiness.source")
        else:
            problems.append("untrusted NPU source=" + str(source))

    components = readiness.get("components")
    if not isinstance(components, dict):
        missing.append("readiness.components")
    else:
        for component in NPU_COMPONENTS:
            component_state = components.get(component)
            if component_state is None or component_state == "unknown":
                missing.append("component:" + component)
            elif component_state != "npu_full":
                problems.append("component " + component + "=" + str(component_state))

    if not isinstance(models, dict):
        missing.append("models")
    else:
        for model in ("sign", "emotion", "face"):
            if model not in models:
                missing.append("models." + model)
            elif models[model] is not True:
                problems.append("models." + model + " is not loaded")

    if problems:
        return _evidence("fail", "NPU 部署就绪证据不满足要求", problems=problems, missing=missing)
    if missing:
        return _evidence("unverified", "NPU 部署来源证据不完整", missing=missing)
    return _evidence("pass", "NPU 资产与模型状态就绪；不等同于本次执行回执", source=source)


def assess_npu(snapshots):
    snapshots = list(snapshots or [])
    if len(snapshots) < 2:
        return _evidence("unverified", "需要任务前和任务后的 NPU 状态快照")
    checks = [_assess_one_npu_snapshot(snapshot) for snapshot in snapshots]
    return combine_evidence(checks, "任务前后 NPU readiness 与模型加载状态")


def assess_openpangu(models, health, require_ready):
    if not isinstance(models, dict) or not isinstance(models.get("data"), list):
        catalog = _evidence("unverified", "OpenAI 兼容模型目录缺失或格式无效")
    else:
        matching = [row for row in models["data"] if isinstance(row, dict) and row.get("id") == OPENPANGU_MODEL]
        if not matching:
            catalog = _evidence("fail", "本地模型目录未列出指定 OpenPangu", expected=OPENPANGU_MODEL)
        elif any("owned_by" not in row for row in matching):
            catalog = _evidence("unverified", "模型目录缺少 owned_by 来源")
        elif any(row.get("owned_by") != "local-npu" for row in matching):
            catalog = _evidence("fail", "OpenPangu 模型目录未声明 local-npu 来源")
        else:
            catalog = _evidence("pass", "模型目录标识了本地 OpenPangu NPU 模型", model=OPENPANGU_MODEL)

    if not isinstance(health, dict):
        runtime = _evidence("unverified", "OpenPangu /health 响应缺失或格式无效")
    else:
        problems = []
        missing = []
        for key, expected in (("backend", "ascend-atb"), ("device", "Ascend310B1")):
            if key not in health:
                missing.append(key)
            elif health[key] != expected:
                problems.append(key + "=" + str(health[key]))
        if health.get("npu_only") is False:
            problems.append("npu_only=false")
        elif health.get("npu_only") is not True:
            missing.append("npu_only=true")
        if require_ready:
            if health.get("ready") is False:
                problems.append("OpenPangu runtime is not loaded/ready after the task")
            elif health.get("ready") is not True:
                missing.append("ready=true")
        declared_missing = health.get("missing")
        if health.get("load_error"):
            problems.append("runtime load_error: " + str(health["load_error"])[:200])
        if isinstance(declared_missing, list) and declared_missing:
            problems.append("runtime missing: " + ", ".join(str(item) for item in declared_missing[:5]))
        if problems:
            runtime = _evidence("fail", "OpenPangu NPU runtime 身份或状态不满足要求", problems=problems, missing=missing)
        elif missing:
            runtime = _evidence("unverified", "OpenPangu NPU runtime 证据不完整", missing=missing)
        else:
            runtime = _evidence("pass", "OpenPangu health 声明 Ascend ATB/NPU；不证明本次调用", ready=health.get("ready"))
    return combine_evidence([catalog, runtime], "本地 OpenPangu 模型目录与 NPU runtime 身份")


def _assess_pcm(decoded_pcm):
    if not isinstance(decoded_pcm, bytes) or not decoded_pcm:
        return _evidence("fail", "ffmpeg 没有解码出 PCM 音频")
    if len(decoded_pcm) % 2:
        return _evidence("fail", "解码 PCM 字节数不是 16-bit 样本对齐")
    samples = array.array("h")
    samples.frombytes(decoded_pcm)
    if os.sys.byteorder != "little":
        samples.byteswap()
    if len(samples) < AUDIO_FRAME_SAMPLES * 5:
        return _evidence("fail", "解码音频短于 100 ms")
    if len(samples) > 60 * AUDIO_RATE:
        return _evidence("fail", "音频超过 60 秒解码上限，不能只凭有效前缀通过")

    active_run = 0
    longest_active_run = 0
    active_frames = 0
    sum_squares = 0
    peak = 0
    for offset in range(0, len(samples) - AUDIO_FRAME_SAMPLES + 1, AUDIO_FRAME_SAMPLES):
        frame = samples[offset:offset + AUDIO_FRAME_SAMPLES]
        frame_peak = max(abs(sample) for sample in frame)
        mean = sum(frame) / AUDIO_FRAME_SAMPLES
        energy = sum((sample - mean) ** 2 for sample in frame)
        frame_rms = int((energy / AUDIO_FRAME_SAMPLES) ** 0.5)
        peak = max(peak, frame_peak)
        sum_squares += energy
        if frame_peak >= 256 and frame_rms >= 128:
            active_frames += 1
            active_run += 1
            longest_active_run = max(longest_active_run, active_run)
        else:
            active_run = 0
    decoded_seconds = round(len(samples) / float(AUDIO_RATE), 3)
    overall_rms = int((sum_squares / max(1, (len(samples) // AUDIO_FRAME_SAMPLES) * AUDIO_FRAME_SAMPLES)) ** 0.5)
    metrics = {
        "decoded_seconds": decoded_seconds,
        "pcm_samples": len(samples),
        "pcm_peak": peak,
        "pcm_ac_rms": overall_rms,
        "active_20ms_frames": active_frames,
        "longest_active_run_20ms_frames": longest_active_run,
    }
    if longest_active_run < 5:
        return _evidence("fail", "音频虽可解码，但没有至少连续 100 ms 的非静音样本", **metrics)
    return _evidence("pass", "音频已解码且包含连续非静音 PCM 样本", **metrics)


def assess_audio(status_code, content_type, body, decoded_pcm):
    if status_code != 200:
        return _evidence("fail", "音频 URL 返回 HTTP " + str(status_code), http_status=status_code)
    if not isinstance(content_type, str) or not content_type.lower().split(";", 1)[0].strip().startswith("audio/"):
        return _evidence("fail", "音频响应 Content-Type 不是 audio/*", content_type=content_type)
    if not isinstance(body, bytes) or not body:
        return _evidence("fail", "音频响应为空")
    if len(body) > MAX_AUDIO_BYTES:
        return _evidence("fail", "音频响应超过大小上限", audio_bytes=len(body))
    if decoded_pcm is None:
        return _evidence("unverified", "仅收到音频响应；尚无实际解码证据", audio_bytes=len(body))
    decoded = _assess_pcm(decoded_pcm)
    decoded["audio_bytes"] = len(body)
    return decoded


def decode_audio(body, *, ffmpeg="ffmpeg", run=None):
    run = subprocess.run if run is None else run
    command = [
        ffmpeg, "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode",
        "-protocol_whitelist", "pipe", "-threads", "1", "-i", "pipe:0", "-t", "61",
        "-ac", "1", "-ar", str(AUDIO_RATE), "-f", "s16le", "pipe:1",
    ]
    try:
        completed = run(command, input=body, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        timeout=20, check=False)
    except FileNotFoundError:
        return _evidence("unverified", "系统未安装 ffmpeg，无法验证音频解码")
    except OSError as exc:
        return _evidence("unverified", "ffmpeg 无法启动", error=str(exc))
    except subprocess.TimeoutExpired:
        return _evidence("fail", "ffmpeg 音频解码超时")
    if completed.returncode != 0:
        return _evidence("fail", "ffmpeg 无法解码音频", decoder_error=completed.stderr.decode("utf-8", "replace")[-400:])
    checked = _assess_pcm(completed.stdout)
    if checked["status"] == "pass":
        checked["pcm"] = completed.stdout
    return checked


def assess_recognition(result):
    if not isinstance(result, dict) or "recognized_text" not in result:
        return _evidence("unverified", "任务结果缺少 recognized_text")
    text = result.get("recognized_text")
    if not isinstance(text, str):
        return _evidence("fail", "recognized_text 类型无效")
    if not text.strip():
        return _evidence("fail", "TFNET 没有识别出文字")
    return _evidence("pass", "任务返回了非空 TFNET 识别文本", characters=len(text.strip()))


def _read_json(client, url):
    response = client.get(url)
    response.raise_for_status()
    value = response.json()
    if not isinstance(value, dict):
        raise ValueError("JSON response must be an object")
    return value


def _is_loopback_url(value):
    parsed = urlsplit(value)
    return (parsed.scheme in ("http", "https")
            and parsed.hostname in ("127.0.0.1", "localhost", "::1")
            and parsed.username is None and parsed.password is None
            and not parsed.query and not parsed.fragment)


def _overall(report):
    checks = report["checks"]
    items = list(checks.values())
    if not REQUIRED_CHECKS.issubset(checks):
        items.append(_evidence("unverified", "验收检查项不完整"))
    report["result"] = combine_evidence(items, "全部必需检查")["status"]
    return report


def _base_report(input_path, metadata, indices):
    return {
        "result": "unverified",
        "input": str(input_path),
        "metadata": metadata,
        "selected_indices": indices,
        "checks": {
            "task": _evidence("unverified", "尚未提交或完成任务"),
            "recognition": _evidence("unverified", "尚无任务识别结果"),
            "npu": _evidence("unverified", "尚未取得任务前后 NPU 状态"),
            "openpangu": _evidence("unverified", "尚未验证本地 OpenPangu 服务"),
            "rewrite": _evidence("unverified", "尚无改写来源证据"),
            "emotion": _evidence("unverified", "尚无情绪识别结果"),
            "audio": _evidence("unverified", "尚无解码音频证据"),
            "runtime_provenance": _evidence(
                "unverified", "当前 API 没有公开足以认证全链路的本次调用来源；不补造字段",
                gaps=[
                    "providers._local_rewrite 丢弃盘古响应 x_npu；metadata.model/lora_adapter 只是配置",
                    "API health 未公开实际 local_llm_url，独立查询的 Pangu 服务无法与本次 job 绑定",
                    "NPU readiness.source=npu-smi+om-assets 证明资产存在，不证明每阶段执行",
                    "本地 TTS 请求没有 combined_emotion，音频响应也未提供本次 TTS/NPU 回执",
                ],
            ),
        },
    }


def run_acceptance(input_path, *, base_url, token, max_frames, timeout,
                   pangu_url="http://127.0.0.1:8001", ffmpeg="ffmpeg"):
    from tools.board_video_smoke import encode_frames, read_frames

    frames, metadata = read_frames(input_path)
    encoded, indices = encode_frames(frames, max_frames)
    report = _base_report(input_path, metadata, indices)

    if not _is_loopback_url(pangu_url):
        report["checks"]["openpangu"] = _evidence("fail", "OpenPangu URL 必须指向本机 loopback 服务")
        return _overall(report)

    import httpx

    headers = {"Authorization": "Bearer " + token} if token else {}
    api_base = base_url.rstrip("/")
    pangu_base = pangu_url.rstrip("/")
    client_timeout = httpx.Timeout(max(10.0, min(float(timeout), 60.0)), connect=8.0)
    with httpx.Client(headers=headers, timeout=client_timeout, trust_env=False) as client, httpx.Client(timeout=client_timeout, trust_env=False) as pangu:
        try:
            before_npu = _read_json(client, api_base + "/api/npu_status")
            models = _read_json(pangu, pangu_base + "/v1/models")
            before_pangu_health = _read_json(pangu, pangu_base + "/health")
        except (httpx.HTTPError, ValueError) as exc:
            report["error"] = "预检接口不可用或响应无效: " + str(exc)[:240]
            report["checks"]["npu"] = _evidence("unverified", "任务前 NPU 状态无法读取")
            report["checks"]["openpangu"] = _evidence("unverified", "任务前 OpenPangu 身份无法读取")
            return _overall(report)

        npu_preflight = _assess_one_npu_snapshot(before_npu)
        pangu_preflight = assess_openpangu(models, before_pangu_health, require_ready=False)
        report["checks"]["npu"] = npu_preflight
        report["checks"]["openpangu"] = pangu_preflight
        provider = before_npu.get("provider")
        if not isinstance(provider, dict) or not provider.get("rewrite"):
            report["checks"]["rewrite"] = _evidence("unverified", "API 未报告 rewrite provider；未提交 job")
            return _overall(report)
        if provider["rewrite"] != "local":
            report["checks"]["rewrite"] = _evidence("fail", "API rewrite provider 不是 local；未提交 job")
            return _overall(report)
        report["observations"] = {"npu_before": before_npu, "pangu_models": models,
                                  "pangu_health_before": before_pangu_health}
        if npu_preflight["status"] != "pass" or pangu_preflight["status"] != "pass":
            report["error"] = "预检证据不足或不满足要求；未提交端到端任务"
            return _overall(report)

        started = time.perf_counter()
        try:
            upload = client.post(
                api_base + "/save_frames_batch",
                files=[("frames", ("%05d.jpg" % i, value, "image/jpeg")) for i, value in enumerate(encoded)],
            )
            upload.raise_for_status()
            session_id = upload.json()["session_id"]
            accepted = client.post(api_base + "/api/v1/jobs", data={"session_id": session_id})
            accepted.raise_for_status()
            job_id = accepted.json()["job_id"]
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            report["error"] = "任务提交失败: " + str(exc)[:240]
            report["checks"]["task"] = _evidence("fail", "视频上传或 job 提交失败")
            return _overall(report)

        first_result_at = None
        final = None
        while time.perf_counter() - started < timeout:
            try:
                job = _read_json(client, api_base + "/api/v1/jobs/" + job_id)
            except (httpx.HTTPError, ValueError) as exc:
                report["error"] = "读取 job 状态失败: " + str(exc)[:240]
                report["checks"]["task"] = _evidence("fail", "job 状态接口读取失败")
                return _overall(report)
            if job.get("result") is not None and first_result_at is None:
                first_result_at = time.perf_counter() - started
            if job.get("status") in {"succeeded", "failed"}:
                final = job
                break
            time.sleep(0.1)

        report["first_result_seconds"] = first_result_at
        report["complete_seconds"] = round(time.perf_counter() - started, 3)
        if final is None:
            report["checks"]["task"] = _evidence("fail", "端到端任务超时", job_id=job_id)
            report["error"] = "端到端任务超时"
            return _overall(report)

        result = final.get("result") if isinstance(final.get("result"), dict) else {}
        report.update(
            job_id=job_id,
            status=final.get("status"),
            stage=final.get("stage"),
            recognized_text=result.get("recognized_text"),
            generated_sentence=result.get("generated_sentence"),
            combined_emotion=result.get("combined_emotion"),
            rewrite_action=result.get("rewrite_action"),
            rewrite_status=result.get("rewrite_status"),
            rewrite_verified=result.get("rewrite_verified"),
            rewrite_metadata=result.get("rewrite_metadata"),
            audio_url=result.get("audio_url"),
        )
        report["checks"]["task"] = assess_completed_job(final, job_id)
        report["checks"]["recognition"] = assess_recognition(result)
        report["checks"]["rewrite"] = assess_local_rewrite(result)

        try:
            after_npu = _read_json(client, api_base + "/api/npu_status")
        except (httpx.HTTPError, ValueError) as exc:
            report["checks"]["npu"] = _evidence("unverified", "任务后 NPU 状态无法读取；停止后续请求")
            report["error"] = str(exc)[:240]
            return _overall(report)
        try:
            after_pangu_health = _read_json(pangu, pangu_base + "/health")
        except (httpx.HTTPError, ValueError) as exc:
            report["checks"]["openpangu"] = _evidence("unverified", "任务后 Pangu 状态无法读取；停止后续请求")
            report["error"] = str(exc)[:240]
            return _overall(report)
        report["checks"]["npu"] = assess_npu([before_npu, after_npu])
        report["checks"]["emotion"] = assess_emotion(
            result, job=final, expected_job_id=job_id, npu_snapshots=[before_npu, after_npu])
        report["observations"].update(npu_after=after_npu, pangu_health_after=after_pangu_health)
        report["checks"]["openpangu"] = combine_evidence(
            [pangu_preflight, assess_openpangu(models, after_pangu_health, require_ready=True)],
            "任务前后 OpenPangu 模型身份与已加载 NPU runtime",
        )

        audio_url = result.get("audio_url")
        if not isinstance(audio_url, str) or not audio_url:
            report["checks"]["audio"] = _evidence("unverified", "任务结果没有 audio_url")
            return _overall(report)
        resolved_audio_url = urljoin(api_base + "/", audio_url)
        base_parts = urlsplit(api_base)
        audio_parts = urlsplit(resolved_audio_url)
        if (audio_parts.scheme, audio_parts.netloc) != (base_parts.scheme, base_parts.netloc):
            report["checks"]["audio"] = _evidence("fail", "audio_url 不属于被验收 API 主机")
            return _overall(report)

        try:
            chunks = []
            total = 0
            with client.stream("GET", resolved_audio_url) as response:
                content_type = response.headers.get("content-type", "")
                status_code = response.status_code
                for chunk in response.iter_bytes():
                    total += len(chunk)
                    if total > MAX_AUDIO_BYTES:
                        break
                    chunks.append(chunk)
            body = b"".join(chunks)
            if total > MAX_AUDIO_BYTES:
                report["checks"]["audio"] = _evidence("fail", "音频超过大小上限", audio_bytes=total)
            else:
                http_evidence = assess_audio(status_code, content_type, body, None)
                if http_evidence["status"] != "unverified":
                    report["checks"]["audio"] = http_evidence
                else:
                    decoded = decode_audio(body, ffmpeg=ffmpeg)
                    if decoded["status"] == "pass":
                        report["checks"]["audio"] = assess_audio(status_code, content_type, body, decoded.pop("pcm"))
                    else:
                        report["checks"]["audio"] = decoded
                        report["checks"]["audio"].setdefault("audio_bytes", len(body))
        except httpx.HTTPError as exc:
            report["checks"]["audio"] = _evidence("unverified", "音频 URL 无法读取: " + str(exc)[:200])
    return _overall(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--base-url", default=os.getenv("SIGNVERSION2_API_URL", "http://127.0.0.1:5002"))
    parser.add_argument("--pangu-url", default=os.getenv("SIGNVERSION2_PANGU_URL", "http://127.0.0.1:8001"))
    parser.add_argument("--token", default=os.getenv("SIGNVERSION2_API_TOKEN", ""))
    parser.add_argument("--max-frames", type=int, default=52)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--ffmpeg", default=os.getenv("SIGNVERSION2_FFMPEG", "ffmpeg"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = run_acceptance(
            args.input.resolve(), base_url=args.base_url, token=args.token,
            max_frames=args.max_frames, timeout=args.timeout,
            pangu_url=args.pangu_url, ffmpeg=args.ffmpeg,
        )
    except Exception as exc:
        report = {
            "result": "fail",
            "error": "%s: %s" % (type(exc).__name__, str(exc)[:300]),
            "checks": {"task": _evidence("fail", "验收脚本执行异常")},
        }
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    print(encoded)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    return 0 if report.get("result") == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
