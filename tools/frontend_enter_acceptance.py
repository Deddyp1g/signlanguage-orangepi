from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright


FAKE_CAMERA = r"""
(() => {
  if (!navigator.mediaDevices) navigator.mediaDevices = {};
  navigator.mediaDevices.getUserMedia = () => new Promise(resolve => { window.__resolveTestCamera = resolve; });
  window.__audioPlayLog = [];
  window.__acceptanceStartMs = performance.now();
  const originalPlay = HTMLAudioElement.prototype.play;
  HTMLAudioElement.prototype.play = function (...args) {
    const entry = {src: this.currentSrc || this.src, status: 'started', started_ms: performance.now(), play_resolved: false, ended: false};
    window.__audioPlayLog.push(entry);
    const onEnded = () => { entry.status = 'ended'; entry.ended = true; entry.ended_ms = performance.now(); };
    this.addEventListener('ended', onEnded, {once: true});
    return originalPlay.apply(this, args).then(value => { entry.play_resolved = true; entry.play_resolved_ms = performance.now(); return value; }, error => { entry.status = `rejected:${error.name}`; entry.error_ms = performance.now(); throw error; });
  };
})();
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Run camera-page acceptance with a local video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:5002")
    parser.add_argument("--output", type=Path, default=Path("reports/frontend_acceptance.json"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "url": f"{args.base_url.rstrip('/')}/camera",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "checks": {},
        "console_errors": [],
        "network_failures": [],
    }
    run_started = time.perf_counter()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=["--autoplay-policy=no-user-gesture-required"])
        context = browser.new_context(
            permissions=["camera"],
            ignore_https_errors=True,
            viewport={"width": 1440, "height": 1000},
        )
        context.add_init_script(FAKE_CAMERA)
        page = context.new_page()
        page.on("console", lambda msg: result["console_errors"].append(msg.text) if msg.type == "error" else None)
        page.on("requestfailed", lambda req: result["network_failures"].append(req.url) if not req.url.startswith("blob:") else None)
        def record_job_response(response):
            if "/api/v1/jobs/" not in response.url:
                return
            try:
                body = response.json()
                job_result = body.get("result") or {}
                result.setdefault("job_updates", []).append({
                    "observed_ms": round((time.perf_counter() - run_started) * 1000, 1),
                    "status": body.get("status"), "stage": body.get("stage"),
                    "result_keys": sorted(job_result), "audio_url": job_result.get("audio_url"),
                    "recognized_text": job_result.get("recognized_text"),
                    "generated_sentence": job_result.get("generated_sentence"),
                    "combined_emotion": job_result.get("combined_emotion"),
                    "rewrite_status": job_result.get("rewrite_status"),
                    "rewrite_verified": job_result.get("rewrite_verified"),
                    "timings": job_result.get("timings"),
                    "npu_stage_timing": job_result.get("npu_stage_timing"),
                })
            except Exception as exc:
                result.setdefault("job_response_errors", []).append(str(exc))
        page.on("response", record_job_response)
        page.goto(result["url"], wait_until="networkidle", timeout=30000)
        result["checks"]["page_loaded"] = page.title() == "手语实时识别与语音合成系统"
        page.evaluate("""() => {
          const input = document.createElement('input');
          input.type = 'file'; input.id = 'acceptance-video'; input.hidden = true;
          document.body.appendChild(input);
        }""")
        page.locator("#acceptance-video").set_input_files(args.video)
        page.evaluate("""async () => {
          const file = document.querySelector('#acceptance-video').files[0];
          const source = document.createElement('video');
          source.muted = true; source.loop = false; source.playsInline = true;
          source.src = URL.createObjectURL(file);
          await new Promise((resolve, reject) => {
            source.onloadeddata = resolve; source.onerror = () => reject(new Error('video decode failed'));
          });
          source.playbackRate = source.duration / 3.6;
          await source.play();
          window.__testVideo = source;
          window.__resolveTestCamera(source.captureStream(15));
          return {duration: source.duration, width: source.videoWidth, height: source.videoHeight};
        }""")
        page.wait_for_function("document.querySelector('#operation-status')?.textContent.includes('摄像头已开启')", timeout=15000)
        result["checks"]["camera_ready"] = True

        page.evaluate("""async () => {
          const source = window.__testVideo;
          source.pause();
          source.currentTime = 0;
          await new Promise(resolve => {
            if (!source.seeking) { resolve(); return; }
            source.addEventListener('seeked', resolve, {once: true});
          });
          await source.play();
        }""")
        page.keyboard.down("Enter")
        page.evaluate("window.__enterDownMs = performance.now()")
        page.wait_for_timeout(3600)
        result["checks"]["enter_down_recording"] = page.locator("#recording-indicator").is_visible()
        result["recording_status"] = page.locator("#operation-status").inner_text()
        page.keyboard.up("Enter")
        released_wall = time.perf_counter()
        page.evaluate("window.__enterReleaseMs = performance.now()")

        deadline = time.time() + 45
        subtitle = ""
        emotion = ""
        while time.time() < deadline:
            subtitle = page.locator("#subtitle").inner_text().strip()
            emotion = page.locator("#emotion-result").inner_text().strip()
            audio_icon = page.locator("#audio-status i").get_attribute("class") or ""
            audio_ended = page.evaluate("window.__audioPlayLog.some(item => item.ended === true)")
            if "fa-volume-up" in audio_icon and audio_ended:
                break
            page.wait_for_timeout(500)
        result["subtitle"] = subtitle
        result["emotion"] = emotion
        result["audio_icon"] = page.locator("#audio-status i").get_attribute("class") or ""
        result["audio_play_log"] = page.evaluate("window.__audioPlayLog")
        result["timing_ms"] = page.evaluate("""() => ({
          enter_down: window.__enterDownMs ?? null,
          enter_release: window.__enterReleaseMs ?? null,
          release_to_audio_start: window.__audioPlayLog[0] ? window.__audioPlayLog[0].started_ms - window.__enterReleaseMs : null,
          release_to_audio_end: window.__audioPlayLog[0]?.ended_ms ? window.__audioPlayLog[0].ended_ms - window.__enterReleaseMs : null
        })""")
        final_observed = next((item for item in reversed(result.get("job_updates", [])) if item.get("status") == "succeeded"), None)
        if final_observed:
            result["timing_ms"]["release_to_final_result"] = round(final_observed["observed_ms"] - (released_wall - run_started) * 1000, 1)
        result["checks"]["released_submitted"] = page.locator("#operation-status").inner_text() != "录制中..."
        result["checks"]["subtitle_updated"] = subtitle not in {"请长按回车键开始拍摄", "未识别到内容", ""}
        result["checks"]["emotion_updated"] = emotion not in {"等待检测", ""}
        result["checks"]["audio_returned"] = "fa-volume-up" in result["audio_icon"]
        result["checks"]["audio_play_started"] = bool(result["audio_play_log"])
        result["checks"]["audio_play_resolved"] = any(item.get("play_resolved") and item.get("src") for item in result["audio_play_log"])
        result["checks"]["audio_play_ended"] = any(item.get("ended") and item.get("src") for item in result["audio_play_log"])
        page.screenshot(path=str(args.output.with_suffix(".png")), full_page=True)
        context.close()
        browser.close()

    result["passed"] = all(result["checks"].values()) and not result["network_failures"]
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
