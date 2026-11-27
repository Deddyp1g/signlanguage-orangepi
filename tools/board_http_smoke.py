"""Exercise the isolated HTTP path after startup warmup."""

from io import BytesIO
import time

import httpx
from PIL import Image


def frame():
    stream = BytesIO()
    Image.new("RGB", (256, 256), "white").save(stream, "JPEG", quality=85)
    return stream.getvalue()


def main():
    headers = {"Authorization": "Bearer stage-token"}
    frames = [frame() for _ in range(52)]
    with httpx.Client(base_url="http://127.0.0.1:5503", headers=headers, timeout=10) as client:
        upload_start = time.perf_counter()
        files = [("frames", (f"{index:05d}.jpg", raw, "image/jpeg")) for index, raw in enumerate(frames)]
        uploaded = client.post("/save_frames_batch", files=files)
        uploaded.raise_for_status()
        upload_seconds = time.perf_counter() - upload_start
        session_id = uploaded.json()["session_id"]
        accepted = client.post("/api/v1/jobs", data={"session_id": session_id})
        accepted.raise_for_status()
        job_id = accepted.json()["job_id"]
        start = time.perf_counter()
        first_result = None
        first_result_seconds = None
        while time.perf_counter() - start < 30:
            job = client.get(f"/api/v1/jobs/{job_id}").json()
            if job.get("result") and first_result is None:
                first_result, first_result_seconds = job["result"], time.perf_counter() - start
            if job["status"] in {"succeeded", "failed"}:
                print("upload_seconds", round(upload_seconds, 4))
                print("first_result_seconds", round(first_result_seconds or -1, 4))
                print("complete_seconds", round(time.perf_counter() - start, 4))
                print("status", job["status"], "stage", job["stage"])
                print("recognized_text", (first_result or {}).get("recognized_text"))
                print("token_count", len((first_result or {}).get("tokens", [])))
                print("confidence_method", (first_result or {}).get("confidence_method"))
                if job.get("status") == "failed":
                    error = job.get("error") or {}
                    raise RuntimeError(
                        f"HTTP job failed: {error.get('code', 'unknown')}: "
                        f"{error.get('message', 'unknown error')}"
                    )
                return
            time.sleep(.1)
        raise TimeoutError("HTTP job did not complete")


if __name__ == "__main__":
    main()
