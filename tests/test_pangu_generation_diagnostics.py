"""Generation diagnostics tests; no NPU or model weights are loaded."""

import asyncio
import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from starlette.requests import Request

import pangu_npu_server as service


class FakeTensor:
    def __init__(self, values):
        self.values = list(values)
        self.shape = (1, len(self.values))

    def npu(self):
        return self

    def __getitem__(self, key):
        if key == 0:
            return FakeRow(self.values)
        rows, columns = key
        if rows != slice(None):
            raise AssertionError("test tensor only supports a single batch")
        return FakeTensor(self.values[columns])

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return [self.values]


class FakeRow:
    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self.values)


def make_runtime():
    root = Path(tempfile.gettempdir()) / "pangu-generation-test"
    return service.PanguRuntime(
        service.PanguRuntimeConfig(
            model_path=root / "model",
            atb_home=root / "atb",
            nnal_home=root / "nnal",
        )
    )


def make_request(payload):
    body = json.dumps(payload).encode("utf-8")
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.request", "body": b"", "more_body": False}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1234),
        "server": ("test", 80),
    }
    return Request(scope, receive)


class PanguGenerationDiagnosticsTest(unittest.TestCase):
    def test_generate_records_new_tokens_and_sets_npu_device_each_time(self):
        runtime = make_runtime()
        runtime.config = runtime.config.__class__(
            model_path=runtime.config.model_path,
            atb_home=runtime.config.atb_home,
            nnal_home=runtime.config.nnal_home,
            device_id=3,
        )
        class Tokenizer:
            def __call__(self, *args, **kwargs):
                return {
                    "input_ids": FakeTensor([101, 102, 103]),
                    "attention_mask": FakeTensor([1, 1, 1]),
                }

            def batch_decode(self, sequences, **kwargs):
                return ['{"a":"hold","h":null,"u":[],"t":""}']

        runtime.tokenizer = Tokenizer()
        runtime.runner = SimpleNamespace(
            generate=lambda **kwargs: FakeTensor([101, 102, 103, 901, 902])
        )
        selected_devices = []
        synchronized_devices = []
        clock = {"now": 0.0}

        def synchronize(device):
            synchronized_devices.append(device)
            clock["now"] += 0.05

        fake_torch = SimpleNamespace(
            Tensor=FakeTensor,
            npu=SimpleNamespace(
                set_device=selected_devices.append,
                synchronize=synchronize,
            ),
            no_grad=nullcontext,
        )

        with patch.dict(sys.modules, {"torch": fake_torch}), patch.object(
            service, "render_pangu_prompt", return_value="rendered"
        ), patch.object(service.time, "perf_counter", side_effect=lambda: clock["now"]):
            first = runtime._generate_sync("prompt", 8, 12.5)
            second = runtime._generate_sync("prompt", 8, 0.0)

        self.assertEqual(first.raw, '{"a":"hold","h":null,"u":[],"t":""}')
        self.assertEqual(first.new_token_ids, [901, 902])
        self.assertEqual(first.input_length, 3)
        self.assertEqual(first.generated_length, 2)
        self.assertEqual(first.load_ms, 12.5)
        self.assertGreaterEqual(first.encode_ms, 0)
        self.assertEqual(first.generate_ms, 50.0)
        self.assertEqual(second.new_token_ids, [901, 902])
        self.assertEqual(selected_devices, [3, 3])
        self.assertEqual(synchronized_devices, [3, 3])

    def test_generate_calls_share_one_serial_executor(self):
        runtime = make_runtime()
        active = 0
        max_active = 0
        guard = threading.Lock()
        rendezvous = threading.Barrier(2)

        async def no_load():
            return 0.0

        def fake_generate(*args):
            nonlocal active, max_active
            with guard:
                active += 1
                max_active = max(max_active, active)
            try:
                try:
                    rendezvous.wait(timeout=0.2)
                except threading.BrokenBarrierError:
                    pass
                time.sleep(0.02)
                return "stub"
            finally:
                with guard:
                    active -= 1

        runtime.load = no_load
        runtime._generate_sync = fake_generate

        async def run_requests():
            return await asyncio.gather(
                runtime.generate("one", max_new_tokens=8),
                runtime.generate("two", max_new_tokens=8),
            )

        asyncio.run(run_requests())
        self.assertEqual(max_active, 1)

    def test_invalid_json_is_rejected_and_counted_only_as_generation_success(self):
        runtime = make_runtime()
        with tempfile.TemporaryDirectory() as temp_dir:
            report_path = Path(temp_dir) / "reports" / "pangu_generation_last.json"
            runtime.report_path = report_path
            result = SimpleNamespace(
                raw='{"a":"hold"} trailing text',
                new_token_ids=[901, 902],
                input_length=37,
                generated_length=2,
                load_ms=0.0,
                encode_ms=4.5,
                generate_ms=11.25,
            )

            async def no_load():
                return 0.0

            runtime.load = no_load
            runtime._generate_sync = lambda *args: result
            app = service.create_app(runtime)
            endpoint = next(
                route.endpoint
                for route in app.routes
                if getattr(route, "path", None) == "/v1/chat/completions"
            )

            with patch.object(runtime, "status", return_value={"ready": True, "device_id": 0}):
                response = asyncio.run(endpoint(make_request({
                    "messages": [{"role": "user", "content": "sensitive prompt"}],
                    "max_tokens": 8,
                })))

            self.assertEqual(response.status_code, 503)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["raw"], result.raw)
            self.assertEqual(report["new_token_ids"], [901, 902])
            self.assertEqual(report["input_length"], 37)
            self.assertEqual(report["generated_length"], 2)
            self.assertEqual(report["load_ms"], 0.0)
            self.assertEqual(report["encode_ms"], 4.5)
            self.assertEqual(report["generate_ms"], 11.25)
            self.assertTrue(report["generation_success"])
            self.assertTrue(report["raw_captured"])
            self.assertFalse(report["protocol_success"])
            self.assertNotIn("sensitive prompt", report_path.read_text(encoding="utf-8"))

            health = service.PanguRuntime.status(runtime)
            self.assertEqual(health["successful_generations"], 1)
            self.assertEqual(health["successful_protocol_responses"], 0)
            self.assertTrue(health["last_generation"]["generation_success"])
            self.assertTrue(health["last_generation"]["raw_captured"])
            self.assertFalse(health["last_generation"]["protocol_success"])
            self.assertFalse(health["last_generation"]["json_valid"])

    def test_valid_protocol_response_increments_both_counters(self):
        runtime = make_runtime()
        report_dir = tempfile.TemporaryDirectory()
        self.addCleanup(report_dir.cleanup)
        runtime.report_path = Path(report_dir.name) / "pangu_generation_last.json"
        result = SimpleNamespace(
            raw='{"a":"hold","h":null,"u":[],"t":""}',
            new_token_ids=[901],
            input_length=37,
            generated_length=1,
            load_ms=0.0,
            encode_ms=4.5,
            generate_ms=11.25,
        )

        async def no_load():
            return 0.0

        runtime.load = no_load
        runtime._generate_sync = lambda *args: result
        app = service.create_app(runtime)
        endpoint = next(
            route.endpoint
            for route in app.routes
            if getattr(route, "path", None) == "/v1/chat/completions"
        )
        with patch.object(runtime, "status", return_value={"ready": True, "device_id": 0}):
            response = asyncio.run(endpoint(make_request({
                "messages": [{"role": "user", "content": "prompt"}],
                "max_tokens": 8,
            })))

        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        health = service.PanguRuntime.status(runtime)
        self.assertEqual(health["successful_generations"], 1)
        self.assertEqual(health["successful_protocol_responses"], 1)
        self.assertTrue(health["last_generation"]["protocol_success"])

    def test_non_tensor_generate_output_is_rejected_as_nonstandard(self):
        fake_torch = SimpleNamespace(Tensor=type("Tensor", (), {}))
        output = SimpleNamespace(sequences=fake_torch.Tensor())
        with self.assertRaises(TypeError):
            service._continuation_from_generate_output(output, fake_torch, 5)


if __name__ == "__main__":
    unittest.main()
