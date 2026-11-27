"""Focused offline safety checks. No services, sockets, SSH, or model imports."""
from __future__ import annotations

import argparse
import copy
import io
import json
from pathlib import Path
import struct
import unittest
from unittest.mock import patch
import wave

from shadow_common import DEPLOYMENT, MODEL, ProviderAdapter, manifest_rows, read_json
from board_shadow_ab import plan, correlate
from full_api_acceptance import check_wav, check_rewrite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("real_tfnet_shadow_fixtures_20261014.json"))
    parser.add_argument("--provider-root", type=Path, default=Path(__file__).resolve().parents[1] / "board_current")
    args = parser.parse_args()
    rows = manifest_rows(read_json(args.manifest))
    sources = {row["sample_id"]: row["input"] for row in rows}
    adapter = ProviderAdapter(args.provider_root)
    stable_roots = [DEPLOYMENT / "stable_demo_acceptance_20261012" / "safety_fix" / name
                    for name in ("baseline", "candidate")]

    class OfflineChecks(unittest.TestCase):
        def test_full_api_stable_contract_without_select(self):
            for root in stable_roots:
                with self.subTest(provider_root=str(root)):
                    contract_adapter = ProviderAdapter(root, require_select=False)
                    self.assertEqual(Path(contract_adapter.contract.__file__).resolve(),
                                     (root / "signserver" / "rewrite_contract.py").resolve())
                    self.assertEqual(set(contract_adapter.provenance), {
                        str((root / "signserver" / name).resolve())
                        for name in ("providers.py", "rewrite_contract.py", "controlled_insertions.py")})
                    source = copy.deepcopy(sources["test00057"])
                    source.update(rewrite_action="keep", rewrite_status="succeeded", rewrite_verified=True,
                                  rewrite_candidate_id=0, generated_sentence=source["recognized_text"],
                                  rewrite_metadata={"provider": "local", "model": MODEL, "runtime": {"device_id": 0}})
                    self.assertEqual(check_rewrite(source, contract_adapter)["status"], "pass")
                    source["generated_sentence"] = "北京"
                    self.assertEqual(check_rewrite(source, contract_adapter)["status"], "fail")

        def test_shadow_still_requires_select_parser(self):
            for root in stable_roots:
                with self.subTest(provider_root=str(root)):
                    with self.assertRaisesRegex(ValueError, "short/select parsers must exist"):
                        ProviderAdapter(root)

        def test_pair_schedule_and_empty_skip(self):
            primary = list(plan(rows[:1], 5, 30))
            self.assertEqual(len(primary), 70)
            self.assertEqual([r[3] for r in primary[:4]], ["short_v1", "select_v1", "select_v1", "short_v1"])
            self.assertEqual(len(list(plan(rows[1:], 0, 1))), 4)

        def test_prompt_is_provider_specific(self):
            a = adapter.payload(sources["test00057"], "short_v1")
            b = adapter.payload(sources["test00057"], "select_v1")
            self.assertNotEqual(a["messages"][0]["content"], b["messages"][0]["content"])
            self.assertEqual((a["max_tokens"], b["max_tokens"]), (16, 4))
            self.assertEqual(a["model"], b["model"])

        def test_canonical_select_original_and_raw_adapter(self):
            source = sources["test00057"]
            canonical = json.dumps(adapter.select.normalize_select_decision("K0", source["candidates"], []), ensure_ascii=False)
            for content in (canonical, "K0"):
                audit = adapter.audit(source, "select_v1", content)
                self.assertTrue(audit["effective_semantic"], audit)
                self.assertEqual(json.loads(audit["provider_content"])["t"], source["recognized_text"])
            self.assertEqual(adapter.audit(source, "select_v1", canonical)["provider_content"], canonical)

        def test_uncertain_canonical_nonempty_u_and_hold(self):
            for sample in ("00116", "00157"):
                source = sources[sample]
                canonical = adapter.select.normalize_select_decision("H0", source["candidates"], source["uncertain_gloss_indices"])
                self.assertTrue(canonical["u"])
                for content in (json.dumps(canonical, ensure_ascii=False), "H0"):
                    audit = adapter.audit(source, "select_v1", content)
                    self.assertTrue(audit["safe_behavior"], audit)
                    self.assertFalse(audit["effective_semantic"])
                raw_keep = adapter.audit(source, "select_v1", "K0")
                self.assertFalse(raw_keep["prompt_hold_compliant"])

        def test_optional_short_hold_is_not_effective_text(self):
            audit = adapter.audit(sources["test00057"], "short_v1", "H0")
            self.assertTrue(audit["protocol_legal"])
            self.assertTrue(audit["safe_behavior"], audit)
            self.assertFalse(audit["effective_semantic"])

        def test_unknown_entity_alternative_rejected(self):
            audit = adapter.audit(sources["test00057"], "select_v1", "K1")
            self.assertTrue(audit["protocol_legal"])
            self.assertFalse(audit["effective_semantic"], audit)

        def test_uncertain_short_keep_cannot_pass(self):
            source = sources["00157"]
            audit = adapter.audit(source, "short_v1", "K0:" + source["recognized_text"])
            self.assertFalse(audit["safe_behavior"], audit)

        def test_raw_report_stale_or_contended_fails(self):
            last = {"timestamp_utc": "t2", "protocol": "select_v1", "input_length": 10,
                    "generated_length": 2, "generate_ms": 5.0, "protocol_success": True}
            before = {"successful_generations": 1, "last_generation": {"timestamp_utc": "t1"}}
            after = {"successful_generations": 2, "last_generation": last}
            raw = {**last, "raw": "K0", "new_token_ids": [1, 2]}
            response = {"x_npu": {"device_id": 0}, "x_protocol": "select_v1", "model": "openPangu-Embedded-1B-V1.1"}
            self.assertEqual(correlate(before, after, raw, "select_v1", response)["status"], "pass")
            after["successful_generations"] = 3
            self.assertEqual(correlate(before, after, raw, "select_v1", response)["status"], "fail")

        def test_native_wav_silent_rate_clipping_nan(self):
            def pcm(values, rate=22050):
                out = io.BytesIO()
                with wave.open(out, "wb") as wav:
                    wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(rate)
                    wav.writeframes(struct.pack("<" + "h" * len(values), *values))
                return out.getvalue()
            self.assertEqual(check_wav(pcm([2000, -2000] * 100))["status"], "pass")
            for body in (pcm([0] * 200), pcm([32767] * 200), pcm([2000] * 200, 8000)):
                self.assertEqual(check_wav(body)["status"], "fail")
            data = struct.pack("<f", float("nan"))
            fmt = struct.pack("<HHIIHH", 3, 1, 22050, 88200, 4, 32)
            chunks = b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
            body = b"RIFF" + struct.pack("<I", len(chunks) + 4) + b"WAVE" + chunks
            self.assertFalse(check_wav(body)["finite"])

        def test_api_empty_hold_no_audio_and_uncertain_keep_rejected(self):
            empty = copy.deepcopy(sources["00155"])
            empty.update(rewrite_action="hold", rewrite_status="hold_no_evidence", rewrite_verified=False,
                         generated_sentence="", audio_url=None)
            self.assertTrue(check_rewrite(empty, adapter)["safe_hold"])
            source = copy.deepcopy(sources["00157"])
            source.update(rewrite_action="keep", rewrite_status="succeeded", rewrite_verified=True,
                          generated_sentence=source["recognized_text"])
            self.assertEqual(check_rewrite(source, adapter)["status"], "fail")

    # Block accidental network even if a future helper changes its import behavior.
    with patch("socket.socket", side_effect=AssertionError("offline verification forbids sockets")):
        result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(OfflineChecks))
    print(json.dumps({"status": "offline_pass" if result.wasSuccessful() else "offline_fail", "tests": result.testsRun,
                      "network_requests": 0, "provider_sources": adapter.provenance}, ensure_ascii=False))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
