"""Reproduce deterministic, synthetic checks without hardware or model weights."""

import hashlib
import json
import math

from signcore import ctc_prefix_beam_search
from training.pangu_lora.v2_synthetic import audit_records, generate_records


def main():
    probabilities = [[0.05, 0.90, 0.05], [0.90, 0.05, 0.05], [0.05, 0.90, 0.05]]
    logits = [[math.log(value) for value in row] for row in probabilities]
    candidates = ctc_prefix_beam_search(logits, token_prune_top_k=3)
    if candidates[0]["token_ids"] != [1, 1] or candidates != ctc_prefix_beam_search(logits):
        raise SystemExit("CTC repeated-token or pruning check failed")

    seed = "public-reproduction-v1"
    options = {"seed": seed, "v1_test_path": None, "v1_source_path": None,
               "coverage_target_count": None, "test_only": True}
    records = generate_records(48, **options)
    if records != generate_records(48, **options):
        raise SystemExit("Synthetic generation was not deterministic")
    audit = audit_records(records, expected_seed=seed, coverage_target_count=None)
    if not audit["ok"] or audit["count"] != 48:
        raise SystemExit(json.dumps(audit, ensure_ascii=False))
    payload = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    print(json.dumps({"ctc_top_token_ids": candidates[0]["token_ids"],
                      "synthetic_rows": audit["count"],
                      "synthetic_sha256": hashlib.sha256(payload.encode()).hexdigest()},
                     sort_keys=True))


if __name__ == "__main__":
    main()
