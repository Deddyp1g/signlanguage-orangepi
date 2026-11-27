"""Read-only source/combination and checkpoint audit; writes only new report evidence."""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("_precision_audit", Path(__file__).with_name("precision_audit_20261014.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def distance(left, right):
    previous = list(range(len(right) + 1))
    for i, word in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (word != other)))
        previous = current
    return previous[-1]


def main():
    result = {"utc": datetime.now(timezone.utc).isoformat(), "scope": "existing sources only; no model forward or network"}
    inputs, source_groups = {}, {}
    split_results = {}
    for split in ("train", "dev"):
        rows = audit.read_jsonl(audit.DATA / f"{split}.jsonl")
        labels = defaultdict(set)
        source_groups[split] = set()
        for row in rows:
            labels[audit.canonical(row["input"])].add(row["target"])
            # Group fields have their recorded semantics; do not equate numeric review row indexes across sources.
            for field in ("semantic_anchor_hash", "raw_v4_pair_sha256", "source_review_id"):
                if row.get(field):
                    source_groups[split].add((field, row[field]))
        inputs[split] = set(labels)
        split_results[split] = {
            "rows": len(rows), "unique_complete_inputs": len(labels),
            "duplicate_complete_input_rows": len(rows) - len(labels),
            "conflicting_complete_inputs": sum(len(values) > 1 for values in labels.values()),
            "origin_counts": dict(Counter(row.get("origin") for row in rows)),
            "teacher_api_called_true": sum(row.get("teacher_api_called") is True for row in rows),
            "human_reviewed_true": sum(row.get("human_reviewed") is True for row in rows),
            "real_tfnet_prediction_true": sum(row.get("real_tfnet_prediction") is True for row in rows),
            "id_duplicates": len(rows) - len({row["id"] for row in rows}),
        }
        if split_results[split]["conflicting_complete_inputs"] or split_results[split]["id_duplicates"]:
            raise ValueError("Conflicting/duplicate training identities found")
    result["synthetic_data"] = split_results
    result["train_dev_complete_input_overlap"] = len(inputs["train"] & inputs["dev"])
    result["train_dev_recorded_source_group_overlap"] = len(source_groups["train"] & source_groups["dev"])
    if result["train_dev_complete_input_overlap"] or result["train_dev_recorded_source_group_overlap"]:
        raise ValueError("Training/development source leakage")

    source = audit.PREVIOUS / "evaluation/sources/tfnet_test.csv"
    annotations = list(csv.DictReader(source.read_text(encoding="utf-8-sig").splitlines()))
    by_id = {row["Number"]: row for row in annotations}
    real = audit.read_jsonl(audit.MANIFEST)
    official_reference_mismatches = []
    edits = total_reference = 0
    exact = 0
    per_row = []
    for row in real:
        annotation = by_id[row["id"].split("/")[-1]]
        if row["reference_zh"] != annotation["Chinese Sentences"]:
            official_reference_mismatches.append(row["id"])
        reference = row["annotation_gloss_for_scoring_only"]
        err = distance(reference, row["gloss"])
        edits += err
        total_reference += len(reference)
        exact += reference == row["gloss"]
        per_row.append({"id": row["id"], "reference_gloss": reference, "actual_tfnet_gloss": row["gloss"],
                        "edit_distance": err, "reference_tokens": len(reference),
                        "note": "Exact raw labels; punctuation retained; no semantic/numbered-label remapping"})
    result["official_annotation_binding"] = {
        "path": str(source), "sha256": audit.digest(source), "official_rows": len(annotations),
        "real100_reference_mismatches": official_reference_mismatches,
        "source_receipt": json.loads(source.with_name("tfnet_test.csv.receipt.json").read_text(encoding="utf-8")),
    }
    if official_reference_mismatches:
        raise ValueError("Real100 official reference mismatch")
    result["raw_label_tfnet_diagnostic"] = {
        "n": 100, "gloss_exact": exact, "edit_distance_sum": edits,
        "reference_tokens": total_reference, "corpus_wer_raw_labels": edits / total_reference,
        "scope": "Unnormalized raw-label diagnostic; not paper-comparable official WER or LoRA translation score",
    }
    ctm = audit.PREVIOUS / "evaluation/sources/tfnet_tmp_predictions.ctm"
    sequences = defaultdict(list)
    for line in ctm.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) >= 5:
            sequences[fields[0]].append(fields[4])
    helper = audit.load_module("_local_vocab_helper", audit.PREVIOUS / "evaluation/eval_common.py")
    vocab, count = helper.read_vocab()
    ctm_words = {word for words in sequences.values() for word in words}
    result["author_published_ctm"] = {
        "sha256": audit.digest(ctm), "sequence_count": len(sequences), "unique_words": len(ctm_words),
        "words_in_local_tfnet_vocab": sorted(ctm_words & set(vocab)), "local_nonblank_vocab": count,
        "sample_sequence": next(iter(sequences.items())),
        "decision": "Cannot substitute German output artifacts for Chinese TFNET100; strict official-output criterion remains unmet",
        "receipt": json.loads(ctm.with_name("tfnet_tmp_predictions.ctm.receipt.json").read_text(encoding="utf-8")),
    }
    run_dir = audit.SINGLE / "runs/singlehs0-v1-20261012"
    selected = json.loads((run_dir / "selected_candidate.json").read_text(encoding="utf-8"))
    history = json.loads((run_dir / "dev_ce_history.json").read_text(encoding="utf-8"))["checkpoints"]
    expected = min(history, key=lambda row: (row["dev_mean_assistant_ce"], row["step"]))
    complete = json.loads((run_dir / "run_complete.json").read_text(encoding="utf-8"))
    if expected["step"] != selected["selected_step"] or complete["global_step"] != 400:
        raise ValueError("Checkpoint selection or terminal training receipt mismatch")
    result["selection_audit"] = {
        "complete_receipt_sha256": audit.digest(run_dir / "run_complete.json"),
        "terminal_status": complete["status"], "completed_global_step": complete["global_step"],
        "candidate_step": selected["selected_step"], "dev_minimum": expected,
        "all_checkpoint_steps": [row["step"] for row in history],
        "selected_adapter_sha256": audit.digest(audit.ADAPTER / "adapter_model.safetensors"),
        "bound_adapter_sha256": selected["adapter_sha256"],
        "status_note": "Old binding.json says running; terminal run_complete is authoritative and no old PID is live",
    }
    if result["selection_audit"]["selected_adapter_sha256"] != selected["adapter_sha256"]:
        raise ValueError("Adapter differs from selected candidate")
    audit.write_json(audit.REPORT / "source_checkpoint_audit.json", result)
    audit.write_json(audit.REPORT / "tfnet_raw_label_diagnostics100.json", per_row)
    print(audit.canonical({"status": "passed", "synthetic": split_results,
                           "source_overlap": result["train_dev_recorded_source_group_overlap"],
                           "tfnet_diagnostic": result["raw_label_tfnet_diagnostic"],
                           "official_ctm_sequences": len(sequences), "official_ctm_local_vocab_overlap": len(ctm_words & set(vocab))}))


if __name__ == "__main__":
    main()
