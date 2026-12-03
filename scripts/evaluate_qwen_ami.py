#!/usr/bin/env python3
"""Evaluate a local Ollama Qwen model on the EXACT AMI 3-class test.csv.

Results: results/ami_qwen_metrics.json, results/ami_qwen_predictions.csv.
Task: 3-class summary-linked AMI utterance classification (NOT extraction).

Example:
  python scripts/evaluate_qwen_ami.py \
      --input data/benchmarks/ami_classification/test.csv \
      --model qwen2.5:7b
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

LABELS = ["action", "decision", "other"]
PROMPT_VERSION = "ami_3class_zeroshot_v1"
SYSTEM_PROMPT = """You are a strict meeting-dialogue classifier.
Classify ONE meeting utterance into exactly one of the labels:
- action: utterance expresses a concrete future task, assignment, or commitment
- decision: utterance expresses a choice or agreement already reached
- other: any other utterance, including general discussion, questions, suggestions without commitment, status updates

Return only valid JSON: {"label":"action"} or {"label":"decision"} or {"label":"other"}.
Do not return explanations or additional fields.
"""


def read_test(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"meeting_id", "text", "label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: missing CSV columns {sorted(required-set(reader.fieldnames or []))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: empty test dataset")
    for i, row in enumerate(rows, start=2):
        row["label"] = row["label"].strip().lower()
        if row["label"] not in LABELS or not row["text"].strip() or not row["meeting_id"].strip():
            raise ValueError(f"{path}:{i}: invalid or empty text/meeting_id/label")
    return rows


def ollama_classify(text: str, model: str, endpoint: str, timeout: int, retries: int) -> str:
    body = json.dumps({
        "model": model,
        "system": SYSTEM_PROMPT,
        "prompt": f"Meeting utterance:\n{json.dumps(text, ensure_ascii=False)}\n\nReturn label JSON:",
        "stream": False,
        "format": "json",
        "options": {"temperature": 0, "seed": 42, "num_predict": 48},
    }).encode("utf-8")
    url = endpoint.rstrip("/") + "/api/generate"
    last_error = None
    for attempt in range(retries + 1):
        try:
            req = Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(req, timeout=timeout) as response:
                output = json.loads(response.read().decode("utf-8"))
            content = output.get("response", "")
            parsed = json.loads(content)
            predicted = str(parsed.get("label", "")).strip().lower()
            if predicted not in LABELS:
                raise ValueError(f"Invalid label returned: {content[:220]!r}")
            return predicted
        except (URLError, HTTPError, ValueError, json.JSONDecodeError, TimeoutError) as exc:
            last_error = exc
            if attempt < retries:
                time.sleep(1)
    raise RuntimeError(
        f"Qwen classification failed after {retries+1} attempt(s). "
        f"Check that Ollama is running and model {model!r} is installed. Last error: {last_error}"
    )


def evaluate(records: list[dict]) -> dict:
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    truth = [r["true_label"] for r in records]
    pred = [r["predicted_label"] for r in records]
    report = classification_report(truth, pred, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "n_test_examples": len(records),
        "label_order": LABELS,
        "test_label_counts": dict(Counter(truth)),
        "predicted_label_counts": dict(Counter(pred)),
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(truth, pred, labels=LABELS).tolist(),
    }


def save_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ["row_index", "meeting_id", "turn_id", "speaker", "text", "true_label", "predicted_label", "correct"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: r.get(k, "") for k in keys} for r in rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("data/benchmarks/ami_classification/test.csv"))
    p.add_argument("--model", default="qwen2.5:7b")
    p.add_argument("--endpoint", default="http://127.0.0.1:11434")
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    p.add_argument("--timeout", type=int, default=240, help="Per-utterance Ollama HTTP timeout in seconds")
    p.add_argument("--retries", type=int, default=2)
    args = p.parse_args()

    rows = read_test(args.input)
    data_sha = hashlib.sha256(args.input.read_bytes()).hexdigest()
    if len(rows) != 212:
        print(f"WARNING: expected 212 rows to match original LR/DistilBERT test; found {len(rows)}.", file=sys.stderr)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out_dir / "ami_qwen_checkpoint.jsonl"
    identity = {"model": args.model, "dataset_sha256": data_sha, "prompt_version": PROMPT_VERSION}

    processed: dict[int, dict] = {}
    if checkpoint.exists():
        with checkpoint.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                if any(item.get(k) != v for k, v in identity.items()):
                    raise ValueError(
                        f"Existing checkpoint {checkpoint} uses another model/test/prompt. "
                        "Move or delete it before a new experiment."
                    )
                idx = int(item["row_index"])
                if idx < 0 or idx >= len(rows) or item["text"] != rows[idx]["text"]:
                    raise ValueError(f"Checkpoint does not match test data at row {idx}")
                processed[idx] = item

    with checkpoint.open("a", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            if i in processed:
                continue
            label = ollama_classify(row["text"], args.model, args.endpoint, args.timeout, args.retries)
            rec = {
                **identity,
                "row_index": i,
                "meeting_id": row["meeting_id"],
                "turn_id": row.get("turn_id", ""),
                "speaker": row.get("speaker", ""),
                "text": row["text"],
                "true_label": row["label"],
                "predicted_label": label,
                "correct": label == row["label"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            processed[i] = rec
            if (i+1) % 10 == 0 or i+1 == len(rows):
                print(f"Processed {len(processed)}/{len(rows)} utterances", flush=True)

    if len(processed) != len(rows):
        raise RuntimeError(f"Incomplete predictions: {len(processed)}/{len(rows)}")
    ordered = [processed[i] for i in range(len(rows))]
    save_csv(args.out_dir / "ami_qwen_predictions.csv", ordered)
    metrics = {
        "experiment": "AMI-derived 3-class summary-linked classification",
        "task_note": "Labels originate from AMI summary links; not direct gold utterance-intent annotations. Qwen was zero-shot prompted, not trained on AMI.",
        "model": args.model,
        "prompt_version": PROMPT_VERSION,
        "test_file": str(args.input),
        "test_csv_sha256": data_sha,
        **evaluate(ordered),
    }
    dest = args.out_dir / "ami_qwen_metrics.json"
    dest.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nQwen AMI Classification Results")
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        print(f"{key:>18}: {metrics[key]:.4f} ({100*metrics[key]:.2f}%)")
    print(f"\nMetrics: {dest}")
    print(f"Predictions: {args.out_dir / 'ami_qwen_predictions.csv'}")
    print(f"Confusion matrix (rows=truth, cols=pred): {metrics['confusion_matrix']}")


if __name__ == "__main__":
    main()
