#!/usr/bin/env python3
"""Evaluate Qwen2.5 on AMI summary-linked dialogue classification with train-only few-shot examples.

This is a separate experiment. It does not overwrite the original zero-shot scores.

Examples:
  python scripts/evaluate_qwen_ami_fewshot.py --split validation
  python scripts/evaluate_qwen_ami_fewshot.py --split test
  python scripts/evaluate_qwen_ami_fewshot.py --split validation --shots-per-class 2

IMPORTANT: Select your prompt/settings on the validation set, then evaluate the test set once.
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

LABELS = ("action", "decision", "other")
PROMPT_VERSION = "ami_summary_linked_train_fewshot_v2"
SYSTEM_PROMPT = """You are classifying individual utterances according to AMI MEETING SUMMARY-LINKED labels.
This is an annotation task, not just detection of explicit phrases like 'I will' or 'we decided'.
Choose exactly one label using the examples below:
- action: dialogue content linked to a salient action item/follow-up in human meeting notes, including tasks, assignments, or work that needs doing.
- decision: dialogue content linked to a salient decision in human meeting notes, including agreed design choices, specifications, requirements, selected plans, and conclusions. A decision-labeled utterance may describe the chosen outcome without saying 'we decided'.
- other: general discussion, information, or material not linked to an action or decision in the notes.
Consider the examples as guidance on this dataset's annotation conventions. Do not default to OTHER simply because an utterance lacks a first-person promise or explicit vote.
Return exactly JSON {"label":"action"}, {"label":"decision"}, or {"label":"other"}.
No rationale, markdown, or other fields."""


def read_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"meeting_id", "text", "label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: columns missing {sorted(required-set(reader.fieldnames or []))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: no examples")
    for idx, row in enumerate(rows, 2):
        row["label"] = row["label"].strip().lower()
        if row["label"] not in LABELS or not row["text"].strip() or not row["meeting_id"].strip():
            raise ValueError(f"{path}:{idx}: bad row")
    return rows


def pick_examples(train: list[dict], inputs: list[dict], shots: int) -> list[list[dict]]:
    """Use train-set TF-IDF nearest examples, equal number from each class.

    No query-side labels used. Nearest examples are collected separately per class
    to avoid reproducing the original zero-shot bias towards OTHER.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    if shots < 1 or shots > 8:
        raise ValueError("--shots-per-class must be between 1 and 8")
    counts = Counter(r["label"] for r in train)
    if min(counts.get(l, 0) for l in LABELS) < shots:
        raise ValueError(f"Not enough training items to select {shots} per label: {counts}")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    train_x = vectorizer.fit_transform([r["text"] for r in train])
    query_x = vectorizer.transform([r["text"] for r in inputs])
    similarities = cosine_similarity(query_x, train_x)
    indices_by_label = {lab: [i for i, r in enumerate(train) if r["label"] == lab] for lab in LABELS}
    output = []
    for sims in similarities:
        selected = []
        for lab in LABELS:
            candidates = indices_by_label[lab]
            nearest = sorted(candidates, key=lambda j: (-float(sims[j]), j))[:shots]
            selected += [train[j] for j in nearest]
        # Mix the labels in a stable way; prevents examples of one class being a final recency cue.
        mixed = [selected[k*shots + j] for j in range(shots) for k in range(len(LABELS))]
        output.append(mixed)
    return output


def build_prompt(utterance: str, examples: list[dict]) -> str:
    chunks = ["Training examples (these are labeled examples from other meetings):"]
    for n, ex in enumerate(examples, 1):
        snippet = " ".join(ex["text"].split())
        chunks.append(f'{n}. Utterance: {json.dumps(snippet[:600], ensure_ascii=False)}\n   Label: {ex["label"]}')
    chunks.append(f'\nNow classify this NEW meeting utterance:\n{json.dumps(utterance, ensure_ascii=False)}\nJSON:')
    return "\n".join(chunks)


def ollama_label(utterance: str, examples: list[dict], model: str, endpoint: str,
                 timeout: int, retries: int) -> str:
    body = json.dumps({
        "model": model, "system": SYSTEM_PROMPT,
        "prompt": build_prompt(utterance, examples), "stream": False,
        "format": "json", "options": {"temperature": 0, "seed": 42, "num_predict": 64},
    }, ensure_ascii=False).encode("utf-8")
    url = endpoint.rstrip("/") + "/api/generate"
    err = None
    for attempt in range(retries + 1):
        try:
            req = Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            with urlopen(req, timeout=timeout) as response:
                reply = json.loads(response.read().decode("utf-8"))
            parsed = json.loads(reply["response"])
            label = str(parsed.get("label", "")).strip().lower()
            if label not in LABELS:
                raise ValueError(f"Model returned invalid label: {reply['response'][:160]!r}")
            return label
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
            err = exc
            if attempt < retries:
                time.sleep(1)
    raise RuntimeError(f"Qwen failed after {retries+1} tries: {err}")


def metrics_for(records: list[dict]) -> dict:
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    truth = [r["true_label"] for r in records]
    pred = [r["predicted_label"] for r in records]
    rep = classification_report(truth, pred, labels=list(LABELS), output_dict=True, zero_division=0)
    return {
        "n_examples": len(records),
        "labels": list(LABELS),
        "true_label_counts": dict(Counter(truth)),
        "predicted_label_counts": dict(Counter(pred)),
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_precision": float(rep["macro avg"]["precision"]),
        "macro_recall": float(rep["macro avg"]["recall"]),
        "macro_f1": float(rep["macro avg"]["f1-score"]),
        "weighted_f1": float(rep["weighted avg"]["f1-score"]),
        "classification_report": rep,
        "confusion_matrix": confusion_matrix(truth, pred, labels=list(LABELS)).tolist(),
    }


def write_predictions(path: Path, records: list[dict]) -> None:
    columns = ["row_index", "meeting_id", "turn_id", "speaker", "text", "true_label", "predicted_label", "correct"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows({k: record.get(k, "") for k in columns} for record in records)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--data-dir", type=Path, default=Path("data/benchmarks/ami_classification"))
    p.add_argument("--train", type=Path, default=None)
    p.add_argument("--input", type=Path, default=None)
    p.add_argument("--model", default="qwen2.5:7b")
    p.add_argument("--endpoint", default="http://127.0.0.1:11434")
    p.add_argument("--out-dir", type=Path, default=Path("results/ami_qwen_fewshot"))
    p.add_argument("--shots-per-class", type=int, default=3)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--retries", type=int, default=2)
    args = p.parse_args()

    train_file = args.train or args.data_dir / "train.csv"
    eval_file = args.input or args.data_dir / f"{args.split}.csv"
    train, evaluation = read_rows(train_file), read_rows(eval_file)
    train_meetings = {r["meeting_id"] for r in train}
    eval_meetings = {r["meeting_id"] for r in evaluation}
    overlap = train_meetings & eval_meetings
    if overlap:
        raise ValueError(f"DATA LEAKAGE: {len(overlap)} meetings shared between train/eval, e.g. {list(overlap)[:3]}")
    train_sha = hashlib.sha256(train_file.read_bytes()).hexdigest()
    eval_sha = hashlib.sha256(eval_file.read_bytes()).hexdigest()
    identity = {
        "prompt_version": PROMPT_VERSION, "model": args.model, "split": args.split,
        "train_sha256": train_sha, "eval_sha256": eval_sha,
        "shots_per_class": args.shots_per_class,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    basename = f"ami_qwen_fewshot_{args.split}_{args.shots_per_class}shot"
    checkpoint = args.out_dir / f"{basename}_checkpoint.jsonl"
    predictions = args.out_dir / f"{basename}_predictions.csv"
    metrics_file = args.out_dir / f"{basename}_metrics.json"

    cached = {}
    if checkpoint.exists():
        with checkpoint.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if any(r.get(k) != val for k, val in identity.items()):
                    raise ValueError(f"Checkpoint {checkpoint} belongs to another model/data/prompt. Move it first.")
                idx = int(r["row_index"])
                if not 0 <= idx < len(evaluation) or r["text"] != evaluation[idx]["text"]:
                    raise ValueError(f"Checkpoint row mismatch at {idx}")
                cached[idx] = r

    examples_by_row = pick_examples(train, evaluation, args.shots_per_class)
    with checkpoint.open("a", encoding="utf-8") as f:
        for i, row in enumerate(evaluation):
            if i in cached:
                continue
            prediction = ollama_label(row["text"], examples_by_row[i], args.model,
                                      args.endpoint, args.timeout, args.retries)
            record = {
                **identity, "row_index": i, "meeting_id": row["meeting_id"],
                "turn_id": row.get("turn_id", ""), "speaker": row.get("speaker", ""),
                "text": row["text"], "true_label": row["label"],
                "predicted_label": prediction, "correct": row["label"] == prediction,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            cached[i] = record
            if len(cached) % 10 == 0 or len(cached) == len(evaluation):
                print(f"Processed {len(cached)}/{len(evaluation)} {args.split} utterances", flush=True)

    ordered = [cached[i] for i in range(len(evaluation))]
    write_predictions(predictions, ordered)
    result = {
        "experiment": "AMI summary-linked 3-class few-shot Qwen classification",
        "note": "Labels derive from AMI human summary links, not independently annotated literal utterance intent.",
        "split": args.split,
        "train_file": str(train_file), "eval_file": str(eval_file),
        **identity, **metrics_for(ordered),
    }
    metrics_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nQwen AMI {args.split} — train-only {args.shots_per_class}-shot-per-class")
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        print(f"{key:>18}: {result[key]:.4f} ({100*result[key]:.2f}%)")
    print("Confusion matrix (rows=truth, cols=pred):", result["confusion_matrix"])
    print("Metrics:", metrics_file)
    print("Predictions:", predictions)


if __name__ == "__main__":
    run()
