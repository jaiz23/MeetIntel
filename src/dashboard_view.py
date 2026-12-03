"""Pure, Streamlit-independent helpers for the MeetIntel dashboard.

Presentation never mutates or drops the raw evidence-rich JSON. Original
structured items remain available in full JSON/CSV exports.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def text_or(value: Any, fallback: str = '—') -> str:
    """Show missing model fields as a readable dash instead of JSON null."""
    text = str(value).strip() if value is not None else ''
    return text or fallback


def action_table(actions: list[dict]) -> list[dict[str, str]]:
    """Only the three columns useful for the default end-user view."""
    return [
        {
            'Owner': text_or(item.get('owner'), 'Unassigned'),
            'Task': text_or(item.get('task')),
            'Due date': text_or(item.get('deadline')),
        }
        for item in actions
    ]


def decision_table(decisions: list[dict]) -> list[dict[str, str]]:
    return [
        {
            'Decision or proposal': text_or(item.get('decision')),
            'Status': text_or(item.get('status'), 'Unverified').capitalize(),
        }
        for item in decisions
    ]


def question_table(questions: list[dict]) -> list[dict[str, str]]:
    return [{'Unresolved question': text_or(item.get('question'))} for item in questions]


def evidence_lines(item: dict, transcript_turns: list) -> list[str]:
    """Render *actual transcript* lines for cited IDs, not model-generated quotes.

    Valid IDs only establish that referenced turns exist, not that the cited
    turns logically support the claim. Human review is still required.
    """
    turn_map = {turn.turn_id: turn for turn in transcript_turns}
    raw_ids = item.get('evidence_turn_ids', [])
    if not isinstance(raw_ids, list):
        return []
    output = []
    seen = set()
    for value in raw_ids:
        if isinstance(value, bool) or not isinstance(value, int) or value in seen:
            continue
        seen.add(value)
        turn = turn_map.get(value)
        if turn is not None:
            output.append(f'[{turn.turn_id}] {turn.speaker}: {turn.text}')
    return output


def read_test_metrics(project_root: str | Path = '.') -> list[dict]:
    """Only load actual held-out classification reports, never placeholder scores."""
    root = Path(project_root)
    reports = [
        ('TF-IDF + Logistic Regression', root / 'results/lr_metrics.json'),
        ('Fine-tuned DistilBERT', root / 'results/distilbert_metrics.json'),
    ]
    rows = []
    for name, path in reports:
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
            test = payload['test']
            row = {'Model': name}
            for field, column in [
                ('accuracy', 'Accuracy'),
                ('macro_precision', 'Macro precision'),
                ('macro_recall', 'Macro recall'),
                ('macro_f1', 'Macro F1'),
            ]:
                metric = test.get(field)
                if not isinstance(metric, (float, int)) or isinstance(metric, bool):
                    raise ValueError(f'Missing/invalid {field}')
                row[column] = round(100 * metric, 2)
            rows.append(row)
        except (ValueError, TypeError, KeyError, OSError, json.JSONDecodeError):
            # Incomplete report should not prevent the main app from running.
            continue
    return rows


def read_classification_details(project_root: str | Path = '.') -> dict[str, dict]:
    """Return per-class reports and matrices produced by actual test evaluations.

    Does not synthesize rows or percentages for models that have not been run.
    """
    root = Path(project_root)
    paths = {
        'TF-IDF + Logistic Regression': root / 'results/lr_metrics.json',
        'Fine-tuned DistilBERT': root / 'results/distilbert_metrics.json',
    }
    output = {}
    for name, path in paths.items():
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
            test = payload['test']
            if not isinstance(test, dict):
                continue
            # A partial metrics file with no class-level evaluation is not
            # enough to create detailed class-wise visualizations.
            labels = test.get('label_order')
            per_class = test.get('classification_report')
            matrix = test.get('confusion_matrix')
            if not isinstance(labels, list) or not labels or not isinstance(per_class, dict):
                continue
            import math
            def safe_class(label):
                metrics = per_class.get(label)
                return (isinstance(metrics, dict) and
                        all(isinstance(metrics.get(k), (int, float)) and
                            not isinstance(metrics.get(k), bool) and
                            math.isfinite(metrics[k]) for k in
                            ('precision', 'recall', 'f1-score', 'support')))
            if not all(isinstance(x, str) and safe_class(x) for x in labels):
                continue
            if not (isinstance(matrix, list) and len(matrix) == len(labels) and
                    all(isinstance(row, list) and len(row) == len(labels) and
                        all(isinstance(n, int) and n >= 0 for n in row) for row in matrix)):
                continue
            output[name] = {
                'label_order': labels,
                'classification_report': per_class,
                'confusion_matrix': matrix,
                'test_count': payload.get('test_count'),
            }
        except (ValueError, KeyError, TypeError, OSError, json.JSONDecodeError):
            continue
    return output


def read_extraction_metrics(project_root: str | Path = '.') -> dict | None:
    """Load structured-extraction scores only when produced by evaluation script."""
    import math
    path = Path(project_root) / 'results/extraction_metrics.json'
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
        for name in ('actions_micro', 'decisions_micro'):
            values = payload[name]
            for key in ('precision', 'recall', 'f1'):
                v = values[key]
                if (isinstance(v, bool) or not isinstance(v, (int, float))
                        or not math.isfinite(v) or not (0 <= v <= 1)):
                    return None
        owner = payload['actions_micro'].get('matched_owner_accuracy')
        if owner is not None and (isinstance(owner, bool) or
                                 not isinstance(owner, (int, float)) or
                                 not math.isfinite(owner) or not (0 <= owner <= 1)):
            return None
        return payload
    except (ValueError, TypeError, KeyError, OSError, json.JSONDecodeError):
        return None
