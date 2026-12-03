"""Build transparently weak/pseudo-labeled training data from Qwen + saved labels.

Only run on training data. NEVER apply AI-generated labels to val/test.
Run from the MeetIntel project root. Uses Python standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

LABELS = {'action', 'decision', 'question', 'other'}
KEY = ('meeting_id', 'turn_id', 'speaker', 'text')


def rows(path: Path):
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def save_rows(path: Path, values: list[dict], fields: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(values)


def key(row):
    return tuple(str(row.get(f, '')).strip() for f in KEY)


def assert_same(source, saved, name):
    if len(source) != len(saved) or [key(r) for r in source] != [key(r) for r in saved]:
        raise ValueError(f'{name}: rows differ from train_suggested.csv. Do not merge changed or shuffled files.')


def run(suggested: Path, saved: Path, audit: Path, output: Path, review: Path,
        priority: Path, summary: Path):
    suggestions = rows(suggested)
    if not suggestions:
        raise ValueError('No suggestions found')
    if len({key(r) for r in suggestions}) != len(suggestions):
        raise ValueError('Duplicate train utterance keys')
    if 'suggested_label' not in suggestions[0]:
        raise ValueError('Missing suggested_label column')
    if saved.exists():
        existing = rows(saved)
        assert_same(suggestions, existing, str(saved))
    else:
        existing = [{'label': ''} for _ in suggestions]
    if audit.exists():
        audit_rows = rows(audit)
        assert_same(suggestions, audit_rows, str(audit))
    else:
        audit_rows = [{} for _ in suggestions]
    weak = []
    reviewed = []
    for i,(src,h,ar) in enumerate(zip(suggestions,existing,audit_rows), 1):
        qwen = str(src['suggested_label']).strip().lower()
        human = str(h.get('label','')).strip().lower()
        tentative = str(ar.get('tentative_review_label','')).strip().lower()
        for name,value in (('qwen',qwen),('human',human),('ai_review',tentative)):
            if value not in LABELS | {''}:
                raise ValueError(f'Invalid {name} label at row {i}: {value}')
        importance = str(ar.get('review_priority','routine') or 'routine').strip().lower()
        note = str(ar.get('review_note','')).strip()
        exclude = str(ar.get('suggest_exclude_from_training','no')).lower() == 'yes'
        # Human-saved labels outrank AI; explicit tentative corrections outrank Qwen,
        # but must never be described as verified ground truth.
        if human:
            value,source,quality = human,'human_saved','user_saved_not_independently_audited'
        elif note.startswith('Likely incorrect Qwen label:') and tentative:
            value,source,quality = tentative,'ai_review_tentative','weak_ai_assisted'
        else:
            value,source,quality = qwen,'qwen2.5','weak_ai_generated'
        used = bool(value) and not exclude
        record = {f:src[f] for f in KEY}
        record.update(label=value, label_source=source, label_quality=quality,
                      review_priority=importance, review_note=note)
        full = {
            **record,
            'row_number':i,
            'qwen_suggested_label':qwen,
            'ai_review_tentative_label':tentative,
            'human_saved_label':human,
            'needs_human_review':'no' if human else 'yes',
            'included_in_weak_training':'yes' if used else 'no',
        }
        reviewed.append(full)
        if used:
            weak.append(record)
    weak_fields = [*KEY, 'label', 'label_source', 'label_quality', 'review_priority', 'review_note']
    review_fields = [*KEY, 'row_number','qwen_suggested_label','ai_review_tentative_label',
                     'human_saved_label','label','label_source','label_quality',
                     'review_priority','review_note','needs_human_review','included_in_weak_training']
    save_rows(output, weak, weak_fields)
    save_rows(review, reviewed, review_fields)
    save_rows(priority, [r for r in reviewed if r['review_priority']=='high'], review_fields)
    stats = {
        'total_source_utterances':len(suggestions),
        'training_rows_kept':len(weak),
        'training_rows_excluded':len(suggestions)-len(weak),
        'training_label_counts':dict(Counter(r['label'] for r in weak)),
        'training_label_sources':dict(Counter(r['label_source'] for r in weak)),
        'high_priority_to_review':sum(r['review_priority']=='high' for r in reviewed),
        'missing_human_reviews':sum(r['needs_human_review']=='yes' for r in reviewed),
        'data_status':'weak/pseudo-labeled; NOT human-verified ground truth',
        'validation_and_test':'No labels generated; must be independently annotated',
        'warning':'Small action/decision minority classes: do not claim final model quality yet.',
    }
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(json.dumps(stats,indent=2))
    print(f'Weak train: {output}\nReview all: {review}\nPriority: {priority}')
    return stats


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--suggested',type=Path,default=Path('data/annotations/train_suggested.csv'))
    p.add_argument('--saved',type=Path,default=Path('data/annotations/train_labeled.csv'))
    p.add_argument('--audit',type=Path,default=Path('data/annotations/train_label_audit.csv'))
    p.add_argument('--output',type=Path,default=Path('data/annotations/train_weak_labeled.csv'))
    p.add_argument('--review',type=Path,default=Path('data/annotations/train_label_review.csv'))
    p.add_argument('--priority',type=Path,default=Path('data/annotations/train_priority_review.csv'))
    p.add_argument('--summary',type=Path,default=Path('results/weak_label_summary.json'))
    a=p.parse_args()
    run(a.suggested,a.saved,a.audit,a.output,a.review,a.priority,a.summary)
