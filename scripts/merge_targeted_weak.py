"""Combine original weak training data with newly sampled Qwen-suggested candidates.

Provenance is retained and held-out meetings are excluded. Labels are never
created for validation or test. Call from the MeetIntel project root.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

KEY = ('meeting_id','turn_id','speaker','text')
LABELS={'action','decision','question','other'}


def read(path:Path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def key(r):
    return tuple(str(r.get(c,'')).strip() for c in KEY)


def run(base:Path,suggested:Path,reviewed:Path,train:Path,val:Path,test:Path,output:Path,summary:Path):
    base_rows=read(base)
    candidates=read(suggested)
    train_ids={r['meeting_id'] for r in read(train)}
    held_out={r['meeting_id'] for r in read(val)+read(test)}
    if train_ids & held_out:raise ValueError('Original split leaks meeting IDs')
    if not base_rows or not candidates:raise ValueError('Missing weak data or targeted suggestions')
    if any(r['meeting_id'] not in train_ids or r['meeting_id'] in held_out for r in base_rows+candidates):
        raise ValueError('Candidate data contains non-training/held-out meeting IDs; stopped.')
    human={}
    if reviewed.exists():
        for r in read(reviewed):
            if r.get('label','').strip().lower() in LABELS:
                if key(r) in human:raise ValueError('Duplicated reviewed candidate key')
                human[key(r)]=r['label'].strip().lower()
    keys=set()
    merged=[]
    for r in base_rows:
        k=key(r)
        if k in keys:raise ValueError('Duplicate key in base weak training data')
        keys.add(k)
        merged.append(dict(r))
    num_add=0
    for r in candidates:
        k=key(r)
        if k in keys: continue
        keys.add(k)
        h=human.get(k,'')
        q=r.get('suggested_label','').strip().lower()
        label=h or q
        if label not in LABELS:continue
        record={c:r[c] for c in KEY}
        record.update(label=label, label_source='human_saved' if h else 'qwen2.5_targeted',
                      label_quality='user_saved_not_independently_audited' if h else 'weak_ai_generated',
                      review_priority='high',
                      review_note='Targeted keyword-sampled candidate; human contextual verification recommended.',
                      candidate_hint=r.get('candidate_hint',''))
        merged.append(record)
        num_add+=1
    # Do not accidentally treat an annotation hint as a training target label.
    if any(r['label'] not in LABELS for r in merged):raise ValueError('Invalid training label')
    output.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys([*KEY,'label','label_source','label_quality','review_priority','review_note','candidate_hint']))
    with output.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(merged)
    stats={'original_weak_training':len(base_rows),'added_targeted_candidates':num_add,
           'combined_train_rows':len(merged),'label_counts':dict(Counter(r['label'] for r in merged)),
           'label_sources':dict(Counter(r['label_source'] for r in merged)),
           'label_status':'AI-assisted weak supervision; NOT an independently human-annotated training corpus',
           'evaluation_splits':'left untouched'}
    summary.parent.mkdir(parents=True,exist_ok=True)
    summary.write_text(json.dumps(stats,indent=2),encoding='utf-8')
    print(json.dumps(stats,indent=2))
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',type=Path,default=Path('data/annotations/train_weak_labeled.csv'))
    p.add_argument('--suggested',type=Path,default=Path('data/annotations/train_targeted_suggested.csv'))
    p.add_argument('--reviewed',type=Path,default=Path('data/annotations/train_targeted_labeled.csv'))
    p.add_argument('--train',type=Path,default=Path('data/annotations/train_unlabeled.csv'))
    p.add_argument('--val',type=Path,default=Path('data/annotations/val_unlabeled.csv'))
    p.add_argument('--test',type=Path,default=Path('data/annotations/test_unlabeled.csv'))
    p.add_argument('--output',type=Path,default=Path('data/annotations/train_weak_combined.csv'))
    p.add_argument('--summary',type=Path,default=Path('results/combined_weak_train_summary.json'))
    a=p.parse_args()
    run(a.base,a.suggested,a.reviewed,a.train,a.val,a.test,a.output,a.summary)
