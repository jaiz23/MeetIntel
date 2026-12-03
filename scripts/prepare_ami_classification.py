"""Prepare a SEPARATE 3-class AMI summary-linked experiment.
This is NOT the original QMSum action/decision/question/other annotation task.
Dataset: https://huggingface.co/datasets/Jvachier/meeting-notes-extractive-v1
"""
from __future__ import annotations
import argparse,json,random,csv,sys
from collections import Counter
from pathlib import Path

LABEL_ORDER=['action','decision','other']


def convert(rows, per_class:int, seed:int=42):
    """Use only summary-linked AMI actions/decisions and unlinked discussion as negatives."""
    choices={lab:[] for lab in LABEL_ORDER}
    for item in rows:
        zone=str(item.get('zone',''))
        importance=int(item.get('importance',0))
        if zone=='action_item' and importance==1: lab='action'
        elif zone=='decision' and importance==1: lab='decision'
        elif zone=='discussion' and importance==0: lab='other'
        else:continue
        text=' '.join(str(item.get('sentence_text','')).split())
        if len(text.split())<3:continue
        mid=str(item.get('note_id','')).strip()
        if not (text and mid):continue
        choices[lab].append({
            'meeting_id':mid,'turn_id':item.get('sentence_id',''),
            'speaker':item.get('speaker',''),'text':text,'label':lab,
            'label_provenance':'derived_from_AMI_human_summary_links',
            'original_zone':zone,'importance':importance,
            'annotation_caveat':'summary_salience_not_direct_utterance_intent'})
    rng=random.Random(seed)
    selected=[]
    for label,examples in choices.items():
        rng.shuffle(examples)
        selected.extend(examples[:per_class])
    rng.shuffle(selected)
    return selected,{k:{'available':len(v),'sampled':min(len(v),per_class)} for k,v in choices.items()}


def save(rows,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:raise ValueError(f'No rows for {path}')
    with path.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def check_disjoint(splits):
    for a in splits:
        for b in splits:
            if a>=b:continue
            x={r['meeting_id'] for r in splits[a]}
            y={r['meeting_id'] for r in splits[b]}
            if x&y:raise ValueError(f'Meeting ID data leakage between {a} and {b}: {x&y}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=Path('data/benchmarks/ami_classification'))
    p.add_argument('--train-per-class',type=int,default=300)
    p.add_argument('--val-per-class',type=int,default=80)
    p.add_argument('--test-per-class',type=int,default=80)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit('Install on your Mac: python -m pip install datasets') from exc
    ds=load_dataset('Jvachier/meeting-notes-extractive-v1','ami',revision='v1.1')
    limits={'train':args.train_per_class,'validation':args.val_per_class,'test':args.test_per_class}
    splits={};summary={}
    for split,maxn in limits.items():
        if maxn<=0:p.error('All per-class limits must be positive')
        if split not in ds:raise ValueError(f'Missing split {split}. Dataset has {list(ds.keys())}')
        rows,counts=convert(ds[split],maxn,args.seed)
        if set(r['label'] for r in rows)!=set(LABEL_ORDER):
            raise ValueError(f'{split} is missing a required class. Distribution: {counts}')
        splits[split]=rows
        summary[split]={'count':len(rows),'labels':dict(Counter(r['label'] for r in rows)),
                        'meetings':len({r['meeting_id'] for r in rows}),
                        'candidates':counts}
    check_disjoint(splits)
    for split,rows in splits.items():
        save(rows,args.dest/f'{split}.csv')
    report={'dataset':'Jvachier/meeting-notes-extractive-v1, config=ami, revision=v1.1',
            'task':'3-class summary-linked action/decision/other classification',
            'IMPORTANT':'Labels are DERIVED from AMI human extractive-summary links, not manually assigned action/decision/question/other utterance intent. Short utterances <3 words filtered. No question class.',
            'splits':summary,'seed':args.seed}
    (args.dest/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
