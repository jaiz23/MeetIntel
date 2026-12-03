"""Find extra training-only utterances likely to involve actions or decisions.

Heuristics generate *candidate* rows only. These are NOT ground-truth labels.
Keep all held-out meeting IDs excluded, and never alter original split CSVs.
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.transcripts import parse_transcript

ACTION = re.compile(r"\b(?:i\s+will|i['’]ll|i\s+am\s+going\s+to|i['’]m\s+going\s+to|we\s+will|we['’]ll|i\s+can\s+(?:do|handle|take|send)|i\s+undertake\s+to|i\s+promise\s+to)\b",re.I)
DECISION = re.compile(r"\b(?:we\s+(?:have\s+)?decided|we\s+(?:have\s+)?agreed|we\s+agree\s+to|we\s+(?:have\s+)?chosen|we\s+selected|decision\s+is|it\s+is\s+decided|let['’]?s\s+(?:go\s+with|settle\s+on|use)|we['’]re\s+going\s+with|we\s+are\s+going\s+with)\b",re.I)


def read(path:Path):
    with path.open(newline='',encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def run(processed:Path,train:Path,val:Path,test:Path,output:Path,per_class:int,seed:int):
    training = read(train);validation = read(val);testing = read(test)
    train_ids = {r['meeting_id'] for r in training}
    held_out = {r['meeting_id'] for r in validation+testing}
    if train_ids & held_out:
        raise ValueError('Found meeting leakage across train/val/test; aborting.')
    already = {(r['meeting_id'],str(r['turn_id'])) for r in training}
    rng = random.Random(seed)
    pools={'action_candidate':[],'decision_candidate':[]}
    for name in sorted(train_ids):
        path=processed/f'{name}.txt'
        if not path.is_file():
            raise FileNotFoundError(f'Missing processed transcript for training meeting {name}: {path}')
        for turn in parse_transcript(path.read_text(encoding='utf-8')):
            if (name,str(turn.turn_id)) in already or len(turn.text.split())<5:
                continue
            # Prioritize decision cues over action cues for sampling only.
            hint='decision_candidate' if DECISION.search(turn.text) else ('action_candidate' if ACTION.search(turn.text) else '')
            if hint:
                pools[hint].append({'meeting_id':name,'turn_id':turn.turn_id,'speaker':turn.speaker,
                                    'text':turn.text,'label':'','candidate_hint':hint})
    selections=[]
    for hint, pool in pools.items():
        rng.shuffle(pool)
        # Round robin over meetings to avoid sampling one speaker/meeting excessively.
        by_meeting={}
        for item in pool:
            by_meeting.setdefault(item['meeting_id'],[]).append(item)
        keys=list(by_meeting);rng.shuffle(keys)
        selected=[]
        while len(selected)<per_class:
            added=False
            for name in keys:
                if by_meeting[name]:
                    selected.append(by_meeting[name].pop());added=True
                    if len(selected)==per_class: break
            if not added: break
        selections+=selected
        print(f'{hint}: {len(selected)} candidates out of {len(pool)} eligible occurrences')
    rng.shuffle(selections)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='',encoding='utf-8') as f:
        fields=['meeting_id','turn_id','speaker','text','label','candidate_hint']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(selections)
    print(f'Wrote {len(selections)} unlabeled candidates to {output}')
    print('Candidate hints are keyword-based search results, NOT annotations. Qwen or human review must provide labels.')
    return selections


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--processed',type=Path,default=Path('data/processed'))
    p.add_argument('--train',type=Path,default=Path('data/annotations/train_unlabeled.csv'))
    p.add_argument('--val',type=Path,default=Path('data/annotations/val_unlabeled.csv'))
    p.add_argument('--test',type=Path,default=Path('data/annotations/test_unlabeled.csv'))
    p.add_argument('--output',type=Path,default=Path('data/annotations/train_targeted_unlabeled.csv'))
    p.add_argument('--per-class',type=int,default=120)
    p.add_argument('--seed',type=int,default=2026)
    a=p.parse_args()
    run(a.processed,a.train,a.val,a.test,a.output,a.per_class,a.seed)
