"""Score human-adjudicated Zarn pairs. Refuses to score incomplete review sheets."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path

FIELDS={'action':'action_items','decision':'decisions','open_question':'open_questions'}


def run(root:Path,split:str):
    base=root/split
    path=base/'review_pairs.csv'
    if not path.exists():raise FileNotFoundError('Run review_zarn_benchmark.py first')
    with path.open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('No gold items found in review sheet')
    answers={row['manual_match_yes_no'].strip().lower() for row in rows}
    if not answers.issubset({'yes','no'}):
        raise ValueError('You must review EVERY row: manual_match_yes_no must be yes or no. No automatic F1 without review.')
    counts={category:dict(tp=0,gold=0,pred=0,owner_correct=0,deadline_correct=0) for category in FIELDS}
    used=set(); seen_gold=set()
    for gpath in sorted((base/'gold').glob('*.json')):
        ppath=base/'predictions'/gpath.name
        if not ppath.exists():raise FileNotFoundError(str(ppath))
        gold=json.loads(gpath.read_text(encoding='utf-8'))
        pred=json.loads(ppath.read_text(encoding='utf-8'))
        for category,key in FIELDS.items():
            counts[category]['gold']+=len(gold.get(key,[]))
            counts[category]['pred']+=len(pred.get(key,[]))
    expected=sum(c['gold'] for c in counts.values())
    if len(rows)!=expected:
        raise ValueError(f'Review sheet has {len(rows)} rows, expected {expected}; do not score partial rows.')
    for row in rows:
        kind=row['category']; c=counts[kind]; example=row['example_id']
        key=(example,kind,int(row['gold_index']))
        if key in seen_gold:raise ValueError(f'Duplicate gold row {key}')
        seen_gold.add(key)
        if row['manual_match_yes_no'].strip().lower()=='yes':
            if row['pred_index'].strip()=='':raise ValueError('Yes matches must provide pred_index')
            idx=int(row['pred_index']);pair=(example,kind,idx)
            pred=json.loads((base/'predictions'/f'{example}.json').read_text(encoding='utf-8'))
            if idx<0 or idx>=len(pred[FIELDS[kind]]):raise ValueError(f'Prediction index out of range: {pair}')
            if pair in used:raise ValueError('One prediction cannot be counted twice: '+str(pair))
            used.add(pair);c['tp']+=1
            if kind=='action':
                gold=json.loads((base/'gold'/f'{example}.json').read_text(encoding='utf-8'))
                gv=gold[FIELDS[kind]][int(row['gold_index'])];pv=pred[FIELDS[kind]][idx]
                n=lambda s:' '.join(str(s or '').strip().lower().split())
                c['owner_correct']+=int(n(gv.get('owner'))==n(pv.get('owner')))
                c['deadline_correct']+=int(n(gv.get('due_date',gv.get('deadline')))==n(pv.get('deadline')))
    report={'dataset':'zarnite/zarn-meeting-to-actions','split':split,
            'labels':'team-reviewed generated benchmark; matches manually adjudicated',
            'metrics':{}}
    for kind,c in counts.items():
        tp,g,p=c['tp'],c['gold'],c['pred']
        precision=tp/p if p else 0.0;recall=tp/g if g else 0.0
        result={'tp':tp,'fp':p-tp,'fn':g-tp,'precision':precision,'recall':recall,
                'f1':2*precision*recall/(precision+recall) if precision+recall else 0.0}
        if kind=='action':
            result['owner_accuracy_on_matched_actions']=c['owner_correct']/tp if tp else None
            result['deadline_exact_match_on_matched_actions']=c['deadline_correct']/tp if tp else None
        report['metrics'][kind]=result
    output=base/'adjudicated_metrics.json'
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('data/benchmarks/zarn'))
    p.add_argument('--split',choices=['train','validation','test'],default='validation')
    a=p.parse_args();run(a.root,a.split)
