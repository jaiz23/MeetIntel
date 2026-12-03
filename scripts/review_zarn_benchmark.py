"""Make an adjudication CSV; similarity suggests candidates but is NEVER a metric."""
from __future__ import annotations
import argparse,csv,json,re
from difflib import SequenceMatcher
from pathlib import Path

CATEGORIES={'action':('action_items','task'),
            'decision':('decisions','decision'),
            'open_question':('open_questions','question')}
HEADERS=['example_id','category','gold_index','pred_index','gold_text','pred_text',
         'gold_owner','pred_owner','gold_deadline','pred_deadline','similarity_hint',
         'manual_match_yes_no','reviewer_notes']


def norm(s):
    return re.sub(r'\s+',' ',re.sub(r'[^\w\s]',' ',str(s or '').lower())).strip()


def to_item(x,field):
    if isinstance(x,str):return {field:x}
    if isinstance(x,dict):return x
    return {}


def best_pairs(golds,preds,key):
    # Greedy one-to-one proposed candidates; low similarity rows still require review.
    ranked=sorted(((SequenceMatcher(None,norm(to_item(g,key).get(key)),
                                      norm(to_item(p,key).get(key))).ratio(),i,j)
                    for i,g in enumerate(golds) for j,p in enumerate(preds)),reverse=True)
    pairs={};taken=set()
    for sim,i,j in ranked:
        if i not in pairs and j not in taken:
            pairs[i]=(j,sim);taken.add(j)
    return pairs


def make_review(root:Path,split:str)->Path:
    base=root/split; gdir=base/'gold'; pdir=base/'predictions'
    files=sorted(gdir.glob('*.json'))
    if not files:raise ValueError(f'No gold JSON files in {gdir}')
    rows=[]
    for f in files:
        pf=pdir/f.name
        if not pf.exists():raise FileNotFoundError(f'No prediction for {f.name}: run run_zarn_benchmark.py')
        gold=json.loads(f.read_text(encoding='utf-8'))
        pred=json.loads(pf.read_text(encoding='utf-8'))
        for category,(field,key) in CATEGORIES.items():
            golds=gold.get(field,[]);preds=pred.get(field,[])
            proposed=best_pairs(golds,preds,key)
            for i,g in enumerate(golds):
                gv=to_item(g,key);j,sim=proposed.get(i,('',0))
                pv=to_item(preds[j],key) if isinstance(j,int) else {}
                rows.append({
                    'example_id':f.stem,'category':category,'gold_index':i,'pred_index':j,
                    'gold_text':gv.get(key,''),'pred_text':pv.get(key,''),
                    'gold_owner':gv.get('owner',''),'pred_owner':pv.get('owner',''),
                    'gold_deadline':gv.get('due_date',gv.get('deadline','')),
                    'pred_deadline':pv.get('deadline',''),
                    'similarity_hint':round(sim,3),
                    'manual_match_yes_no':'','reviewer_notes':''})
    output=base/'review_pairs.csv'
    with output.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=HEADERS);writer.writeheader();writer.writerows(rows)
    print(f'Created {output}: {len(rows)} gold items to review')
    print('For EACH row inspect gold vs predicted content. Enter yes/no in manual_match_yes_no.')
    print('If the correct prediction is a different one, edit pred_index and pred_text, then mark yes.')
    print('Never report similarity_hint as precision, recall, or accuracy.')
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('data/benchmarks/zarn'))
    p.add_argument('--split',choices=['train','validation','test'],default='validation')
    a=p.parse_args();make_review(a.root,a.split)
