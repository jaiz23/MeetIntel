"""Strict lexical baseline for extraction evaluation; manually audit paraphrase matches.
Use JSON pairs with action_items [{task,owner}], decisions [{decision,status}].
This does not automatically assign semantic credit for paraphrases.
"""
import argparse,json,re
from pathlib import Path

def norm(s):return re.sub(r'[^\w]+',' ',str(s or '').casefold()).strip()

def score(gold,pred,key):
    taken=set();tp=0;correct_owner=0
    for p in pred:
        for i,g in enumerate(gold):
            if i in taken:continue
            if norm(p.get(key))==norm(g.get(key)) and norm(p.get(key)):
                taken.add(i);tp+=1
                if key=='task' and norm(p.get('owner'))==norm(g.get('owner')):correct_owner+=1
                break
    fp=len(pred)-tp;fn=len(gold)-tp
    precision=tp/(tp+fp) if tp+fp else 0
    recall=tp/(tp+fn) if tp+fn else 0
    f1=2*precision*recall/(precision+recall) if precision+recall else 0
    return {'tp':tp,'fp':fp,'fn':fn,'precision':precision,'recall':recall,'f1':f1,'matched_owner_accuracy':correct_owner/tp if tp and key=='task' else None}

def run(gold_dir,pred_dir):
    action_counts={'tp':0,'fp':0,'fn':0}; decision_counts={'tp':0,'fp':0,'fn':0}; owner_correct=0; action_matched=0
    files=sorted(gold_dir.glob('*.json'))
    if not files:raise ValueError('No ground truth JSON files in '+str(gold_dir))
    per=[]
    for f in files:
        p=pred_dir/f.name
        if not p.exists():raise FileNotFoundError('Missing matching prediction '+str(p))
        gold=json.loads(f.read_text());pred=json.loads(p.read_text())
        a=score(gold.get('action_items',[]),pred.get('action_items',[]),'task')
        d=score(gold.get('decisions',[]),pred.get('decisions',[]),'decision')
        per.append({'file':f.name,'actions':a,'decisions':d})
        for k in ('tp','fp','fn'):
            action_counts[k]+=a[k]; decision_counts[k]+=d[k]
        owner_correct+=(a['matched_owner_accuracy'] or 0)*a['tp']; action_matched+=a['tp']
    def summed(c):
        p=c['tp']/(c['tp']+c['fp']) if c['tp']+c['fp'] else 0
        r=c['tp']/(c['tp']+c['fn']) if c['tp']+c['fn'] else 0
        return {**c,'precision':p,'recall':r,'f1':2*p*r/(p+r) if p+r else 0}
    output={'note':'Strict normalized exact text matching; paraphrases require human adjudication. Labels must be independently verified.',
            'actions_micro':{**summed(action_counts),'matched_owner_accuracy':owner_correct/action_matched if action_matched else None},
            'decisions_micro':summed(decision_counts),
            'per_meeting':per}
    Path('results').mkdir(exist_ok=True)
    Path('results/extraction_metrics.json').write_text(json.dumps(output,indent=2))
    print(json.dumps({k:v for k,v in output.items() if k!='per_meeting'},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--gold-dir',type=Path,required=True)
    p.add_argument('--pred-dir',type=Path,required=True)
    a=p.parse_args();run(a.gold_dir,a.pred_dir)
