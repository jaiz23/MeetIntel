"""Sample speaker turns across meetings to produce an unlabeled annotation CSV."""
import argparse,csv,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.transcripts import parse_transcript

def run(source:Path,output:Path,limit:int=600,per_meeting:int=70,seed:int=42):
    rng=random.Random(seed)
    files=sorted(source.glob('*.txt'))
    if not files:raise ValueError('No .txt meeting transcripts in '+str(source))
    all_meetings=[]
    for path in files:
        turns=parse_transcript(path.read_text(encoding='utf-8'))
        items=[{'meeting_id':path.stem,'turn_id':t.turn_id,'speaker':t.speaker,'text':t.text,'label':''}
               for t in turns if len(t.text)>=12]
        rng.shuffle(items); all_meetings.append(items[:per_meeting])
    rows=[]
    while len(rows)<limit and any(all_meetings):
        for items in all_meetings:
            if len(rows)>=limit:break
            if items:rows.append(items.pop())
    rng.shuffle(rows)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=['meeting_id','turn_id','speaker','text','label'])
        writer.writeheader();writer.writerows(rows)
    print(f'Sampled {len(rows)} utterances from {len(set(r["meeting_id"] for r in rows))} meetings -> {output}')
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('data/processed'))
    p.add_argument('--output',type=Path,default=Path('data/annotations/unlabeled.csv'))
    p.add_argument('--limit',type=int,default=600);p.add_argument('--per-meeting',type=int,default=70)
    a=p.parse_args();run(a.source,a.output,a.limit,a.per_meeting)
