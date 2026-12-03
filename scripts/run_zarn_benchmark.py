"""Run the existing local Qwen pipeline over a small Zarn benchmark split."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.extraction import analyze_transcript


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['train','validation','test'],default='validation')
    parser.add_argument('--root',type=Path,default=Path('data/benchmarks/zarn'))
    parser.add_argument('--audit',action='store_true',help='Extra recall pass; additional local inference')
    parser.add_argument('--model',default='qwen2.5:7b')
    args=parser.parse_args()
    base=args.root/args.split
    tdir=base/'transcripts'; dest=base/'predictions';dest.mkdir(parents=True,exist_ok=True)
    paths=sorted(tdir.glob('*.txt'))
    if not paths:parser.error(f'No transcripts in {tdir}. Run prepare_zarn_benchmark.py first.')
    for idx,path in enumerate(paths,1):
        goldpath=base/'gold'/f'{path.stem}.json'
        meeting_date=None
        if goldpath.exists():
            gold=json.loads(goldpath.read_text(encoding='utf-8'))
            if isinstance(gold.get('meeting_context'),dict):
                meeting_date=gold['meeting_context'].get('meeting_date')
        print(f'[{idx}/{len(paths)}] Analyzing {path.name}',flush=True)
        result=analyze_transcript(path.read_text(encoding='utf-8'),model=args.model,
                                   meeting_date=meeting_date,audit=args.audit)
        (dest/f'{path.stem}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Saved predictions in:',dest)
if __name__=='__main__':main()
