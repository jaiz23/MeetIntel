"""Download a Zarn split and convert examples to MeetIntel-ready .txt and gold .json.
Dataset: https://huggingface.co/datasets/zarnite/zarn-meeting-to-actions
Keep original reference records intact in gold JSON; benchmarking is separate from training.
"""
from __future__ import annotations
import argparse, json, re, urllib.request
from pathlib import Path

BASE_URL = 'https://huggingface.co/datasets/zarnite/zarn-meeting-to-actions/resolve/main/data'


def clean_line(s):
    return re.sub(r'\s+', ' ', str(s or '')).strip()


def safe_id(s):
    cleaned = re.sub(r'[^A-Za-z0-9_-]+', '_', str(s))[:100].strip('_')
    if not cleaned:
        raise ValueError('Missing example_id')
    return cleaned


def convert_row(row):
    if not isinstance(row, dict) or not isinstance(row.get('transcript'), list):
        raise ValueError('Each row must have a transcript list')
    lines=[]
    for part in row['transcript']:
        if not isinstance(part, dict):
            continue
        speaker = clean_line(part.get('speaker', '')) or 'Unknown speaker'
        speaker = speaker.replace(':',' -')
        utterance = clean_line(part.get('text',''))
        if utterance:
            lines.append(f'{speaker}: {utterance}')
    if len(lines) < 2:
        raise ValueError('Too few speaker turns')
    actions = row.get('reference_action_items', [])
    decisions = row.get('reference_decisions', [])
    questions = row.get('open_questions', [])
    if not (isinstance(actions, list) and isinstance(decisions, list) and isinstance(questions, list)):
        raise ValueError('Expected reference lists')
    gold = {
        'example_id': row.get('example_id'),
        'benchmark_split': row.get('benchmark_split'),
        'dataset_label_type': 'generated_team_reviewed_benchmark_starter',
        'meeting_context': row.get('meeting_context', {}),
        'action_items': actions,
        'decisions': decisions,
        'open_questions': questions,
        'reference_summary': row.get('reference_summary', {}),
        'reference_variants': row.get('reference_variants', []),
    }
    return '\n'.join(lines) + '\n', gold


def prepare(source: Path, dest: Path, split: str, limit: int) -> dict:
    tdir=dest/'transcripts'; gdir=dest/'gold'
    tdir.mkdir(parents=True,exist_ok=True); gdir.mkdir(parents=True,exist_ok=True)
    count=0; turns=0; examples=[]
    seen=set()
    with source.open(encoding='utf-8') as fh:
        for raw in fh:
            if not raw.strip():continue
            row=json.loads(raw)
            if row.get('benchmark_split',split)!=split:
                raise ValueError(f'Found split {row.get("benchmark_split")} in {split} input')
            ident=safe_id(row.get('example_id',''))
            if ident in seen:raise ValueError(f'Duplicate example ID: {ident}')
            seen.add(ident)
            text,gold=convert_row(row)
            (tdir/f'{ident}.txt').write_text(text,encoding='utf-8')
            (gdir/f'{ident}.json').write_text(json.dumps(gold,indent=2,ensure_ascii=False),encoding='utf-8')
            count+=1; turns+=len(text.strip().splitlines()); examples.append(ident)
            if count>=limit:break
    if count==0:raise ValueError('No meeting examples found')
    report={'source_dataset':'zarnite/zarn-meeting-to-actions','split':split,
            'examples':count,'speaker_turns':turns,'ids':examples,
            'reference_origin':'generated, Zarnite-team-reviewed; not natural recorded meetings'}
    (dest/'dataset_manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split',choices=['train','validation','test'],default='validation')
    parser.add_argument('--limit',type=int,default=3)
    parser.add_argument('--dest',type=Path,default=None)
    parser.add_argument('--source',type=Path,default=None,help='Optional previously downloaded JSONL file')
    args=parser.parse_args()
    if args.limit<1:parser.error('--limit must be >=1')
    dest=args.dest or Path('data/benchmarks/zarn')/args.split
    if args.source:
        source=args.source
    else:
        raw=Path('data/raw/zarn')/f'{args.split}.jsonl'
        raw.parent.mkdir(parents=True,exist_ok=True)
        if not raw.exists():
            url=f'{BASE_URL}/{args.split}.jsonl'
            print('Downloading:',url)
            with urllib.request.urlopen(url,timeout=120) as resp, raw.open('wb') as out:
                import shutil
                shutil.copyfileobj(resp,out)
        source=raw
    report=prepare(source,dest,args.split,args.limit)
    print(json.dumps(report,indent=2))
    print('Transcripts:',dest/'transcripts','\nReference answers:',dest/'gold')

if __name__=='__main__':main()
