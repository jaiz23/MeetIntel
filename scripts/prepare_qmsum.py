"""Convert QMSum JSON meetings to speaker-labelled transcripts; document corpus size.
Usage: python scripts/prepare_qmsum.py --source data/raw/qmsum --dest data/processed
"""
import argparse, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def find_meetings(source: Path):
    # Prefer data/ALL to avoid counting the same meeting in several source subsets.
    candidates = list((source/'data'/'ALL').rglob('*.json')) if (source/'data'/'ALL').exists() else list(source.rglob('*.json'))
    seen = set()
    for path in sorted(candidates):
        try:
            loaded = json.loads(path.read_text(encoding='utf-8'))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(loaded, dict): loaded = [loaded]
        if not isinstance(loaded, list): continue
        for idx, record in enumerate(loaded):
            if not isinstance(record, dict) or not isinstance(record.get('meeting_transcripts'), list):
                continue
            key = str(record.get('meeting_id') or record.get('id') or f'{path.stem}_{idx}')
            if key in seen: continue
            seen.add(key)
            yield key, record

def run(source: Path, dest: Path):
    if not source.exists():
        raise FileNotFoundError(f'Missing QMSum folder: {source}. Clone the public repository first.')
    dest.mkdir(parents=True, exist_ok=True)
    stats = {'meetings':0, 'turns':0, 'approx_sentences':0, 'word_tokens':0, 'files':[]}
    for key, record in find_meetings(source):
        lines = []
        for item in record['meeting_transcripts']:
            if not isinstance(item, dict): continue
            speaker = re.sub(r'\s+', ' ', str(item.get('speaker','Unknown'))).strip().replace(':','')
            content = re.sub(r'\s+', ' ', str(item.get('content',''))).strip()
            if not content: continue
            lines.append(f'{speaker}: {content}')
            stats['turns'] += 1
            stats['word_tokens'] += len(re.findall(r"\b[\w']+\b", content))
            stats['approx_sentences'] += max(1,len(re.findall(r'[.!?]+(?:\s|$)', content)))
        if not lines: continue
        safe_id = re.sub(r'[^A-Za-z0-9_.-]+', '_', key)
        (dest/f'{safe_id}.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        stats['meetings'] += 1
        stats['files'].append({'meeting_id':key,'turns':len(lines)})
    if stats['meetings']==0:
        raise RuntimeError('No QMSum meeting_transcripts records found. Inspect the downloaded repository layout.')
    (dest/'corpus_stats.json').write_text(json.dumps(stats, indent=2), encoding='utf-8')
    print({k:v for k,v in stats.items() if k!='files'})
    print('Counts are estimates: word_tokens are regex word counts, not model tokenizer counts.')
    print('Verify the 50,000-sentence OR equivalent-token requirement with your instructor.')
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('data/raw/qmsum'))
    p.add_argument('--dest',type=Path,default=Path('data/processed'))
    a=p.parse_args();run(a.source,a.dest)
