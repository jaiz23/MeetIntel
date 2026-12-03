"""Reprocess already generated JSON without another LLM call.

Example:
 python scripts/reprocess_results.py --transcript northstar_release_meeting.txt --input meeting_results.json --output cleaned_results.json
"""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.postprocess import finalize_results
from src.transcripts import parse_transcript


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--transcript', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('results/cleaned_results.json'))
    args = parser.parse_args()
    raw = json.loads(args.input.read_text(encoding='utf-8'))
    turns = parse_transcript(args.transcript.read_text(encoding='utf-8'))
    result = finalize_results(raw, turns)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    for kind in ('action_items', 'decisions', 'open_questions'):
        print(f'{kind}: {len(raw.get(kind, []))} -> {len(result[kind])}')
    print('Saved:', args.output)


if __name__ == '__main__':
    main()
