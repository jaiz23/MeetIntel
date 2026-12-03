"""Run Qwen extraction on a speaker-labelled text file, save JSON."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.extraction import analyze_transcript
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('file',type=Path)
    p.add_argument('--output',type=Path,default=Path('results/demo_analysis.json'))
    p.add_argument('--model',default='qwen2.5:7b');p.add_argument('--meeting-date',default=None)
    p.add_argument('--audit',action='store_true',help='Extra Qwen pass for potentially missed actions and decisions; slower')
    a=p.parse_args()
    result=analyze_transcript(a.file.read_text(encoding='utf-8'),a.model,a.meeting_date,audit=a.audit)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False));print('Saved:',a.output)
