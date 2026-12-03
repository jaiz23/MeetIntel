"""Optional Qwen-assisted train labeling (NEVER use for independent held-out test labels).
Read train_unlabeled.csv, write train_suggested.csv. Human must review label column.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.classification import LABELS

PROMPT='''Classify each meeting utterance using exactly one class: action (assigned or committed task),
decision (confirmed team choice), question (information request), other (everything else).
Return JSON {"items":[{"row_id":0,"label":"action"}]} with one item per input row.
No explanations. Do not label proposals as confirmed decisions.'''

def run(path:Path,output:Path,model:str='qwen2.5:7b',batch_size:int=12):
    from ollama import chat
    if 'train' not in path.name.lower():
        raise ValueError('Safety: this helper is only for train* CSV. Label validation/test independently.')
    df=pd.read_csv(path,dtype=str).fillna('')
    if not {'text','meeting_id','label'}.issubset(df):raise ValueError('Expected meeting_id,text,label columns')
    guesses=['']*len(df)
    for start in range(0,len(df),batch_size):
        items=[{'row_id':i,'text':df.iloc[i]['text']} for i in range(start,min(start+batch_size,len(df)))]
        result=chat(model=model,messages=[{'role':'system','content':PROMPT},
            {'role':'user','content':json.dumps(items,ensure_ascii=False)}],format='json',options={'temperature':0,'num_ctx':4096})
        predicted=json.loads(result.message.content).get('items',[])
        for row in predicted:
            try:
                index=int(row.get('row_id'))
                label=str(row.get('label','')).lower().strip()
                if start<=index<min(start+batch_size,len(df)) and label in LABELS:guesses[index]=label
            except (TypeError,ValueError):pass
        print(f'Suggested {min(start+batch_size,len(df))}/{len(df)} rows')
    df['suggested_label']=guesses
    # Labels stay BLANK until they have been reviewed and corrected by a human.
    df['label']=''
    output.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(output,index=False)
    print('Review each suggested_label, fill every label manually, save as train_labeled.csv. Do not train directly on unreviewed suggestions.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('data/annotations/train_unlabeled.csv'))
    p.add_argument('--output',type=Path,default=Path('data/annotations/train_suggested.csv'))
    a=p.parse_args();run(a.input,a.output)
