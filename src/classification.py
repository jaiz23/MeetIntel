"""Shared held-out dataset checks and metrics for Logistic Regression/DistilBERT."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
LABELS=['action','decision','question','other']

def load_split(path:str|Path)->pd.DataFrame:
    frame=pd.read_csv(path,dtype=str).fillna('')
    required={'meeting_id','text','label'}
    if not required.issubset(frame.columns):raise ValueError(f'{path}: required columns {sorted(required)}')
    for c in required:frame[c]=frame[c].str.strip()
    frame['label']=frame['label'].str.lower()
    if frame.empty or frame[list(required)].eq('').any().any():
        raise ValueError(f'{path}: missing labels/text/meeting IDs. Finish human annotation first.')
    unknown=set(frame.label)-set(LABELS)
    if unknown:raise ValueError(f'{path}: unexpected labels {unknown}')
    return frame

def load_splits(train, val, test):
    parts=[load_split(p) for p in (train,val,test)]
    for i in range(3):
        for j in range(i+1,3):
            if set(parts[i].meeting_id)&set(parts[j].meeting_id):
                raise ValueError('Meeting ID appears in multiple splits: data leakage')
    if set(parts[0].label)!=set(LABELS):
        raise ValueError('Training set must include all 4 labels')
    return parts

def metrics(gold,pred):
    report=classification_report(gold,pred,labels=LABELS,output_dict=True,zero_division=0)
    return {'accuracy':float(accuracy_score(gold,pred)),
            'macro_precision':report['macro avg']['precision'],
            'macro_recall':report['macro avg']['recall'],
            'macro_f1':report['macro avg']['f1-score'],
            'classification_report':report,
            'confusion_matrix':confusion_matrix(gold,pred,labels=LABELS).tolist(),
            'label_order':LABELS}

def save_json(path:Path,obj:dict):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2),encoding='utf-8')
