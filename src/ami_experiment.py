"""Shared functions for separate 3-class AMI summary-linked classification experiment."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import classification_report,confusion_matrix,accuracy_score
LABELS=['action','decision','other']


def load_three(train_path,val_path,test_path):
    parts=[]
    for path in (train_path,val_path,test_path):
        f=pd.read_csv(path,dtype=str).fillna('')
        needed={'meeting_id','text','label'}
        if not needed<=set(f.columns):raise ValueError(f'{path}: missing {needed-set(f.columns)}')
        f['label']=f['label'].str.strip().str.lower()
        if not len(f) or f[['meeting_id','text','label']].eq('').any().any():
            raise ValueError(f'{path}: missing data or empty file')
        if not set(f.label)<=set(LABELS):raise ValueError(f'{path}: unsupported label')
        parts.append(f)
    for i in range(3):
        for j in range(i+1,3):
            if set(parts[i].meeting_id)&set(parts[j].meeting_id):
                raise ValueError('Data leakage: meeting IDs overlap across splits')
    if set(parts[0].label)!=set(LABELS):raise ValueError('Training data must include all 3 labels')
    return parts


def evaluation(ytrue,ypred):
    d=classification_report(ytrue,ypred,labels=LABELS,zero_division=0,output_dict=True)
    return {'accuracy':float(accuracy_score(ytrue,ypred)),
            'macro_precision':d['macro avg']['precision'],
            'macro_recall':d['macro avg']['recall'],
            'macro_f1':d['macro avg']['f1-score'],
            'classification_report':d,
            'confusion_matrix':confusion_matrix(ytrue,ypred,labels=LABELS).tolist(),
            'label_order':LABELS}


def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2),encoding='utf-8')
