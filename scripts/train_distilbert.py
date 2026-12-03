"""Fine-tune DistilBERT using a small PyTorch loop, compatible with Apple MPS.
Use only reviewed labels and meeting-disjoint train/val/test CSVs.
"""
from __future__ import annotations
import argparse, random, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.classification import LABELS,load_splits,metrics,save_json

BASE='distilbert-base-uncased'
ID_TO_LABEL={i:s for i,s in enumerate(LABELS)}
LABEL_TO_ID={s:i for i,s in ID_TO_LABEL.items()}

class Utterances(Dataset):
    def __init__(self,frame):
        self.texts=frame.text.tolist()
        self.labels=[LABEL_TO_ID[s] for s in frame.label]
    def __len__(self):return len(self.texts)
    def __getitem__(self,index):return self.texts[index],self.labels[index]

def make_collator(tokenizer,max_len):
    def collate(rows):
        texts,labels=zip(*rows)
        enc=tokenizer(list(texts),padding=True,truncation=True,max_length=max_len,return_tensors='pt')
        enc['labels']=torch.tensor(labels,dtype=torch.long)
        return enc
    return collate

def evaluate(model, loader, device):
    model.eval();golds=[];preds=[]
    with torch.inference_mode():
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()}
            output=model(**batch)
            golds.extend(batch['labels'].cpu().tolist())
            preds.extend(output.logits.argmax(dim=-1).cpu().tolist())
    return [ID_TO_LABEL[i] for i in golds],[ID_TO_LABEL[i] for i in preds]

def run(train_path,val_path,test_path,out_dir,epochs=3,batch_size=4,lr=2e-5,max_len=128):
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    train,val,test=load_splits(train_path,val_path,test_path)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('Training device:',device)
    tokenizer=AutoTokenizer.from_pretrained(BASE)
    model=AutoModelForSequenceClassification.from_pretrained(BASE,num_labels=len(LABELS),
                      id2label=ID_TO_LABEL,label2id=LABEL_TO_ID).to(device)
    collate=make_collator(tokenizer,max_len)
    train_loader=DataLoader(Utterances(train),batch_size=batch_size,shuffle=True,collate_fn=collate)
    val_loader=DataLoader(Utterances(val),batch_size=batch_size,shuffle=False,collate_fn=collate)
    test_loader=DataLoader(Utterances(test),batch_size=batch_size,shuffle=False,collate_fn=collate)
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr)
    out_dir=Path(out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    best=-1;hist=[]
    for epoch in range(epochs):
        model.train();losses=[]
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            batch={k:v.to(device) for k,v in batch.items()}
            out=model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step();losses.append(out.loss.item())
        val_gold,val_pred=evaluate(model,val_loader,device)
        score=metrics(val_gold,val_pred)
        mean_loss=float(np.mean(losses))
        hist.append({'epoch':epoch+1,'train_loss':mean_loss,'val_macro_f1':score['macro_f1']})
        print(f'Epoch {epoch+1}: train loss={mean_loss:.3f}, val macro-F1={score["macro_f1"]:.3f}')
        if score['macro_f1']>best:
            best=score['macro_f1'];model.save_pretrained(out_dir);tokenizer.save_pretrained(out_dir)
    # Evaluate only best-validation checkpoint on held-out test set.
    del model
    if device.type=='mps': torch.mps.empty_cache()
    model=AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    test_gold,test_pred=evaluate(model,test_loader,device)
    test_report=metrics(test_gold,test_pred)
    save_json(Path('results/distilbert_metrics.json'),
              {'model':BASE,'device':str(device),'best_validation_macro_f1':best,
               'training_history':hist,'test':test_report,'train_count':len(train),'test_count':len(test)})
    test.assign(prediction=test_pred).to_csv('results/distilbert_test_predictions.csv',index=False)
    print(f'DistilBERT test macro F1: {test_report["macro_f1"]:.3f}. Saved model: {out_dir}')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--train',default='data/annotations/train_labeled.csv')
    p.add_argument('--val',default='data/annotations/val_labeled.csv')
    p.add_argument('--test',default='data/annotations/test_labeled.csv')
    p.add_argument('--out',default='models/distilbert')
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--batch-size',type=int,default=4)
    a=p.parse_args();run(a.train,a.val,a.test,a.out,a.epochs,a.batch_size)
