"""Fine-tune DistilBERT on summary-linked AMI 3-class data; Apple MPS supported."""
from __future__ import annotations
import argparse,sys,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from src.ami_experiment import LABELS,load_three,evaluation,write_json

ID2LAB=dict(enumerate(LABELS)); LAB2ID={s:i for i,s in ID2LAB.items()}
BASE='distilbert-base-uncased'

class Rows(Dataset):
    def __init__(self,df):self.texts=df.text.tolist();self.labels=[LAB2ID[x] for x in df.label]
    def __len__(self):return len(self.texts)
    def __getitem__(self,i):return self.texts[i],self.labels[i]


def collator(tokenizer):
    def collate(rows):
        xs,ys=zip(*rows)
        b=tokenizer(list(xs),padding=True,truncation=True,max_length=128,return_tensors='pt')
        b['labels']=torch.tensor(ys,dtype=torch.long)
        return b
    return collate


def predictions(model,loader,device):
    model.eval();ytrue=[];ypred=[]
    with torch.inference_mode():
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()}
            logits=model(**batch).logits
            ytrue.extend(ID2LAB[x] for x in batch['labels'].cpu().tolist())
            ypred.extend(ID2LAB[x] for x in logits.argmax(-1).cpu().tolist())
    return ytrue,ypred


def main():
    p=argparse.ArgumentParser(description=__doc__)
    base=Path('data/benchmarks/ami_classification')
    p.add_argument('--train',type=Path,default=base/'train.csv')
    p.add_argument('--val',type=Path,default=base/'validation.csv')
    p.add_argument('--test',type=Path,default=base/'test.csv')
    p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--out',type=Path,default=Path('models/ami_distilbert'))
    args=p.parse_args()
    if args.epochs<1 or args.batch_size<1:p.error('Positive --epochs and --batch-size required')
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    tr,va,te=load_three(args.train,args.val,args.test)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print('Training device:',device)
    tok=AutoTokenizer.from_pretrained(BASE)
    model=AutoModelForSequenceClassification.from_pretrained(BASE,num_labels=3,
                    id2label=ID2LAB,label2id=LAB2ID).to(device)
    collate=collator(tok)
    loader=lambda f,sh:DataLoader(Rows(f),batch_size=args.batch_size,shuffle=sh,collate_fn=collate)
    trl,val,test=loader(tr,True),loader(va,False),loader(te,False)
    optim=torch.optim.AdamW(model.parameters(),lr=2e-5)
    best=-1.0;history=[]
    args.out.mkdir(parents=True,exist_ok=True)
    for epoch in range(args.epochs):
        model.train();losses=[]
        for batch in trl:
            batch={k:v.to(device) for k,v in batch.items()}
            optim.zero_grad(set_to_none=True)
            res=model(**batch);res.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optim.step();losses.append(float(res.loss.item()))
        y,pred=predictions(model,val,device)
        m=evaluation(y,pred)
        history.append({'epoch':epoch+1,'train_loss':float(np.mean(losses)),
                        'val_macro_f1':m['macro_f1']})
        print(f'Epoch {epoch+1}: validation macro-F1={m["macro_f1"]:.3f}',flush=True)
        if m['macro_f1']>best:
            best=m['macro_f1'];model.save_pretrained(args.out);tok.save_pretrained(args.out)
    del model
    if device.type=='mps':torch.mps.empty_cache()
    model=AutoModelForSequenceClassification.from_pretrained(args.out).to(device)
    yt,yp=predictions(model,test,device)
    report={'experiment':'AMI-derived 3-class summary-linked classification',
            'note':'No question class; summary-link-derived labels are not full utterance-intent ground truth.',
            'model':BASE,'device':str(device),'train_count':len(tr),'test_count':len(te),
            'best_validation_macro_f1':best,'training_history':history,'test':evaluation(yt,yp)}
    write_json('results/ami_distilbert_metrics.json',report)
    print('Test macro-F1:',round(report['test']['macro_f1'],4))

if __name__=='__main__':main()
