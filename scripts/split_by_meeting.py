"""Split annotation rows into train/validation/test by meeting BEFORE labeling."""
import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

def run(source:Path,dest:Path,seed:int=42):
    df=pd.read_csv(source,dtype=str).fillna('')
    if df.meeting_id.nunique()<6:raise ValueError('Need at least six different meetings for a three-way split; 10+ preferred')
    outer=GroupShuffleSplit(test_size=.20,n_splits=1,random_state=seed)
    trval_idx,test_idx=next(outer.split(df,groups=df.meeting_id))
    trval=df.iloc[trval_idx]; test=df.iloc[test_idx]
    inner=GroupShuffleSplit(test_size=.20,n_splits=1,random_state=seed+1)
    train_idx,val_idx=next(inner.split(trval,groups=trval.meeting_id))
    groups={'train':trval.iloc[train_idx],'val':trval.iloc[val_idx],'test':test}
    for name,frame in groups.items():
        dest.mkdir(parents=True,exist_ok=True)
        frame.to_csv(dest/f'{name}_unlabeled.csv',index=False)
        print(name, len(frame), 'rows /',frame.meeting_id.nunique(),'meetings')
    assert all(not (set(groups[a].meeting_id) & set(groups[b].meeting_id)) for a,b in [('train','val'),('train','test'),('val','test')])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('data/annotations/unlabeled.csv'))
    p.add_argument('--dest',type=Path,default=Path('data/annotations'))
    a=p.parse_args();run(a.input,a.dest)
