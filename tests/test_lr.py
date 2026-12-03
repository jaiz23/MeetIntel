from pathlib import Path
import pandas as pd
from scripts.train_lr import run

def test_training_baseline_smoke(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    texts={
      'action':['I will implement the API','Sarah will finish testing','Please build the dashboard','I will write a report'],
      'decision':['We decided to use Postgres','We agreed to deploy on AWS','The team has chosen Python','We selected FastAPI'],
      'question':['Who will test it?','When does deployment start?','Can you explain the bug?','What is the deadline?'],
      'other':['The design was discussed','The tests are running','Thanks everyone','We had a good meeting']}
    for split in ('train','val','test'):
        rows=[]
        for j,(label,utterances) in enumerate(texts.items()):
            for i,t in enumerate(utterances):
                rows.append({'meeting_id':f'{split}_meeting_{i%2}', 'text':t + ' '+split,'label':label})
        pd.DataFrame(rows).to_csv(f'{split}.csv',index=False)
    run('train.csv','val.csv','test.csv')
    assert Path('models/logreg.joblib').exists()
    assert Path('results/lr_metrics.json').exists()
