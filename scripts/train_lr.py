"""Train TF-IDF + Logistic Regression baseline on manually verified labels."""
import argparse, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from src.classification import load_splits,metrics,save_json

def run(train_path,val_path,test_path):
    train,val,test=load_splits(train_path,val_path,test_path)
    model=Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),max_features=10000,sublinear_tf=True)),
                    ('logreg',LogisticRegression(max_iter=1500,class_weight='balanced',random_state=42))])
    model.fit(train.text,train.label)
    val_report=metrics(val.label,model.predict(val.text))
    test_report=metrics(test.label,model.predict(test.text))
    save_json(Path('results/lr_metrics.json'),{'validation':val_report,'test':test_report,
            'train_count':len(train),'test_count':len(test)})
    Path('models').mkdir(exist_ok=True)
    joblib.dump(model,'models/logreg.joblib')
    test.assign(prediction=model.predict(test.text)).to_csv('results/lr_test_predictions.csv',index=False)
    print(f'LR: validation macro F1={val_report["macro_f1"]:.3f}; test macro F1={test_report["macro_f1"]:.3f}')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',default='data/annotations/train_labeled.csv')
    p.add_argument('--val',default='data/annotations/val_labeled.csv')
    p.add_argument('--test',default='data/annotations/test_labeled.csv')
    a=p.parse_args();run(a.train,a.val,a.test)
