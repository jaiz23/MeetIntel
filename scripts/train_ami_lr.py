"""3-class AMI summary-linked baseline (separate from QMSum 4-class experiment)."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from src.ami_experiment import load_three,evaluation,write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    base=Path('data/benchmarks/ami_classification')
    p.add_argument('--train',type=Path,default=base/'train.csv')
    p.add_argument('--val',type=Path,default=base/'validation.csv')
    p.add_argument('--test',type=Path,default=base/'test.csv')
    args=p.parse_args()
    tr,va,te=load_three(args.train,args.val,args.test)
    model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,max_features=10000),
                        LogisticRegression(max_iter=1200,class_weight='balanced',random_state=42))
    model.fit(tr.text,tr.label)
    report={'experiment':'AMI-derived 3-class summary-linked classification',
            'note':'No question class; not directly comparable to QMSum 4-class labels.',
            'train_count':len(tr),'validation_count':len(va),'test_count':len(te),
            'validation':evaluation(va.label,model.predict(va.text)),
            'test':evaluation(te.label,model.predict(te.text))}
    Path('models').mkdir(exist_ok=True)
    joblib.dump(model,'models/ami_logreg.joblib')
    write_json('results/ami_lr_metrics.json',report)
    print('Validation macro-F1:',round(report['validation']['macro_f1'],4))
    print('Test macro-F1:',round(report['test']['macro_f1'],4))

if __name__=='__main__':main()
