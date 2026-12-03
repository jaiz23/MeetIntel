import csv,json
from pathlib import Path
import pytest
from scripts.prepare_zarn_benchmark import convert_row,prepare
from scripts.review_zarn_benchmark import make_review
from scripts.score_zarn_review import run as score_review
from scripts.prepare_ami_classification import convert,check_disjoint
from src.ami_experiment import load_three,evaluation


def test_zarn_conversion(tmp_path):
    row={'example_id':'demo_1','benchmark_split':'validation','meeting_context':{'meeting_date':'2026-11-25'},
         'transcript':[{'speaker':'Sam','text':'I will fix the login bug by Friday.'},
                       {'speaker':'Lee','text':'We agreed to use email login.'}],
         'reference_action_items':[{'task':'Fix login bug','owner':'Sam','due_date':'Friday'}],
         'reference_decisions':[{'decision':'Use email login.'}],
         'open_questions':['Who deploys?']}
    text,gold=convert_row(row)
    assert 'Sam: I will fix' in text and len(gold['action_items'])==1
    inp=tmp_path/'example.jsonl'
    inp.write_text(json.dumps(row)+'\n',encoding='utf-8')
    manifest=prepare(inp,tmp_path/'zarn'/'validation','validation',1)
    assert manifest['examples']==1
    assert (tmp_path/'zarn'/'validation'/'gold'/'demo_1.json').is_file()


def test_adjudicated_metrics_only_after_review(tmp_path):
    base=tmp_path/'zarn'/'validation'
    gdir=base/'gold';pdir=base/'predictions'
    gdir.mkdir(parents=True);pdir.mkdir(parents=True)
    gold={'action_items':[{'task':'Fix login bug','owner':'Sam','due_date':'Friday'}],
          'decisions':[{'decision':'Use email login.'}],'open_questions':[]}
    pred={'action_items':[{'task':'Fix login bug','owner':'Sam','deadline':'Friday'}],
          'decisions':[{'decision':'Use email login.'}],'open_questions':[]}
    (gdir/'demo.json').write_text(json.dumps(gold));(pdir/'demo.json').write_text(json.dumps(pred))
    output=make_review(tmp_path/'zarn','validation')
    with pytest.raises(ValueError,match='review EVERY row'):
        score_review(tmp_path/'zarn','validation')
    with output.open(newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==2
    for row in rows:row['manual_match_yes_no']='yes'
    with output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    report=score_review(tmp_path/'zarn','validation')
    assert report['metrics']['action']['f1']==1.0
    assert report['metrics']['action']['owner_accuracy_on_matched_actions']==1.0
    assert report['metrics']['decision']['f1']==1.0


def test_ami_mapping_not_equivalent_to_four_class():
    raw=[{'zone':'action_item','importance':1,'sentence_text':'I will write the report tomorrow',
          'note_id':'a','sentence_id':1,'speaker':'A'},
         {'zone':'decision','importance':1,'sentence_text':'We agreed to defer the release',
          'note_id':'a','sentence_id':2,'speaker':'B'},
         {'zone':'discussion','importance':0,'sentence_text':'Can you explain the plan now',
          'note_id':'a','sentence_id':3,'speaker':'A'},
         {'zone':'action_item','importance':0,'sentence_text':'Yes',
          'note_id':'a','sentence_id':4,'speaker':'A'}]
    result,counts=convert(raw,10)
    assert set(r['label'] for r in result)=={'action','decision','other'}
    assert 'question' not in counts
    assert all(r['annotation_caveat'] for r in result)


def test_ami_disjoint_enforced():
    with pytest.raises(ValueError,match='leakage'):
        check_disjoint({'train':[{'meeting_id':'a'}],'test':[{'meeting_id':'a'}]})


def test_three_class_validation(tmp_path):
    def write(name, meeting):
        fp=tmp_path/f'{name}.csv'
        fp.write_text('meeting_id,text,label\n'+
                      f'{meeting},I will ship it,action\n'+
                      f'{meeting},We decided today,decision\n'+
                      f'{meeting},This is the status,other\n')
        return fp
    files=[write('train','t'),write('val','v'),write('test','e')]
    tr,val,te=load_three(*files)
    assert len(tr)==3 and len(val)==3 and len(te)==3
    assert evaluation(tr.label,tr.label)['macro_f1']==1
