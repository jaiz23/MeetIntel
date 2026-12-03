from pathlib import Path
import pandas as pd
import pytest
from src.annotation import contextual_turns, load_progress, progress, read_rows, save_progress


def sample():
    return pd.DataFrame([
        {'meeting_id':'case01','turn_id':'1','speaker':'John','text':'Who owns it?','label':''},
        {'meeting_id':'case01','turn_id':'2','speaker':'Sarah','text':'I will take it.','label':''},
    ])


def test_human_annotation_roundtrip(tmp_path):
    src, dst = tmp_path/'train_unlabeled.csv', tmp_path/'train_labeled.csv'
    sample().to_csv(src,index=False)
    df = load_progress(src,dst)
    df.at[1,'label']='action'
    save_progress(df,dst)
    result = load_progress(src,dst)
    assert result.iloc[1].label == 'action'
    assert progress(result)['completed'] == 1
    assert progress(result)['remaining'] == 1
    assert read_rows(src).iloc[1].label == ''  # source never overwritten


def test_reject_changed_input_file(tmp_path):
    src, dst = tmp_path/'train_unlabeled.csv',tmp_path/'train_labeled.csv'
    sample().to_csv(src,index=False)
    saved=sample()
    saved.at[0,'label']='question'
    save_progress(saved,dst)
    changed=sample()
    changed.at[0,'text']='Different sample'
    changed.to_csv(src,index=False)
    with pytest.raises(ValueError,match='does not match'):
        load_progress(src,dst)


def test_reject_invalid_label(tmp_path):
    path=tmp_path/'unlabeled.csv'
    df=sample();df.at[0,'label']='maybe';df.to_csv(path,index=False)
    with pytest.raises(ValueError, match='unexpected labels'):
        read_rows(path)


def test_context(tmp_path):
    proc=tmp_path/'processed'; proc.mkdir()
    (proc/'case01.txt').write_text('John: Who owns it?\nSarah: I will take it.\nJohn: Good.\n',encoding='utf-8')
    result,error=contextual_turns(sample().iloc[1],proc)
    assert error is None
    assert [turn.turn_id for turn in result]==[1,2,3]
    assert result[1].speaker=='Sarah'


def test_reject_non_matching_context(tmp_path):
    proc=tmp_path/'processed';proc.mkdir()
    (proc/'case01.txt').write_text('John: Who owns that?\nSarah: I will take it.\n',encoding='utf-8')
    result,error=contextual_turns(sample().iloc[0],proc)
    assert not result
    assert 'differs' in error
