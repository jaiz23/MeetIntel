import json
from pathlib import Path
import pytest
from src.transcripts import parse_transcript,chunk_turns,render_turns
from src.extraction import analyze_transcript,_normalize,_deduplicate
from scripts.prepare_qmsum import run as prep_qmsum
from scripts.make_labels_csv import run as make_labels
from scripts.split_by_meeting import run as split

def test_turn_parsing_and_chunking():
    text='Sarah: I will finish it.\nJohn: Great.\n  by Friday\nMike: Who owns testing?'
    turns=parse_transcript(text)
    assert len(turns)==3
    assert turns[1].text=='Great. by Friday'
    chunks=chunk_turns(turns,max_chars=200,overlap_turns=1)
    assert len(chunks)>=1
    assert '[1] Sarah' in render_turns(turns)

def test_validation_evidence():
    val=_normalize({'summary':'s','action_items':[{'task':'Finish API','owner':'Sarah','deadline':'Friday','status':'committed','evidence_turn_ids':[1,5]}],
                    'decisions':[],'open_questions':[]},{1,2})
    assert val['action_items'][0]['evidence_turn_ids']==[1]
    assert val['action_items'][0]['evidence_id_valid']

def test_dedup():
    rows=[{'task':'Finish API','owner':'Sarah','deadline':None,'dependency':None,'evidence_turn_ids':[1]},
          {'task':'Finish API!','owner':'Sarah','deadline':'Friday','dependency':None,'evidence_turn_ids':[2]}]
    out=_deduplicate(rows,'task')
    assert len(out)==1 and out[0]['deadline']=='Friday' and out[0]['evidence_turn_ids']==[1,2]

def test_qmsum_converts_and_splits(tmp_path):
    raw=tmp_path/'raw'/'data'/'ALL';raw.mkdir(parents=True)
    meetings=[]
    for i in range(9):
        meetings.append({'meeting_id':f'm{i:02}', 'meeting_transcripts':[
            {'speaker':'Sarah','content':'I will finish testing on Friday.'},
            {'speaker':'Mike','content':'Should we proceed with PostgreSQL?'}]})
    (raw/'train.json').write_text(json.dumps(meetings))
    out=tmp_path/'processed'
    stats=prep_qmsum(tmp_path/'raw',out)
    assert stats['meetings']==9
    csvpath=tmp_path/'annotations'/'unlabeled.csv'
    rows=make_labels(out,csvpath,limit=20,per_meeting=3)
    assert len(rows)==18
    split(csvpath,tmp_path/'annotations')
    assert (tmp_path/'annotations'/'test_unlabeled.csv').exists()
