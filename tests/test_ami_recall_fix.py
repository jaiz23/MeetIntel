"""Run with: python -m pytest tests/test_ami_recall_fix.py -q"""
from src.transcripts import parse_transcript
from src.postprocess import _FUTURE_COMMITMENT, finalize_results
from src.extraction import _audit_chunks


def test_colloquial_group_commitment_becomes_audit_candidate():
    turns = parse_transcript('''A: Next meeting we will discuss functional design.
B: We need everyone to prepare their own work.
C: Okay, we can discuss it later.
B: So we're all gonna go off and do our individual things.
B: Then we'll come back and liaise again.
C: Yeah.
''')
    assert _FUTURE_COMMITMENT.search(turns[3].text)
    audit = _audit_chunks(turns, [], [])
    audited_ids = {t.turn_id for chunk in audit for t in chunk}
    assert 4 in audited_ids


def test_answered_currency_conversion_is_not_unowned_task():
    turns = parse_transcript('''B: We've got a selling price at twenty five Euros.
C: That's approximately seventeen Pounds.
B: Okay.\n''')
    raw = {'action_items': [{
        'task': 'Determine the selling price in Pounds',
        'owner': None,
        'status': 'unverified',
        'evidence_turn_ids': [1, 2, 3],
    }], 'decisions': [], 'open_questions': []}
    cleaned = finalize_results(raw, turns)
    assert cleaned['action_items'] == []


def test_concrete_unowned_team_commitment_can_be_retained():
    turns = parse_transcript('''B: We're all gonna prepare the functional design materials for the next meeting.
C: Okay.
''')
    raw = {'action_items': [{
        'task': 'Prepare functional design materials for the next meeting',
        'owner': None,
        'status': 'unverified',
        'evidence_turn_ids': [1],
    }], 'decisions': [], 'open_questions': []}
    cleaned = finalize_results(raw, turns)
    assert len(cleaned['action_items']) == 1
