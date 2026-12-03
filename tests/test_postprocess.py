"""Regression tests for conservative cross-chunk consolidation."""
from src.postprocess import finalize_results, deduplicate
from src.transcripts import parse_transcript


def test_action_duplicates_and_strong_evidence():
    turns = parse_transcript('''John: We need those blocked authentication tests rerun.
Mike: I'll rerun the blocked authentication test cases by Friday.
John: That's the dependency for beta.
Mike: I'll rerun all eleven blocked authentication cases and report pass or fail by Friday.
''')
    raw = {'summary': '', 'action_items': [
        {'task': 'Rerun blocked authentication test cases', 'owner': 'Mike', 'status': 'assigned', 'deadline': 'Friday', 'dependency': None, 'evidence_turn_ids': [2, 3]},
        {'task': 'Rerun all eleven blocked authentication cases and report pass or fail', 'owner': 'Mike', 'status': 'assigned', 'deadline': 'Friday', 'dependency': None, 'evidence_turn_ids': [2, 4]},
    ], 'decisions': [], 'open_questions': []}
    result = finalize_results(raw, turns)
    assert len(result['action_items']) == 1
    assert result['action_items'][0]['owner'] == 'Mike'
    assert result['action_items'][0]['deadline'] == 'Friday'
    assert set(result['action_items'][0]['evidence_turn_ids']) <= {2, 4}


def test_questions_resolved_by_explicit_next_turn_answer():
    turns = parse_transcript('''Emma: Are we willing to ship with a known critical accessibility defect?
John: No. Confirmed: a critical keyboard navigation blocker prevents beta release.
Emma: Who approves emergency changes after freeze?
Alex: That is still pending review.
''')
    raw = {'summary': '', 'action_items': [], 'decisions': [], 'open_questions': [
        {'question': 'Are we willing to ship with a known critical accessibility defect?', 'evidence_turn_ids': [1]},
        {'question': 'Who approves emergency changes after freeze?', 'evidence_turn_ids': [3, 4]},
    ]}
    result = finalize_results(raw, turns)
    assert len(result['open_questions']) == 1
    assert 'emergency' in result['open_questions'][0]['question'].lower()


def test_rejects_unowned_discussion_and_keeps_conditional_commitment():
    turns = parse_transcript('''John: Confirmed: feature freeze is December 7.
Emma: Let's check whether a migration is needed.
Sarah: I'll triage any confirmed security defects within a business day of Daniel reporting them.
''')
    raw = {'summary': '', 'action_items': [
        {'task': 'Freeze feature changes', 'owner': None, 'status': 'unverified', 'deadline': 'December 7', 'evidence_turn_ids': [1]},
        {'task': 'Check whether migration is needed', 'owner': None, 'status': 'unverified', 'deadline': None, 'evidence_turn_ids': [2]},
        {'task': 'Triage confirmed security defects', 'owner': 'Sarah', 'status': 'unverified', 'deadline': 'within one business day', 'evidence_turn_ids': [3]},
    ], 'decisions': [], 'open_questions': []}
    cleaned = finalize_results(raw, turns)
    assert len(cleaned['action_items']) == 1
    assert cleaned['action_items'][0]['owner'] == 'Sarah'
    assert cleaned['action_items'][0]['status'] == 'committed'


def test_different_tasks_from_same_turn_not_accidentally_merged():
    rows = [
        {'task':'Publish the escalation playbook','owner':'Olivia','evidence_turn_ids':[1]},
        {'task':'Train the five pilot agents','owner':'Olivia','evidence_turn_ids':[1]},
    ]
    assert len(deduplicate(rows, 'task')) == 2
