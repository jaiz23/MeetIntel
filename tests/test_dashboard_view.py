import json
from pathlib import Path

from src.dashboard_view import action_table, decision_table, evidence_lines, read_test_metrics
from src.transcripts import parse_transcript


def test_action_view_keeps_only_user_columns():
    raw = [{'owner': 'Sarah', 'task': 'Fix login', 'deadline': None,
            'dependency': 'Staging ready', 'evidence_turn_ids': [2],
            'evidence_id_valid': True, 'status': 'assigned'}]
    assert action_table(raw) == [{'Owner': 'Sarah', 'Task': 'Fix login', 'Due date': '—'}]
    assert len(raw[0]) == 7  # full raw records still have all fields


def test_missing_owner_rendered_readably():
    assert action_table([{'owner': None, 'task': 'Check deployment'}])[0]['Owner'] == 'Unassigned'


def test_decisions_keep_status_visible():
    raw = [{'decision': 'Use email only', 'status': 'confirmed', 'evidence_turn_ids': [4]}]
    assert decision_table(raw) == [{'Decision or proposal': 'Use email only', 'Status': 'Confirmed'}]


def test_evidence_is_taken_from_original_transcript_not_model_quote():
    turns = parse_transcript('Emma: Please fix it.\nSarah: I will do it Monday.')
    item = {'evidence_turn_ids': [2, 2, 999, True],
            'evidence': ['[2] Sarah: MODEL-INVENTED QUOTE']}
    assert evidence_lines(item, turns) == ['[2] Sarah: I will do it Monday.']


def test_missing_metrics_do_not_create_fake_scores(tmp_path):
    assert read_test_metrics(tmp_path) == []
    results = tmp_path / 'results'
    results.mkdir()
    (results / 'lr_metrics.json').write_text(json.dumps({
        'test': {'accuracy': 0.8, 'macro_precision': 0.7,
                 'macro_recall': 0.65, 'macro_f1': 0.674}}))
    rows = read_test_metrics(tmp_path)
    assert len(rows) == 1
    assert rows[0]['Macro F1'] == 67.4


def test_detail_view_only_uses_real_classification_reports(tmp_path):
    from src.dashboard_view import read_classification_details
    assert read_classification_details(tmp_path) == {}
    results = tmp_path / 'results'
    results.mkdir()
    (results / 'lr_metrics.json').write_text(json.dumps({
        'test_count': 4,
        'test': {
            'label_order': ['action', 'decision'],
            'confusion_matrix': [[2, 0], [1, 1]],
            'classification_report': {
                'action': {'precision': 0.6667, 'recall': 1.0, 'f1-score': 0.8, 'support': 2},
                'decision': {'precision': 1.0, 'recall': 0.5, 'f1-score': 0.6667, 'support': 2},
            },
        },
    }))
    details = read_classification_details(tmp_path)
    assert list(details) == ['TF-IDF + Logistic Regression']
    assert details['TF-IDF + Logistic Regression']['confusion_matrix'] == [[2, 0], [1, 1]]
    assert details['TF-IDF + Logistic Regression']['test_count'] == 4


def test_extraction_view_requires_grounded_score_file(tmp_path):
    from src.dashboard_view import read_extraction_metrics
    assert read_extraction_metrics(tmp_path) is None
    results = tmp_path / 'results'
    results.mkdir()
    metric_path = results / 'extraction_metrics.json'
    metric_path.write_text(json.dumps({
        'actions_micro': {'precision': 0.5, 'recall': 0.6, 'f1': 0.545,
                          'matched_owner_accuracy': 1.0},
        'decisions_micro': {'precision': 0.75, 'recall': 0.9, 'f1': 0.82},
        'note': 'Strict lexical matching',
    }))
    assert read_extraction_metrics(tmp_path)['actions_micro']['precision'] == 0.5
    metric_path.write_text(json.dumps({
        'actions_micro': {'precision': 1.2, 'recall': 0.6, 'f1': 0.7},
        'decisions_micro': {'precision': 0.75, 'recall': 0.9, 'f1': 0.82},
    }))
    assert read_extraction_metrics(tmp_path) is None
