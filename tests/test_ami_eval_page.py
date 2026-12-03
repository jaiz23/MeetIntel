"""Offline tests for the dashboard data loaders; no Streamlit/Ollama needed."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.model_eval_page import (
    build_class_table, build_comparison_table, load_metrics, read_classification_metrics,
)


def payload(accuracy, precision, recall, f1, nested=False):
    cm = [[44, 2, 6], [19, 46, 15], [21, 15, 44]]
    core = {
        'accuracy': accuracy, 'macro_precision': precision,
        'macro_recall': recall, 'macro_f1': f1,
        'confusion_matrix': cm, 'label_order': ['action', 'decision', 'other'],
        'classification_report': {
            'action': {'precision': 44/84, 'recall': 44/52, 'f1-score': 88/136, 'support': 52},
            'decision': {'precision': 46/63, 'recall': 46/80, 'f1-score': 92/143, 'support': 80},
            'other': {'precision': 44/65, 'recall': 44/80, 'f1-score': 88/145, 'support': 80},
        },
    }
    return {'test_count': 212, 'test': core} if nested else {'n_examples': 212, **core}


class TestAmiModelDashboard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'results/ami_qwen_fewshot').mkdir(parents=True)
        self.save('ami_lr_metrics.json', payload(.6745283, .6906266, .6855769, .681997, True))
        self.save('ami_distilbert_metrics.json', payload(.7735849, .778605, .788782, .772224, True))
        self.save('ami_qwen_fewshot/ami_qwen_fewshot_test_3shot_metrics.json',
                  payload(.6321, .6436, .6571, .6324))

    def save(self, rel, obj):
        (self.root / 'results' / rel).write_text(json.dumps(obj))

    def test_three_models_load_and_chart(self):
        result = read_classification_metrics(self.root)
        self.assertEqual(list(result), ['Logistic Regression', 'DistilBERT', 'Qwen2.5 (few-shot)'])
        table = build_comparison_table(result)
        self.assertEqual(table['Macro-F1 (%)'].tolist(), [68.2, 77.22, 63.24])
        self.assertEqual(result['Qwen2.5 (few-shot)']['count'], 212)
        rows = build_class_table(result['Qwen2.5 (few-shot)'])
        self.assertEqual(rows['Class'].tolist(), ['Action', 'Decision', 'Other'])

    def test_missing_file_does_not_invent_scores(self):
        (self.root / 'results/ami_distilbert_metrics.json').unlink()
        self.assertNotIn('DistilBERT', read_classification_metrics(self.root))

    def test_corrupt_or_invalid_scores_rejected(self):
        path = self.root / 'results/ami_qwen_metrics.json'
        path.write_text('not valid json')
        self.assertIsNone(load_metrics(path))
        path.write_text(json.dumps(payload(.8, .7, 5, .6)))
        self.assertIsNone(load_metrics(path))

    def test_sentence_to_remove_not_in_dashboard(self):
        source = (Path(__file__).resolve().parents[1] / 'src/model_eval_page.py').read_text()
        self.assertNotIn('AMI labels were derived from links to human-authored meeting summaries', source)


if __name__ == '__main__':
    unittest.main()
