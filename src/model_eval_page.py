"""MeetIntel evaluation dashboard: same 212-example AMI classification test.

Loads results from training/evaluation scripts, never supplies invented model scores.
Use via render_model_evaluation(ROOT) in app.py's evaluation_page().
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

LABELS = ('action', 'decision', 'other')
FIELDS = ('accuracy', 'macro_precision', 'macro_recall', 'macro_f1')
MODEL_FILES = (
    ('Logistic Regression', Path('results/ami_lr_metrics.json')),
    ('DistilBERT', Path('results/ami_distilbert_metrics.json')),
    ('Qwen2.5 (few-shot)', Path('results/ami_qwen_fewshot/ami_qwen_fewshot_test_3shot_metrics.json')),
)
ZERO_SHOT = Path('results/ami_qwen_metrics.json')
FEW_SHOT_VAL = Path('results/ami_qwen_fewshot/ami_qwen_fewshot_validation_3shot_metrics.json')


def _metrics_dict(payload: dict, *, source: Path) -> dict | None:
    """Normalize old classifier reports and newer Qwen flat reports."""
    record = payload.get('test', payload)
    if not isinstance(record, dict):
        return None
    if any(type(record.get(key)) not in (float, int) or
           not math.isfinite(record[key]) or not (0 <= record[key] <= 1)
           for key in FIELDS):
        return None

    classes = record.get('classification_report') or {}
    if not isinstance(classes, dict):
        classes = {}
    label_order = record.get('label_order') or record.get('labels') or list(LABELS)
    if list(label_order) != list(LABELS):
        return None
    cm = record.get('confusion_matrix')
    if cm is not None and (not isinstance(cm, list) or len(cm) != 3 or
                           any(not isinstance(r, list) or len(r) != 3 or
                               any(type(x) is not int or x < 0 for x in r) for r in cm)):
        return None

    n = (payload.get('test_count') or record.get('n_test_examples') or
         record.get('n_examples') or payload.get('n_examples'))
    if n is None and isinstance(classes.get('macro avg'), dict):
        n = classes['macro avg'].get('support')
    if n is None and cm is not None:
        n = sum(sum(row) for row in cm)
    try:
        n = int(n) if n is not None else None
    except (ValueError, TypeError):
        return None
    if n is not None and (n <= 0 or (cm is not None and sum(sum(row) for row in cm) != n)):
        return None

    return {
        'source': str(source),
        'metrics': {key: float(record[key]) for key in FIELDS},
        'count': n,
        'classification_report': classes,
        'confusion_matrix': cm,
        'label_order': list(label_order),
        'training_history': payload.get('training_history', []),
    }


def load_metrics(path: Path) -> dict | None:
    """Read a real saved metrics file. Missing/invalid files return None."""
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(payload, dict):
            return None
        return _metrics_dict(payload, source=path)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return None


def read_classification_metrics(root: Path | str) -> dict[str, dict]:
    root = Path(root)
    found = {}
    for name, filename in MODEL_FILES:
        report = load_metrics(root / filename)
        if report is not None:
            found[name] = report
    return found


def build_comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, _ in MODEL_FILES:
        if name not in results:
            continue
        metrics = results[name]['metrics']
        rows.append({
            'Model': name,
            'Accuracy (%)': round(100 * metrics['accuracy'], 2),
            'Precision (%)': round(100 * metrics['macro_precision'], 2),
            'Recall (%)': round(100 * metrics['macro_recall'], 2),
            'Macro-F1 (%)': round(100 * metrics['macro_f1'], 2),
        })
    return pd.DataFrame(rows)


def build_class_table(result: dict) -> pd.DataFrame:
    items = []
    for name in LABELS:
        stats = result['classification_report'].get(name) or {}
        if not isinstance(stats, dict):
            continue
        if any(type(stats.get(k)) not in (int, float) for k in ('precision', 'recall', 'f1-score', 'support')):
            continue
        items.append({
            'Class': name.title(),
            'Precision (%)': round(stats['precision'] * 100, 2),
            'Recall (%)': round(stats['recall'] * 100, 2),
            'F1 (%)': round(stats['f1-score'] * 100, 2),
            'Support': int(stats['support']),
        })
    return pd.DataFrame(items)


def read_qwen_comparisons(root: str | Path) -> pd.DataFrame:
    """Optional historic Qwen v1/v2.1 candidate counts, not AMI classification scores."""
    folder = Path(root) / 'results/qwen_v21_validation'
    rows = []
    if not folder.is_dir():
        return pd.DataFrame()
    for path in sorted(folder.glob('*_v1.json')):
        stem = path.stem.removesuffix('_v1')
        alternative = folder / f'{stem}_v2.json'
        if not alternative.is_file():
            continue
        try:
            a = json.loads(path.read_text(encoding='utf-8'))
            b = json.loads(alternative.read_text(encoding='utf-8'))
            def counts(payload):
                actions = payload.get('action_items') or []
                decisions = payload.get('decisions') or []
                if not isinstance(actions, list) or not isinstance(decisions, list):
                    raise ValueError('Bad extraction format')
                confirmed = sum(1 for d in decisions if isinstance(d, dict) and d.get('status') == 'confirmed')
                return len(actions), confirmed, len(decisions) - confirmed
            a1, a2, a3 = counts(a)
            b1, b2, b3 = counts(b)
            rows.append({'Meeting': stem, 'v1 actions': a1, 'v2.1 actions': b1,
                         'v1 confirmed decisions': a2, 'v2.1 confirmed decisions': b2,
                         'v1 proposals': a3, 'v2.1 proposals': b3})
        except (OSError, json.JSONDecodeError, ValueError, TypeError, AttributeError):
            continue
    return pd.DataFrame(rows)


def _pct(value: float) -> str:
    return f'{100 * value:.2f}%'


def render_model_evaluation(root: str | Path = '.') -> None:
    """Render AMI 3-way comparison while leaving Meeting analyzer unchanged."""
    import streamlit as st

    root = Path(root)
    models = read_classification_metrics(root)
    zero = load_metrics(root / ZERO_SHOT)
    val = load_metrics(root / FEW_SHOT_VAL)
    st.title('Model evaluation')
    st.caption('AMI held-out test · 212 meeting-dialogue examples · Action / Decision / Other')

    missing = [name for name, _ in MODEL_FILES if name not in models]
    if missing:
        st.warning('Missing saved test metrics for: ' + ', '.join(missing))
        with st.expander('Expected result files'):
            for name, rel in MODEL_FILES:
                st.write(f'{name}: `{rel}`')
        if not models:
            return

    distinct_counts = {r['count'] for r in models.values() if r['count'] is not None}
    if len(distinct_counts) > 1 or (distinct_counts and distinct_counts != {212}):
        st.warning('The saved model reports do not all show 212 test examples. Verify the same AMI split was used.')

    best_model = max(models, key=lambda key: models[key]['metrics']['macro_f1'])
    best_score = models[best_model]['metrics']['macro_f1']
    qwen = models.get('Qwen2.5 (few-shot)')
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Best macro-F1', _pct(best_score))
    c2.metric('Best model', best_model)
    c3.metric('Qwen macro-F1', _pct(qwen['metrics']['macro_f1']) if qwen else '—')
    c4.metric('Test examples', str(next(iter(distinct_counts))) if len(distinct_counts) == 1 else '—')

    overview, breakdown, prompting = st.tabs([
        'Three-model comparison', 'Class-level results', 'Qwen prompting'
    ])

    with overview:
        st.subheader('Held-out AMI classification results')
        summary = build_comparison_table(models)
        if not summary.empty:
            st.dataframe(summary, hide_index=True, use_container_width=True)
            chart = summary.set_index('Model')[['Macro-F1 (%)']]
            st.markdown('**Macro-F1 comparison (%)**')
            st.bar_chart(chart, y_label='Macro-F1 (%)', use_container_width=True)
        st.caption('Accuracy, macro-precision, macro-recall and macro-F1 are all calculated on the AMI test split.')

    with breakdown:
        st.subheader('Performance by class')
        choice = st.selectbox('Select model', list(models), index=list(models).index(best_model),
                              key='ami_three_model_details')
        report = models[choice]
        table = build_class_table(report)
        if not table.empty:
            st.dataframe(table, hide_index=True, use_container_width=True)
            st.bar_chart(table.set_index('Class')[['F1 (%)']], y_label='Class F1 (%)', use_container_width=True)
        if report['confusion_matrix'] is not None:
            st.markdown('**Confusion matrix**')
            cm = pd.DataFrame(report['confusion_matrix'],
                              index=[f'Actual {label.title()}' for label in LABELS],
                              columns=[f'Predicted {label.title()}' for label in LABELS])
            st.dataframe(cm, use_container_width=True)
            st.caption('Rows: actual labels. Columns: predicted labels.')
        if choice == 'DistilBERT' and report.get('training_history'):
            history = pd.DataFrame(report['training_history'])
            if {'epoch', 'val_macro_f1'}.issubset(history.columns):
                st.markdown('**DistilBERT validation macro-F1 by epoch**')
                st.line_chart(history.set_index('epoch')[['val_macro_f1']] * 100,
                              y_label='Macro-F1 (%)', use_container_width=True)

    with prompting:
        st.subheader('Qwen2.5: zero-shot vs few-shot')
        if qwen and zero:
            before, after = zero['metrics']['macro_f1'], qwen['metrics']['macro_f1']
            a, b, c = st.columns(3)
            a.metric('Zero-shot macro-F1', _pct(before))
            b.metric('Few-shot macro-F1', _pct(after))
            c.metric('Change', f'{100 * (after - before):+.2f} percentage points')
            records = [
                {'Prompting': 'Zero-shot', **{field: zero['metrics'][field] * 100 for field in FIELDS}},
                {'Prompting': 'Few-shot (3/class)', **{field: qwen['metrics'][field] * 100 for field in FIELDS}},
            ]
            rename = {'accuracy': 'Accuracy (%)', 'macro_precision': 'Precision (%)',
                      'macro_recall': 'Recall (%)', 'macro_f1': 'Macro-F1 (%)'}
            variant_df = pd.DataFrame(records).rename(columns=rename)
            st.dataframe(variant_df, hide_index=True, use_container_width=True)
            st.bar_chart(variant_df.set_index('Prompting')[['Macro-F1 (%)']],
                         y_label='Macro-F1 (%)', use_container_width=True)
        elif qwen:
            st.info('Few-shot Qwen scores are available. The zero-shot report was not found.')
            st.metric('Qwen few-shot macro-F1', _pct(qwen['metrics']['macro_f1']))
        elif zero:
            st.info('Zero-shot Qwen scores are available. Run the few-shot test experiment for the comparison.')
        else:
            st.info('No Qwen test reports found yet.')
        if val:
            st.caption(f"Few-shot AMI validation macro-F1: {_pct(val['metrics']['macro_f1'])}. "
                       'The model comparison above uses test results only.')
        st.caption('Qwen used the pretrained model with AMI training-set examples in the prompt; '
                   'DistilBERT was fine-tuned and Logistic Regression was trained on the same task.')

    # Keep previous optional structured-extraction review functionality when installed.
    try:
        from src.qwen_eval_ui import render_qwen_evaluation
    except ImportError:
        return
    with st.expander('Optional: Qwen full-meeting extraction evaluation'):
        # This is a different benchmark from the AMI three-class comparison.
        render_qwen_evaluation(root, read_qwen_comparisons(root))
