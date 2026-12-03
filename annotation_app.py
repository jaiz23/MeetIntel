"""MeetIntel annotation workbench: python -m streamlit run annotation_app.py.

A small human annotation tool. This is intentionally separate from the
user-facing meeting dashboard; it is used only to build evaluation data.
"""
from pathlib import Path

import streamlit as st

from src.annotation import LABELS, contextual_turns, load_progress, progress, save_progress

st.set_page_config(page_title='MeetIntel | Label Review', page_icon='🏷️', layout='wide')
ROOT = Path(__file__).resolve().parent
ANNOTATIONS = ROOT / 'data' / 'annotations'
PROCESSED = ROOT / 'data' / 'processed'

st.title('MeetIntel · Label Review')
st.caption('Human annotation for utterance classification • Training, validation and test stay meeting-disjoint')

with st.expander('Read the labeling policy before starting', expanded=False):
    st.markdown('''
**action** — an explicit commitment or accepted task assignment: "I will test it tomorrow."

**decision** — a confirmed team choice: "We decided to use email notifications."

**question** — a genuine information request, even if later answered: "Who owns deployment?"

**other** — statements, suggestions, unaccepted requests, greetings and discussion.

- Use **surrounding turns** to resolve short responses like "Yes, I'll do it."
- A suggestion is **not** a confirmed decision or committed action.
- An unresolved question is a property of the **whole meeting**, not the classification label `question`.
- Each row is a **speaker turn**, which may contain multiple sentences. If mixed, choose its primary communicative purpose and document this limitation in the report.
- Model suggestions are displayed for the training split only; all labels require human review. Validation and test labels must be human assigned independently.
''')

candidates = sorted(
    [p for p in ANNOTATIONS.glob('*_unlabeled.csv') if p.name.startswith(('train_', 'val_', 'test_', 'demo_'))]
    + [p for p in ANNOTATIONS.glob('train*_suggested.csv') if p.is_file()]
)
if not candidates:
    st.warning('No annotation CSV found. Generate QMSum samples and split them first; see README.md.')
    st.code('python scripts/make_labels_csv.py --source data/processed --output data/annotations/unlabeled.csv --limit 600 --per-meeting 70\npython scripts/split_by_meeting.py --input data/annotations/unlabeled.csv --dest data/annotations', language='bash')
    st.stop()

source = st.selectbox('Select annotation split', candidates, format_func=lambda p: p.name)
base = source.name.replace('_unlabeled.csv', '').replace('_suggested.csv', '')
output = ANNOTATIONS / f'{base}_labeled.csv'
if base == 'demo':
    st.info('Demo labels are only for practicing the interface. Do not use them in your research training data.')
if base in ('val', 'test'):
    st.info('This is a held-out split. Label it independently; no Qwen suggested labels are shown.')

try:
    df = load_progress(source, output)
except (ValueError, OSError) as error:
    st.error(f'Cannot load annotations: {error}')
    st.stop()

report = progress(df)
st.progress(report['completed'] / report['total'])
st.caption(f"{report['completed']}/{report['total']} reviewed · {report['remaining']} remaining")
if report['completed']:
    st.caption('Reviewed label distribution: ' + ' · '.join(f'{k}: {v}' for k,v in report['distribution'].items()))

state_key = f'annotation_row_index::{source.name}'
if state_key not in st.session_state:
    st.session_state[state_key] = 0
index = max(0, min(st.session_state[state_key], len(df)-1))
row = df.iloc[index]

left, middle, right = st.columns([1,1,3])
with left:
    if st.button('← Previous', disabled=index == 0, use_container_width=True):
        st.session_state[state_key] = index-1
        st.rerun()
with middle:
    if st.button('Next →', disabled=index == len(df)-1, use_container_width=True):
        st.session_state[state_key] = index+1
        st.rerun()
with right:
    if st.button('Find next unlabeled'):
        missing = [i for i, value in enumerate(df['label']) if not value]
        if missing:
            st.session_state[state_key] = next((i for i in missing if i>index), missing[0])
            st.rerun()
        else:
            st.success('All rows are labeled!')

st.subheader(f'Utterance {index+1} of {len(df)}')
st.caption(f"Meeting: {row['meeting_id']} · Turn {row['turn_id']} · Speaker: {row['speaker']}")
st.markdown(f"> **{row['speaker']}:** {row['text']}")
context, warning = contextual_turns(row, PROCESSED)
if warning:
    st.warning(warning)
else:
    with st.expander('Show surrounding conversation', expanded=True):
        for turn in context:
            prefix = '**Current →** ' if str(turn.turn_id) == str(row['turn_id']) else ''
            st.markdown(f"{prefix}`[{turn.turn_id}]` **{turn.speaker}:** {turn.text}")

if base.startswith('train') and 'suggested_label' in df.columns:
    suggestion = str(row.get('suggested_label','')).strip()
    if suggestion in LABELS:
        st.caption(f'Qwen suggestion (not verified): {suggestion}')

options = ['— Select label —'] + LABELS
selected = options.index(row['label']) if row['label'] in LABELS else 0
choice = st.radio('Your verified label', options, index=selected, horizontal=True, key=f'choice_{source.name}_{index}_{row["meeting_id"]}_{row["turn_id"]}')

save_col, next_col = st.columns(2)
with save_col:
    if st.button('Save label', type='primary', disabled=choice not in LABELS, use_container_width=True):
        df.at[index, 'label'] = choice
        save_progress(df, output)
        st.success(f'Saved {choice} to {output.name}')
        st.rerun()
with next_col:
    if st.button('Save and next', type='primary', disabled=choice not in LABELS, use_container_width=True):
        df.at[index, 'label'] = choice
        save_progress(df, output)
        st.session_state[state_key] = min(index+1, len(df)-1)
        st.rerun()

if output.exists():
    st.download_button('Download reviewed CSV', data=output.read_bytes(), file_name=output.name, mime='text/csv')
if report['remaining'] == 0:
    st.success(f'Finished {base}! Your verified CSV is saved at {output.relative_to(ROOT)}.')
    if base == 'train' and any(report['distribution'][k] == 0 for k in LABELS):
        st.warning('Training requires examples from all four classes. Inspect the sampling strategy before training.')
