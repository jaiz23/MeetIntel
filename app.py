"""MeetIntel dashboard — run with: python -m streamlit run app.py.

Only the primary analysis button invokes local Ollama. The bundled preview
shows a clearly labeled, previously generated synthetic test result.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.dashboard_view import (
    action_table,
    decision_table,
    evidence_lines,
    question_table,
    read_test_metrics,
    read_classification_details,
    read_extraction_metrics,
    text_or,
)
from src.extraction import analyze_transcript
from src.transcripts import parse_transcript, render_turns

ROOT = Path(__file__).resolve().parent
DEMO_TRANSCRIPT = ROOT / 'data/examples/pilot_planning_meeting.txt'
DEMO_RESULTS = ROOT / 'data/examples/pilot_demo_preview.json'
FALLBACK_TRANSCRIPT = ROOT / 'data/examples/demo_transcript.txt'

st.set_page_config(
    page_title='MeetIntel | AI Meeting Intelligence',
    page_icon='🧠',
    layout='wide',
    initial_sidebar_state='expanded',
)

# Restrained UI changes; result contents are rendered with safe Streamlit text APIs.
st.markdown(
    """
    <style>
      .block-container {max-width: 1160px; padding-top: 2rem; padding-bottom: 3rem;}
      div[data-testid="stMetric"] {
        background: rgba(90, 120, 160, 0.055);
        border: 1px solid rgba(110, 135, 160, 0.17);
        border-radius: 14px;
        padding: 16px 18px;
      }
      div[data-testid="stMetricLabel"] {font-size: 0.9rem;}
      div[data-testid="stMetricValue"] {font-weight: 700;}
      [data-testid="stSidebar"] .stRadio {margin-top: 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


def load_sample_transcript() -> str:
    path = DEMO_TRANSCRIPT if DEMO_TRANSCRIPT.exists() else FALLBACK_TRANSCRIPT
    return path.read_text(encoding='utf-8')


def fingerprint(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def show_evidence(item: dict, transcript: str) -> None:
    """Evidence is not surfaced as technical IDs until requested."""
    try:
        turns = parse_transcript(transcript)
    except ValueError:
        turns = []
    lines = evidence_lines(item, turns)
    if lines:
        st.code('\n'.join(lines), language=None)
        st.caption('Source turns are shown verbatim. They still require human verification.')
    else:
        st.info('No verifiable transcript citations for this entry.')


def action_details(actions: list[dict], transcript: str) -> None:
    if not actions:
        return
    with st.expander('View task details & original transcript evidence'):
        options = list(range(len(actions)))
        selected = st.selectbox(
            'Choose an action item',
            options,
            format_func=lambda idx: (
                f'{idx+1}. {text_or(actions[idx].get("task"))} '
                f'— {text_or(actions[idx].get("owner"), "Unassigned")}'
            ),
            key='meetintel_action_detail',
        )
        item = actions[selected]
        left, right = st.columns(2)
        left.markdown(f'**Owner:** {text_or(item.get("owner"), "Unassigned")}')
        right.markdown(f'**Due:** {text_or(item.get("deadline"))}')
        st.write('**Depends on:**', text_or(item.get('dependency'), 'No dependency specified'))
        st.caption(f'Extraction status: {text_or(item.get("status"), "Unverified")}')
        st.markdown('**Supporting transcript**')
        show_evidence(item, transcript)


def decision_details(decisions: list[dict], transcript: str) -> None:
    if not decisions:
        return
    with st.expander('View decision evidence'):
        selected = st.selectbox(
            'Choose a decision',
            list(range(len(decisions))),
            format_func=lambda i: f'{i+1}. {text_or(decisions[i].get("decision"))}',
            key='meetintel_decision_detail',
        )
        show_evidence(decisions[selected], transcript)


def question_details(questions: list[dict], transcript: str) -> None:
    if not questions:
        return
    with st.expander('View question evidence'):
        selected = st.selectbox(
            'Choose an unresolved question',
            list(range(len(questions))),
            format_func=lambda i: f'{i+1}. {text_or(questions[i].get("question"))}',
            key='meetintel_question_detail',
        )
        show_evidence(questions[selected], transcript)


def render_report(report: dict, transcript: str, is_preview: bool) -> None:
    st.divider()
    st.subheader('Meeting overview')
    if is_preview:
        st.info('Example preview: previously generated Qwen results for a synthetic meeting. No new model inference was run.')

    actions = report.get('action_items') or []
    decisions = report.get('decisions') or []
    questions = report.get('open_questions') or []
    k1, k2, k3 = st.columns(3)
    k1.metric('Action items', len(actions))
    k2.metric('Decisions / proposals', len(decisions))
    k3.metric('Open questions', len(questions))

    st.markdown('#### Meeting summary')
    st.write(report.get('summary') or 'No summary was generated.')

    st.markdown('#### Action items')
    st.caption('A clear view of who is responsible, what needs doing, and when it is due.')
    if actions:
        st.dataframe(
            pd.DataFrame(action_table(actions)),
            hide_index=True,
            use_container_width=True,
            height=min(510, 52 + len(actions) * 36),
            column_config={
                'Owner': st.column_config.TextColumn('Owner', width='small'),
                'Task': st.column_config.TextColumn('Task', width='large'),
                'Due date': st.column_config.TextColumn('Due date', width='medium'),
            },
        )
        action_details(actions, transcript)
    else:
        st.info('No assigned or committed actions were detected.')

    st.markdown('#### Decisions & proposals')
    if decisions:
        st.dataframe(
            pd.DataFrame(decision_table(decisions)),
            hide_index=True,
            use_container_width=True,
            height=min(420, 52 + len(decisions) * 36),
            column_config={
                'Decision or proposal': st.column_config.TextColumn('Decision or proposal', width='large'),
                'Status': st.column_config.TextColumn('Status', width='small'),
            },
        )
        decision_details(decisions, transcript)
    else:
        st.info('No decisions or proposals were detected.')

    st.markdown('#### Open questions')
    if questions:
        for item in question_table(questions):
            st.markdown(f'- {item["Unresolved question"]}')
        question_details(questions, transcript)
    else:
        st.success('No unresolved questions detected by the analyzer.')

    st.markdown('#### Export results')
    b1, b2 = st.columns(2)
    with b1:
        st.download_button(
            'Download action items CSV',
            data=pd.DataFrame(actions).to_csv(index=False).encode('utf-8'),
            file_name='meetintel_actions.csv',
            mime='text/csv',
            use_container_width=True,
            disabled=not bool(actions),
        )
    with b2:
        st.download_button(
            'Download full JSON report',
            data=json.dumps(report, indent=2, ensure_ascii=False).encode('utf-8'),
            file_name='meeting_results.json',
            mime='application/json',
            use_container_width=True,
        )

    with st.expander('Advanced: source transcript & technical metadata'):
        metadata = report.get('metadata') or {}
        st.json(metadata)
        try:
            st.code(render_turns(parse_transcript(transcript)), language=None)
        except ValueError:
            st.code(transcript, language=None)
    st.caption(
        ''
        ''
    )


def analyzer_page() -> None:
    st.title('MeetIntel')
    st.caption('AI-Powered Meeting Intelligence · Turn conversations into clear actions')
    st.subheader('Analyze a meeting')
    with st.container(border=True):
        uploaded = st.file_uploader(
            'Upload a speaker-labeled meeting transcript (.txt)',
            type=['txt'],
            help='Use one speaker turn per line, e.g. Sarah: I will finish the report by Friday.',
        )
        if uploaded is not None:
            transcript = uploaded.getvalue().decode('utf-8', errors='replace')
            st.caption(f'Using uploaded file: {uploaded.name}')
        else:
            transcript = st.text_area(
                'Or paste / edit a transcript',
                value=load_sample_transcript(),
                height=190,
                help='A fictional short meeting is preloaded so you can test immediately.',
            )
        with st.expander('Advanced analysis settings'):
            meeting_date = st.text_input('Meeting date (optional, YYYY-MM-DD)', value='')
            audit = st.checkbox(
                'Extra recall audit for missed actions and decisions',
                value=False,
                help='Runs an additional local Qwen pass. It can improve recall but may add duplicates.',
            )
        analyze_col, demo_col = st.columns([1, 1])
        analyze_clicked = analyze_col.button(
            'Analyze meeting', type='primary', use_container_width=True,
        )
        can_preview = uploaded is None and transcript == load_sample_transcript() and DEMO_RESULTS.exists()
        preview_clicked = demo_col.button(
            'Preview sample report',
            use_container_width=True,
            disabled=not can_preview,
            help='Shows a previously generated synthetic example without calling Ollama.',
        )

    transcript_hash = fingerprint(transcript)
    if analyze_clicked:
        st.session_state.pop('meetintel_report', None)
        try:
            # Fast input validation before local inference starts.
            if len(parse_transcript(transcript)) < 2:
                raise ValueError('Please provide at least two speaker turns.')
            if meeting_date.strip():
                from datetime import date
                date.fromisoformat(meeting_date.strip())
            with st.spinner('Extracting actions and decisions using local Qwen2.5…'):
                result = analyze_transcript(
                    transcript, meeting_date=meeting_date.strip() or None, audit=audit,
                )
            st.session_state['meetintel_report'] = result
            st.session_state['meetintel_source_hash'] = transcript_hash
            st.session_state['meetintel_is_preview'] = False
        except ValueError as exc:
            st.error(f'Please check your input: {exc}')
        except Exception as exc:
            st.error(f'Analysis failed: {exc}')
    elif preview_clicked:
        st.session_state['meetintel_report'] = json.loads(DEMO_RESULTS.read_text(encoding='utf-8'))
        st.session_state['meetintel_source_hash'] = transcript_hash
        st.session_state['meetintel_is_preview'] = True

    report = st.session_state.get('meetintel_report')
    if report is not None:
        if st.session_state.get('meetintel_source_hash') != transcript_hash:
            st.info('The transcript changed. Click Analyze meeting to refresh the results.')
        else:
            render_report(report, transcript, st.session_state.get('meetintel_is_preview', False))
    else:
        st.caption('Upload a .txt file or use the sample transcript. The model runs locally through Ollama.')


def evaluation_page() -> None:
    from src.model_eval_page import render_model_evaluation
    render_model_evaluation(ROOT)


with st.sidebar:
    st.markdown('## 🧠 MeetIntel')
    st.caption('AI-Powered Meeting Intelligence')
    page = st.radio('Navigation', ['Meeting analyzer', 'Model evaluation'])


if page == 'Meeting analyzer':
    analyzer_page()
else:
    evaluation_page()
