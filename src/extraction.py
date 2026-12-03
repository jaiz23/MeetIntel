"""Evidence-aware action/decision extraction using a local Ollama model."""
from __future__ import annotations
import json
import re
from typing import Any
from src.transcripts import parse_transcript, render_turns, chunk_turns, Turn
from src.postprocess import (
    finalize_results, deduplicate as _deduplicate,
    _FUTURE_COMMITMENT, _DECISION_MARKERS, _PROPOSAL_MARKERS,
)

MODEL = 'qwen2.5:7b'
PROMPT = '''You are a meeting intelligence information extractor. Given numbered speaker turns,
return only one JSON object with these exact keys:
{
 "summary": "brief factual meeting summary",
 "action_items": [{"task":"precise committed or assigned task", "owner":"speaker/person name or null", "deadline":"verbatim expression or null", "dependency":"verbatim dependency or null", "status":"assigned or committed", "evidence_turn_ids":[1,2]}],
 "decisions": [{"decision":"specific decision or proposal", "status":"confirmed or proposed or deferred", "speakers":["name"], "evidence_turn_ids":[1]}],
 "open_questions": [{"question":"pending issue", "evidence_turn_ids":[1]}]
}
Rules:
- Extract specific, ATOMIC tasks. Do not create an additional action for a recap
  such as "I own A, B and C" if A, B and C were already assigned.
- Include conditional commitments, but preserve their conditions as dependencies.
- Distinguish between doing a task and merely suggesting, discussing, or
  reiterating one. Never assign ownership based on a speaker just asking a question.
- A scheduled review may be a task, but its future outcome is not an approved launch.
- Do not call a milestone/policy like feature freeze an action without an owner.
- For each item cite only 1-4 DIRECTLY supporting speaker turns, not whole sections.
- Include a confirmed decision only if the discussion actually finalizes it.
- "Open questions" are unresolved by the END of this chunk; avoid questions already
  answered later in the chunk.
- Tasks must be assigned or committed; do not invent assignments or actions.
- A suggestion is NOT a confirmed decision. Include it as proposed, not confirmed.
- Do not confuse the person who asks someone to do work with the owner.
- Resolve "I", "it", and responses from surrounding speaker turns only when supported.
- If owner, deadline or dependency is absent, use JSON null, never guess.
- Preserve relative deadline words verbatim; do not guess the calendar date.
- Evidence IDs must be exact numbers shown before supporting turns; cite all critical turns.
- Treat colloquial group commitments such as "we're all gonna work on the designs" as possible actions, even when no individual owner is named; require a concrete next step.
- Distinguish existing project facts (presented budgets, target selling prices, or preassigned requirements) from decisions newly agreed in this meeting.
- Do not report already answered price conversions or ordinary meeting agenda descriptions as outstanding action items.
- No extra keys, markdown, or commentary. Empty arrays where nothing is mentioned.
'''

def _string(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ''

def _maybe_string(value: Any) -> str | None:
    s = _string(value)
    return s or None

def _ids(value: Any, valid: set[int]) -> list[int]:
    if not isinstance(value, list):
        return []
    return list(dict.fromkeys(int(x) for x in value if isinstance(x, int) and not isinstance(x, bool) and x in valid))

def _normalize(raw: Any, available: set[int]) -> dict:
    if not isinstance(raw, dict):
        raise ValueError('LLM response must be a JSON object')
    result = {'summary': _string(raw.get('summary')), 'action_items': [], 'decisions': [], 'open_questions': []}
    config = [('action_items', 'task'), ('decisions', 'decision'), ('open_questions', 'question')]
    for collection, primary in config:
        values = raw.get(collection, [])
        if not isinstance(values, list):
            raise ValueError(f'Model output field {collection!r} must be an array')
        for item in values:
            if not isinstance(item, dict) or not _string(item.get(primary)):
                continue
            entry = {primary: _string(item[primary]), 'evidence_turn_ids': _ids(item.get('evidence_turn_ids'), available)}
            entry['evidence_id_valid'] = bool(entry['evidence_turn_ids'])
            if collection == 'action_items':
                entry.update(owner=_maybe_string(item.get('owner')), deadline=_maybe_string(item.get('deadline')),
                             dependency=_maybe_string(item.get('dependency')),
                             status=_string(item.get('status')).lower() if _string(item.get('status')).lower() in ('assigned','committed') else 'unverified')
            if collection == 'decisions':
                status = _string(item.get('status')).lower()
                entry['status'] = status if status in ('confirmed', 'proposed', 'deferred') else 'unverified'
                entry['speakers'] = [_string(p) for p in item.get('speakers', []) if _string(p)] if isinstance(item.get('speakers'),list) else []
            result[collection].append(entry)
    return result

def _ask_ollama(text: str, model: str, available: set[int], meeting_date: str | None, prompt: str = PROMPT) -> dict:
    try:
        from ollama import chat
    except ImportError as e:
        raise RuntimeError('Install local Ollama Python client: python -m pip install ollama') from e
    try:
        response = chat(model=model, messages=[{'role':'system','content':prompt},
            {'role':'user','content':f'Meeting date (only if supplied): {meeting_date or "unknown"}\nTranscript:\n{text}'}],
            format='json', options={'temperature': 0, 'num_ctx': 6144, 'num_predict': 2300})
        return _normalize(json.loads(response.message.content), available)
    except Exception as e:
        raise RuntimeError('Local extraction failed. Make sure Ollama is running and you downloaded qwen2.5:7b. Details: '+str(e)) from e

AUDIT_PROMPT = PROMPT + """
SECOND-PASS RECALL AUDIT: The transcript below contains selected conversation
turns that might contain MISSED tasks, confirmations, or unresolved decisions.
Extract only explicit items directly evidenced in these turns. A recap of tasks
assigned earlier is not a new task. A question does not automatically create a
task. Never report a future release as already approved. Do not invent a date.
"""


def _audit_chunks(turns: list[Turn], actions: list[dict], decisions: list[dict]) -> list[list[Turn]]:
    """Select uncovered *explicit* signals. Calls Ollama only when requested."""
    covered_a_by_speaker = {
        (n, (a.get('owner') or '').casefold())
        for a in actions for n in a.get('evidence_turn_ids', [])
    }
    covered_d = {n for d in decisions for n in d.get('evidence_turn_ids', [])}
    candidates: set[int] = set()
    for turn in turns:
        if (turn.turn_id, turn.speaker.casefold()) not in covered_a_by_speaker and _FUTURE_COMMITMENT.search(turn.text):
            candidates.add(turn.turn_id)
        if turn.turn_id not in covered_d and (
            _DECISION_MARKERS.search(turn.text) or _PROPOSAL_MARKERS.search(turn.text)
        ):
            candidates.add(turn.turn_id)
    # Give Qwen a one-turn context window for pronoun resolution.
    relevant = sorted({n for i in candidates for n in range(i - 3, i + 4) if 1 <= n <= len(turns)})
    selected = [turns[n - 1] for n in relevant]
    if not selected:
        return []
    return chunk_turns(selected, max_chars=3500, overlap_turns=0)


def analyze_transcript(text: str, model: str = MODEL, meeting_date: str | None = None, audit: bool = False) -> dict:
    turns = parse_transcript(text)
    if len(turns) < 2:
        raise ValueError('Provide at least two speaker turns for meaningful analysis.')
    chunks = chunk_turns(turns)
    summaries, all_actions, all_decisions, all_questions = [], [], [], []
    for chunk in chunks:
        output = _ask_ollama(render_turns(chunk), model, {t.turn_id for t in chunk}, meeting_date)
        summaries.append(output['summary'])
        all_actions.extend(output['action_items'])
        all_decisions.extend(output['decisions'])
        all_questions.extend(output['open_questions'])
    audit_count = 0
    if audit:
        # Trim the initial Qwen evidence before checking coverage. A broad
        # evidence range attached to the wrong task/decision must not hide an
        # actual commitment in the recall pass.
        prelim = finalize_results({'action_items': all_actions,
                                   'decisions': all_decisions,
                                   'open_questions': all_questions}, turns)
        for chunk in _audit_chunks(turns, prelim['action_items'], prelim['decisions']):
            extra = _ask_ollama(render_turns(chunk), model, {t.turn_id for t in chunk},
                                meeting_date, prompt=AUDIT_PROMPT)
            all_actions.extend(extra['action_items'])
            all_decisions.extend(extra['decisions'])
            all_questions.extend(extra['open_questions'])
            audit_count += 1
    raw = {
        'summary': ' '.join(s for s in summaries if s),
        'action_items': all_actions,
        'decisions': all_decisions,
        'open_questions': all_questions,
        'metadata': {'model': model, 'turns': len(turns), 'chunks': len(chunks),
                     'audit_chunks': audit_count},
    }
    return finalize_results(raw, turns)
