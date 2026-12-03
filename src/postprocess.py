"""Conservative, explainable post-processing of LLM meeting extraction.

This is *not* a semantic verifier. It deduplicates strongly overlapping items,
prioritizes direct evidence, and rejects some demonstrably unsupported outputs.
Ambiguous items remain for human review; a valid turn number alone is not proof.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

from src.transcripts import Turn

_WORD = re.compile(r"[a-z0-9]+")
_IGNORE = {
    'a', 'an', 'the', 'to', 'and', 'or', 'of', 'in', 'on', 'for',
    'what', 'who', 'about', 'which', 'when', 'how', 'remains', 'remain', 'decided', 'with',
    'by', 'at', 'from', 'into', 'is', 'are', 'be', 'been', 'will', 'would',
    'should', 'shall', 'can', 'could', 'i', 'we', 'you', 'he', 'she', 'they',
    'it', 'this', 'that', 'our', 'their', 'my', 'your', 'all', 'one', 'any',
    'up', 'as', 'per', 'not', 'yet', 'only', 'before', 'after', 'once', 'then',
    'first', 'final', 'by', 'november', 'december', 'january', 'february',
    'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october',
    'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday',
    'today', 'tomorrow', 'next', 'day', 'week', 'please', 'existing', 'new',
}
_EQUIV = {
    'authentication': 'auth', 'authenticating': 'auth', 'tests': 'test',
    'testing': 'test', 'tested': 'test', 'cases': 'case', 'rerunning': 'rerun',
    'retest': 'rerun', 'retesting': 'rerun', 'approval': 'approve',
    'approving': 'approve', 'approved': 'approve', 'fixing': 'fix',
    'fixes': 'fix', 'correcting': 'correct', 'drafting': 'draft',
    'reviews': 'review', 'reviewed': 'review', 'updating': 'update',
    'messages': 'message', 'results': 'result', 'rehearsing': 'rehearsal',
    'documents': 'document', 'documenting': 'document', 'features': 'feature',
    'accounts': 'account', 'users': 'user', 'emails': 'email',
    'sending': 'send', 'sent': 'send', 'accessibility': 'accessibility',
    'approvals': 'approve', 'approves': 'approve', 'changes': 'change',
    'passing': 'pass', 'passes': 'pass', 'defects': 'defect',
    'restrictions': 'restriction', 'endpoints': 'endpoint',
}
_NULLS = {'', 'none', 'null', 'n/a', 'unknown', 'unspecified'}
_FUTURE_COMMITMENT = re.compile(
    r"\b(i\s*(?:will|'ll|am going to)|we\s*(?:will|'ll)|we(?:'re| are)\s+(?:all\s+)?(?:gonna|going to)|\b(?:will|shall)\s+(?:review|send|run|fix|complete|prepare|update|perform|publish|audit|lead|route|disable|verify|train|triage))\b",
    re.I,
)
_DECISION_MARKERS = re.compile(r'\b(confirmed|decided|agreed|approved|let.s go with|we.re (?:using|not adopting)|is excluded|is deferred|out of scope)\b', re.I)
_PROPOSAL_MARKERS = re.compile(r'\b(propos(?:e|ed|al)|suggest(?:ed)?|consider|might|prefer|pending|not (?:yet )?approved|not finalized|not confirmed|unresolved|defer(?:red)?)\b',re.I)


def _tokens(value: str) -> set[str]:
    words = [_EQUIV.get(w, w) for w in _WORD.findall((value or '').lower())]
    return {w for w in words if w not in _IGNORE and not w.isdigit()}


def _score(a: str, b: str) -> tuple[float, float, float, int]:
    a_tokens, b_tokens = _tokens(a), _tokens(b)
    common = len(a_tokens & b_tokens)
    if not a_tokens or not b_tokens:
        return 0.0, 0.0, 0.0, 0
    containment = common / min(len(a_tokens), len(b_tokens))
    jaccard = common / len(a_tokens | b_tokens)
    ordered_a = ' '.join(sorted(a_tokens))
    ordered_b = ' '.join(sorted(b_tokens))
    ratio = SequenceMatcher(None, ordered_a, ordered_b).ratio()
    return containment, jaccard, ratio, common


def _same_item(a: dict, b: dict, field: str) -> bool:
    if field == 'task':
        ao, bo = (a.get('owner') or '').casefold(), (b.get('owner') or '').casefold()
        if ao and bo and ao != bo:
            return False
    ct, ja, ratio, shared = _score(a[field], b[field])
    # At least two substantive shared words; prevents one-word generic collisions.
    if shared < 2:
        return False
    evidence_overlap = bool(set(a.get('evidence_turn_ids', [])) & set(b.get('evidence_turn_ids', [])))
    return (
        (ratio >= 0.92 and ja >= 0.55) or
        (ct >= 0.82 and ja >= 0.38 and shared >= 3) or
        (evidence_overlap and ct >= 0.67 and ja >= 0.3 and shared >= 3)
    )


def deduplicate(items: list[dict], field: str) -> list[dict]:
    """Merge confidently equivalent tasks/decisions/questions without changing meaning."""
    result: list[dict] = []
    for original in items:
        item = dict(original)
        item['evidence_turn_ids'] = list(item.get('evidence_turn_ids', []))
        match = next((prior for prior in result if _same_item(prior, item, field)), None)
        if match is None:
            result.append(item)
            continue
        # Keep the more informative description, but not an overlong recap.
        if len(item[field]) > len(match[field]) and len(item[field]) < 180:
            if field == 'question' and item[field].lower().startswith('what remains to be decided about'):
                pass  # Prefer a specific earlier question over generic meeting recap.
            elif field != 'task':
                match[field] = item[field]
            else:
                # Prefer the more specific version only when it describes the
                # same core action. A new instruction to amend a welcome email
                # should not replace the original "Draft welcome email" task.
                old_words = _WORD.findall(match[field].lower())
                new_words = _WORD.findall(item[field].lower())
                if old_words and new_words and _EQUIV.get(old_words[0], old_words[0]) == _EQUIV.get(new_words[0], new_words[0]):
                    match[field] = item[field]
        match['evidence_turn_ids'] = sorted(set(match['evidence_turn_ids']) | set(item['evidence_turn_ids']))
        match['evidence_id_valid'] = bool(match['evidence_turn_ids'])
        if field == 'task':
            for key in ('owner', 'deadline', 'dependency'):
                if not match.get(key) and item.get(key):
                    match[key] = item[key]
            if item.get('status') in ('assigned', 'committed') and match.get('status') == 'unverified':
                match['status'] = item['status']
        if field == 'decision':
            if item.get('status') in ('confirmed', 'deferred') and match.get('status') in ('proposed', 'unverified'):
                match['status'] = item['status']
            match['speakers'] = list(dict.fromkeys(match.get('speakers', []) + item.get('speakers', [])))
    return result


def _turn_relevance(item: dict, turn: Turn, field: str) -> float:
    focus = _tokens(item[field])
    source = _tokens(turn.text)
    common = len(focus & source)
    strength = common / max(1, min(len(focus), 12))
    if field == 'task':
        if (item.get('owner') or '').casefold() == turn.speaker.casefold():
            strength += 0.12
        if _FUTURE_COMMITMENT.search(turn.text):
            strength += 0.12
    elif field == 'decision' and _DECISION_MARKERS.search(turn.text):
        strength += 0.28
    elif field == 'question' and ('?' in turn.text or 'unresolved' in turn.text.lower()):
        strength += 0.12
    return strength


def _trim_evidence(item: dict, field: str, turns: dict[int, Turn], limit: int = 4) -> None:
    valid = [n for n in item.get('evidence_turn_ids', []) if n in turns]
    ranked = sorted(valid, key=lambda n: _turn_relevance(item, turns[n], field), reverse=True)
    if ranked:
        best = _turn_relevance(item, turns[ranked[0]], field)
        kept = [n for n in ranked if _turn_relevance(item, turns[n], field) >= max(0.19, best * 0.54)][:limit]
        item['evidence_turn_ids'] = sorted(kept or ranked[:1])
    else:
        item['evidence_turn_ids'] = []
    item['evidence_id_valid'] = bool(item['evidence_turn_ids'])


def _evidence_text(item: dict, turns: dict[int, Turn]) -> str:
    return ' '.join(turns[n].text for n in item.get('evidence_turn_ids', []) if n in turns)


def _is_recap(item: dict, turns: dict[int, Turn]) -> bool:
    text = _evidence_text(item, turns).lower()
    task = item.get('task', '').lower()
    # End-of-meeting recap lists are not distinct deliverables in their own right.
    return (
        (('i own ' in text or 'already scheduled' in text or 'i can work with that' in text)
         and (task.startswith(('own ', 'work on ')) or task.count(',') >= 2))
        or (task.startswith('own ') and task.count(',') >= 1)
    )


def _is_action(item: dict, turns: dict[int, Turn]) -> bool:
    if not item.get('evidence_turn_ids'):
        return False
    owner = item.get('owner')
    source = _evidence_text(item, turns)
    task = item.get('task', '').lower()
    if _is_recap(item, turns):
        return False
    if task.startswith('work on ') and not _FUTURE_COMMITMENT.search(source):
        return False
    if not owner:
        # A real future team action with unknown owner may be retained. Bare
        # discussions, policy decisions and agenda items aren't action items.
        return bool(_FUTURE_COMMITMENT.search(source)) and not _DECISION_MARKERS.search(source)
    if item.get('status') == 'unverified':
        # Preserve a conditional but explicitly committed task such as
        # "I'll triage confirmed defects if Daniel reports any".
        owner_said_it = any(turns[n].speaker.casefold() == owner.casefold() and
                            _FUTURE_COMMITMENT.search(turns[n].text)
                            for n in item['evidence_turn_ids'] if n in turns)
        if not owner_said_it:
            return False
        item['status'] = 'committed'
    if task.startswith(('define success criteria', 'freeze feature changes')) and _DECISION_MARKERS.search(source):
        return False
    return True


def _is_decision(item: dict, turns: dict[int, Turn]) -> bool:
    if not item.get('evidence_turn_ids'):
        return False
    evidence = _evidence_text(item, turns)
    text = item['decision'].lower()
    if text.startswith(('revisit ', 'discuss ', 'review ')) and not (_PROPOSAL_MARKERS.search(evidence) or _DECISION_MARKERS.search(evidence)):
        return False
    if ('still open' in text or 'remain unresolved' in text) and ',' in text:
        # A collection of open topics is not a single proposed decision.
        return False
    if item.get('status') == 'unverified':
        return False
    return True


def _was_resolved(question: dict, index: dict[int, Turn], decisions: list[dict]) -> bool:
    numbers = question.get('evidence_turn_ids', [])
    if not numbers:
        return False
    last = max(numbers)
    q_tokens = _tokens(question['question'])
    if len(q_tokens) < 2:
        return False
    # A nearby, explicit subsequent decision on the same topic can close an
    # earlier question; long-distance matching is too risky.
    for decision in decisions:
        if decision.get('status') != 'confirmed':
            continue
        ids = decision.get('evidence_turn_ids', [])
        if not any(last < n <= last + 8 for n in ids):
            continue
        d_tokens = _tokens(decision['decision'])
        if len(q_tokens & d_tokens) >= 2 and len(q_tokens & d_tokens) / len(q_tokens) >= 0.36:
            return True
    for n in range(last + 1, min(last + 4, max(index, default=0)) + 1):
        if n in index and _DECISION_MARKERS.search(index[n].text):
            src = _tokens(index[n].text)
            overlap = len(src & q_tokens)
            # A direct reply immediately following the question is strong
            # evidence even when it uses different vocabulary.
            direct_answer = n == last + 1 and re.match(r'\s*(yes|no)[.! ]', index[n].text, re.I)
            if (overlap >= 2 and (overlap / len(q_tokens) >= 0.35 or n == last + 1)) or (direct_answer and overlap >= 1):
                return True
    return False


def _list_open_topics(item: dict, index: dict[int, Turn]) -> list[dict]:
    text = item['question']
    if ('still open' not in text.lower() and 'remain unresolved' not in text.lower()) or ',' not in text:
        return [item]
    topics = re.split(r',|\s+and\s+', re.sub(r'\s+(?:are still open|remain unresolved).*$', '', text, flags=re.I))
    expanded = []
    for topic in topics:
        topic = topic.strip(' .,:;')
        if topic and len(topic.split()) >= 2:
            expanded.append({'question': f'What remains to be decided about {topic}?',
                             'evidence_turn_ids': item['evidence_turn_ids'],
                             'evidence_id_valid': item.get('evidence_id_valid', False)})
    return expanded or [item]


def finalize_results(raw: dict, source_turns: list[Turn]) -> dict:
    """Post-process model output without calling a model.

    Accepts chunk-aggregated results or an existing exported meeting_results.json.
    Summary/metadata are retained; candidates are never fabricated.
    """
    index = {t.turn_id: t for t in source_turns}
    actions = [dict(a) for a in raw.get('action_items', []) if isinstance(a, dict) and a.get('task')]
    decisions = [dict(d) for d in raw.get('decisions', []) if isinstance(d, dict) and d.get('decision')]
    questions = [dict(q) for q in raw.get('open_questions', []) if isinstance(q, dict) and q.get('question')]
    original_counts = {k: len(raw.get(k, [])) for k in ('action_items', 'decisions', 'open_questions')}

    for collection, field in [(actions, 'task'), (decisions, 'decision'), (questions, 'question')]:
        for item in collection:
            for attr in ('owner', 'deadline', 'dependency') if field == 'task' else ():
                if isinstance(item.get(attr), str) and item[attr].strip().lower() in _NULLS:
                    item[attr] = None
            _trim_evidence(item, field, index)

    actions = [a for a in actions if _is_action(a, index)]
    # Cross-chunk end-of-meeting confirmations often paraphrase tasks that
    # already appeared as explicit deliverables. Avoid adding them again.
    chronological = sorted(actions, key=lambda a: min(a['evidence_turn_ids']))
    chosen = []
    for item in chronological:
        ids = item['evidence_turn_ids']
        evid = _evidence_text(item, index).lower()
        if ids and ('i own ' in evid or 'i already own ' in evid):
            earlier = [a for a in chosen if a.get('owner') == item.get('owner') and
                       max(a['evidence_turn_ids']) < min(ids)]
            aggregate = set().union(*(_tokens(a['task']) for a in earlier)) if earlier else set()
            current = _tokens(item['task'])
            if current and len(aggregate & current) >= 2 and len(aggregate & current) / len(current) >= 0.54:
                continue
        chosen.append(item)
    actions = deduplicate(chosen, 'task')
    # A recap whose task only paraphrases an existing action is not a second task.
    # Do a second pass to clean evidence combined by deduplication.
    decisions = deduplicate([d for d in decisions if _is_decision(d, index)], 'decision')
    questions = [expanded for q in questions for expanded in _list_open_topics(q, index)]
    questions = deduplicate(questions, 'question')
    questions = [q for q in questions if q.get('evidence_turn_ids') and not _was_resolved(q, index, decisions)]

    for collection, field in [(actions, 'task'), (decisions, 'decision'), (questions, 'question')]:
        for item in collection:
            _trim_evidence(item, field, index)
            item['evidence'] = [f'[{n}] {index[n].speaker}: {index[n].text}' for n in item['evidence_turn_ids']]
    meta = dict(raw.get('metadata') or {})
    meta['pre_postprocess_counts'] = original_counts
    meta['postprocess_note'] = 'Heuristic cleanup; model claims must still be manually verified.'
    return {'summary': raw.get('summary', ''), 'action_items': actions,
            'decisions': decisions, 'open_questions': questions, 'metadata': meta}
