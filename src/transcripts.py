"""Parse speaker-aware transcripts and create overlapping local-LLM chunks."""
from __future__ import annotations
import re
from dataclasses import dataclass

@dataclass(frozen=True)
class Turn:
    turn_id: int
    speaker: str
    text: str

# Example formats: "John: hello", "[12] John: hello", "12 | John: hello"
SPEAKER_RE = re.compile(r'^\s*(?:(?:\[(\d+)\]|(\d+)\s*\|)\s*)?([^:\n]{1,80}):\s*(.*)$')

def parse_transcript(text: str) -> list[Turn]:
    if not isinstance(text, str):
        raise ValueError('Provide a text transcript.')
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    result: list[Turn] = []
    for raw in text.splitlines():
        line = re.sub(r'[ \t]+', ' ', raw).strip()
        if not line:
            continue
        match = SPEAKER_RE.match(line)
        if match:
            speaker, content = match.group(3).strip(), match.group(4).strip()
            if content:
                result.append(Turn(len(result) + 1, speaker, content))
        elif result:
            prev = result[-1]
            result[-1] = Turn(prev.turn_id, prev.speaker, prev.text + ' ' + line)
        else:
            raise ValueError('Use speaker-labeled lines, e.g. "Sarah: I will finish the report."')
    if not result:
        raise ValueError('No speaker turns found. Format each turn as "Speaker: text".')
    return result

def render_turns(turns: list[Turn]) -> str:
    return '\n'.join(f'[{turn.turn_id}] {turn.speaker}: {turn.text}' for turn in turns)

def chunk_turns(turns: list[Turn], max_chars: int = 4400, overlap_turns: int = 3) -> list[list[Turn]]:
    if max_chars < 200 or overlap_turns < 0:
        raise ValueError('Invalid chunk settings')
    chunks, begin = [], 0
    while begin < len(turns):
        length, end = 0, begin
        while end < len(turns):
            l = len(turns[end].speaker) + len(turns[end].text) + 24
            if end > begin and length + l > max_chars:
                break
            length += l
            end += 1
        if end == begin:
            end = begin + 1
        chunks.append(turns[begin:end])
        if end == len(turns):
            break
        begin = max(begin + 1, end - overlap_turns)
    if len(chunks) > 30:
        raise ValueError('Too many transcript chunks for a local demo; select a shorter transcript.')
    return chunks
