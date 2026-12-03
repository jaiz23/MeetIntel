"""Human-review helpers for meeting-utterance classification annotation.

Keep the original, unlabeled input CSV unchanged. Save a separate _labeled.csv file.
Never auto-fill test/validation labels from model suggestions.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
from src.classification import LABELS
from src.transcripts import parse_transcript

REQUIRED_COLUMNS = ('meeting_id', 'turn_id', 'speaker', 'text', 'label')
KEY_COLUMNS = ('meeting_id', 'turn_id', 'text')


def read_rows(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    for column in REQUIRED_COLUMNS:
        frame[column] = frame[column].astype(str).str.strip()
    frame['label'] = frame['label'].str.lower()
    invalid = set(frame['label']) - (set(LABELS) | {''})
    if invalid:
        raise ValueError(f'{path}: unexpected labels {invalid}')
    if frame.empty or frame[list(KEY_COLUMNS)].eq('').any().any():
        raise ValueError(f'{path}: empty rows or missing meeting_id, turn_id, text')
    if frame.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError(f'{path}: duplicated annotation rows')
    return frame


def load_progress(source: Path, labeled: Path) -> pd.DataFrame:
    """Return original rows enriched with previously human-saved labels.

    Abort if the source CSV changes after annotation began, to prevent
    accidental assignment of older labels to changed dataset rows.
    """
    source_rows = read_rows(source)
    if not labeled.exists():
        return source_rows
    saved = read_rows(labeled)
    if len(saved) != len(source_rows) or not source_rows[list(KEY_COLUMNS)].equals(saved[list(KEY_COLUMNS)]):
        raise ValueError(
            f'{labeled} does not match {source}. Do not change or re-sample a split while labeling.'
        )
    source_rows['label'] = saved['label']
    return source_rows


def save_progress(frame: pd.DataFrame, path: Path) -> None:
    """Write annotated data atomically so closing the app won't corrupt the CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.annot-', suffix='.csv', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as file:
            frame.to_csv(file, index=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def progress(frame: pd.DataFrame) -> dict:
    completed = int(frame['label'].isin(LABELS).sum())
    return {
        'completed': completed,
        'total': len(frame),
        'remaining': len(frame) - completed,
        'distribution': {label: int((frame['label'] == label).sum()) for label in LABELS},
    }


def contextual_turns(frame_row: pd.Series, processed_dir: Path, radius: int = 2):
    """Return nearby original utterances, with true meeting-relative turn IDs."""
    meeting_id = str(frame_row['meeting_id'])
    path = processed_dir / f'{meeting_id}.txt'
    if not path.is_file():
        return [], f'Context file not found: {path}'
    turns = parse_transcript(path.read_text(encoding='utf-8'))
    try:
        current = int(frame_row['turn_id'])
    except (TypeError, ValueError):
        return [], f'Invalid turn_id: {frame_row["turn_id"]}'
    if current < 1 or current > len(turns):
        return [], f'Turn {current} is outside the meeting transcript'
    if turns[current-1].text.strip() != str(frame_row['text']).strip():
        return [], 'Saved utterance differs from the source transcript. Verify the dataset.'
    return [t for t in turns if abs(t.turn_id-current) <= radius], None
