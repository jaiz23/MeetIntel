"""Validate three human-reviewed, meeting-disjoint annotation CSVs before training."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.classification import load_splits, LABELS


def run(folder: Path):
    frames = load_splits(folder/'train_labeled.csv', folder/'val_labeled.csv', folder/'test_labeled.csv')
    for name, frame in zip(('train', 'val', 'test'), frames):
        print(f'\n{name}: {len(frame)} utterances from {frame.meeting_id.nunique()} meetings')
        for label in LABELS:
            n = int((frame.label == label).sum())
            print(f'  {label:>8}: {n:4} ({100*n/len(frame):5.1f}%)')
        if name != 'train' and any(not (frame.label == label).any() for label in LABELS):
            print('  NOTE: one or more labels have no examples here; per-class evaluation will be limited.')
    print('\nPASS: complete labels, accepted classes, and no meetings shared across splits.')

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=Path('data/annotations'))
    run(parser.parse_args().folder)
