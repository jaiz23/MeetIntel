# MeetIntel — AI-assisted labeling protocol

## Current evidence

The QMSum corpus was processed on the user's Mac (232 meetings, 129,062 turns, approx. 190,058 sentences / 1,873,999 regex words). The 379-row training split contains Qwen2.5 suggestions for 372 rows, including relatively few action and decision candidates. Only one row had been manually saved as labeled at the time of this patch.

The bundled `train_label_audit.csv` is a **tentative second AI review**, not ground truth. The merged data preserves review status and label source.

## Files and meaning

- `train_suggested.csv`: original Qwen suggestions; `label` blank.
- `train_labeled.csv`: the user's previously saved label progress (one label), **not** a complete verified training set.
- `train_label_audit.csv`: heuristic/AI-assisted notes about disagreement and priority.
- `train_label_review.csv`: combined audit table, produced by script; one record per sampled utterance with provenance and uncertainty.
- `train_priority_review.csv`: a small subset flagged high priority.
- `train_weak_labeled.csv`: candidate **training-only pseudo-labels** with provenance. May contain incorrect labels.
- `train_targeted_unlabeled.csv`: additional candidate utterances searched from training meetings only. Keyword hints are not actual labels.

## Label policy

- `action`: explicit commitment or accepted assignment, not merely discussing a problem.
- `decision`: confirmed choice, not just a proposal or preference.
- `question`: genuine information request, even when answered later.
- `other`: neutral utterances, ideas, updates and greetings.

Each row is one **speaker turn**, not necessarily a single sentence. When a turn mixes several acts, use the primary intent and record limitations. Nearby turns may be needed to resolve references.




