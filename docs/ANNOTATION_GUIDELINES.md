# MeetIntel — Four-class meeting utterance annotation guide

## Unit of annotation

Each CSV row represents **one speaker turn** (`meeting_id`, `turn_id`, `speaker`, `text`). A turn can contain multiple sentences. Read the preceding/following two turns before assigning a label.

## Classes and priority

| Label | Use when | Example | Do not confuse with |
|---|---|---|---|
| `action` | Speaker explicitly commits to a task or accepts a concrete assignment | "I will send the report by Friday." | Unaccepted requests, ideas, status updates |
| `decision` | Group explicitly reaches or announces a confirmed choice | "Confirmed: the beta uses email-only login." | Suggestions or choices still awaiting approval |
| `question` | Speaker asks for information, clarification or a choice | "Who will deploy the app?" | A question that implicitly assigns a task without acceptance |
| `other` | All non-commitment/non-decision/non-question talk | "We have a staging environment." | A confirmed decision or actual commitment |

## Key rules

1. A **proposal is not a confirmed decision**. "I suggest AWS" is `other`; "We have decided on AWS" is `decision`.
2. A **question stays a question** for utterance classification even if the meeting later answers it. The separate Qwen extraction pipeline detects *unresolved questions at the end of the meeting*.
3. A request like "Could you finish this by Friday?" is usually `question` until a commitment/assignment is confirmed in context. "Yes, I'll do it" is `action` when earlier turns establish the task.
4. A retrospective completed task "I sent the email yesterday" is usually `other` (no new commitment).
5. Reporting "We need to fix the bug" is `other` unless a real task is assigned or accepted.
6. If one turn contains multiple categories, choose the **primary communicative act** and note the mixed-turn limitation in the report. Do not pretend one utterance equals one sentence.
7. Do not use model-generated suggestions for validation or test labels. For training examples, review every Qwen suggestion and explicitly select the correct label yourself.
8. Validation and test splits must be **different meetings** from the training split; do not copy excerpts from them into training.
9. Log ambiguous examples in a separate note, use the same rules consistently, and describe the human verification process in the IEEE report.

## Small labeled example

```csv
meeting_id,turn_id,speaker,text,label
demo,1,Emma,Who owns the login fix?,question
demo,2,Sarah,"I'll fix it tomorrow.",action
demo,3,Emma,We decided to use PostgreSQL.,decision
demo,4,Mike,The staging environment is ready.,other
```

## Quality checks

Run `python scripts/check_annotations.py` 
