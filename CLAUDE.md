# Claude guidance: transformers-from-scratch

Bhaskar's learning repo. It builds a char-level GPT from scratch (NumPy, then PyTorch), and doubles as raw material for a future blog or short course.

**Spec:** "Transformer From Scratch — Problem Statement", a private Claude Doc read through the Claude Docs connector. Its link is in the "Goal + sources" line of the tracking note below; never put the link in this repo, which is public. It is the source of truth for the milestones and the math must-haves.
**Status and time tracking:** `../../_tracking/obsidian/personal/learning/transformers-from-scratch.md` (Bhaskar's private tracking repo, not part of this one)

## Hard rules

- **No AI-written implementation code.** Bhaskar writes all code under `milestones/` and `code/`. Claude may quiz him, review his code, point out bugs, explain concepts and run his scripts, but never writes the solution. Reference code is off limits until M7 passes.
- **Paper first, then NumPy.** Ask for a prediction before running anything.
- **Never fabricate results.** Log only what was actually run or answered.

## What lives where (one source of truth each)

| Where | What |
|-------|------|
| This repo | Code, drills (problems and answers kept in separate files), `mistakes.md`, `clicks.md` |
| `_tracking/.../learning/transformers-from-scratch.md` | Status line, time estimate, and a short session log pointing here. No drill content |
| Claude Doc (spec) | Milestones and must-have checklist. Tick items there when done. At a major milestone (e.g. after M4), export a markdown snapshot to `docs/spec-snapshot-YYYY-MM-DD.md`. Don't sync continuously |
| Daily notes in `_tracking` | Slots plus one line of progress |

## Logging during a session

- **Wrong answer** → append to `mistakes.md`: date, item, what I said, and *why my rule was wrong* in one line.
- **Something clicked** → append to `clicks.md` under `Click:`, in Bhaskar's own words, the same day.
- **Missing prerequisite found** → append to `clicks.md` under `Needed first:`. These entries decide the course's chapter order.
- **New drill set** → `drills/NN-topic-problems.md` holds problems only. `drills/NN-topic-answers.md` holds the verified answers. Keep them apart so a learner can try the problems first.
- **Milestone or must-have done** → update the README progress table, tick the item in the spec doc, and add one line to the `_tracking` session log.
- **End of every session** → append a row to the spec doc's "Progress log" table (Date · Item · What broke / what clicked), the same day. Use the Claude Docs tools (`read` the doc, `view` the table, `insert` a row at the table end); never web-fetch the doc's link. This step is easy to miss, so check it before closing the session.

## Not yet

Don't build blog or course tooling (site generators, chapter restructuring, publishing setup) before M4, and ideally not before M7. The chapter order isn't known until the hard parts are done, and scaffolding now pulls effort away from learning.

## Git

GitHub account `25b3nk`. Identity (`user.name`, `user.email`) is already set in this repo's local git config; don't change it. Remote: `git@gh:25b3nk/transformers-from-scratch.git`.
