---
topic: scaling with final-batch training loss
issue: https://github.com/Open-Athena/marin-dna/issues/605
description: Eight-model W&B loss-history analysis for the Marin DNA paper.
author: Codex on behalf of the MarinDNA authors
---

# Final-batch scaling analysis logbook

## 2026-12-11 · LOSS-605-001

Does mean terminal training loss support the same fixed-exposure scaling pattern as the human monitoring loss?
The primary endpoint uses 10 steps, with 50- and 100-step sensitivity checks.

The source snapshot pins the paper at `0520a453a9a046cd045670ea4f42112d6cf2440e` and uses the stable W&B IDs archived at that revision.
From `scripts/issue605`, `python fetch_history.py` collected 3,288 finite, distinct run-step records across all eight runs.
All 272 S11 anchor values matched the archive to absolute tolerance 1e-7.
The terminal and S11 windows are complete, including both anchors in the final 100 steps.

The offline analysis entry point is `uv run --script analyze.py`.
At this milestone, the shared local compute lock was occupied, so the fit and figure command exited before Python started.
The next milestone is to reproduce the monitoring baseline, inspect the three figures, and post verified fit and correlation results to the issue.
The choice of figure for the manuscript remains a follow-up.
