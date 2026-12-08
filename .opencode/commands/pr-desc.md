---
description: Generate a concise, evidence-based PR description
---

Write a PR title and body. Do not modify Git state, commit, push, open, or merge a PR.

1. Read `AGENTS.md` (PR descriptions) and `.github/pull_request_template.md`.
   These are the canonical format and writing rules; do not add another outline.
2. Confirm the actual PR target from the existing PR or the user's instructions.
   If the target is unknown, ask. Never assume `origin/master`, `main`, or upstream.
3. Inspect `git status --short`, `git diff <base>...HEAD`, and
   `git log --oneline <base>..HEAD`, replacing `<base>` with the confirmed ref.
   Describe only committed changes. Use the task/spec for intent and scope.
4. Collect real verification results. Do not attribute tests on a changed working
   tree to the committed revision. Label missing checks, inspection-only baselines,
   and pending CI explicitly. Do not fabricate a before/after run.
5. Output a Conventional Commits title, then the filled Markdown body:
   `## Summary`, `## Evidence`, `## Merge Danger`. No other preamble or sections.
   Use a small visual and clear English, approximately 80% ASD-STE100-inspired
   as defined in `AGENTS.md`. Aim for 120-220 words; small changes can be shorter.
6. Remove placeholders and comments. Check that the evidence supports the claims
   and that risk and rollback statements cover data/artifact effects, not just code.
