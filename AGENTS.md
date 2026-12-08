# smolPert agent instructions

Read [.opencode/AGENTS.md](.opencode/AGENTS.md) for the development guide.
The PR rules below apply to all agents, including PR descriptions generated with
`gh --body` or `--body-file`, which do not automatically fill the GitHub template.

## PR descriptions

Use [.github/pull_request_template.md](.github/pull_request_template.md) for every
new or rewritten PR body and any comment that serves as the full PR description.
These repository rules take precedence over a generic PR-writing skill's format.
Short review replies and status comments do not need all three sections.
This is a writing contract, not permission to commit, push, open, or merge a PR.

### Scope and length

- Read the committed diff against the actual PR target and the linked task/spec.
  Use commit messages for context, not as evidence of implemented behavior.
- Confirm the base branch from the existing PR or the user's target. Do not assume
  `master`, `main`, or the current branch's upstream is the PR target.
  If the target is unknown, ask before describing the comparison.
- Exclude staged, unstaged, and untracked changes from the PR's claimed scope.
  Identify the tested revision and any relevant working-tree changes in evidence.
- Use a Conventional Commits title: `type(scope): short imperative summary`.
  Scope is optional. Aim for at most 72 characters. Use the existing repository
  types: feat, fix, improve, refactor, test, docs, style, chore, or cleanup.
- Start the body at `## Summary`. Keep exactly the three template sections.
  Aim for 120-220 words; a small change can be shorter. Stay below 300 words unless
  a safety or compatibility detail requires more. Do not pad to reach a minimum.
- Group by behavior, not by file. Skip preambles, file inventories, development
  diaries, repeated summaries, and large logs. Link detailed reports instead.
  Keep necessary risk information in the body, not only behind a link.

### English: approximately 80% ASD-STE100-inspired

Use clear technical English, with approximately 80% adherence to the practical
ASD-STE100 style principles below. This is a qualitative writing target, not a
measured compliance score or a claim of formal ASD-STE100 conformance. The project
relaxes controlled-vocabulary restrictions to preserve exact scientific meaning.

- Use short sentences, usually at most 20 words, with one idea per sentence.
- Prefer active voice, simple verb forms, and explicit subjects.
- Use one term for one concept. Prefer common, concrete words: "use", not "utilize".
- Avoid idioms, metaphors, promotional language, vague pronouns, and noun chains.
- Expand unfamiliar abbreviations once. Keep established domain terms when needed.
- Preserve exact API names, Hydra keys, paths, units, metrics, and model names.
  Do not simplify away scientific qualifications or change an identifier for style.
- Use direct risk language: "Reversible" or "Hard to reverse", not "two-way door"
  or "one-way door"; "Affected scope", not "blast radius".

### Required content

1. **Summary**: state the change and reason in one or two sentences. Add the
   smallest useful visual, normally one 3-8-line text block: before/after flow,
   pseudocode, call tree, or focused diff. Use Mermaid only when it is clearer.
   For a trivial edit, a one-line `Before -> After` is enough. Do not repeat the
   full diff or draw several diagrams that say the same thing.
2. **Evidence**: show the relevant before/after behavior and the exact commands
   with observed results. For a fix, prefer the same regression test before and
   after. Label inspection-based "before" claims as such if not executed.
   For a new feature, give the expected behavior and observed check. For docs,
   report the document checks; do not imply that runtime tests ran.
   Never invent a baseline, test count, screenshot, benchmark, or output.
   State `Not run: <check> - <reason>` for missing required checks. Distinguish
   failed, pending, skipped, and passed checks; local results are not CI results.
   For scientific claims, name the data/split, config, seed, and metric needed to
   interpret the result, or link a report with these details. A smoke test is not
   evidence of improved model quality.
3. **Merge Danger**: state reversibility, affected scope, the concrete failure
   risk, and the rollback action or recovery limit. Reverting code does not undo
   data writes, deleted artifacts, published outputs, or external side effects.
   Flag destructive data/cache/checkpoint changes and incompatible APIs/formats
   as hard to reverse when recovery is not demonstrated. For split, preprocessing,
   metric, or default changes, state whether old results remain comparable and
   whether artifacts or benchmarks must be regenerated. If unknown, say so.

Before delivery, remove template comments/placeholders, verify each claim against
its source, and check length and risk wording. Refresh the body after material
changes to the diff, test results, or risk assessment. Use issue links only when
relevant; do not claim an issue is closed unless the PR resolves its full scope.

Adapted from [AI Hero: The /pr Skill](https://www.aihero.dev/skills-pr):
Summary, Evidence, Merge Danger; the smallest useful visual; observed evidence;
and an explicit reversibility and impact assessment. The plain-English style and
length guidance above are smolPert-specific adaptations.
