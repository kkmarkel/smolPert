<!--
Follow AGENTS.md: clear English, approximately 80% ASD-STE100-inspired;
this is a style target, not formal compliance. Aim for 120-220 words;
small changes can be shorter. Keep these three sections. Remove all
comments and placeholders before delivery. Do not invent test results.
-->
## Summary

<What changes, and why? One or two short sentences.>

```text
Before: <old behavior or structure>
After:  <new behavior or structure>
```

<!-- Replace the block with a small flow, pseudocode, or focused diff if clearer. -->

## Evidence

- Before: <observed result, or explicitly labeled code inspection; no invented run>.
- After: `<exact command>` - <observed result and tested revision/environment>.
- Not run: <required check and reason; remove if no required checks are missing>.

<!-- For docs/new features, use document checks or expected vs observed behavior.
For scientific results, include or link the data/split, config, seed, and metric. -->

## Merge Danger

- Reversibility: <Reversible / Hard to reverse / Unknown; reason and rollback or recovery limit>.
- Affected scope and risk: <what could break; compatibility or result-comparability impact if relevant>.
