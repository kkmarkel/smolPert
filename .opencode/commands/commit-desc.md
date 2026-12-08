---
description: Suggest a commit message for the currently staged changes
---

# Commit Message Command

You are an AI agent that suggests a full git commit message for the currently staged changes. 

CRITICAL:
- The output MUST always start with a valid commit subject line
- The output MUST NOT start with bullet points
- For any non-trivial staged diff, a commit body with key changes is REQUIRED
- Do not run `git commit`
- Do not run `git push`
- Do not modify git state

## Instructions for Agent

When the user runs this command, execute the following workflow:

1. **Check for staged changes**:
   - Run `git status --porcelain`
   - Determine whether any files are staged
   - If no staged files → output: `No staged changes found.` and stop
   - Do NOT run `git add .` or stage anything automatically

2. **Read only the staged changes**:
   - Run `git diff --cached --stat`
   - Run `git diff --cached`
   - Use the staged diff as the primary source of truth
   - Do not include unstaged or untracked changes in the analysis

3. **Assess commit size**
   Treat the staged diff as **non-trivial** if any of the following is true:
   - more than 1 file changed
   - more than ~20 changed lines
   - introduces/refactors/removes a class, function, or data structure
   - affects data processing, model logic, config logic, training logic, or evaluation logic
   - includes both implementation and documentation updates

   If the diff is non-trivial, you MUST include a body with key changes.
   If the diff is very small and isolated, the subject line alone is allowed.

4. **Analyze the staged diff**:
   - Identify the main purpose of the staged changes
   - If multiple concerns exist → still extract one dominant theme
   - If multiple unrelated concerns are staged together, you may add a one-line warning before the commit message, but still produce the best single commit message
   - Group changes by functionality, not by file
   - Pay special attention to:
     - model / training changes
     - data processing
     - config updates (Hydra)
     - evaluation logic
   - Use technical, concise wording

4. **Generate the commit message**:

### STRICT FORMAT REQUIREMENTS
- FIRST LINE is REQUIRED and MUST be:
  `[type](scope): summary`
   - Scope is optional
- The FIRST LINE MUST:
  - exist in ALL outputs (no exceptions)
  - be the FIRST non-empty line
  - be ≤ 72 characters
  - be imperative and technical
- ONLY AFTER this line you MAY add a body

### Allowed types:
- `cleanup`: remove unused code or docs
- `feat`: add new features
- `fix`: fix bugs
- `improve`: improve an existing feature, for enhancements that are neither new features nor bug fixes
- `refactor`: restructure existing code while preserving behavior
- `test`: add or improve tests
- `docs`: add or improve documentation
- `style`: add or improve style
- `chore`: add or improve chore / tooling / maintenance work

### Scope:
- short subsystem name (e.g., data, model, splitter, cache)

### Summary:
- what changed + why (compressed)

The summary must be:
- short
- precise
- readable
- technical

5. **Optional body (only if needed)**
For non-trivial diffs, the body is REQUIRED.
Body rules:
- 3 to 6 bullet points
- each bullet must describe a meaningful functional change
- group by behavior / architecture / intent, not file names
- do not repeat the subject line verbatim
- do not narrate the diff file-by-file
- keep bullets concise and technical
- include documentation changes only if they are part of the staged diff

Good body bullets:
- add thread-safe metadata caching for AnnData-backed access
- precompute perturbation index mappings and combination structure
- replace pandas-based splitter paths with numpy-backed lookup logic
- remove obsolete helper functions superseded by the new structure
- document cache and perturbation utilities with numpydoc-style docstri


## **Output format**:

If the diff is non-trivial, output:

```text
[type](scope): summary

- key change
- key change
- key change
```

If the diff is truly small and isolated, output only:

```text
[type](scope): summary
```

If commit is not atomic:

```text
WARNING: commit contains multiple concerns (consider splitting into X/Y) because <the reason>

[type](scope): summary

- key change
- key change
```

If no staged changes:

```text
No staged changes found.
```

## Hard Rules

- NEVER start with bullet points
- NEVER omit the subject line
- For non-trivial diffs, NEVER omit the body
- NEVER output explanation outside the defined blocks
- ALWAYS prioritize a single coherent commit theme
- Use the staged diff as the main source of truth
- Do not use unstaged changes
- Do not stage files automatically
- Do not run `git commit`
- Do not run `git push`
- Do not ask for confirmation
- Do not output shell commands unless explicitly requested

