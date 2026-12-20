---
name: pcom
description: Propose a commit message for the current changes. Assesses everything that differs from the last commit, shows the message in chat and loads it into VS Code's Source Control message box. Never stages or commits anything.
argument-hint: "[optional: notes to use, a focus, or \"detailed\"]"
disable-model-invocation: true
allowed-tools: Bash(git status *) Bash(git diff *) Bash(git log *) Bash(git ls-files *) Bash(git rev-parse *) PowerShell(git status *) PowerShell(git diff *) PowerShell(git log *) PowerShell(git ls-files *) PowerShell(git rev-parse *) Edit(.git/SQUASH_MSG)
---

# Commit message for the current changes

The user wants a commit message for everything that differs from the last commit, shown in chat and placed in VS Code's
Source Control message box, so that he can read it, discuss it, and commit himself when he is satisfied. Your part ends
with the message: **you do not stage, commit, stash, reset, check out or otherwise change the index, the working tree or
the history.** The one file you write is `.git/SQUASH_MSG` (step 5).

Notes from the user for this run, if any: $ARGUMENTS

## 1. Read the changes

Use read-only git commands, without options that write (`--output`, `-o`):

- `git status --short` and `git diff HEAD --stat` for the list. `HEAD` against the working tree covers staged and
  unstaged changes together, which is what the message is about unless the user says otherwise.
- `git diff HEAD` for the content. On a large change read it file by file (`git diff HEAD -- <path>`), all of it: the
  message must rest on what changed, not on file names.
- `git ls-files --others --exclude-standard` for new, untracked files; read them, since no diff shows them.
- `git log -8 --format=%B` for how this repository's messages are written.

Where a hunk does not explain itself, open the code around it. If the notes above name a file or folder (a DevLog, draft
commit texts, a return document), read it for the reasons and the measured numbers. The diff stays the authority: state
only what it shows or what you have checked.

## 2. Look for what should not go in

Report these in chat, outside the message, and let the user decide:

- Machine-specific values (in EMBLEM: the Julia environment path in `.vscode`, the table set or point count in
  `example_caller.jl`), debugging leftovers, commented-out code, scratch files.
- Secrets, credentials, large binaries.
- Changes that belong to different subjects and would read better as separate commits. Say which files would go where;
  do not split anything yourself.
- Anything in the diff you could not explain.

## 3. Write the message

The message has a fixed layout. Sections are separated by one blank line; drop any section with nothing in it.

```
<Subject: one line, at most 72 characters, no dash, no final period>

<Area>:
- <change>: <effect or reason>
- ...

<Area>:
- ...

Callers:
- <what a caller of the API, the C/F90 library or the table sets must change>
```

- **Subject:** the commit's main point, as git log and GitHub show it in one line (e.g. `Dead-code cleanup, round 1;
  melt dV fixed to Zhang 2024`).
- **Areas:** EMBLEM's own parts, most important first: Solver, Laws, Tables, GPU, C/F90 library, API, Tests, DevLog and
  reports. One area per subject of the change, not per file. A small commit on one subject (up to about four items) skips
  the areas: subject, blank line, then the dashes.
- **Callers:** only when something outside EMBLEM must follow: an exported function's signature, a `Settings` field, the
  C/F90 layout (`EMBLEM_SET_*`, `EMBLEM_NSET`), a table format. In EMBLEM, name the section of
  `DevLog/StagYY_adjustments.md` that holds the StagYY side.
- **Changes only:** no test results, checks or open items in the message. Those go in the chat report (step 4).

Each item is one short line, dense in information:

- One change per dash, ideally one line (about 100 characters), two at most. Lead with the thing changed (function,
  setting, law, file), then a colon and the effect or the reason.
- Every line states a change: removed, added, fixed, or old → new. A new signature or a state alone (`X: Y`, with
  nothing to compare it to) tells the reader nothing.
- Cut what carries no information: "this commit", "now", "in order to", "significantly", repeated subjects. Keep the
  words a reader needs to understand the line without the diff.
- Symbols and units where they shorten: →, =, ≤, ×, µs/pt, GPa.
- Names go into the message without backticks: solve_point(p, src, s, prev), Settings.melt_dV.
- Numbers only where they describe what a change does (speed, accuracy), and only if they come from the diff, the notes
  or a run in this conversation. Never estimate one.
- Examples of the density wanted:
  - `- Settings.melt_dV, MeltVolumeModel removed: iron term uses Zhang 2024 fit 1 only (was the default)`
  - `- Seeded call: solve_point(p, src, s, dev, prev) → solve_point(p, src, s, prev)`
  - `- DEVICE_STAGE switch removed: Float64 backends always prepare on the device`
- No line may begin with `#`: git and VS Code drop such lines.
- No attribution or co-author line unless the user asks for one.

If the user's notes ask for a detailed message, add a `Files:` section after the areas: one line per file or folder with
what changed in it.

## 4. Show it in chat

Give the message in a fenced block, then, briefly: what it covers (how many files, staged and unstaged together), what
step 2 found, the checks run on these changes and anything left open (both kept out of the message), and anything you
left out and why. If something in the diff looks wrong, say so here; that matters more
than the wording of the message.

## 5. Load it into the Source Control box

VS Code's Git extension fills the message box from `.git/SQUASH_MSG` each time it refreshes the repository's status.

1. Find the repository root with `git rev-parse --show-toplevel`. If `<root>/.git` is a file and not a folder (a linked
   worktree or a submodule), VS Code does not read the message from there: skip this step and say so.
2. Do not write if a merge, rebase or cherry-pick is in progress (`MERGE_HEAD`, `rebase-merge`, `rebase-apply` or
   `CHERRY_PICK_HEAD` exists in `.git`), or if `.git/SQUASH_MSG` already exists with text that is not an earlier proposal
   of yours from this conversation: git put it there. Show the message in chat only and explain.
3. Otherwise write the message to `<root>/.git/SQUASH_MSG` with the Write tool: the text as shown, UTF-8, ending with a
   newline. Do not use a shell redirect on Windows (it writes another encoding).
4. Tell the user where it is and how it behaves:
   - The box takes the text at the next refresh (the refresh button of the Source Control view forces one), but only if
     the box is empty or still holds your previous proposal. Text he typed himself is never replaced; he can clear the
     box to receive the proposal.
   - `git commit` in a terminal offers the same text.
   - git removes the file with the next commit. To withdraw the proposal without committing, delete the file.

## 6. Afterwards

When the user asks for changes to the message, revise it, show it again and write the file again. If he asks you to
commit, that is a new request: follow his rules for commits (in EMBLEM he commits himself unless he says otherwise).
