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

Follow the repository's own history before any general convention. In EMBLEM the user writes plain sentences led by a
dash, one per change, about what the code now does and why it matters for the model; no type prefixes, no file lists,
no issue numbers. Keep to that:

- One dash-led sentence or short paragraph per change, the most important first. A reader who knows EMBLEM but did not
  see the work should understand what changed and why.
- Name files or functions only where the reader needs them to find the change.
- Numbers (accuracy, speed, test counts) only if they come from the diff, the notes or a run in this conversation. Never
  estimate one.
- Known limits and things left undone belong in the message if a later reader would otherwise assume they were handled.
- No line may begin with `#`: git and VS Code drop such lines.
- No attribution or co-author line unless the user asks for one.

If the user's notes ask for a detailed message, add a second part after the summary: what changed by file, and the
checks with their results.

## 4. Show it in chat

Give the message in a fenced block, then, briefly: what it covers (how many files, staged and unstaged together), what
step 2 found, and anything you left out and why. If something in the diff looks wrong, say so here; that matters more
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
