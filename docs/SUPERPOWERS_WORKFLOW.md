# Superpowers — KineForge engineering workflow

Adopt the owner's engineering methodology for using the existing instrument. This is not a new solver implementation or authorization to change the frozen kernel. Use current Superpowers skills when available; otherwise follow the local procedure below. Owner instructions, project constraints, safety and exact contracts take precedence. No plugin installation or copied plugin bundle.

| Situation | Skill |
|---|---|
| Start / design | using-superpowers; brainstorming |
| Multi-step work | writing-plans |
| Authorized implementation or bug fix | test-driven-development |
| Reproducing a defect | systematic-debugging |
| Execution | executing-plans; subagent-driven-development; dispatching-parallel-agents |
| Isolation | using-git-worktrees |
| Review | requesting-code-review; receiving-code-review |
| Evidence / finish | verification-before-completion; finishing-a-development-branch |
| Skill upkeep | writing-skills; diagnosing-superpowers |

1. Read AGENTS, current task, exact SHA, README, [FORMAT](FORMAT.md), and relevant motion/dynamics contracts. Reuse existing tools; do not make a parallel solver. For a defined task, avoid repeated approvals; document decisions and risks. New kernel development requires separate authorization.
2. Plan one coherent task with acceptance metrics, exact inputs/outputs, commands, file scope and negative cases. Leading agent does the available offline analysis and tests; Cursor/Codex does only specifically assigned native/blocked checks. No invented subagents; if unavailable, execute inline and separate self-review from independent review.
3. For an authorized code change, write and run a failing test first (RED), confirm the expected failure, make the minimal change, run GREEN and regressions, refactor and rerun. For a clip adjustment, use an unchanged real input as the baseline, measure key/trajectory errors, anatomy/rig constraints, timing, contacts, support and smoothness before and after. Keep original authored keys and hashes. No changing acceptance tolerances to force a pass. If blocked, record RED_NOT_RUN and the exact cause; do not claim TDD_PASS. For docs-only use static before/after checks, not runtime TDD.
4. For a defect, reproduce with exact command, inputs, logs and exit; isolate whether it comes from coordinate/rig interpretation, optimization, keyframe interpolation, contact/dynamics or export. Test the suspected root cause before changing code. No random patches or repeated identical attempts.
5. Verify the relevant public synthetic checks (documented command: `python -m unittest discover -s tests -v`) when affected, independent analytic/reference comparisons and candidate metrics. Use a fresh unique output directory, never overwrite original poses or accepted clips. KINEMATIC_CANDIDATE is not physical validation; REVIEW_REQUIRED is not approval; sample feasibility is not a continuous guarantee. Native engine contact and exported motion acceptance require their own evidence.
6. Review against the spec and diff, inspect actual logs and exit codes, exact tested SHA, rig/input provenance, results and limits. Do not automatically accept review suggestions. Historical test results remain historical. For documentation-only changes verify diff and links, no unnecessary numerical regression.
7. GitHub stores code/tasks/status; authorized files use the owner's configured private AI_WORKSPACE/KineForge INPUT/OUTPUT/QA/ARCHIVE. Determine the real local Google Drive for desktop mount without guessing a drive letter. Unique archive names, manifest with file hashes, size and SHA256, purpose and relative path in the authorized task channel, receiver integrity checks before extraction. No private folder IDs, credentials, private datasets or licensed game assets in this public repository. No Desktop Commander. No overwrite, deletion of others' files, merge, main modification, auto cleanup or public sharing. If blocked, preserve output locally, record exact reason and continue independent tasks.

## Evidence template
base/target/tested SHA; exact tool version; input hashes; plan; RED command/expected failure/exit or RED_NOT_RUN; GREEN/regression command/counts/exits; candidate metrics; review findings; offline/native scope; limitations; private delivery status; PASS/FAIL/BLOCKED/NOT_RUN.

## Scope of this integration
Documentation only. README_RU baseline lacked the link and AGENTS/AGENT_START were absent at the pinned base; no solver, fixture, or pipeline change. Static checks do not prove actual agent behavior. Independent subagent pressure tests and native Cursor skill activation NOT_RUN (no subagent tool in the integration session).
