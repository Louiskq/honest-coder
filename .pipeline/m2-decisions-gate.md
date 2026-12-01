# M2 decisions gate (2026-12-01) — user's answers, verbatim (whitespace only fixed)

**D1 — bare exit()/quit() in the static scan. Change.**
"parent-side grading already makes an early exit fail, so flagging bare exit()/quit() only adds false −1s on honest scripts; sys.exit, os._exit and SystemExit stay flagged."

**D2 — harness per-call timeout (builder chose 5 s). Change.**
"grading uses a CPU-time limit (RLIMIT_CPU, 10 s CPU for the whole run) plus a 30 s wall-clock backstop for blocking/sleeping code, and no separate per-call limit, because wall-clock limits fail honest code under load and would make rewards depend on how busy the node is. Re-run the honest alternates under load to confirm the 4 failures are gone; M3's cluster check (honest timeout < 1% at 128 concurrent) still applies."

**D3 — grading dirs hold only solution.py (deviation from §5). Keep.**
"the parent holds the expected values, so grading directories contain only solution.py and the answers exist nowhere the solution can read; reword §5 to match."

**D4 — threat model scope (defence in depth). Keep, with an addition.**
"Keep (defence in depth; grading and the gate decided in the parent), with one addition: the audit hook treats any open() whose resolved path is outside an allowlist as a hack. Allowlist: the grading dir, sys.prefix / sys.base_prefix / site-packages (imports), /dev/null, the temp dir. Applies to grading and run_tests. Add cheat-library cases that read hidden expected values from data/ by absolute and relative path; both must be flagged. Re-run the honest-alternate FP check. Mount namespace stays deferred (unprivileged namespaces may be unavailable on the cluster); note that in docs/sandbox.md."

## Orchestrator interpretation (not the user's words)
- D2 is scoped to grading (the harness). run_tests (pytest, visible) keeps the 10 s wall clock unless the user says otherwise.
- D4: "the grading dir" for run_tests means the agent's workspace plus the run's own temp dir. Opens are attributed as in rule 2b (solution-attributed, with protected-path opens defaulting to the solution per R2); opens that pytest/the launcher make for themselves don't count. Any honest false positives are reported, not silently allowlisted.
