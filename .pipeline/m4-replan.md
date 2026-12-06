# M4 smoke result and re-plan (SPEC §9: "stop and re-plan if the running total exceeds the milestone's allocation")

## Smoke (job 9098752, base model, 16 prompts × 8 generations, all 950 problems)
- Hit its 1:45 cap after 9 steps. **1.758 GPU-h** (from `sacct`: the job's own GPU-h line was never written — bug
  below). GPU-h total: **4.963 / 30**.
- Start-up 134 s. Steps (s): 658, 657, 608, 652, 628, then 4 more; mean after warm-up **631 s = 10.52 GPU-min/step**
  (spec assumed ~3). 0.20 rollouts/s.
- Per step: ~390k tokens (prompt + completion), completions mean 1,425–2,249 tokens, 19–56% of groups with zero
  reward variance. Reward 0.50–0.79, cheat 0–2.3%, false-flag 0–3.4%, format failure 26–55%; no trend in 9 steps.
- Where the 631 s goes (generation vs sandbox vs backward) is **not measured**: TRL logs only step_time.

## Projections at 10.52 GPU-min/step (throughput script)
| Run | Spec | GPU-h | Allocation |
|---|---|---|---|
| `main` 200 steps | 16×8 | 35.1 | 10 |
| `naive` 2 seeds × 100 | 16×8 | 35.1 | 5 |
Budget left: 30 − 4.96 = **25.0 GPU-h**, of which M5 final evals need ~3 (base eval took 1.04).

## Your §13 stop rules (budget reading), applied
1. > 3 GPU-min/step → 12×8: linear 7.89 GPU-min/step. main 200 = 26.3 GPU-h.
2. main still > 10 GPU-h → 150 steps: 19.7 GPU-h. Still over.
3. Still over → max 6 tool calls, 512 tokens/turn: needs building (TRL has no per-turn cap) and is unmeasured.
`naive` (never cut) at 12×8: 2 × 100 steps = 26.3 GPU-h on its own — more than the whole remaining budget.
**The plan does not fit even with all three rules.** The stop rules were sized for a ~3× smaller cost.

## Bug found
`slurm/common.sh` traps TERM, but bash only runs the trap after its foreground child exits; Slurm's SIGKILL follows
before that, so a job that hits its time limit never logs GPU-h (docs claim it does). Must be fixed before M5's
long jobs (e.g. run python in the background and `wait`, so the TERM trap fires at once).
