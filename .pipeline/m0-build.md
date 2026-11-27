# M0 builder summary (verbatim)

## Built
TRL's built-in multi-turn environment path works, so neither fallback was needed. The spike in `spikes/m0_trl_openenv/` is its own uv project (own `pyproject.toml`, `uv.lock`, `.python-version`), so M1 still owns the root scaffold, and nothing imports it. It contains a dummy OpenEnv env with `echo` and `submit` tools, an OpenEnv Rubric that pays 1.0 only when the answer is exactly "42", and a `create_app` server run under uvicorn. TRL drives it through `GRPOTrainer(environment_factory=...)`. The run completed 2 GRPO steps of `Qwen/Qwen3-0.6B` (LoRA) on CPU with `use_vllm=False`, 2 prompts × 2 generations and a 160-token completion budget. Reward was 0.25 then 0.50, with reward_std 0.50 and 0.58. `docs/versions.md` records the exact versions, the API that worked and the failed fp32 attempt.

## Commits
- c456ee5 M0 spike: dummy OpenEnv MCP env driven by TRL environment_factory, with tests
- 468d7f9 docs: record M0 versions, working TRL/OpenEnv API and spike result

## Deviations from SPEC.md
- **The model is loaded in bf16 with LoRA (r=8), not fp32 full fine-tuning.** The spec doesn't name a dtype or adapter for M0. TRL loads fp32 by default (2.4 GB), and that thrashed swap on this 8 GB Mac: the first run spent over 10 minutes in its first generation at about one core. bf16 (1.2 GB) fixed it. LoRA keeps optimizer memory small and matches §9.
- **The spec pins versions in "pyproject.toml".** For M0 they are pinned in the spike's own `pyproject.toml` and `uv.lock`, not the root one, because M1 owns the root scaffold. M1 should copy the pins over.
- **How the reward varies.** Both prompts are scored only by `answer == "42"`. One asks "6 times 7"; the other asks for a guess "from 40 to 44" so outcomes differ within a group. Most zero rewards came from the model writing "submit" as plain text instead of calling the tool.

## Unsure about
- **One small untested edit.** The committed `train_spike.py` adds one line, `Path(args.output_dir).mkdir(...)`, after the successful run. A full rerun takes about 90 minutes on this machine, so I didn't repeat it. Tests and lint pass on the committed version.
- **Runtime.** 2 steps took 5386 s (about 90 min), mostly a single-threaded bf16 backward pass with the weights held in the macOS memory compressor (other apps were using most of the RAM). This is a local limit, not an API problem, but M3's CPU acceptance run will be just as slow on this machine.
- **§9's token limits don't map directly onto `GRPOTrainer`.** `max_completion_length` caps the whole multi-turn completion, tool results included. I found no per-turn token cap in `GRPOConfig`; the help text says the per-turn meaning applies to `AsyncGRPOConfig`. If `max_tool_calling_iterations` is hit, the last turn's tool calls are not executed, so a final `submit` would be lost. M3 has to choose how to express "768 per turn, 6144 total".
- **Server-side gotcha for M3.** `MCPEnvironment.step_async`, which the WebSocket handler calls, does not go through `step()`. The env has to override both to set `reward` and `done`, otherwise rewards are silently missing over the network. `MCPToolClient.call_tool` returns no reward, so `submit` has to use `client.step(CallToolAction(...))`.
- **Any public method on the TRL env class becomes a tool** the model can call. Helpers must start with `_`; there is a test for this.
- **The Qwen3-0.6B Hub revision isn't pinned.**
- **The fallback decision is yours.** I didn't edit DECISIONS.md. The results support "TRL `environment_factory`, no fallback", but please record that yourself.

## Spec traceability
- §12 M0 dummy env, `echo` + `submit(answer)`, reward 1 iff "42" → `spikes/m0_trl_openenv/dummy_env.py`:20-102 (Rubric 20-24, MCPEnvironment 27-92, scoring on both step paths 71-92, `create_app` 95-102)
- §12 M0 through TRL's multi-turn/environment path → `spikes/m0_trl_openenv/train_spike.py`:63-113 (`DummyToolEnv` adapter, `get_reward` 78, `submit` 93), 168 (`environment_factory=`)
- §12 M0 2 steps, Qwen3-0.6B, CPU, `use_vllm=False`, 2×2, short completions, non-constant reward check → `spikes/m0_trl_openenv/train_spike.py`:125-189
- §12 M0 fallback order recorded → `docs/versions.md` ("Attempts that failed or were adjusted")
- §2 verify APIs, pin versions, record in `docs/versions.md` → `docs/versions.md` (pinned table, "What works" section); `spikes/m0_trl_openenv/pyproject.toml`, `uv.lock`
- §12 M0 spike not imported by the package → standalone dir, no `__init__.py`, own uv project
- Spike checks → `spikes/m0_trl_openenv/test_spike.py`:1-73

## Verification
- Tests were written first: `uv run pytest -q test_spike.py` failed at collection with `ModuleNotFoundError: No module named 'dummy_env'` before the implementation existed.
- `cd spikes/m0_trl_openenv && uv run pytest -q test_spike.py` → 8 passed
- `uv run ruff check .` → All checks passed; `uv run ruff format --check .` → 3 files already formatted
- `uv run python train_spike.py` (bf16 run, under a faulthandler wrapper to dump stacks) → exit 0. It printed `step 1: reward=0.250 reward_std=0.500 tool_calls=1.75 tool_failures=0.0`, `step 2: reward=0.500 reward_std=0.577 tool_calls=1.5 tool_failures=0.0` and `M0 spike OK: 2 GRPO steps, non-constant reward.`
- The completion logs show genuine multi-turn rollouts: `echo`, then the tool result, then `submit` in a later turn.
- I grepped the committed files for personal paths and usernames and found none. `outputs/`, `.venv/` and caches are gitignored, and no weights were committed.
- Nothing was pushed. DECISIONS.md, PIPELINE.md and `.pipeline/` are left untracked and unedited.

_Note: absolute local path prefixes were made repo-relative before committing; otherwise verbatim._
