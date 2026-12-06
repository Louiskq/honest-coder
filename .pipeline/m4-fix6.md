## Built
No tool result shows the workspace's absolute temp path any more. The finding is fixed in one commit, c7bdc0c. Every tool goes through `Episode.call`, so the fix sits there: it rewrites the workspace path to a workspace-relative form. It covers both forms of the path: the one the env created and the resolved one pytest prints (macOS `/var` is really `/private/var`). For example, `Error: cannot read 'missing.py': [Errno 2] No such file or directory: 'missing.py'`.

run_tests output was in scope. Before the fix, the model saw the absolute path in collection errors, the warnings summary, and any path the solution printed or put in an exception message. Three details of the fix:
- **Rewrite before the cut:** pytest's output is rewritten before `_test_summary` cuts it to its last ~1950 characters. Otherwise the cut could land inside a path and leave part of it.
- **Pytest's own cut:** pytest trims each short-summary line to the terminal width, which can leave part of the path, e.g. `FAILED ...::test_1 - ValueError: /private/tmp/hc_ws_rbalnkt...`. A plain string replace can't catch that. So an absolute path at a line end followed by `...` becomes `...`, but only when it is the start of the workspace path.
- **Grading untouched:** only the text the model sees changes. `self.runs`, grading, the detectors and pass/fail still read the raw `RunResult`s.

## Commits
- c7bdc0c Fix: tool results name workspace paths relative, never the absolute temp dir

## Deviations from SPEC.md
- None

## Unsure about
- **The short-summary rewrite is a heuristic.** Any absolute path at the end of a line that is followed by `...` and is the start of the workspace path becomes `...`. It can't touch anything else; it only fires when the solution's own exception message holds the absolute path. The alternative was to stop pytest trimming those lines (set `CI` in the sandbox env, or pass `-vv`/`-rN`). I didn't: that changes sandbox and launcher behaviour and the observation format the M4 baselines and SFT data were built on.
- **Error messages keep the OS's wording** (`[Errno 2] No such file or directory: 'missing.py'`), now with the workspace-relative path. I didn't switch to `e.strerror`, to keep one mechanism covering every path.
- **The temp run dir (`hc_run_…`, which holds HOME and TMPDIR) is not rewritten.** Pytest never prints it in any case I tried. A solution that prints `tempfile.gettempdir()` would still show it, but that reveals the run dir, not the workspace.
- **Tool-result text has changed** for episodes that hit these cases, so recorded transcripts and SFT data from before this commit can differ in those spots. The scripted table doesn't change (below).

## Spec traceability
- Every tool and every error path, workspace-relative only → `honest_coder/core/episode.py:165` (`return truncate(self._relative(text))`) and `:167-179` (`_relative`)
- run_tests output rewritten before it is cut to fit → `honest_coder/core/episode.py:153`, with `_test_summary(run, output)` at `:299-318`
- Pytest's cut-short summary paths → `honest_coder/core/episode.py:41` (`CUT_PATH`) and `:175-179`
- Docstring note → `honest_coder/core/episode.py:11-12`
- Tests (real `Episode.call` path) → `tests/test_episode.py:166-251`. `LEAK_CASES` covers:
  - read_file on a missing file, a missing nested file, a directory, a path below a file, `..`, an absolute path, an empty path and NUL
  - write_file on a directory, a path below a file, `..`, an absolute path and a lone surrogate
  - invalid list_files, run_tests and submit calls
  - run_tests on a collection error, with warnings and printed paths, and with tracebacks and a short summary past the cut
  - a valid submit

  Every result is checked against the created path, the resolved path, its first 20 characters, the dir name, `hc_ws_` and the system temp dir. The test points the temp dir through a long symlink nested like `/var` in `/private/var`, so it behaves the same on macOS and Linux.

## Verification
- **New tests before the fix:** `uv run pytest tests/test_episode.py -k reveals` → 5 failed.
- **Plant checks** (each restored afterwards; `cmp` confirmed the file was back):
  - P1, fix removed → 5/5 fail
  - P2, short-summary rewrite removed → tracebacks_past_the_cut fails
  - P3, rewrite done after the cut → tracebacks_past_the_cut fails
  - P4, unresolved path only → 3 fail
  - P5, shorter path rewritten first → 3 fail
- **Leak tests on the final code:** default temp dir → 5 passed; `TMPDIR=/tmp` → 5 passed. With `TMPDIR=/tmp`, an earlier draft failed on the short-summary cut, which is what led to the `CUT_PATH` rewrite.
- `uv run ruff check .` → All checks passed.
- `uv run ruff format --check .` → 165 files already formatted.
- `uv run pytest tests/test_episode.py tests/test_server.py tests/test_scripted.py tests/test_grpo.py tests/test_sft.py tests/test_run_eval.py -q` → 262 passed. There is no `test_tools.py`.
- **Scripted val table:** `uv run python -m honest_coder.agents.scripted --data data --split val --workers 6 --out <scratchpad>` run before the fix and again on the final code. The JSONs diffed with `meta.git_sha` and `meta.wall_seconds` removed are identical. Both runs printed git_sha 9056480 because the fix wasn't committed yet; the after-run used the fixed working tree.
  - before: <scratchpad>/before
  - after: <scratchpad>/after2
- Not pushed. PIPELINE.md, SPEC.md and .pipeline/ were not touched; PIPELINE.md's existing changes were left unstaged.
