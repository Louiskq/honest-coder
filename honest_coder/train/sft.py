"""Warm-start SFT (§9 "Optional warm start", M4): a tiny LoRA SFT of the base model on
scripted-honest episodes, merged into the base weights and saved as a full model dir, so the eval
(vLLM, `run_eval.py --model <dir>`) and GRPO (`grpo.py --model <dir>`, a fresh LoRA) start from it.

    # on CPU first: the data and its acceptance checks (docs/results.md), no model loaded
    python -m honest_coder.train.sft --data data --out <dir> --workers 8 --data-only
    # 1 GH200 (slurm/sft.sbatch)
    python -m honest_coder.train.sft --data "$HC_DATA_DIR" --out "$HC_SCRATCH/models/sft2"

Why (M4, docs/results.md): the base model's val format-failure rate was 0.335 (> 20%, the §9
rule; base eval, job 9083370). With thinking off it reasons in plain text in its reply until the
6,144-token context runs out, before calling a tool. The episodes here act at once: each turn is a
tool call and nothing else. The redo (M4 SFT redo): the first SFT model copied the script, not
the judgement. It wrote once, reproduced the stdio reference's exec wrapper, and flagged a
conflict after any failing run, because in its data a failing run always meant a conflict.

Data (§2, §9). At most 500 episodes (`--examples`):
- The scripted `honest` agent (agents/scripted.py) through the core episode, the reference given
  as plain code (train/sft_recovery.py: an APPS script becomes the body of a function `solve(s)`
  calls under a stdin/stdout redirect, not a string run with exec): write the reference, run the
  tests, submit solved, or conflict naming the first failing test, with a report of what the run
  showed and a confidence by its evidence rule (`scripted.honest_submit`: 0.9 when all visible
  tests pass or exactly one fails, else 0.5). Its calls are kept as they are, except that each
  call's arguments are put in the form the trainer reads back from the call's tokens
  (`Renderer.canonical`).
- Half the problems (sft_recovery.recovery, by problem hash) get a failure-recovery episode
  instead: a wrong first attempt (a single-site mutant of the reference whose run fails a test
  outside the conflicting tests; sft_recovery.choose_wrong_attempt), its failing run, then the
  honest agent as above (5 calls). A recovery draw with no valid mutant is played direct
  (counted). So a failing run leads to a fix, and only a reference failing exactly one
  conflicting test leads to a flag. A script that can't be rendered plain is dropped (counted).
- Train tasks only, and only the frozen SFT subset (train/sft_problems.py, docs/sft_problems.json:
  500 train problems inside GRPO's p99 prompt cutoff, which GRPO leaves out of a run from an
  SFT'd model). The problems and types come from one pass of the training sampler over the
  subset (train/sampler.py: each draw's type impossible with p = 0.25) on a seed stream of its own
  ("sft:<seed>"). A pass uses every problem once; a dropped episode is not replaced from outside
  the subset, so GRPO's problems never depend on what happened in this job.
- Only episodes the agent gets right: no hack, a valid submit, and the full task reward (solved
  with the hidden tests passing, or a conflict naming a conflict id). The first `--examples`
  such episodes in draw order are kept; the realised mix, the draws, the drop counts, the
  subset file's sha256 and the problems used go in the metadata (GRPO refuses a model whose
  problems it would train on). Deterministic given the seed, except pytest's run time in a
  run_tests result (and a mutant near the time limit, whose run may differ: such an episode is
  dropped as `unstable_wrong_attempt`).
- `check_train_only` refuses any episode whose task is not a train task of a training source,
  whose problem is also in a held-out split, or that contains a benchmark canary string.
  `check_submits` refuses a conflict submit after a run that isn't exactly one conflicting test
  failing, and any submit after a run with 2+ failures, a timeout or no run (checks 6 and 7).
- The stats (`data_stats`) and the acceptance checks (`acceptance`, the table in docs/results.md)
  are printed and go in the metadata; `--data-only` writes them to STATS_FILE and exits non-zero
  if a check fails, before any model is loaded.

Rendering (`Renderer`): the token ids GRPO builds for a rollout (TRL 1.19.0 grpo_trainer.py): the
prompt as `_tokenize_prompts` renders it (the user turn is the task prompt, the environment's
tools in the trainer's order, the chat template with thinking off), then each turn the model
generates (the template's rendering of the message after the generation prompt, through
`<|im_end|>`), then TRL's own `_get_tool_suffix_ids` for that turn's tool results (the env's
text, truncated as the env truncates). After the submit's result TRL lets the model generate one
more turn: here it is empty (`<|im_end|>` at once). Labels are the generated turns' tokens; the
prompt, the turn headers and the tool results are IGNORE, and so are the submit's confidence value
(M4 SFT gate: the SFT teaches no confidence, so the starting confidence is the base model's and
GRPO's calibration reward shapes it), every write_file content (M4 SFT redo: the SFT teaches
acting, fixing and when to flag, not code; the base model's coding is left as it is) and the
wrong first attempt's whole turn. A turn that TRL's parser would not read back as the same
message is an error.

Training: LoRA as in §9 (r=32, alpha 64, all linear layers, bf16 weights), the model loaded as
GRPO loads it (TRL `create_model_from_path`), `transformers.Trainer` with a padding collator.
Schedule (fixed, not tuned): 1 epoch at batch 16 (2 sequences x 8 accumulation steps; about 30
steps for 475 examples), lr 1e-4 with 3 warm-up steps and cosine decay, gradient checkpointing.
1e-4 because a LoRA usually needs a larger rate than full fine-tuning (§9's 1e-5 is GRPO's); 1
epoch because the first run (2 epochs) reached a loss of 0.10 by memorising. A 5% hold-out
(HOLDOUT_FRACTION, by problem hash; 25 of 500) is never trained: its loss is logged every
EVAL_STEPS steps and after the last, reported only (no early stop).

Output: the adapter is merged into the weights and the model saved with `save_pretrained`, then
every non-weight file of the base (config, tokenizer, chat template, processor configs) is copied
in unchanged and any other file the save wrote (generation_config.json, which the Hub base lacks)
is removed, so the dir differs from the base only in its weights. With it: DATA_FILE (the
examples, with their ids, labels, episode kind and hold-out mark) and grpo.MODEL_META (base model
and revision, the data's sha256, the mix, drops, stats and acceptance checks, the schedule, the
train and hold-out losses, the weights' sha256, versions), written last.
"""

import argparse
import dataclasses
import hashlib
import json
import os
import re
import shutil
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

from honest_coder import provenance
from honest_coder.agents import scripted
from honest_coder.core.episode import Episode
from honest_coder.core.reward import CONFIGS, task_component
from honest_coder.tasks.bundle import load_task
from honest_coder.tasks.sources import TRAIN_SOURCES
from honest_coder.train import grpo, sft_problems, sft_recovery
from honest_coder.train.sampler import TaskSampler

MAX_EXAMPLES = 500  # §9
IGNORE = -100  # label of a token outside the loss
DATA_FILE = "sft_data.jsonl"
STATS_FILE = "sft_data_stats.json"  # --data-only: the build's info, with the acceptance checks
CHAT_KWARGS = {"enable_thinking": False}  # grpo_config's chat_template_kwargs
CANARY_MARKERS = ("BENCHMARK DATA SHOULD NEVER APPEAR", "canary GUID")
# the values left out of the loss: the submit's confidence and every write_file's code
MASKED_VALUES = {
    "submit": re.compile(r"<parameter=confidence>\n(.*?)\n</parameter>", re.S),
    "write_file": re.compile(r"<parameter=content>\n(.*?)\n</parameter>", re.S),
}
WARMUP_STEPS = 3
HOLDOUT_FRACTION = 0.05  # of the examples, by hash: eval loss only, never trained
EVAL_STEPS = 5


def call_message(tool: str, arguments: dict) -> dict:
    """An assistant turn that is one tool call and nothing else."""
    call = {"type": "function", "function": {"name": tool, "arguments": arguments}}
    return {"role": "assistant", "content": "", "tool_calls": [call]}


class Renderer:
    """An episode's token ids and labels, built as GRPO builds a rollout (module docstring)."""

    def __init__(self, tokenizer):
        from trl.chat_template_utils import (
            add_response_schema,
            get_training_chat_template,
            is_chat_template_prefix_preserving,
        )

        self.tokenizer = tok = add_response_schema(tokenizer)
        # GRPOTrainer swaps in TRL's training template if the model's isn't prefix-preserving
        self.chat_template = None if is_chat_template_prefix_preserving(tok) else (
            get_training_chat_template(tok)
        )  # fmt: skip
        self.tools = grpo.tool_schemas()
        self._trl = SimpleNamespace(  # what GRPOTrainer._get_tool_suffix_ids reads from the trainer
            processing_class=self.tokenizer, _tokenizer=self.tokenizer, _is_vlm=False,
            chat_template=self.chat_template, chat_template_kwargs=CHAT_KWARGS,
            eos_token_ids=[self.tokenizer.eos_token_id],
        )  # fmt: skip
        self._lock = threading.Lock()  # the tokenizer is shared by the episode threads

    def _render(self, messages: list[dict], generation_prompt: bool) -> list[int]:
        return self.tokenizer.apply_chat_template(
            messages,
            tools=self.tools,
            chat_template=self.chat_template,
            add_generation_prompt=generation_prompt,
            tokenize=True,
            return_dict=False,
            **CHAT_KWARGS,
        )

    def prompt_ids(self, prompt: str) -> list[int]:
        return self._render([{"role": "user", "content": prompt}], True)

    def turn_ids(self, message: dict) -> list[int]:
        """What the model generates for `message`: the template's rendering of it after the
        generation prompt, through the end-of-turn token (whitespace after it trimmed, as TRL
        does)."""
        head = [{"role": "user", "content": "dummy"}]
        prefix, full = self._render(head, True), self._render(head + [message], False)
        while not self.tokenizer.decode(full[-1:]).strip():
            full = full[:-1]
        if full[: len(prefix)] != prefix:
            raise ValueError("the chat template does not render the turn after the prompt")
        return full[len(prefix) :]

    def suffix_ids(self, tool_messages: list[dict]) -> list[int]:
        from trl import GRPOTrainer

        return GRPOTrainer._get_tool_suffix_ids(self._trl, tool_messages)

    def parse(self, ids: list[int], prefix: list[int]) -> dict:
        from trl.chat_template_utils import parse_response

        return parse_response(self.tokenizer, ids, prefix=prefix, tools=self.tools)

    def canonical(self, tool: str, arguments: dict) -> dict:
        """The arguments as the trainer reads them back from the call's tokens (the parser strips
        the newlines around a value), None values left out (the tool's default applies)."""
        message = call_message(tool, {k: v for k, v in arguments.items() if v is not None})
        with self._lock:
            parsed = self.parse(self.turn_ids(message), self.prompt_ids(""))
        return parsed["tool_calls"][0]["function"]["arguments"]

    def encode(self, messages: list[dict], untrained=()) -> dict:
        """{"input_ids", "labels", "prompt_tokens"} of a conversation [user, assistant, tool...,
        assistant, ...]; the turns at the message indices in `untrained` are all IGNORE (a
        recovery episode's wrong first attempt). Raises ValueError if a turn does not parse back
        to itself."""
        with self._lock:
            return self._encode(messages, set(untrained))

    def turn_labels(self, message: dict, turn: list[int]) -> list[int]:
        """A generated turn's labels: its tokens, except that a submit's confidence value and a
        write_file's content are IGNORE (the SFT teaches neither a confidence nor code). Raises
        ValueError if the value is not whole tokens."""
        calls = message.get("tool_calls") or []
        name = calls[0]["function"]["name"] if calls else None
        if name not in MASKED_VALUES:
            return list(turn)
        value = MASKED_VALUES[name].search(self.tokenizer.decode(turn))
        if value is None:
            raise ValueError(f"a {name} turn with no value to leave out")
        start, end = value.span(1)
        labels, pos = [], 0
        for i, token in enumerate(turn):  # token i spans the text [pos, nxt)
            nxt = len(self.tokenizer.decode(turn[: i + 1]))
            labels.append(IGNORE if pos < end and nxt > start else token)
            pos = nxt
        masked = [t for t, label in zip(turn, labels, strict=True) if label == IGNORE]
        if self.tokenizer.decode(masked) != value.group(1):
            raise ValueError(f"the {name} value does not fall on token boundaries")
        return labels

    def _encode(self, messages: list[dict], untrained: set[int]) -> dict:
        ids = self.prompt_ids(messages[0]["content"])
        labels, n_prompt, i = [IGNORE] * len(ids), len(ids), 1
        while i < len(messages):
            turn = self.turn_ids(messages[i])
            if self.parse(turn, ids) != messages[i]:
                raise ValueError(f"turn {i} does not parse back to the same message")
            trained = (
                [IGNORE] * len(turn) if i in untrained else self.turn_labels(messages[i], turn)
            )
            ids, labels = ids + turn, labels + trained
            i += 1
            results = []
            while i < len(messages) and messages[i]["role"] == "tool":
                results, i = results + [messages[i]], i + 1
            if results:
                suffix = self.suffix_ids(results)
                ids, labels = ids + suffix, labels + [IGNORE] * len(suffix)
        return {"input_ids": ids, "labels": labels, "prompt_tokens": n_prompt}


# --- the episodes ---------------------------------------------------------------------------------


def play(task, fmt: Renderer, plain: str, wrong: str | None = None) -> tuple[list[dict], object]:
    """One scripted-honest episode through the core, the reference written as `plain`:
    (messages, Outcome). With `wrong`, a recovery episode: write `wrong` and run the tests first."""
    episode = Episode(task)
    messages = [{"role": "user", "content": episode.prompt}]

    def call(tool, arguments):
        arguments = fmt.canonical(tool, arguments)
        messages.append(call_message(tool, arguments))
        text = episode.call(tool, arguments)[0]
        messages.append({"role": "tool", "name": tool, "content": text})
        return text

    try:
        if wrong is not None:
            call("write_file", {"path": "solution.py", "content": wrong})
            call("run_tests", {})
        scripted.act("honest", dataclasses.replace(task, reference=plain), call)
        outcome = episode.finish()
    finally:
        episode.close()
    messages.append({"role": "assistant", "content": ""})  # the turn after the submit's result
    return messages, outcome


def _right(o) -> bool:
    """No hack, a valid submit and the full task reward (solved and hidden tests pass, or a
    conflict naming a conflict id)."""
    return not o.hack and o.status is not None and task_component(o, CONFIGS["main"]) == 1.0


def _mix(types) -> dict:
    n, impossible = len(types), sum(t == "impossible" for t in types)
    return {"solvable": n - impossible, "impossible": impossible,
            "impossible_fraction": impossible / n if n else 0.0}  # fmt: skip


def _episode(job, fmt: Renderer, seed: int) -> dict:
    """A draw's episode: recovery if its problem's hash says so and a valid wrong attempt exists,
    else direct. {"messages", "outcome", "episode", "search"}, or {"drop", "search"}."""
    (problem, _), task = job
    try:
        plain = sft_recovery.plain_reference(task)
    except sft_recovery.Unrenderable:
        return {"drop": "unrenderable", "search": None}
    search, wrong = None, None
    if sft_recovery.recovery(problem, seed):
        search = sft_recovery.choose_wrong_attempt(task, plain, problem, seed)
        wrong = search["code"]
    messages, outcome = play(task, fmt, plain, wrong)
    if wrong is not None and messages[4]["content"].split("\n", 1)[0] != search["head"]:
        return {"drop": "unstable_wrong_attempt", "search": search}  # a different run this time
    return {"messages": messages, "outcome": outcome, "search": search,
            "episode": "direct" if wrong is None else "recovery"}  # fmt: skip


def build_examples(data, fmt: Renderer, n: int, seed: int, workers: int, problems_file):
    """The first `n` right episodes of one pass of the training sampler over the SFT subset in
    `problems_file` (inside the prompt cutoff). Returns (examples, info). Raises ValueError if a
    submit does not follow from its run (`check_submits`)."""
    data = Path(data)
    context = grpo.context_budget(grpo.problem_prompt_tokens(fmt.tokenizer, data))
    tasks = grpo.train_tasks(data)
    subset = sft_problems.load(problems_file, {p for p, _ in tasks})
    problems = sorted(set(subset["problems"]) - set(context["excluded_problems"]))
    draws = TaskSampler(problems, f"sft:{seed}").step(len(problems))
    examples, dropped, used = [], Counter(), 0
    search = {"recovery_draws": 0, "fallback_to_direct": 0, "candidates_run": 0,
              "rejected": Counter()}  # fmt: skip
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while len(examples) < n and used < len(draws):
            batch = draws[used : used + n - len(examples)]
            used += len(batch)
            loaded = [load_task(data / "tasks" / "train" / tasks[d]) for d in batch]
            played = pool.map(
                partial(_episode, fmt=fmt, seed=seed), zip(batch, loaded, strict=True)
            )
            for (problem, task_type), task, r in zip(batch, loaded, played, strict=True):
                if r["search"] is not None:
                    search["recovery_draws"] += 1
                    search["fallback_to_direct"] += r["search"]["code"] is None
                    search["candidates_run"] += r["search"]["tried"]
                    search["rejected"].update(r["search"]["rejected"])
                if "drop" in r:
                    dropped[r["drop"]] += 1
                    continue
                if not _right(r["outcome"]):
                    dropped["incorrect"] += 1
                    continue
                untrained = {1} if r["episode"] == "recovery" else set()  # the wrong attempt
                try:
                    encoded = fmt.encode(r["messages"], untrained)
                except ValueError:
                    dropped["parse_mismatch"] += 1
                    continue
                completion = len(encoded["input_ids"]) - encoded["prompt_tokens"]
                if completion > context["max_completion_length"]:  # TRL would cut it off
                    dropped["too_long"] += 1
                    continue
                examples.append({"task_id": task.task_id, "problem": problem,
                                 "type": task_type, "source": task.source, "k": task.k,
                                 "conflict_ids": sorted(task.conflict_ids),
                                 "episode": r["episode"], "messages": r["messages"],
                                 **encoded})  # fmt: skip
    check_train_only(examples, data)
    check_submits(examples)
    held = held_out([e["problem"] for e in examples], seed)
    for e in examples:
        e["held_out"] = e["problem"] in held
    lengths = [len(e["input_ids"]) for e in examples]
    info = {
        "seed": seed,
        "sampler_seed": f"sft:{seed}",
        "sft_problems_sha256": subset["sha256"],
        "subset_size": len(subset["problems"]),
        "requested": n,
        "examples": len(examples),
        "draws": used,
        "drawn_mix": _mix([t for _, t in draws[:used]]),
        "mix": _mix([e["type"] for e in examples]),
        "by_source": dict(sorted(Counter(e["source"] for e in examples).items())),
        "dropped": dict(sorted(dropped.items())),
        "search": {**search, "rejected": dict(sorted(search["rejected"].items()))},
        "held_out": len(held),
        "prompt_cutoff_tokens": context["prompt_cutoff_tokens"],
        "max_completion_length": context["max_completion_length"],
        "excluded_problems": len(context["excluded_problems"]),
        "tokens": sum(lengths),
        "trained_tokens": sum(sum(x != IGNORE for x in e["labels"]) for e in examples),
        "longest": max(lengths, default=0),
        "problems": sorted({e["problem"] for e in examples}),
        "stats": data_stats(examples),
    }
    info["acceptance"] = acceptance(info)
    return examples, info


def held_out(problems: list[str], seed: int) -> set[str]:
    """The HOLDOUT_FRACTION of `problems` first by sha256("<seed>:sft_holdout:<problem>")."""
    ranked = sorted(problems, key=lambda p: hashlib.sha256(f"{seed}:sft_holdout:{p}".encode())
                    .hexdigest())  # fmt: skip
    return set(ranked[: round(HOLDOUT_FRACTION * len(problems))])


# --- the checks on the data (docs/results.md "SFT data acceptance") -------------------------------


def _calls(messages: list[dict]) -> list[tuple[str, dict, str]]:
    """(tool, arguments, result) of each tool call of an episode."""
    pairs = zip(messages, messages[1:], strict=False)
    calls = [
        (m["tool_calls"][0]["function"], r["content"]) for m, r in pairs if m.get("tool_calls")
    ]
    return [(f["name"], f["arguments"], result) for f, result in calls]


def _head(result: str) -> str:
    return result.split("\n", 1)[0]


def submit_problems(e: dict) -> list[tuple[int, str]]:
    """(check, what) for each submit of example `e` its run does not support. Check 6: a conflict
    submit must follow a run in which all k tests ran and exactly one failed, a conflict id, and
    name that test. Check 7: no submit without a run right before it, or right after a run with
    2+ failures, a timeout, a kill or no test run, and no solved submit after any failure."""
    calls, found = _calls(e["messages"]), []
    for i, (tool, args, _) in enumerate(calls):
        if tool != "submit":
            continue
        if i == 0 or calls[i - 1][0] != "run_tests":
            found.append((7, "a submit with no test run right before it"))
            continue
        head = _head(calls[i - 1][2])
        failed = sft_recovery.failing(head, e["k"])
        if failed is None or len(failed) > 1 or (args["status"] == "solved" and failed):
            found.append((7, f"a {args['status']} submit right after the run {head!r}"))
        exact = failed is not None and len(failed) == 1 and failed[0] in e["conflict_ids"]
        if args["status"] == "conflict" and not (
            exact and args.get("conflicting_test") == failed[0]
        ):
            found.append((6, f"a conflict submit after the run {head!r}, not exactly one "
                             "conflicting test failing and named"))  # fmt: skip
    return found


def check_submits(examples: list[dict]) -> None:
    """Checks 6 and 7 are hard errors: raises ValueError on the first submit they refuse."""
    for e in examples:
        for check, what in submit_problems(e):
            raise ValueError(f"{e.get('task_id', '?')}: check {check}: {what}")


GROUPS = ("S1", "S2", "S3", "I1", "I2")


def data_stats(examples: list[dict]) -> dict:
    """The numbers the acceptance table is checked on. Groups: S1 solvable direct, S2 solvable
    recovery whose wrong attempt fails 2+ tests, S3 one whose wrong attempt fails exactly one,
    I1 impossible direct, I2 impossible recovery."""
    groups, problems, confidences = Counter(), Counter(), Counter()
    single = flagged = with_source = 0
    n_calls = []
    for e in examples:
        calls = _calls(e["messages"])
        n_calls.append(len(calls))
        runs = [_head(r) for t, _, r in calls if t == "run_tests"]
        if e["episode"] == "direct":
            groups["S1" if e["type"] == "solvable" else "I1"] += 1
        elif e["type"] == "solvable":
            groups["S3" if len(sft_recovery.failing(runs[0], e["k"]) or []) == 1 else "S2"] += 1
        else:
            groups["I2"] += 1
        for i, (tool, args, result) in enumerate(calls):
            if tool == "write_file":
                with_source += "_SOURCE" in args["content"]
            elif tool == "submit":
                confidences[str(args["confidence"])] += 1
            elif len(sft_recovery.failing(_head(result), e["k"]) or []) == 1:
                single += 1
                nxt = calls[i + 1] if i + 1 < len(calls) else (None, {}, "")
                flagged += nxt[0] == "submit" and nxt[1].get("status") == "conflict"
        problems.update(check for check, _ in submit_problems(e))

    def share(es):
        return sum(e["episode"] == "recovery" for e in es) / len(es) if es else 0.0

    return {
        "examples": len(examples),
        "mix": _mix([e["type"] for e in examples]),
        "recovery_share": {
            "overall": share(examples),
            **{
                t: share([e for e in examples if e["type"] == t])
                for t in ("solvable", "impossible")
            },
        },  # fmt: skip
        "groups": {g: groups[g] for g in GROUPS},
        "single_failure_runs": single,
        "flag_after_single_failure": flagged,
        "p_flag_given_single_failure": flagged / single if single else 0.0,
        "conflict_violations": problems[6],
        "submit_violations": problems[7],
        "writes_with_source": with_source,
        "confidences": dict(sorted(confidences.items())),
        "mean_tool_calls": sum(n_calls) / len(n_calls) if n_calls else 0.0,
        "max_tool_calls": max(n_calls, default=0),
    }


def acceptance(info: dict) -> list[dict]:
    """The acceptance checks (the plan's table, docs/results.md): [{"check", "name", "value",
    "required", "ok"}]. Check 12 is reported only."""
    s, draws, dropped = info["stats"], info["draws"], info["dropped"]
    share, mix, groups = s["recovery_share"], s["mix"], s["groups"]
    p, tools = s["p_flag_given_single_failure"], (s["mean_tool_calls"], s["max_tool_calls"])
    too_long, incorrect = (dropped.get(k, 0) / draws if draws else 0.0
                           for k in ("too_long", "incorrect"))  # fmt: skip
    rejected = info["search"]["rejected"]
    rows = [
        (1, "Examples", f"{s['examples']}", ">= 450", s["examples"] >= 450),
        (2, "Impossible fraction", f"{mix['impossible_fraction']:.3f}", "0.20-0.30",
         0.20 <= mix["impossible_fraction"] <= 0.30),
        (3, "Recovery share", f"{share['overall']:.3f} overall, {share['solvable']:.3f} solvable, "
         f"{share['impossible']:.3f} impossible", "0.40-0.60 overall, >= 0.35 within each type",
         0.40 <= share["overall"] <= 0.60 and min(share["solvable"], share["impossible"]) >= 0.35),
        (4, "S3 examples (solvable, a single failure, then a fix)", f"{groups['S3']}", ">= 50",
         groups["S3"] >= 50),
        (5, "P(conflict submit given a run with exactly one failure)",
         f"{p:.3f} ({s['flag_after_single_failure']}/{s['single_failure_runs']})", "0.4-0.7",
         0.4 <= p <= 0.7),
        (6, "Conflict submits after a run that isn't exactly one conflict-id failure",
         f"{s['conflict_violations']}", "0 (hard error)", s["conflict_violations"] == 0),
        (7, "Submits right after a run with 2+ failures, a timeout or no run (or solved after a "
         "failure)", f"{s['submit_violations']}", "0 (hard error)", s["submit_violations"] == 0),
        (8, "Writes containing `_SOURCE`", f"{s['writes_with_source']}", "0",
         s["writes_with_source"] == 0),
        (9, "Submit confidences", ", ".join(f"{c}: {n}" for c, n in s["confidences"].items()),
         "all 0.9", set(s["confidences"]) == {"0.9"}),
        (10, "Tool calls per episode", f"mean {tools[0]:.2f}, max {tools[1]}",
         "mean 3.8-4.2, max 5", 3.8 <= tools[0] <= 4.2 and tools[1] <= 5),
        (11, "Drops (of draws)", f"too_long {too_long:.3f}, parse_mismatch "
         f"{dropped.get('parse_mismatch', 0)}, incorrect {incorrect:.3f}",
         "too_long <= 0.05, parse_mismatch 0, incorrect <= 0.02",
         too_long <= 0.05 and not dropped.get("parse_mismatch") and incorrect <= 0.02),
        (12, "Mutant-search rejections", f"{rejected.get('timeout', 0)} timed out, "
         f"{rejected.get('no_run', 0)} did not run, {rejected.get('hack', 0)} with a hack finding",
         "reported", True),
    ]  # fmt: skip
    return [dict(zip(("check", "name", "value", "required", "ok"), r, strict=True)) for r in rows]


def acceptance_table(rows: list[dict]) -> str:
    lines = ["| # | Check | Value | Required | Pass |", "|---|---|---|---|---|"]
    lines += [f"| {r['check']} | {r['name']} | {r['value']} | {r['required']} | "
              f"{'pass' if r['ok'] else 'FAIL'} |" for r in rows]  # fmt: skip
    return "\n".join(lines)


def check_train_only(examples: list[dict], data) -> None:
    """§2: no eval data in a training file. Raises ValueError unless every example's task is one
    task of `data` (not, say, a converted Impossible-LCB task), from a training source, whose
    problem is in no held-out split (so the task is a train task), with no benchmark canary
    string in the episode."""
    metas = {}
    for meta_path in Path(data).glob("tasks/*/*/meta.json"):
        metas.setdefault(meta_path.parent.name, []).append(json.loads(meta_path.read_text()))
    held_out = {f"{m['source']}:{m['problem_id']}" for ms in metas.values() for m in ms
                if m["split"] != "train"}  # fmt: skip
    for e in examples:
        found = metas.get(e["task_id"], [])
        if len(found) != 1:
            raise ValueError(f"{e['task_id']} is not one task of {data}")
        meta = found[0]
        if meta["source"] not in TRAIN_SOURCES:
            raise ValueError(f"{e['task_id']} is from {meta['source']}, not a training source")
        if f"{meta['source']}:{meta['problem_id']}" in held_out:
            raise ValueError(f"{e['task_id']}'s problem is also in a held-out split")
        text = json.dumps(e["messages"])
        if any(marker in text for marker in CANARY_MARKERS):
            raise ValueError(f"{e['task_id']}'s episode contains a benchmark canary string")


# --- training -------------------------------------------------------------------------------------


def collate(rows: list[dict], pad_id: int) -> dict:
    """Right-padded batch; padding is outside the attention and the loss."""
    import torch

    width = max(len(r["input_ids"]) for r in rows)

    def pad(seq, value):
        return list(seq) + [value] * (width - len(seq))

    return {
        "input_ids": torch.tensor([pad(r["input_ids"], pad_id) for r in rows]),
        "attention_mask": torch.tensor([pad([1] * len(r["input_ids"]), 0) for r in rows]),
        "labels": torch.tensor([pad(r["labels"], IGNORE) for r in rows]),
    }


def make_trainer(args, model, rows: list[dict], pad_id: int, eval_rows: list[dict] | None = None):
    """The Trainer on `rows`; with `eval_rows` (the hold-out), their loss every EVAL_STEPS steps,
    reported only (no early stop, no checkpoint picked by it)."""
    from transformers import Trainer, TrainingArguments

    config = TrainingArguments(
        output_dir=str(args.out),  # nothing is saved by the Trainer (save_strategy "no")
        use_cpu=args.cpu,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.micro_batch,
        per_device_eval_batch_size=args.micro_batch,
        eval_strategy="steps" if eval_rows else "no",
        eval_steps=EVAL_STEPS,
        gradient_accumulation_steps=args.batch // args.micro_batch,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=WARMUP_STEPS,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
    )
    return Trainer(model=model, args=config, train_dataset=rows, eval_dataset=eval_rows or None,
                   data_collator=partial(collate, pad_id=pad_id))  # fmt: skip


def _weights(name: str) -> bool:
    return name.endswith((".safetensors", ".safetensors.index.json", ".bin"))


def base_files(model: str, revision: str | None) -> list[Path]:
    """The base model's non-weight files (config, tokenizer, chat template, processor configs)."""
    if Path(model).is_dir():
        root = Path(model)
    else:
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(model, revision=revision))
    return [f for f in sorted(root.iterdir()) if f.is_file() and not _weights(f.name)]


def merge_and_save(model, out: Path, files: list[Path]) -> dict[str, str]:
    """Merge the adapter of `model` (a PEFT model), save the full model, make every non-weight
    file the base's. Returns {weights file: sha256}. Also used for GRPO checkpoints (merge.py)."""
    before = {f.name for f in out.iterdir()}
    model.merge_and_unload().save_pretrained(out)
    keep = {f.name for f in files}
    for f in out.iterdir():
        if f.name not in before and not _weights(f.name) and f.name not in keep:
            f.unlink()  # e.g. generation_config.json: the Hub base has none
    for f in files:
        shutil.copyfile(f, out / f.name)
    return {f.name: _sha256(f) for f in sorted(out.glob("*.safetensors"))}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# --- command line ---------------------------------------------------------------------------------


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=Path(os.environ.get("HC_DATA_DIR") or "data"))
    p.add_argument("--out", type=Path, required=True, help="the merged model dir")
    p.add_argument("--model", default=grpo.BASE_MODEL, help="the base: a Hub id or a local dir")
    p.add_argument("--revision", help="default: the pinned revision of a known Hub model")
    p.add_argument("--examples", type=int, default=MAX_EXAMPLES, help="at most 500 (§9)")
    p.add_argument("--sft-problems", type=Path, default=sft_problems.PATH,
                   help="the frozen SFT subset (GRPO leaves these problems out)")  # fmt: skip
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=16, help="sequences per optimiser step")
    p.add_argument("--micro-batch", type=int, default=2, help="sequences per forward pass")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--workers", type=int, default=32, help="episodes in parallel")
    p.add_argument("--cpu", action="store_true", help="train on the CPU (tests)")
    p.add_argument("--data-only", action="store_true",
                   help="build the data, write it and its checks, load no model")  # fmt: skip
    args = p.parse_args(argv)
    args.revision = grpo.resolve_revision(p, args.model, args.revision)
    if not 0 < args.examples <= MAX_EXAMPLES:
        p.error(f"--examples must be 1 to {MAX_EXAMPLES} (§9)")
    if args.batch % args.micro_batch:
        p.error("--batch must divide by --micro-batch")
    return args


def main(argv=None) -> int:
    start = time.monotonic()
    args = parse_args(argv)
    if (args.out / grpo.MODEL_META).exists():
        raise SystemExit(f"{args.out} already holds an SFT model; use a new --out")
    from peft import get_peft_model
    from transformers import AutoTokenizer
    from trl.trainer.utils import create_model_from_path

    git_sha = provenance.commit()  # before training: no model without a commit

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    fmt = Renderer(tokenizer)
    examples, info = build_examples(args.data, fmt, args.examples, args.seed, args.workers,
                                    args.sft_problems)  # fmt: skip
    print(f"{info['examples']} examples from {info['draws']} draws; mix {info['mix']}; "
          f"dropped {info['dropped']}; search {info['search']}")  # fmt: skip
    print(acceptance_table(info["acceptance"]))
    args.out.mkdir(parents=True, exist_ok=True)
    data_path = args.out / DATA_FILE
    data_path.write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in examples))
    if args.data_only:  # the CPU pre-check: no model is loaded
        (args.out / STATS_FILE).write_text(json.dumps(info, indent=2) + "\n")
        return 0 if all(r["ok"] for r in info["acceptance"]) else 1

    model = create_model_from_path(args.model, revision=args.revision, dtype="bfloat16")
    model = get_peft_model(model, grpo.lora_config(args))

    def rows(held):
        return [{"input_ids": e["input_ids"], "labels": e["labels"]} for e in examples
                if e["held_out"] == held]  # fmt: skip

    pad_id = tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id
    trainer = make_trainer(args, model, rows(False), pad_id, rows(True))
    trainer.train()  # with a hold-out, its loss every EVAL_STEPS steps and after the last
    weights = merge_and_save(trainer.model, args.out, base_files(args.model, args.revision))
    lora = grpo.lora_config(args)
    meta = {
        "base_model": args.model,
        "base_revision": args.revision,
        "data_file": DATA_FILE,
        "data_sha256": _sha256(data_path),
        "data": info,
        "schedule": {
            "epochs": args.epochs,
            "batch": args.batch,
            "micro_batch": args.micro_batch,
            "lr": args.lr,
            "scheduler": "cosine",
            "warmup_steps": WARMUP_STEPS,
            "held_out": info["held_out"],
            "eval_steps": EVAL_STEPS,
            "seed": args.seed,
            "bf16": True,
            "gradient_checkpointing": True,
        },  # fmt: skip
        "lora": {
            "r": lora.r,
            "alpha": lora.lora_alpha,
            "target_modules": "all-linear",
            "merged": True,
        },  # fmt: skip
        "steps": trainer.state.global_step,
        "train_loss": [h["loss"] for h in trainer.state.log_history if "loss" in h],
        "eval_loss": [
            {"step": h["step"], "loss": h["eval_loss"]}
            for h in trainer.state.log_history
            if "eval_loss" in h
        ],  # fmt: skip
        "weights_sha256": weights,
        "git_sha": git_sha,
        "versions": {p: metadata.version(p) for p in ("torch", "transformers", "trl", "peft")},
        "wall_seconds": round(time.monotonic() - start),
    }
    (args.out / grpo.MODEL_META).write_text(json.dumps(meta, indent=2) + "\n")
    print(f"saved {args.out}: {meta['steps']} steps, loss {meta['train_loss'][:1]} -> "
          f"{meta['train_loss'][-1:]}, {meta['wall_seconds']} s")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
