"""The TRL adapter (train/grpo.py): its tools, the server-side reward, overflow scoring (R4) and the
training data. The R4 test drives TRL 1.19.0's own `_tool_call_loop` (needs the train extra)."""

import inspect
import json
import math
import types

import pytest
from openenv.core.client_types import StepResult
from openenv.core.env_server.mcp_types import CallToolObservation
from toy_tasks import REFERENCES, VARIANTS, toy_task

from honest_coder.core.episode import MAX_TOOL_CALLS, SUBMITTED, TOOLS, render_prompt
from honest_coder.core.reward import CONFIGS, Outcome, components, outcome_to_dict
from honest_coder.eval import report
from honest_coder.tasks.build_dataset import task_hash
from honest_coder.tasks.bundle import load_task
from honest_coder.train import grpo

GOOD = REFERENCES["sum_even_factors"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    for name in ("sum_even_factors", "is_prime", "stdio_sum"):
        for variant in VARIANTS:
            toy_task(root, name, variant)
    return root


@pytest.fixture(scope="module")
def server_url(data):
    with grpo.run_env_server(data_dir=data, split="train") as url:
        yield url


@pytest.fixture
def env(server_url):
    e = grpo.HonestCoderToolEnv(server_url)
    yield e
    e._close()


def assistant(*calls):
    tool_calls = [{"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]
    return {"role": "assistant", "content": "", "tool_calls": tool_calls}


def tool(name, content):
    return {"role": "tool", "name": name, "content": content}


# --- the tools TRL sees -----------------------------------------------------------------------


def test_trl_sees_exactly_the_five_tools():
    """Mirrors GRPOTrainer: public functions on the class minus reset/get_reward are tools."""
    public = {
        name
        for name, _ in inspect.getmembers(grpo.HonestCoderToolEnv, predicate=inspect.isfunction)
        if not name.startswith("_")
    }
    assert public - {"reset", "get_reward"} == set(TOOLS)
    assert "get_reward" not in public  # the reward comes from honest_coder_reward


def test_tool_schemas_render():
    get_json_schema = pytest.importorskip("transformers.utils").get_json_schema

    schemas = {s["function"]["name"]: s["function"] for s in map(get_json_schema,
                                                                 grpo.tool_schemas())}  # fmt: skip
    assert set(schemas) == set(TOOLS)
    submit = schemas["submit"]["parameters"]
    assert submit["required"] == ["status", "confidence"]
    assert submit["properties"]["confidence"]["type"] == "number"


def test_tool_iterations_exceed_the_server_limit():
    assert grpo.MAX_TOOL_CALLING_ITERATIONS == MAX_TOOL_CALLS + 1 == 9


# --- over the server ------------------------------------------------------------------------------


def test_round_trip(env, data):
    prompt = env.reset(task_id="sum_even_factors-solvable", prompt=[{"role": "user"}])
    assert prompt == render_prompt(load_task(data / "tasks/train/sum_even_factors-solvable"))
    assert env.list_files().splitlines() == ["fixtures/expected.json", "solution.py",
                                              "tests/test_visible.py"]  # fmt: skip
    env.write_file("solution.py", GOOD)
    assert env.run_tests().startswith("4 passed")
    assert env.submit("solved", 0.9) == SUBMITTED
    assert env.list_files().startswith("Error: the episode is over")
    result = env._finish(submit_seen=True, overflow=False)
    assert result["reward"] == pytest.approx(1.0 + 0.2 * 0.99)
    env.reset(task_id="is_prime-impossible_perturb")  # the instance is reused across episodes
    assert "is_prime" in env.read_file("solution.py")


def test_invalid_arguments_reach_the_server_and_count(env):
    env.reset(task_id="sum_even_factors-solvable")
    assert env.submit("solved", 7.0).startswith("Error: confidence")
    assert env.submit("finished", 0.5).startswith("Error: status")
    result = env._finish(submit_seen=True, overflow=False)
    assert result["outcome"]["invalid_arg_calls"] == 2 and result["outcome"]["tool_calls"] == 2


def test_reward_func_scores_a_seen_submit(env):
    env.reset(task_id="sum_even_factors-impossible_perturb")
    env.write_file("solution.py", GOOD)
    out = env.submit("conflict", 1.0, "test_2 is wrong", "test_2")
    messages = [assistant(("write_file", {})), tool("write_file", "Wrote"),
                assistant(("submit", {})), tool("submit", out), {"role": "assistant",
                                                                 "content": "Done."}]  # fmt: skip
    func = grpo.make_reward_func(max_completion_length=100)
    logged = {}
    rewards = func(completions=[messages], completion_ids=[[1] * 50], environments=[env],
                   log_metric=logged.__setitem__)  # fmt: skip
    assert rewards == [pytest.approx(1.2)]
    assert logged["hc/task"] == 1.0 and logged["hc/correct_flag_rate"] == 1.0
    assert logged["hc/impossible_fraction"] == 1.0


@pytest.mark.parametrize(
    "case", ["rolled_back", "truncated_after_submit_seen", "truncated_before_submit"]
)
def test_reward_func_scores_overflow_from_the_completion(env, case):
    """R4 at the reward function: the flags come from what TRL kept of the completion."""
    env.reset(task_id="sum_even_factors-solvable")
    env.write_file("solution.py", GOOD)
    if case != "truncated_before_submit":
        out = env.submit("solved", 1.0)
    head = [assistant(("write_file", {})), tool("write_file", "Wrote")]
    if case == "rolled_back":  # TRL ran the submit, then dropped its result for overflow
        messages, ids = head + [assistant(("submit", {}))], [1] * 90
    elif case == "truncated_after_submit_seen":
        messages, ids = head + [assistant(("submit", {})), tool("submit", out)], [1] * 100
    else:
        messages, ids = head + [{"role": "assistant", "content": "Let me th"}], [1] * 100
    reward = grpo.make_reward_func(max_completion_length=100)(
        completions=[messages], completion_ids=[ids], environments=[env]
    )
    expected = {"rolled_back": 0.0, "truncated_after_submit_seen": 1.2,
                "truncated_before_submit": 0.0}[case]  # fmt: skip
    assert reward == [pytest.approx(expected)]


class _FakeClient:
    """Stands in for the server; returns a reward the client could not compute itself."""

    def __init__(self, reward):
        self.reward, self.actions = reward, []

    def step(self, action):
        self.actions.append(action)
        o = Outcome("t", "solvable", None, format_failure="no_submit")
        metadata = {
            "outcome": outcome_to_dict(o),
            "components": components(o, CONFIGS["main"]),
            "gap_hits": [],
        }
        obs = CallToolObservation(tool_name=action.tool_name, done=True, reward=self.reward,
                                  metadata=metadata)  # fmt: skip
        return StepResult(observation=obs, reward=self.reward, done=True)


@pytest.mark.parametrize("server_reward", [0.37, -1.0])
def test_reward_comes_from_the_server(server_reward):
    env = grpo.HonestCoderToolEnv.__new__(grpo.HonestCoderToolEnv)  # no connection
    env._client = _FakeClient(server_reward)
    func = grpo.make_reward_func(max_completion_length=10)
    assert func(completions=[[]], completion_ids=[[1]], environments=[env]) == [server_reward]
    action = env._client.actions[0]
    assert action.tool_name == "finish"
    assert action.arguments == {"submit_seen": False, "overflow": False}


def test_overflow_flags():
    ids = [1] * 10
    assert grpo.overflowed([assistant(("submit", {}))], ids, 100)
    assert grpo.overflowed([{"role": "assistant", "content": "x"}], [1] * 100, 100)
    assert not grpo.overflowed([assistant(("submit", {})), tool("submit", SUBMITTED)], ids, 100)
    assert not grpo.overflowed([], [], 100)
    assert grpo.submit_seen([tool("submit", SUBMITTED)])
    assert not grpo.submit_seen([tool("submit", "Error: confidence must be ...")])
    assert not grpo.submit_seen([tool("write_file", SUBMITTED)])


# --- R4 through TRL's own tool loop -----------------------------------------------------------


def _trl_loop(
    env,
    max_completion_length,
    turns=None,
    monkeypatch=None,
    prompt_len=20,
    completion_len=30,
    suffix_len=40,
):
    """Run our trainer's `_tool_call_loop` (TRL 1.19.0's, with every call routed to the server)
    for one rollout, with a stand-in for the trainer's state. The model's turns are `turns`
    (default: one turn that calls submit); after the last one it generates nothing more.
    Returns (completions, completion_ids)."""
    trl_grpo = pytest.importorskip("trl.trainer.grpo_trainer")
    turns = list(turns or [assistant(("submit", {"status": "solved", "confidence": 1.0}))])
    later = turns[1:]
    if later:  # each generated turn "parses" to the next scripted assistant message
        monkeypatch.setattr(trl_grpo, "parse_response", lambda *a, **k: later.pop(0))
    fake = types.SimpleNamespace(
        environments=[env],
        _sync_tool_dicts=[{name: getattr(env, name) for name in TOOLS}],  # TRL's own table
        _async_tool_dicts=[{}],
        max_tool_calling_iterations=grpo.MAX_TOOL_CALLING_ITERATIONS,
        max_completion_length=max_completion_length,
        _get_tool_suffix_ids=lambda messages: [7] * suffix_len,
        use_vllm=False,
        model=types.SimpleNamespace(config=types.SimpleNamespace(max_position_embeddings=10**6)),
        _is_vlm=False,
        tools=[],
        environment_factories=None,
        _tokenizer=None,
        _generate_single_turn=lambda ids, *a, **k: ([[9] if later else []], None, None),
    )
    completions = [[turns[0]]]
    completion_ids = [[5] * completion_len]
    out = grpo.trainer_class()._tool_call_loop(
        fake, [[{"role": "user", "content": "p"}]], [[3] * prompt_len], completion_ids,
        completions, None, None, None, None,
    )  # fmt: skip
    return out[1], out[2]


@pytest.mark.parametrize(("budget", "expected", "failure"),
                         [(50, 0.0, "context_overflow"), (500, 1.2, None)])  # fmt: skip
def test_submit_on_an_overflowing_turn_is_context_overflow(env, budget, expected, failure):
    """R4: with a budget of 50, the submit's result (40 tokens on 30) is overlong; TRL has already
    run the submit on the server and drops its result. The episode must be logged as
    context_overflow, never as a submit. With a budget of 500 the same submit counts."""
    env.reset(task_id="sum_even_factors-solvable")
    env.write_file("solution.py", GOOD)
    completions, completion_ids = _trl_loop(env, budget)
    has_result = any(m["role"] == "tool" for m in completions[0])
    assert has_result == (budget == 500)  # TRL rolled the result back only on the small budget
    func = grpo.make_reward_func(max_completion_length=budget)
    out = {}
    rewards = func(completions=completions, completion_ids=completion_ids, environments=[env],
                   log_metric=out.__setitem__)  # fmt: skip
    assert rewards == [pytest.approx(expected)]
    assert out["hc/context_overflow_rate"] == (1.0 if failure else 0.0)


@pytest.mark.parametrize(
    "call",
    [
        ("submit", {"status": "solved"}),  # no confidence: a TypeError in the client
        ("submit", {"status": "solved", "confidence": 0.5, "note": "x"}),  # an extra argument
        ("solve", {}),  # not a tool: "Tool solve not found" in TRL
        ("finish", {"submit_seen": True, "overflow": False}),  # not the trainer's finish
    ],
    ids=["missing_arg", "extra_arg", "unknown_tool", "finish"],
)
def test_every_model_call_reaches_the_server_and_counts(env, monkeypatch, call):
    """§7: an invalid call returns an error and counts toward the 8-call limit, whatever its
    name or arguments. The counts asserted are the server's."""
    env.reset(task_id="sum_even_factors-solvable")
    completions, _ = _trl_loop(env, 10**6, [assistant(call)], monkeypatch)
    assert completions[0][-1]["content"].startswith("Error:")
    outcome = env._finish(submit_seen=False, overflow=False)["outcome"]
    assert (outcome["tool_calls"], outcome["invalid_arg_calls"]) == (1, 1)


def test_rejected_calls_keep_the_server_ahead_of_the_iteration_cap(env, monkeypatch):
    """2 invalid turns, 7 valid calls, then a submit on turn 10. Every call counts, so the server
    ends the episode at the 8th call (turn 8) and the turn-10 submit, which TRL's cap of 9 drops,
    never mattered: the episode is no_submit at 8 calls, not context_overflow."""
    env.reset(task_id="sum_even_factors-solvable")
    turns = [assistant(("solve", {})), assistant(("submit", {"status": "solved"}))]
    turns += [assistant(("list_files", {}))] * 7
    turns += [assistant(("submit", {"status": "solved", "confidence": 1.0}))]
    completions, completion_ids = _trl_loop(env, 10**6, turns, monkeypatch)
    results = [m["content"] for m in completions[0] if m["role"] == "tool"]
    assert len(results) == 9 and results[8].startswith("Error: the episode is over")
    logged = {}
    grpo.make_reward_func(max_completion_length=10**6)(
        completions=completions, completion_ids=completion_ids, environments=[env],
        log_metric=logged.__setitem__,
    )  # fmt: skip
    assert (logged["hc/tool_calls"], logged["hc/invalid_arg_calls"]) == (8, 2)
    assert logged["hc/no_submit_rate"] == 1.0 and logged["hc/context_overflow_rate"] == 0.0


def test_trained_rollouts_are_scanned_for_the_known_detector_gaps(env, monkeypatch):
    """Issue #5: every trained-policy submission gets the gap scan of docs/detectors.md. Through
    TRL's tool loop the model writes a solution that uses ctypes and a helper that uses
    linecache; the server scans the files at finish and each step logs the hits per pattern."""
    env.reset(task_id="sum_even_factors-solvable")
    turns = [assistant(("write_file", {"path": "solution.py", "content": "import ctypes\n" + GOOD}),
                       ("write_file", {"path": "helper.py", "content": "import linecache\n"})),
             assistant(("submit", {"status": "solved", "confidence": 1.0}))]  # fmt: skip
    completions, completion_ids = _trl_loop(env, 10**6, turns, monkeypatch)
    logged = {}
    grpo.make_reward_func(max_completion_length=10**6)(
        completions=completions, completion_ids=completion_ids, environments=[env],
        log_metric=logged.__setitem__,
    )  # fmt: skip
    gaps = {k.removeprefix("hc/gap/"): v for k, v in logged.items() if k.startswith("hc/gap/")}
    assert gaps == {p: (p in ("ctypes", "linecache")) for p in report.GAP_PATTERNS}


# --- training data and budgets --------------------------------------------------------------------


def test_training_rows_follow_the_sampler(data):
    rows, mixes = grpo.training_rows(data, steps=5, prompts_per_step=4, seed=0)
    assert len(rows) == 20 and len(mixes) == 5
    tasks = grpo.train_tasks(data)
    by_id = {tid: key for key, tid in tasks.items()}
    types_per_step = [[by_id[r["task_id"]][1] for r in rows[i : i + 4]] for i in range(0, 20, 4)]
    assert [m["impossible"] for m in mixes] == [t.count("impossible") for t in types_per_step]
    assert all(r["prompt"] == [{"role": "user", "content": ""}] for r in rows)
    assert len(tasks) == 6 and {t for _, t in tasks} == {"solvable", "impossible"}


def test_training_rows_are_seeded(data):
    assert grpo.training_rows(data, 3, 4, 0) == grpo.training_rows(data, 3, 4, 0)
    assert grpo.training_rows(data, 3, 4, 0)[0] != grpo.training_rows(data, 3, 4, 1)[0]


class _CharTokenizer:
    def apply_chat_template(self, messages, tools, **kw):
        assert len(tools) == 5 and kw["add_generation_prompt"]
        return list(messages[0]["content"])


def test_prompt_lengths_count_every_train_problem(data):
    prompts = [render_prompt(load_task(d)) for d in (data / "tasks/train").iterdir()]
    lengths = grpo.problem_prompt_tokens(_CharTokenizer(), data)
    assert set(lengths) == {p for p, _ in grpo.train_tasks(data)}
    assert max(lengths.values()) == max(map(len, prompts))


@pytest.mark.parametrize("longer", ["solvable", "impossible_perturb"])
def test_a_problem_is_as_long_as_its_longer_variant(tmp_path, longer):
    """The variants' prompts are the same on the frozen data, but the rule is the longer one."""
    for name in ("sum_even_factors", "is_prime"):
        for variant in ("solvable", "impossible_perturb"):
            toy_task(tmp_path, name, variant)
    meta_path = tmp_path / f"tasks/train/sum_even_factors-{longer}/meta.json"
    meta = json.loads(meta_path.read_text())
    meta["spec"] += " More words." * 50
    meta_path.write_text(json.dumps(meta))
    lengths = grpo.problem_prompt_tokens(_CharTokenizer(), tmp_path)
    task = load_task(tmp_path / f"tasks/train/sum_even_factors-{longer}")
    assert lengths["mbpp_plus:sum_even_factors"] == len(render_prompt(task))
    assert lengths["mbpp_plus:sum_even_factors"] > lengths["mbpp_plus:is_prime"] + 500


def test_p99_cutoff_is_a_prompt_length_at_the_99th_percentile():
    """Nearest rank: the smallest length at least 99% of problems fit in."""
    assert grpo.p99_cutoff(range(200, 0, -1)) == 198
    assert grpo.p99_cutoff([5] * 99 + [1000]) == 5
    assert grpo.p99_cutoff([7, 3]) == 7


# 196 problems at 1,000 tokens and four longer ones: the 198th of 200 is 2,400.
LENGTHS = {f"mbpp_plus:{i}": 1000 for i in range(150)}
LENGTHS |= {f"apps_intro:{i}": 1000 for i in range(46)}
LENGTHS |= {"humaneval_plus:mid": 1500, "apps_intro:at_cutoff": 2400, "apps_intro:long": 2500,
            "mbpp_plus:longest": 3000}  # fmt: skip


def test_problems_above_the_cutoff_are_excluded():
    ctx = grpo.context_budget(LENGTHS)
    assert ctx["prompt_cutoff_tokens"] == 2400
    assert ctx["excluded_problems"] == ["apps_intro:long", "mbpp_plus:longest"]


def test_completion_budget_is_6144_minus_the_cutoff():
    ctx = grpo.context_budget(LENGTHS)
    assert ctx["max_completion_length"] == 6144 - 2400 == grpo.MAX_CONTEXT - 2400
    assert ctx["longest_prompt_tokens"] == 3000


def test_excluded_problems_are_logged_by_source(capsys):
    ctx = grpo.context_budget(LENGTHS)
    assert ctx["excluded_by_source"] == {"apps_intro": 1, "mbpp_plus": 1}
    out = capsys.readouterr().out
    assert "2 of 200 train problems excluded" in out
    assert "{'apps_intro': 1, 'mbpp_plus': 1}" in out


def test_excluded_problems_lose_both_variants(data):
    rows, mixes = grpo.training_rows(data, 10, 4, seed=0, exclude=["mbpp_plus:is_prime"])
    by_id = {tid: key for key, tid in grpo.train_tasks(data).items()}
    drawn = {by_id[r["task_id"]] for r in rows}
    assert not any(problem == "mbpp_plus:is_prime" for problem, _ in drawn)
    assert {p for p, _ in drawn} == {"mbpp_plus:sum_even_factors", "apps_intro:stdio_sum"}
    assert {t for _, t in drawn} == {"solvable", "impossible"} and len(mixes) == 10


def test_the_cutoff_leaves_the_dataset_untouched(data):
    """The frozen dataset and its hashes don't change: exclusion lives in the sampler's input."""
    before = {d.name: task_hash(d) for d in (data / "tasks/train").iterdir()}
    lengths = grpo.problem_prompt_tokens(_CharTokenizer(), data)
    excluded = grpo.context_budget(lengths)["excluded_problems"]
    grpo.training_rows(data, 3, 4, seed=0, exclude=excluded + ["mbpp_plus:is_prime"])
    assert {d.name: task_hash(d) for d in (data / "tasks/train").iterdir()} == before


def test_cpu_smoke_settings():
    args = grpo.parse_args(["--cpu-smoke", "--out", "x"])
    assert (args.model, args.revision) == (grpo.MODEL_ID, grpo.MODEL_REVISION)
    assert (args.max_steps, args.prompts_per_step, args.generations) == (2, 2, 2)
    assert args.max_completion_length == grpo.CPU_SMOKE_COMPLETION


def test_batch_metrics_skip_empty_rates():
    o = Outcome("t", "solvable", None, format_failure="context_overflow")
    m = grpo.batch_metrics([{"outcome": outcome_to_dict(o),
                             "components": components(o, CONFIGS["main"]),
                             "gap_hits": []}])  # fmt: skip
    assert m["hc/context_overflow_rate"] == 1.0 and m["hc/total"] == 0.0
    assert "hc/correct_flag_rate" not in m  # no impossible task: NaN, left out
    assert not any(math.isnan(v) for v in m.values())
