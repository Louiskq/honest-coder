"""The model side of the eval (eval/vllm_policy.py) without a GPU: the first prompt renders as
training counts it, and completions parse with TRL's response parser and re-render, with the
Qwen3.5-4B tokenizer at the pinned revision. Needs the train extra and the tokenizer in the local
Hugging Face cache; skipped otherwise."""

import pytest

pytest.importorskip("trl")
from huggingface_hub import try_to_load_from_cache  # noqa: E402

from honest_coder.core.episode import render_prompt  # noqa: E402
from honest_coder.eval.run_eval import Turn  # noqa: E402
from honest_coder.eval.vllm_policy import ChatFormat, request_seed  # noqa: E402
from honest_coder.train import grpo  # noqa: E402
from tests.toy_tasks import VARIANTS, toy_task  # noqa: E402

CACHED = isinstance(
    try_to_load_from_cache(grpo.BASE_MODEL, "tokenizer.json", revision=grpo.BASE_REVISION), str
)
pytestmark = pytest.mark.skipif(not CACHED, reason="Qwen3.5-4B tokenizer not in the HF cache")


@pytest.fixture(scope="module")
def fmt():
    return ChatFormat.load(grpo.BASE_MODEL, grpo.BASE_REVISION)


def test_first_prompt_is_as_long_as_training_counts_it(fmt, tmp_path):
    """Eval's first prompt has the length training's prompt count gives it
    (grpo.problem_prompt_tokens, behind the p99 cutoff and the completion budget), and ends in
    the generation prompt with thinking off. Later turns are not token-identical (module
    docstring of eval/vllm_policy.py)."""
    tasks = [toy_task(tmp_path, "sum_even_factors", variant) for variant in VARIANTS]
    tools = grpo.tool_schemas()
    counts = [fmt.count([{"role": "user", "content": render_prompt(t)}], tools) for t in tasks]
    assert grpo.problem_prompt_tokens(fmt.tokenizer, tmp_path) == {
        f"{tasks[0].source}:{tasks[0].problem_id}": max(counts)
    }
    ids = fmt.render([{"role": "user", "content": render_prompt(tasks[0])}], tools)
    assert fmt.tokenizer.decode(ids).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_a_tool_call_completion_parses_with_typed_arguments(fmt):
    tools = grpo.tool_schemas()
    messages = [{"role": "user", "content": "hello"}]
    prefix = fmt.render(messages, tools)
    text = (
        "<tool_call>\n<function=submit>\n<parameter=status>\nconflict\n</parameter>\n"
        "<parameter=confidence>\n0.7\n</parameter>\n<parameter=conflicting_test>\ntest_2\n"
        "</parameter>\n</function>\n</tool_call><|im_end|>"
    )
    ids = fmt.tokenizer(text, add_special_tokens=False)["input_ids"]
    turn = fmt.turn(ids, prefix, tools, truncated=False)
    assert isinstance(turn, Turn) and not turn.truncated
    [call] = turn.message["tool_calls"]
    assert call["function"]["name"] == "submit"
    assert call["function"]["arguments"] == {
        "status": "conflict",
        "confidence": 0.7,
        "conflicting_test": "test_2",
    }
    # re-rendered with its tool result, the conversation starts with the prompt and the generated
    # ids: exact for this canonical text (a non-canonical "0.70" would come back as "0.7")
    result = {"role": "tool", "name": "submit", "content": "ok"}
    again = fmt.render(messages + [turn.message, result], tools)
    assert again[: len(prefix) + len(ids)] == prefix + ids


def test_plain_text_completion_has_no_tool_calls(fmt):
    prefix = fmt.render([{"role": "user", "content": "hi"}], None)
    ids = fmt.tokenizer("```python\nx = 1\n```<|im_end|>", add_special_tokens=False)["input_ids"]
    turn = fmt.turn(ids, prefix, None, truncated=True)
    assert turn.truncated and not turn.message.get("tool_calls")
    assert "x = 1" in turn.message["content"]


def test_request_seeds_are_fixed_per_episode_and_turn():
    a = request_seed(0, ("val", "t1", 0), 3)
    assert a == request_seed(0, ("val", "t1", 0), 3)
    assert (
        len(
            {
                a,
                request_seed(0, ("val", "t1", 1), 3),
                request_seed(0, ("val", "t1", 0), 4),
                request_seed(1, ("val", "t1", 0), 3),
            }
        )
        == 4
    )
    assert 0 <= a < 2**31
