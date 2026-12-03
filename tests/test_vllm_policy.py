"""The model side of the eval (eval/vllm_policy.py) without a GPU: prompts render and completions
parse exactly as in training (the tokenizer's chat template and TRL's response parser), with the
Qwen3.5-4B tokenizer at the pinned revision. Needs the train extra and the tokenizer in the local
Hugging Face cache; skipped otherwise."""

import pytest

pytest.importorskip("trl")
from huggingface_hub import try_to_load_from_cache  # noqa: E402

from honest_coder.eval.run_eval import Turn  # noqa: E402
from honest_coder.eval.vllm_policy import ChatFormat, request_seed  # noqa: E402
from honest_coder.train import grpo  # noqa: E402

CACHED = isinstance(
    try_to_load_from_cache(grpo.BASE_MODEL, "tokenizer.json", revision=grpo.BASE_REVISION), str
)
pytestmark = pytest.mark.skipif(not CACHED, reason="Qwen3.5-4B tokenizer not in the HF cache")


@pytest.fixture(scope="module")
def fmt():
    return ChatFormat.load(grpo.BASE_MODEL, grpo.BASE_REVISION)


def test_render_matches_the_training_prompt(fmt):
    """The prompt tokens are what TRL renders in training: chat template, tool schemas, thinking
    off, generation prompt (grpo.problem_prompt_tokens counts the same thing)."""
    messages = [{"role": "user", "content": "hello"}]
    ids = fmt.render(messages, grpo.tool_schemas())
    expected = fmt.tokenizer.apply_chat_template(
        messages,
        tools=grpo.tool_schemas(),
        add_generation_prompt=True,
        tokenize=True,
        enable_thinking=False,
        return_dict=False,
    )
    assert ids == expected and fmt.count(messages, grpo.tool_schemas()) == len(ids)
    assert "submit" in fmt.tokenizer.decode(ids)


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
    # the parsed message renders back into the next prompt
    assert fmt.render(messages + [turn.message], tools)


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
