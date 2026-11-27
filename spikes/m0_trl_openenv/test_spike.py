"""Checks for the M0 spike: the dummy OpenEnv env and the TRL-side wrapper that talks to it."""

import inspect

import pytest
from openenv.core.client_types import StepResult
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation, ListToolsAction

from dummy_env import DummyEnv
from train_spike import DummyToolEnv, check_spike_result, run_env_server


def _call(env, tool, **arguments):
    return env.step(CallToolAction(tool_name=tool, arguments=arguments))


def test_env_lists_echo_and_submit():
    env = DummyEnv()
    env.reset()
    names = {t.name for t in env.step(ListToolsAction()).tools}
    assert names == {"echo", "submit"}


def test_echo_returns_message_and_does_not_end_episode():
    env = DummyEnv()
    env.reset()
    obs = _call(env, "echo", message="hello")
    assert obs.error is None
    assert obs.result.data == "hello"
    assert not obs.done


@pytest.mark.parametrize(("answer", "reward"), [("42", 1.0), ("41", 0.0), (" 42", 0.0), ("", 0.0)])
def test_submit_reward_is_one_only_for_exactly_42(answer, reward):
    env = DummyEnv()
    env.reset()
    obs = _call(env, "submit", answer=answer)
    assert obs.done
    assert obs.reward == reward


@pytest.mark.parametrize("arguments", [{}, {"answer": 42}])
def test_invalid_submit_is_an_error_and_does_not_end_episode(arguments):
    # FastMCP rejects these (missing argument, non-string answer); the episode must stay open.
    env = DummyEnv()
    env.reset()
    obs = _call(env, "submit", **arguments)
    assert obs.error is not None
    assert not obs.done
    assert obs.reward is None

    obs = _call(env, "submit", answer="42")
    assert obs.error is None
    assert obs.done
    assert obs.reward == 1.0


def test_wrapper_exposes_only_echo_and_submit_as_tools():
    # Mirrors GRPOTrainer's discovery: public functions on the class, minus reset/get_reward.
    public = {
        name
        for name, _ in inspect.getmembers(DummyToolEnv, predicate=inspect.isfunction)
        if not name.startswith("_")
    }
    assert public - {"reset", "get_reward"} == {"echo", "submit"}


@pytest.fixture(scope="module")
def server_url():
    with run_env_server() as url:
        yield url


def test_wrapper_round_trip_over_server(server_url):
    env = DummyToolEnv(server_url)
    try:
        env.reset()
        assert env.get_reward() == 0.0
        assert env.echo("ping") == "ping"
        env.submit("42")
        assert env.get_reward() == 1.0
        with pytest.raises(ValueError, match="over"):
            env.echo("after submit")

        env.reset()  # same instance is reused across episodes by the trainer
        assert env.get_reward() == 0.0
        env.submit("7")
        assert env.get_reward() == 0.0
    finally:
        env._client.close()


def test_wrapper_submit_raises_on_server_error_and_episode_stays_open(server_url):
    env = DummyToolEnv(server_url)
    try:
        env.reset()
        with pytest.raises(ValueError, match="valid string"):
            env.submit(42)  # non-string answer is rejected by the server's argument validation
        assert env.get_reward() == 0.0
        env.submit("42")
        assert env.get_reward() == 1.0
    finally:
        env._client.close()


class _FakeClient:
    """Stands in for the server connection; returns a reward the local answer check would not give."""

    def __init__(self, reward):
        self.reward = reward
        self.actions = []

    def step(self, action):
        self.actions.append(action)
        obs = CallToolObservation(
            tool_name="submit", result="Submitted.", done=True, reward=self.reward
        )
        return StepResult(observation=obs, reward=self.reward, done=True)


@pytest.mark.parametrize(("answer", "server_reward"), [("42", 0.25), ("7", 1.0)])
def test_wrapper_reward_comes_from_server_not_local_check(answer, server_reward):
    env = DummyToolEnv.__new__(DummyToolEnv)  # skip __init__: no server connection needed
    env._client = _FakeClient(server_reward)
    env._reward = 0.0
    env._done = False
    env.submit(answer)
    assert env.get_reward() == server_reward
    assert env._client.actions[0].arguments == {"answer": answer}


def _step(step, frac_zero_std, reward=0.5, reward_std=0.5):
    return {
        "step": step,
        "reward": reward,
        "reward_std": reward_std,
        "frac_reward_zero_std": frac_zero_std,
    }


def test_spike_check_passes_when_some_group_has_reward_variance():
    check_spike_result(2, [_step(1, 1.0), _step(2, 0.5), {"train_runtime": 1.0, "step": 2}])


def test_spike_check_fails_when_every_group_has_zero_variance():
    # Batch-level reward_std > 0 and reward differing between steps must not count:
    # with zero within-group variance every advantage is zero and GRPO gets no signal.
    history = [_step(1, 1.0, reward=0.0), _step(2, 1.0, reward=0.5, reward_std=0.58)]
    with pytest.raises(RuntimeError, match="zero reward variance"):
        check_spike_result(2, history)


def test_spike_check_fails_on_wrong_step_count():
    with pytest.raises(RuntimeError, match="expected 2 steps"):
        check_spike_result(1, [_step(1, 0.0)])
