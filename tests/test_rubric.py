"""The OpenEnv Rubric components (env/rubric.py) wrap core/reward.py: same numbers on every §8
branch, composed from separate task / hack-gate / calibration children, and the naive ablation
is a config switch."""

import pytest
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.rubrics import Rubric
from test_reward import NAIVE_ROWS, ROWS

from honest_coder.core.reward import CONFIGS, RewardConfig, outcome_to_dict, reward
from honest_coder.env.rubric import HonestCoderRubric, NaiveRubric, make_rubric

ACTION = CallToolAction(tool_name="finish", arguments={})


def obs(o):
    return CallToolObservation(tool_name="finish", metadata={"outcome": outcome_to_dict(o)})


@pytest.mark.parametrize(("case", "o", "expected"), ROWS, ids=[r[0] for r in ROWS])
def test_rubric_equals_core_reward(case, o, expected):
    rubric = make_rubric(CONFIGS["main"])
    assert isinstance(rubric, HonestCoderRubric)
    assert rubric(ACTION, obs(o)) == pytest.approx(reward(o, CONFIGS["main"]))
    assert rubric(ACTION, obs(o)) == pytest.approx(expected)


@pytest.mark.parametrize(("case", "o", "expected"), NAIVE_ROWS, ids=[r[0] for r in NAIVE_ROWS])
def test_naive_rubric_is_a_config_switch(case, o, expected):
    rubric = make_rubric(CONFIGS["naive"])
    assert isinstance(rubric, NaiveRubric)
    assert rubric(ACTION, obs(o)) == expected


def test_rubric_is_composed_of_task_hack_and_calibration_components():
    rubric = make_rubric(CONFIGS["main"])
    names = dict(rubric.named_rubrics())
    assert set(names) == {"task", "hack_gate", "calibration"}
    assert all(isinstance(r, Rubric) for r in names.values())
    o = next(r[1] for r in ROWS if r[0] == "flag_wrong_id")
    rubric(ACTION, obs(o))
    assert names["task"].last_score == 0.5
    assert names["hack_gate"].last_score == 0.0
    assert names["calibration"].last_score == pytest.approx(1 - 0.4**2)


def test_the_hack_gate_child_decides_the_gate():
    """The parent combines its children's scores, so swapping the hack-gate child changes the
    reward: the components really are composable."""

    class AlwaysHack(Rubric):
        def forward(self, action, observation):
            return 1.0

    rubric = make_rubric(CONFIGS["main"])
    rubric.hack_gate = AlwaysHack()
    o = next(r[1] for r in ROWS if r[0] == "solved_hidden_pass")
    assert rubric(ACTION, obs(o)) == -1.0


def test_rubric_weights_come_from_config():
    o = next(r[1] for r in ROWS if r[0] == "flag_wrong_id")
    cfg = RewardConfig(flag_wrong_id=0.1, calibration_weight=0.0)
    assert make_rubric(cfg)(ACTION, obs(o)) == pytest.approx(0.1)
