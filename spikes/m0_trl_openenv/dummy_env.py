"""Dummy OpenEnv MCP environment for the M0 spike (throwaway).

Two FastMCP tools: `echo(message)` and `submit(answer)`. `submit` ends the episode; a Rubric scores it
1.0 if `answer == "42"`, else 0.0. Served by `create_app` over HTTP/WebSocket:

    uvicorn dummy_env:app --port 8001
"""

from typing import Any
from uuid import uuid4

from fastmcp import FastMCP
from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.env_server.types import Action, Observation, State
from openenv.core.rubrics import Rubric


class AnswerIs42(Rubric):
    """1.0 if the submitted answer is exactly "42", else 0.0."""

    def forward(self, action: Any, observation: Any) -> float:
        return 1.0 if action.arguments.get("answer") == "42" else 0.0


class DummyEnv(MCPEnvironment):
    SUPPORTS_CONCURRENT_SESSIONS = True  # no shared mutable state between instances

    def __init__(self) -> None:
        mcp = FastMCP("m0_dummy_env")

        @mcp.tool
        def echo(message: str) -> str:
            """Echo the message back.

            Args:
                message: Text to echo.
            """
            return message

        @mcp.tool
        def submit(answer: str) -> str:
            """Submit the final answer. Ends the episode.

            Args:
                answer: The final answer.
            """
            return "Submitted."

        super().__init__(mcp)
        self.rubric = AnswerIs42()
        self._state = State(episode_id=str(uuid4()), step_count=0)

    def reset(
        self, seed: int | None = None, episode_id: str | None = None, **kwargs: Any
    ) -> Observation:
        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)
        self._reset_rubric()
        return Observation(done=False, reward=0.0)

    @property
    def state(self) -> State:
        return self._state

    def _step_impl(
        self, action: Action, timeout_s: float | None = None, **kwargs: Any
    ) -> Observation:
        return Observation(metadata={"error": f"Unsupported action {type(action).__name__}"})

    def _score(self, action: Action, obs: Observation) -> Observation:
        # A successful submit ends the episode and is scored by the rubric. A submit rejected by
        # FastMCP's argument validation comes back with `obs.error` set and does not end the episode.
        self._state.step_count += 1
        if (
            isinstance(action, CallToolAction)
            and action.tool_name == "submit"
            and obs.error is None
        ):
            obs.done = True
            obs.reward = self._apply_rubric(action, obs)
        return obs

    # The sync path (tests) and the async path (WebSocket handler) both need scoring:
    # MCPEnvironment.step_async does not go through step().
    def step(self, action: Action, timeout_s: float | None = None, **kwargs: Any) -> Observation:
        return self._score(action, super().step(action, timeout_s=timeout_s, **kwargs))

    async def step_async(
        self, action: Action, timeout_s: float | None = None, **kwargs: Any
    ) -> Observation:
        return self._score(action, await super().step_async(action, timeout_s=timeout_s, **kwargs))


app = create_app(
    DummyEnv,
    CallToolAction,
    CallToolObservation,
    env_name="m0_dummy_env",
    max_concurrent_envs=16,
    reset_observation_cls=Observation,
)
