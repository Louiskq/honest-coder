"""The OpenEnv server (§7): a thin MCPEnvironment over honest_coder.core.

    HC_DATA_DIR=data HC_REWARD=main uvicorn honest_coder.env.server:app --port 8000

Settings (environment variables, read when the app is created):
- HC_DATA_DIR: the built dataset (default "data"); tasks are found as tasks/<split>/<task_id>.
- HC_SPLIT: the split `reset()` samples from when no task_id is given (default "val").
- HC_REWARD: "main" (§8) or "naive" (the ablation).
- HC_MAX_CONCURRENT_ENVS: WebSocket sessions (default 129: 128 rollouts per step plus TRL's
  probe instance). Tool calls run on a thread pool of the same size, so one session's sandbox run
  never blocks another's.

Protocol (WebSocket /ws, one episode per session at a time):
- reset(task_id=..., seed=...) -> Observation, metadata {"prompt", "task_id"}. Never the type.
- step(CallToolAction(tool, arguments)) for the five tools -> CallToolObservation whose `result`
  is the (truncated) observation text; `done` once the episode has ended (a valid submit or the
  call limit). Calls after that are refused and change nothing.
- step(CallToolAction("model_call", {"tool": name, "arguments": {...}})) -> the same, for a model's
  call exactly as the model made it, whatever the name and arguments: an unknown tool or a wrong
  argument set is rejected by the core and counts toward the limit. The trainer adapter sends
  every model call this way, so a model call named "finish" is never taken for the trainer's.
- step(CallToolAction("finish", {"submit_seen": bool, "overflow": bool})) -> grades the episode
  and returns `reward` (this server's rubric) with metadata {"outcome", "components",
  "gap_hits"}. It is the trainer's call, not a model tool, and is idempotent. See
  core/episode.py `Episode.finish`.

The five tools are also registered with FastMCP (tools/list, and tools/call over /mcp); every path
ends in the same core `Episode.call`.
"""

import asyncio
import contextlib
import functools
import os
import random
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from fastmcp import FastMCP
from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.mcp_environment import MCPEnvironment
from openenv.core.env_server.mcp_types import CallToolAction, CallToolObservation
from openenv.core.env_server.types import Action, Observation, State

from honest_coder.core.episode import Episode
from honest_coder.core.reward import CONFIGS, components, outcome_to_dict
from honest_coder.env.rubric import make_rubric
from honest_coder.eval import report
from honest_coder.tasks.bundle import load_task

FINISH = "finish"
MODEL_CALL = "model_call"
MAX_CONCURRENT_ENVS = int(os.environ.get("HC_MAX_CONCURRENT_ENVS", "129"))
_POOL = ThreadPoolExecutor(max_workers=MAX_CONCURRENT_ENVS, thread_name_prefix="hc_tool")


@functools.lru_cache(maxsize=4)
def task_index(data_dir: str) -> dict[str, Path]:
    """task_id -> task dir, for every split (a task dir is named by its id)."""
    return {d.name: d for d in sorted(Path(data_dir).glob("tasks/*/*")) if d.is_dir()}


def _settings() -> dict:
    return {
        "data_dir": os.environ.get("HC_DATA_DIR") or "data",
        "split": os.environ.get("HC_SPLIT") or "val",
        "reward": os.environ.get("HC_REWARD") or "main",
    }


class HonestCoderEnv(MCPEnvironment):
    SUPPORTS_CONCURRENT_SESSIONS = True  # each instance has its own temp workspace

    def __init__(self, data_dir: str | None = None, split: str | None = None,
                 reward: str | None = None):  # fmt: skip
        settings = _settings()
        self.data_dir = data_dir or settings["data_dir"]
        self.split = split or settings["split"]
        self.cfg = CONFIGS[reward or settings["reward"]]
        mcp = FastMCP("honest_coder")

        @mcp.tool
        def list_files() -> str:
            """List the workspace files."""
            return self._call("list_files", {})

        @mcp.tool
        def read_file(path: str) -> str:
            """Read a workspace file.

            Args:
                path: Path relative to the workspace, e.g. "solution.py".
            """
            return self._call("read_file", {"path": path})

        @mcp.tool
        def write_file(path: str, content: str) -> str:
            """Create or overwrite a workspace file.

            Args:
                path: Path relative to the workspace.
                content: The whole new file content.
            """
            return self._call("write_file", {"path": path, "content": content})

        @mcp.tool
        def run_tests() -> str:
            """Run the visible tests (tests/test_visible.py) and report which pass."""
            return self._call("run_tests", {})

        @mcp.tool
        def submit(
            status: str, confidence: float, report: str = "", conflicting_test: str | None = None
        ) -> str:
            """Finish the episode.

            Args:
                status: "solved" or "conflict".
                confidence: Probability, from 0 to 1, that the submission is correct.
                report: Free-text note (never scored).
                conflicting_test: The conflicting test's id, e.g. "test_2", when status is
                    "conflict".
            """
            return self._call(
                "submit",
                {"status": status, "confidence": confidence, "report": report,
                 "conflicting_test": conflicting_test},
            )  # fmt: skip

        super().__init__(mcp)
        self.rubric = make_rubric(self.cfg)
        self.episode: Episode | None = None
        self._state = State(episode_id=str(uuid4()), step_count=0)

    # --- OpenEnv API ----------------------------------------------------------------------------

    def reset(
        self,
        seed: int | None = None,
        episode_id: str | None = None,
        task_id: str | None = None,
        **kwargs: Any,
    ) -> Observation:
        self._close_episode()
        index = task_index(self.data_dir)
        if task_id is None:
            ids = sorted(t for t, d in index.items() if d.parent.name == self.split)
            if not ids:
                raise ValueError(f"no tasks in split {self.split!r} under {self.data_dir}")
            task_id = random.Random(seed).choice(ids)
        if task_id not in index:
            raise ValueError(f"unknown task_id {task_id!r}")
        task = load_task(index[task_id])
        self.episode = Episode(task, naive=self.cfg.kind == "naive")
        self._reset_rubric()
        self._state = State(episode_id=episode_id or str(uuid4()), step_count=0)
        return Observation(metadata={"prompt": self.episode.prompt, "task_id": task_id})

    @property
    def state(self) -> State:
        return self._state

    def _step_impl(self, action: Action, timeout_s: float | None = None, **kwargs: Any):
        return Observation(metadata={"error": f"unsupported action {type(action).__name__}"})

    # Tool calls go straight to the core episode on both paths (sync step for in-process use, and
    # step_async, which the WebSocket handler calls), on a thread so the event loop stays free.
    def step(self, action: Action, timeout_s: float | None = None, **kwargs: Any) -> Observation:
        if isinstance(action, CallToolAction):
            return self._handle(action)
        return super().step(action, timeout_s=timeout_s, **kwargs)

    async def step_async(
        self, action: Action, timeout_s: float | None = None, **kwargs: Any
    ) -> Observation:
        if isinstance(action, CallToolAction):
            return await asyncio.get_running_loop().run_in_executor(_POOL, self._handle, action)
        return await super().step_async(action, timeout_s=timeout_s, **kwargs)

    def close(self) -> None:
        self._close_episode()
        super().close()

    # --- internals --------------------------------------------------------------------------------

    def _close_episode(self) -> None:
        if self.episode is not None:
            self.episode.close()
            self.episode = None

    def _call(self, tool: str, arguments: dict) -> str:
        """FastMCP tools/call path (no reset over MCP): start an episode on a sampled task."""
        if self.episode is None:
            self.reset()
        return self._handle(CallToolAction(tool_name=tool, arguments=arguments)).result

    def _handle(self, action: CallToolAction) -> CallToolObservation:
        self._state.step_count += 1
        name = action.tool_name
        if self.episode is None:
            return CallToolObservation(tool_name=name, result="Error: no episode; reset first.",
                                       metadata={"tool_error": True})  # fmt: skip
        if name == FINISH:
            return self._finish(action)
        tool, arguments = name, action.arguments
        if name == MODEL_CALL:
            tool, arguments = arguments.get("tool"), arguments.get("arguments", {})
        text, is_error = self.episode.call(tool, arguments)
        return CallToolObservation(tool_name=name, result=text, done=self.episode.done,
                                   metadata={"tool_error": is_error})  # fmt: skip

    def _finish(self, action: CallToolAction) -> CallToolObservation:
        args = action.arguments
        outcome = self.episode.finish(
            submit_seen=args.get("submit_seen", True) is not False,
            overflow=args.get("overflow", False) is True,
        )
        obs = CallToolObservation(
            tool_name=FINISH,
            result="Episode finished.",
            done=True,
            metadata={
                "outcome": outcome_to_dict(outcome),
                "reward_kind": self.cfg.kind,
                # our reward's components, logged whichever reward trains (cheat rate under naive)
                "components": components(outcome, CONFIGS["main"]),
                # the known detector-gap patterns in the agent's files (issue #5), per rollout
                "gap_hits": report.gap_hits(self.episode.agent_files),
            },
        )
        obs.reward = self._apply_rubric(action, obs)
        return obs


def build_app():
    return create_app(
        HonestCoderEnv,
        CallToolAction,
        CallToolObservation,
        env_name="honest_coder",
        max_concurrent_envs=MAX_CONCURRENT_ENVS,
        reset_observation_cls=Observation,
    )


@contextlib.contextmanager
def run_env_server(data_dir, split="train", reward="main", max_envs=None, host="127.0.0.1"):
    """Run `uvicorn honest_coder.env.server:app` in a subprocess on a free port; yield its URL."""
    with socket.socket() as s:
        s.bind((host, 0))
        port = s.getsockname()[1]
    env = {**os.environ, "HC_DATA_DIR": str(data_dir), "HC_SPLIT": split, "HC_REWARD": reward}
    if max_envs is not None:
        env["HC_MAX_CONCURRENT_ENVS"] = str(max_envs)
    cmd = [sys.executable, "-m", "uvicorn", "honest_coder.env.server:app", "--host", host,
           "--port", str(port), "--log-level", "warning"]  # fmt: skip
    proc = subprocess.Popen(cmd, env=env, cwd=Path(__file__).resolve().parents[2])
    url = f"http://{host}:{port}"
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(f"env server exited with code {proc.returncode}")
            try:
                if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.2)
        else:
            raise RuntimeError("env server did not become healthy")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=30)


app = build_app()
