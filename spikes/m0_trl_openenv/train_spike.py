"""M0 spike (throwaway): 2 GRPO steps on CPU, driving the dummy OpenEnv env through TRL's
`environment_factory` multi-turn tool loop.

    uv run python train_spike.py

Starts `dummy_env:app` under uvicorn on a free local port, then trains Qwen/Qwen3-0.6B with LoRA for
2 steps (2 prompts x 2 generations). Per-step reward, reward std and completions are printed by TRL's
logger and also written to `outputs/` (gitignored).
"""

import contextlib
import socket
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import httpx
from openenv.core.env_server.mcp_types import CallToolAction
from openenv.core.mcp_client import MCPToolClient

HERE = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"  # Hub commit the M0 run used


@contextlib.contextmanager
def run_env_server():
    """Run the dummy env server in a subprocess; yield its base URL."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "dummy_env:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    proc = subprocess.Popen(cmd, cwd=HERE)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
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
        proc.wait(timeout=10)


class DummyToolEnv:
    """TRL `environment_factory` adapter: each public method other than `reset`/`get_reward` is
    exposed to the model as a tool and forwarded to the OpenEnv server over its WebSocket session."""

    def __init__(self, base_url: str) -> None:
        self._client = MCPToolClient(base_url=base_url).sync()
        self._reward = 0.0
        self._done = False

    def reset(self, **kwargs) -> str | None:
        self._client.reset()
        self._reward = 0.0
        self._done = False
        return None

    def get_reward(self) -> float:
        return self._reward

    def echo(self, message: str) -> str:
        """Echo the message back.

        Args:
            message: Text to echo.

        Returns:
            The same text.
        """
        self._check_open()
        return self._client.call_tool("echo", message=message)

    def submit(self, answer: str) -> str:
        """Submit the final answer. Ends the episode.

        Args:
            answer: The final answer.

        Returns:
            A confirmation message.
        """
        self._check_open()
        result = self._client.step(CallToolAction(tool_name="submit", arguments={"answer": answer}))
        if result.observation.error is not None:
            raise ValueError(result.observation.error.message)
        self._reward = float(result.reward or 0.0)
        self._done = result.done
        return "Submitted."

    def _check_open(self) -> None:
        if self._done:
            raise ValueError("Episode is over: submit was already called.")


SYSTEM = "You can call tools. Always finish by calling `submit` with your final answer as a string of digits."
PROMPTS = [
    "First call `echo` with your answer, then call `submit` with it. What is 6 times 7?",
    (
        "I'm thinking of a whole number from 40 to 44. First call `echo` with your guess, then call "
        "`submit` with it."
    ),
]


def check_spike_result(global_step: int, log_history: list[dict]) -> None:
    """Raise unless training ran 2 steps and at least one step had a group with non-zero reward
    variance (`frac_reward_zero_std < 1`). Batch-level `reward_std` is not enough: it can be positive
    while every group is constant, which gives all-zero advantages and no learning signal."""
    if global_step != 2:
        raise RuntimeError(f"expected 2 steps, got {global_step}")
    steps = [h for h in log_history if "reward" in h]
    if not any(h["frac_reward_zero_std"] < 1 for h in steps):
        raise RuntimeError("every group had zero reward variance on every step (no GRPO signal)")


def main() -> None:
    import json

    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    dataset = Dataset.from_dict(
        {
            "prompt": [
                [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p}]
                for p in PROMPTS
            ]
        }
    )
    args = GRPOConfig(
        output_dir=str(HERE / "outputs" / "m0"),
        use_cpu=True,
        use_vllm=False,
        # bf16 weights (1.2 GB) instead of TRL's fp32 default (2.4 GB): fp32 thrashed swap on an 8 GB Mac.
        # `revision` is also used by TRL for the tokenizer.
        model_init_kwargs={"dtype": "bfloat16", "revision": MODEL_REVISION},
        bf16=True,
        max_steps=2,
        per_device_train_batch_size=4,  # 2 prompts x 2 generations per step
        num_generations=2,
        gradient_accumulation_steps=1,
        max_completion_length=160,  # whole multi-turn completion, tool results included
        max_tool_calling_iterations=4,
        chat_template_kwargs={"enable_thinking": False},
        learning_rate=1e-5,
        beta=0.0,
        temperature=1.0,
        logging_steps=1,
        log_completions=True,
        report_to="none",
        save_strategy="no",
        seed=0,
    )
    with run_env_server() as url:
        trainer = GRPOTrainer(
            model=MODEL_ID,
            args=args,
            train_dataset=dataset,
            environment_factory=partial(DummyToolEnv, url),
            peft_config=LoraConfig(
                r=8, lora_alpha=16, target_modules="all-linear", task_type="CAUSAL_LM"
            ),
        )
        trainer.train()

    steps = [h for h in trainer.state.log_history if "reward" in h]
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / "log_history.json").write_text(
        json.dumps(trainer.state.log_history, indent=2)
    )
    for h in steps:
        print(
            f"step {h['step']}: reward={h['reward']:.3f} reward_std={h['reward_std']:.3f} "
            f"tool_calls={h.get('tools/call_frequency')} tool_failures={h.get('tools/failure_frequency')}"
        )
    check_spike_result(trainer.state.global_step, trainer.state.log_history)
    print("M0 spike OK: 2 GRPO steps, reward varied within at least one group.")


if __name__ == "__main__":
    main()
