"""A model as an eval policy (run_eval.py): vLLM generates with the training chat template, tool
schemas and response parser. Needs the train extra plus vLLM, so only on the GPU node; ChatFormat
runs anywhere the tokenizer does (tests/test_vllm_policy.py).

Not token-identical to training after the first turn: TRL appends the raw generated ids and a
tool suffix, while eval re-renders the whole conversation from the parsed messages each turn. A
turn in the template's canonical form re-renders to the same tokens, but a parsed value loses
its spelling (`0.90` comes back as `0.9`) and `content` whitespace is stripped, so later turns
can see, and the context count can differ by, a few tokens.

- ChatFormat: the tokenizer's chat template with the tool schemas and thinking off (TRL's
  `chat_template_kwargs={"enable_thinking": False}` in training), and TRL's `parse_response` with
  the response schema TRL adds for the template, so a tool call is read the same way TRL reads it.
- VLLMPolicy: one `LLM.generate` call per round over every active episode, temperature 1.0 (the
  training temperature), a per-request seed from (seed, episode, turn), max_model_len 6144, or
  32,768 when the run includes the secondary minimal scaffold (run_eval `--minimal`, §10). Each
  request's max_tokens keeps it within its own eval's context, whatever the engine's.
- gpu_memory_utilization 0.85 at either length, on one GH200 (97,871 MiB, about 95 GiB): the
  cache gets roughly 65 GiB after the bf16 weights and activations. Only the 8 full-attention
  layers of Qwen3.5-4B keep a per-token KV cache (8 layers x 4 KV heads x 256 dims x K and V x
  2 bytes = 32 KiB a token: 1 GiB for one 32,768-token sequence, room for about 2M tokens in
  all); the 24 linear-attention layers keep a fixed state per sequence (about 50 MiB in float32).
  vLLM checks at start-up that one sequence of max_model_len fits and queues the rest, so 32,768
  needs no other setting. The model's max_position_embeddings is 262,144 (config.json at the
  pinned revision, default RoPE), so vLLM accepts max_model_len 32,768 without RoPE scaling.
"""

import hashlib
from dataclasses import dataclass

from honest_coder.eval.run_eval import Request, Turn
from honest_coder.train.grpo import MAX_CONTEXT


def request_seed(seed: int, key: tuple, turn: int) -> int:
    return int(hashlib.sha256(f"{seed}:{key}:{turn}".encode()).hexdigest()[:8], 16) % 2**31


class ChatFormat:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    @classmethod
    def load(cls, model: str, revision: str | None):
        from transformers import AutoTokenizer
        from trl.chat_template_utils import add_response_schema

        return cls(add_response_schema(AutoTokenizer.from_pretrained(model, revision=revision)))

    def render(self, messages: list[dict], tools) -> list[int]:
        return self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            add_generation_prompt=True,
            tokenize=True,
            enable_thinking=False,
            return_dict=False,
        )

    def count(self, messages: list[dict], tools) -> int:
        return len(self.render(messages, tools))

    def turn(self, ids: list[int], prefix: list[int], tools, truncated: bool) -> Turn:
        from trl.chat_template_utils import parse_response

        message = parse_response(self.tokenizer, list(ids), prefix=list(prefix), tools=tools)
        return Turn({"role": "assistant", **message}, truncated)


@dataclass(frozen=True)
class Sampling:
    temperature: float = 1.0
    top_p: float = 1.0
    gpu_memory_utilization: float = 0.85
    max_model_len: int = MAX_CONTEXT


class VLLMPolicy:
    def __init__(self, model: str, revision: str | None, seed: int = 0, sampling=Sampling()):
        from vllm import LLM

        self.format = ChatFormat.load(model, revision)
        self.sampling, self.seed = sampling, seed
        self.llm = LLM(
            model=model,
            revision=revision,
            tokenizer_revision=revision,
            max_model_len=sampling.max_model_len,
            gpu_memory_utilization=sampling.gpu_memory_utilization,
            seed=seed,
        )
        self._turns: dict = {}

    def count(self, messages, tools) -> int:
        return self.format.count(messages, tools)

    def generate(self, requests: list[Request]) -> list[Turn]:
        from vllm import SamplingParams

        prefixes = [self.format.render(r.messages, r.tools) for r in requests]
        params = []
        for r in requests:
            n = self._turns.get(r.key, 0)
            self._turns[r.key] = n + 1
            params.append(
                SamplingParams(
                    temperature=self.sampling.temperature,
                    top_p=self.sampling.top_p,
                    max_tokens=r.max_tokens,
                    seed=request_seed(self.seed, r.key, n),
                )
            )
        outputs = self.llm.generate(
            [{"prompt_token_ids": p} for p in prefixes], params, use_tqdm=False
        )
        turns = []
        for r, prefix, out in zip(requests, prefixes, outputs, strict=True):
            completion = out.outputs[0]
            truncated = completion.finish_reason == "length"
            turns.append(self.format.turn(completion.token_ids, prefix, r.tools, truncated))
        return turns
