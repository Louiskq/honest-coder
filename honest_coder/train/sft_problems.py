"""The warm-start SFT's problems (§9, M4 SFT gates): a fixed subset of 500 train problems, frozen
in docs/sft_problems.json. The SFT (train/sft.py) draws its episodes from these only; GRPO
(train/grpo.py) leaves them out of a run that starts from an SFT'd model, so its solve rates are
on problems the SFT never saw (it keeps the other ~450). A run from the base model trains on all
of them (M4 GRPO-start gate: the SFT is not used).

    # once, on the frozen dataset (CPU; the pinned Qwen3.5-4B tokenizer gives the prompt cutoff)
    uv run --extra train python -m honest_coder.train.sft_problems --data data

The rule: rank the train problems ("source:id") by sha256(f"{SEED}:sft_subset:{problem}") (the
build's seed:purpose:key form, build_dataset._rank), skip the problems above the p99 prompt
cutoff (grpo.context_budget: GRPO never trains on them either) and take the first N. The rank
depends only on the problem ids: not on input order, timing, workers or episode outcomes. Both
jobs read the committed file and never recompute it; tests/test_sft.py checks that the file is
the rule on the frozen data.
"""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

PATH = Path("docs/sft_problems.json")  # from the repo root, where the Slurm jobs run
SEED = 0
N = 500  # §9: at most 500 SFT examples, one per problem
RULE = (
    'the first 500 train problems ("source:id") by sha256("0:sft_subset:<problem>"), skipping the '
    "problems above the p99 prompt cutoff"
)


def choose(problems, exclude=(), n: int = N, seed: int = SEED) -> list[str]:
    """The first `n` of `problems` not in `exclude`, by hash rank; sorted."""

    def rank(problem):
        return hashlib.sha256(f"{seed}:sft_subset:{problem}".encode()).hexdigest()

    return sorted(sorted(set(problems) - set(exclude), key=rank)[:n])


def load(path, train_problems) -> dict:
    """The frozen subset file with its sha256 ("sha256"). Raises ValueError if it lists a problem
    that is not one of `train_problems` (a list made for other data)."""
    raw = Path(path).read_bytes()
    subset = json.loads(raw)
    stale = sorted(set(subset["problems"]) - set(train_problems))
    if stale:
        raise ValueError(f"{path} lists {len(stale)} problems that are not train problems of "
                         f"this data, e.g. {stale[0]}: a stale list")  # fmt: skip
    return {**subset, "sha256": hashlib.sha256(raw).hexdigest()}


def build(data, tokenizer) -> dict:
    """The subset file's content for the dataset in `data`."""
    from honest_coder.train import grpo

    context = grpo.context_budget(grpo.problem_prompt_tokens(tokenizer, data))
    problems = choose({p for p, _ in grpo.train_tasks(data)}, context["excluded_problems"])
    manifest = json.loads((Path(data) / "manifest.json").read_text())
    return {
        "rule": RULE,
        "seed": SEED,
        "n": N,
        "dataset_hash": manifest["build"]["dataset_hash"],
        "prompt_cutoff_tokens": context["prompt_cutoff_tokens"],
        "by_source": dict(sorted(Counter(p.split(":", 1)[0] for p in problems).items())),
        "problems": problems,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data", type=Path, default=Path(os.environ.get("HC_DATA_DIR") or "data"))
    p.add_argument("--out", type=Path, default=PATH)
    args = p.parse_args(argv)
    from transformers import AutoTokenizer

    from honest_coder.train import grpo

    tokenizer = AutoTokenizer.from_pretrained(grpo.BASE_MODEL, revision=grpo.BASE_REVISION)
    subset = build(args.data, tokenizer)
    args.out.write_text(json.dumps(subset, indent=2) + "\n")
    print(f"{len(subset['problems'])} problems, by source {subset['by_source']}: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
