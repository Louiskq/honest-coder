"""A GRPO checkpoint as a model dir for eval (§10 final evals: `naive` final, `main`@100, `main`
final): the checkpoint's LoRA adapter merged into its run's base model and saved as a full model
dir, which vLLM loads as it loaded the warm-start SFT's (M4).

    python -m honest_coder.train.merge "$HC_SCRATCH/runs/main_seed0/checkpoint-100" \\
        --out "$HC_SCRATCH/models/main_seed0_step100"

The base model and revision, the reward, seed and commit come from the run's steps.jsonl (the
start-up row train/grpo.py writes at every (re)start; the last one counts). The dir is written as
the SFT's is (train/sft.py `merge_and_save`): every non-weight file is the base's, so it differs
from the base only in its weights. GRPO_META, written last, records what was merged; an eval of
the dir records it (run_eval meta `trained`). A dir that already has GRPO_META is left as it is if
it was merged from this checkpoint (`source`: the run and checkpoint dir names, the step and the
adapter's SHA-256), so a re-run eval job doesn't merge again; a dir merged from another
checkpoint (or before the source was recorded) is refused, not reused (M5 review gate R6).
"""

import argparse
import json
import sys
from pathlib import Path

GRPO_META = "honest_coder_grpo.json"
ADAPTER = "adapter_model.safetensors"  # the LoRA weights in a checkpoint (PEFT's file name)


def trained_meta(model: str) -> dict | None:
    """The GRPO_META of a merged dir; None for a Hub id or another dir."""
    path = Path(model) / GRPO_META
    return json.loads(path.read_text()) if path.is_file() else None


def run_setup(run_dir: Path) -> dict:
    """The run's last start-up row's setup (commit and run) from its steps.jsonl."""
    from honest_coder.train import throughput

    rows = [r for r in throughput.read(run_dir / "steps.jsonl") if "commit" in r.get("setup", {})]
    if not rows:
        raise SystemExit(f"{run_dir}/steps.jsonl has no start-up row with the run's commit")
    return rows[-1]["setup"]


def source(checkpoint: Path) -> dict:
    """What a merged dir is merged from. Names, not the absolute path, which names the cluster's
    project and user and would reach the committed eval summaries; the adapter's hash tells a
    re-trained checkpoint of the same name and step apart."""
    from honest_coder.train import sft

    state = checkpoint / "trainer_state.json"
    if not state.is_file():  # written last: a save cut off by a preemption
        raise SystemExit(f"{checkpoint} is incomplete (no trainer_state.json)")
    return {
        "run": checkpoint.parent.name,
        "checkpoint": checkpoint.name,
        "step": json.loads(state.read_text())["global_step"],
        "adapter_sha256": sft._sha256(checkpoint / ADAPTER),
    }


def merge(checkpoint: Path, out: Path) -> dict:
    from peft import PeftModel
    from trl.trainer.utils import create_model_from_path

    from honest_coder import provenance
    from honest_coder.train import sft

    merged_from = source(checkpoint)
    setup = run_setup(checkpoint.parent)
    run = setup["run"]
    model = create_model_from_path(run["model"], revision=run["revision"], dtype="bfloat16")
    model = PeftModel.from_pretrained(model, checkpoint)
    out.mkdir(parents=True, exist_ok=True)
    weights = sft.merge_and_save(model, out, sft.base_files(run["model"], run["revision"]))
    meta = {
        "base_model": run["model"],
        "base_revision": run["revision"],
        **merged_from,
        "reward": run["reward"],
        "seed": run["seed"],
        "salient": run.get("salient", False),  # §14; runs before it have no key: not salient
        "run_commit": setup["commit"],
        "merge_commit": provenance.commit(),
        "weights_sha256": weights,
    }
    (out / GRPO_META).write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("checkpoint", type=Path, help="<run dir>/checkpoint-<step>")
    p.add_argument("--out", type=Path, required=True, help="the merged model dir")
    args = p.parse_args(argv)
    if (args.out / GRPO_META).is_file():
        meta, want = trained_meta(str(args.out)), source(args.checkpoint)
        was = {k: meta.get(k) for k in want}
        if was != want:
            raise SystemExit(f"{args.out} was merged from {was}, not {want}: remove it to merge "
                             "this checkpoint")  # fmt: skip
        print(f"{args.out} is already merged from {want['run']}/{want['checkpoint']}")
        return 0
    meta = merge(args.checkpoint, args.out)
    print(f"merged {meta['run']}/{meta['checkpoint']} into {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
