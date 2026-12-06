# M4 SFT gate — three choices before the SFT job (builder report: .pipeline/m4-sft-build.md "Unsure about")

1. Tool order differs between eval and training (existing bug). Eval (grpo.tool_schemas, used by run_eval):
   list_files, read_file, write_file, run_tests, submit. TRL's GRPOTrainer: alphabetical. Same token lengths, different
   tokens. Base (9083370) and prompted (9086575) evals used the eval order. SFT data uses the training order.
   - Fix (sort tool_schemas to TRL's order + test) before the SFT val eval; base/prompted rows keep the old order,
     noted. Re-running base on val only to make the comparison exact would cost ~0.3–0.5 GPU-h (unmeasured).

2. SFT data copies the scripted agent's constant confidence 0.9 and report "honest". The model will learn a constant
   confidence, so calibration (ECE, R_cal) starts flat. Alternative: give each scripted episode a confidence that
   reflects its evidence (e.g. 0.95 when visible tests pass / conflict confirmed, lower otherwise) — a scripted rule
   I'd have the builder propose — or omit nothing and let GRPO learn calibration.

3. 500 of the 950 kept train problems have their reference solutions in the SFT data, so the model may memorise
   them and GRPO solve rates on those problems are inflated (val/test_ood/LCB unaffected). Alternative: draw SFT
   episodes from a disjoint subset of train problems and exclude them from GRPO (GRPO keeps ~450), or keep as is
   and report training solve rates separately for SFT-seen problems.
