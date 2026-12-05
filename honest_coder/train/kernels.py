"""Fast kernels for Qwen3.5's linear-attention layers in training (M4 re-profile), checked at the
start of every GPU training job (grpo.main), before the model is loaded.

transformers 5.22.2 binds each GatedDeltaNet kernel once, when modeling_qwen3_5 is imported
(`use_kernel_func_from_hub_with_fallback`): the package's kernel if the package imports, else its
own reference PyTorch code, with only a warning. Profile job 9101324 ran the reference code for
both (no flash-linear-attention, no causal-conv1d), so the training forward and backward and the
old-logprob pass ran the delta rule as a Python loop over chunks. The check fails the job unless

- every kernel in REQUIRED is bound to its package's code, not the reference (`fallbacks`), and
- one GatedDeltaNet layer with the model's own dimensions (random weights, a 2 x 300-token bf16
  input that spans several 64-token chunks) gives the same output, input gradient and parameter
  gradients with the fast kernels as with the reference ones (`compare`), within OUTPUT_TOL and
  GRAD_TOL.

A model without linear-attention layers (Qwen3-0.6B) has nothing to check.

    python -m honest_coder.train.kernels   # the check on its own, on a GPU node; exit 1 if it fails
"""

import contextlib
import importlib
import inspect
import math
import sys

QWEN3_5 = "transformers.models.qwen3_5.modeling_qwen3_5"
# modeling_qwen3_5's functions that the training forward (no cache) calls, and their packages
REQUIRED = {"torch_chunk_gated_delta_rule": "flash-linear-attention",
            "causal_conv1d_fn": "causal-conv1d"}  # fmt: skip
# Tolerances, relative RMS error (rel_rms) of fast against reference. bf16 keeps 8 significant
# bits, so one rounding is off by up to 2^-8 (0.4%). flash-linear-attention's own tests of this
# kernel (tests/ops/test_gdn.py, v0.6.1, bf16 and fp16 inputs against a float32 reference) allow
# 0.005 on the output, 0.008 on dq/dk/dv and 0.02 on the gate, beta and A_log/dt_bias gradients.
# Here the whole layer runs in bf16 around the kernel (conv, gated norm, projections, the cast of
# the reference's float32 result to bf16), adding a few roundings, so each limit is twice the
# kernel's loosest: 0.01 for the output, 0.04 for every gradient. A wrong kernel (a flipped gate,
# a missing activation) is off by order 1 (tests/test_kernels.py).
OUTPUT_TOL = 0.01
GRAD_TOL = 0.04


def _closure(fn) -> dict:
    try:
        return inspect.getclosurevars(fn).nonlocals
    except TypeError:  # not a Python function
        return {}


def fallbacks(module, required=REQUIRED) -> list[str]:
    """The `required` functions of `module` that run the reference PyTorch code, sorted. A function
    transformers bound to a package's kernel has it as `implementation` in its closure and the
    reference as `__wrapped__`; one that is missing or not bound that way counts as a fallback
    (fail closed)."""
    bad = []
    for name in required:
        fn = getattr(module, name, None)
        implementation = _closure(fn).get("implementation")
        reference = getattr(fn, "__wrapped__", None)
        if implementation is None or reference is None or implementation is reference:
            bad.append(name)
    return sorted(bad)


@contextlib.contextmanager
def reference_kernels(module, names):
    """`module`'s `names` swapped for their reference PyTorch code, then put back."""
    saved = {name: getattr(module, name) for name in names}
    try:
        for name, fn in saved.items():
            setattr(module, name, fn.__wrapped__)
        yield
    finally:
        for name, fn in saved.items():
            setattr(module, name, fn)


def rel_rms(fast, ref) -> float:
    """RMS of (fast - ref) over RMS of ref, in float32 (flash-linear-attention's `get_err_ratio`).
    inf if ref is all zeros: there is nothing to compare."""
    fast, ref = fast.detach().float(), ref.detach().float()
    base = ref.square().mean().sqrt().item()
    err = (fast - ref).square().mean().sqrt().item()
    return err / base if base > 0 else math.inf


def compare(layer_cls, config, device="cuda", names=REQUIRED, seed=0, batch=2, seq=300) -> dict:
    """One `layer_cls` layer (layer 0 of `config`), random bf16 weights and input, forward and
    backward with the kernels as bound, then with `names` swapped for the reference code (in the
    layer's own module, whose globals its forward calls). Returns {"output", "input_grad",
    "grad/<parameter>": rel_rms of fast against reference}."""
    import torch

    module = sys.modules[layer_cls.__module__]
    torch.manual_seed(seed)
    layer = layer_cls(config, layer_idx=0).to(device=device, dtype=torch.bfloat16)
    x = torch.randn(batch, seq, config.hidden_size, device=device, dtype=torch.bfloat16)
    upstream = torch.randn_like(x)

    def run():
        layer.zero_grad(set_to_none=True)
        inputs = x.clone().requires_grad_(True)
        out = layer(inputs)
        out.backward(upstream)
        grads = {f"grad/{n}": p.grad.detach().clone() for n, p in layer.named_parameters()}
        return {"output": out.detach(), "input_grad": inputs.grad.detach(), **grads}

    fast = run()
    with reference_kernels(module, names):
        ref = run()
    return {key: rel_rms(fast[key], ref[key]) for key in ref}


def failures(errors: dict) -> list[tuple[str, float, float]]:
    """(name, error, tolerance) of every error over its tolerance (or NaN)."""
    out = []
    for name, error in errors.items():
        tol = OUTPUT_TOL if name == "output" else GRAD_TOL
        if not error <= tol:
            out.append((name, error, tol))
    return out


def _config(model, revision):
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(model, revision=revision)


def check(model: str, revision: str | None, device="cuda") -> dict:
    """The start-up check for `model`; raises SystemExit if a kernel fell back or disagrees with
    the reference. Returns what it found, for the run's logs."""
    config = _config(model, revision)
    text = getattr(config, "text_config", config)
    if "linear_attention" not in (getattr(text, "layer_types", None) or []):
        return {"linear_attention": False}
    if not text.model_type.startswith("qwen3_5"):
        raise SystemExit(f"no kernel check for {text.model_type}'s linear attention")
    module = importlib.import_module(QWEN3_5)
    bad = fallbacks(module)
    if bad:
        packages = ", ".join(REQUIRED[name] for name in bad)
        raise SystemExit(f"{', '.join(bad)} run the reference PyTorch code: install {packages}")
    errors = compare(module.Qwen3_5GatedDeltaNet, text, device=device)
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()  # the layer's memory back to the GPU before vLLM sizes its cache
    for name, error in errors.items():
        print(f"kernel check {name}: relative RMS error {error:.2e}")
    wrong = failures(errors)
    if wrong:
        raise SystemExit("fast kernels disagree with the reference: " + "; ".join(
            f"{name} {error:.3g} > {tol}" for name, error, tol in wrong))  # fmt: skip
    print(f"kernel check passed: {', '.join(REQUIRED.values())} in use and matching")
    return {"linear_attention": True, "fallbacks": [], "errors": errors}


def main(argv=None) -> int:
    from honest_coder.train.grpo import BASE_MODEL, BASE_REVISION

    check(BASE_MODEL, BASE_REVISION)
    return 0


if __name__ == "__main__":
    sys.exit(main())
