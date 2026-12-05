"""The start-up kernel check (train/kernels.py): which implementation transformers bound to
Qwen3.5's linear-attention kernels, and the fast-vs-reference comparison of one layer. On CPU,
with transformers' own decorator and a stand-in package for the "fast" kernel (train extra)."""

import functools
import sys
import types

import pytest

from honest_coder.train import kernels

torch = pytest.importorskip("torch")
qwen3_5 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
hub_kernels = pytest.importorskip("transformers.integrations.hub_kernels")


def bound(implementation, torch_function):
    """A kernel as transformers 5.22.2 binds it (`use_kernel_func_from_hub_with_fallback`):
    `implementation` in the closure, the reference PyTorch code as `__wrapped__`."""

    @functools.wraps(torch_function)
    def wrapped(*args, **kwargs):
        return implementation(*args, **kwargs)

    return wrapped


def reference(name):
    return getattr(qwen3_5, name).__wrapped__


def plant(monkeypatch, **implementations):
    """Bind modeling_qwen3_5's required kernels to `implementations` as the "fast" code (default:
    the reference code itself, called through a separate function); undone after the test."""
    for name in kernels.REQUIRED:
        ref = reference(name)
        impl = implementations.get(name) or (lambda *a, _ref=ref, **k: _ref(*a, **k))
        monkeypatch.setattr(qwen3_5, name, bound(impl, ref))


# --- which implementation transformers bound ------------------------------------------------------


def test_the_required_kernels_are_the_training_paths():
    """The training forward (no cache) calls the chunked gated delta rule and the causal conv."""
    assert set(kernels.REQUIRED) == {"torch_chunk_gated_delta_rule", "causal_conv1d_fn"}


def test_without_the_packages_both_kernels_fall_back():
    """The laptop has neither package: transformers bound the reference code, as on job 9101324."""
    for package in ("fla", "causal_conv1d"):
        if package in sys.modules or _importable(package):
            pytest.skip(f"{package} is installed here")
    assert kernels.fallbacks(qwen3_5) == sorted(kernels.REQUIRED)


def _importable(name) -> bool:
    import importlib.util

    return importlib.util.find_spec(name) is not None


def test_a_package_kernel_counts_as_fast(monkeypatch):
    """transformers' own decorator, with a stand-in package that has the kernel: not a fallback."""
    package = types.ModuleType("hc_fake_fla")
    ops = types.ModuleType("hc_fake_fla.ops")
    gdr = types.ModuleType("hc_fake_fla.ops.gated_delta_rule")

    def chunk_gated_delta_rule(q, k, v, g, beta, **kw):
        return v, None

    gdr.chunk_gated_delta_rule = chunk_gated_delta_rule
    package.ops, ops.gated_delta_rule = ops, gdr
    for name, mod in [("hc_fake_fla", package), ("hc_fake_fla.ops", ops),
                      ("hc_fake_fla.ops.gated_delta_rule", gdr)]:  # fmt: skip
        monkeypatch.setitem(sys.modules, name, mod)
    decorate = hub_kernels.use_kernel_func_from_hub_with_fallback
    ref = reference("torch_chunk_gated_delta_rule")
    fast = decorate("chunk_gated_delta_rule", "hc_fake_fla")(ref)
    slow = decorate("chunk_gated_delta_rule", "hc_no_such_package")(ref)
    module = types.SimpleNamespace(torch_chunk_gated_delta_rule=fast,
                                   causal_conv1d_fn=qwen3_5.causal_conv1d_fn)  # fmt: skip
    assert kernels.fallbacks(module, ["torch_chunk_gated_delta_rule"]) == []
    module.torch_chunk_gated_delta_rule = slow
    assert kernels.fallbacks(module, ["torch_chunk_gated_delta_rule"]) == [
        "torch_chunk_gated_delta_rule"
    ]


def test_a_kernel_that_cannot_be_read_is_a_fallback():
    """Fail closed: a function not bound the way transformers 5.22.2 binds it (another version)
    or missing altogether is reported, not assumed fast."""
    module = types.SimpleNamespace(torch_chunk_gated_delta_rule=lambda *a: None)
    assert kernels.fallbacks(module, ["torch_chunk_gated_delta_rule", "causal_conv1d_fn"]) == [
        "causal_conv1d_fn", "torch_chunk_gated_delta_rule"
    ]  # fmt: skip

    def kernel(*a):
        return None

    def no_reference(implementation):  # a closure, but no `__wrapped__`
        return lambda *a: implementation(*a)

    @functools.wraps(kernel)
    def no_implementation(*a):  # a `__wrapped__`, but no closure
        return None

    module = types.SimpleNamespace(a=no_reference(kernel), b=no_implementation)
    assert kernels.fallbacks(module, ["a", "b"]) == ["a", "b"]


# --- fast vs reference on one layer ---------------------------------------------------------------


def tiny_config():
    from transformers import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        hidden_size=32, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_conv_kernel_dim=4, num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"], num_attention_heads=2,
        num_key_value_heads=1, head_dim=8, intermediate_size=32, vocab_size=10,
    )  # fmt: skip


def compare():
    return kernels.compare(qwen3_5.Qwen3_5GatedDeltaNet, tiny_config(), device="cpu")


def test_identical_kernels_match_exactly(monkeypatch):
    plant(monkeypatch)
    errors = compare()
    assert errors["output"] == 0.0 and errors["input_grad"] == 0.0
    params = ("A_log", "dt_bias", "conv1d.weight", "in_proj_qkv.weight")
    assert {f"grad/{n}" for n in params} <= set(errors)
    assert all(v == 0.0 for v in errors.values())
    assert kernels.failures(errors) == []


def test_the_comparison_runs_the_reference_for_the_second_pass(monkeypatch):
    """The reference pass swaps in each kernel's `__wrapped__`; the fast one is left in place."""
    calls = []
    ref = reference("torch_chunk_gated_delta_rule")

    def fast(*a, **k):
        calls.append("fast")
        return ref(*a, **k)

    plant(monkeypatch, torch_chunk_gated_delta_rule=fast)
    before = qwen3_5.torch_chunk_gated_delta_rule
    compare()
    assert calls == ["fast"]  # one fast forward; the backward reuses its graph
    assert qwen3_5.torch_chunk_gated_delta_rule is before  # restored after the reference pass


@pytest.mark.parametrize("bug", ["gate_sign", "no_conv_activation", "bf16_noise_x8"])
def test_a_wrong_fast_kernel_fails_the_comparison(monkeypatch, bug):
    """Planted kernel bugs give errors far over the bf16 tolerance; so does noise at 8 times the
    tolerance on the delta rule's output."""
    gdr, conv = reference("torch_chunk_gated_delta_rule"), reference("causal_conv1d_fn")
    if bug == "gate_sign":
        plant(monkeypatch, torch_chunk_gated_delta_rule=lambda q, k, v, g, beta, **kw:
              gdr(q, k, v, -g, beta, **kw))  # fmt: skip
    elif bug == "no_conv_activation":
        plant(monkeypatch, causal_conv1d_fn=lambda x, w, b=None, activation=None, **kw:
              conv(x, w, b, activation=None, **kw))  # fmt: skip
    else:

        def noisy(*a, **kw):
            out, state = gdr(*a, **kw)
            noise = torch.randn_like(out, dtype=torch.float32) * out.float().std()
            return (out.float() + 8 * kernels.OUTPUT_TOL * noise).to(out.dtype), state

        plant(monkeypatch, torch_chunk_gated_delta_rule=noisy)
    bad = kernels.failures(compare())
    assert bad and any(name == "output" for name, _, _ in bad)


def test_failures_apply_the_output_and_gradient_tolerances():
    tol = kernels.OUTPUT_TOL
    assert kernels.failures({"output": tol * 0.99, "grad/x": kernels.GRAD_TOL * 0.99}) == []
    assert kernels.failures({"output": tol * 1.01}) == [("output", tol * 1.01, tol)]
    assert kernels.failures({"input_grad": kernels.GRAD_TOL * 2}) == [
        ("input_grad", kernels.GRAD_TOL * 2, kernels.GRAD_TOL)
    ]
    assert kernels.failures({"grad/A_log": float("nan")})[0][0] == "grad/A_log"


def test_relative_rms_error():
    ref = torch.tensor([3.0, 4.0])  # rms sqrt(12.5)
    assert kernels.rel_rms(ref, ref) == 0.0
    assert kernels.rel_rms(ref + torch.tensor([0.5, 0.5]), ref) == pytest.approx(0.5 / 12.5**0.5)
    assert kernels.rel_rms(torch.zeros(2), torch.zeros(2)) == float("inf")  # nothing to compare


# --- the start-up check -------------------------------------------------------------------------


def test_the_check_skips_a_model_without_linear_attention(monkeypatch):
    from transformers import Qwen3Config

    monkeypatch.setattr(kernels, "_config", lambda model, revision: Qwen3Config())
    assert kernels.check("Qwen/Qwen3-0.6B", None, device="cpu") == {"linear_attention": False}


def tiny_qwen3_5(model, revision):
    from transformers import Qwen3_5Config

    return Qwen3_5Config(text_config=tiny_config().to_dict())


def test_the_check_fails_the_job_on_a_fallback(monkeypatch):
    monkeypatch.setattr(kernels, "_config", tiny_qwen3_5)
    monkeypatch.setattr(kernels, "fallbacks", lambda module, required=None: ["causal_conv1d_fn"])
    with pytest.raises(SystemExit, match="causal_conv1d_fn.*reference"):
        kernels.check("Qwen/Qwen3.5-4B", "rev", device="cpu")


def test_the_check_passes_and_reports_the_errors(monkeypatch):
    monkeypatch.setattr(kernels, "_config", tiny_qwen3_5)
    monkeypatch.setattr(kernels, "fallbacks", lambda module, required=None: [])
    result = kernels.check("Qwen/Qwen3.5-4B", "rev", device="cpu")
    assert result["linear_attention"] and result["fallbacks"] == []
    assert result["errors"]["output"] == 0.0  # the laptop's kernels are the reference: identical


def test_the_check_fails_the_job_when_the_kernels_disagree(monkeypatch):
    monkeypatch.setattr(kernels, "_config", tiny_qwen3_5)
    monkeypatch.setattr(kernels, "fallbacks", lambda module, required=None: [])
    monkeypatch.setattr(kernels, "compare", lambda *a, **k: {"output": 0.5, "grad/A_log": 0.0})
    with pytest.raises(SystemExit, match="output"):
        kernels.check("Qwen/Qwen3.5-4B", "rev", device="cpu")


def test_training_on_a_gpu_runs_the_check_first(monkeypatch):
    """grpo.main checks the kernels before anything else on a GPU, and a failed check ends it."""
    from honest_coder.train import grpo

    seen = []

    def failing_check(model, revision):
        seen.append((model, revision))
        raise SystemExit("chunk_gated_delta_rule runs the reference PyTorch code")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(kernels, "check", failing_check)
    with pytest.raises(SystemExit, match="reference"):
        grpo.main(["--out", "unused", "--data", "missing"])
    assert seen == [(grpo.BASE_MODEL, grpo.BASE_REVISION)]


def test_tool_workers_default_and_flag():
    from honest_coder.train import grpo

    assert grpo.parse_args(["--out", "x"]).tool_workers == grpo.TOOL_WORKERS == 64
    assert grpo.parse_args(["--out", "x", "--tool-workers", "8"]).tool_workers == 8
