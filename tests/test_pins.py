"""The root lock must keep every version the M0 spike ran with (DECISIONS.md D3)."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def lock_versions(path):
    data = tomllib.loads(path.read_text())
    versions = {}
    for pkg in data["package"]:
        if pkg.get("source", {}).get("registry"):
            versions.setdefault(pkg["name"], set()).add(pkg["version"])
    return versions


def test_shared_packages_have_spike_versions():
    spike = lock_versions(ROOT / "spikes/m0_trl_openenv/uv.lock")
    root = lock_versions(ROOT / "uv.lock")
    shared = spike.keys() & root.keys()
    assert {"torch", "trl", "transformers", "openenv", "numpy", "pytest"} <= shared
    drift = {name: (spike[name], root[name]) for name in shared if spike[name] != root[name]}
    assert drift == {}


def test_spike_packages_are_all_in_root_lock():
    spike = lock_versions(ROOT / "spikes/m0_trl_openenv/uv.lock")
    root = lock_versions(ROOT / "uv.lock")
    assert sorted(spike.keys() - root.keys()) == []
