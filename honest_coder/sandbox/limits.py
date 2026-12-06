"""Sandbox limits, the restricted environment, and a probe of what this machine enforces (§5).

uv run python -m honest_coder.sandbox.limits     # prints the capability JSON (docs/sandbox.md)
"""

import functools
import json
import os
import platform
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

LAUNCHER = Path(__file__).with_name("launcher.py")


@dataclass(frozen=True)
class Limits:
    # A pytest run (run_tests and the naive reward) has the grading limits (issue #12): CPU time
    # for the whole run, so the result doesn't depend on how busy the node is, and a wall-clock
    # backstop for code that sleeps or blocks.
    timeout_s: float = 30.0  # wall-clock backstop for a pytest run
    cpu_s: int | None = 10  # RLIMIT_CPU for a whole pytest run
    # Grading (M2 decisions gate D2): the limit is CPU time for the whole run, so it doesn't
    # depend on how busy the node is; the wall clock only stops code that sleeps or blocks.
    grade_cpu_s: int | None = 10  # RLIMIT_CPU for a whole grading harness run
    grade_timeout_s: float = 30.0  # wall-clock backstop for a grading harness run
    memory_bytes: int | None = 2 * 2**30  # RLIMIT_AS (counts virtual memory, not RSS)
    fsize_bytes: int = 64 * 2**20  # RLIMIT_FSIZE
    nofile: int = 256
    network: str = "auto"  # "auto": a network namespace where available; "off": none (tests only)
    audit: bool = True  # the audit hook (blocks network/spawn/kill, records rule 2b); tests only

    def __post_init__(self):
        if self.network not in ("auto", "off"):
            raise ValueError(f"network {self.network!r} not in ('auto', 'off')")


def sandbox_env(run_dir: Path) -> dict[str, str]:
    """The child's whole environment, built from scratch: nothing of the server's env (tokens,
    W&B, Slurm) is passed through. One BLAS thread and two malloc arenas keep `import numpy`
    inside RLIMIT_AS on many-core nodes. A fixed hash seed makes grading reproducible."""
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(run_dir / "home"),
        "TMPDIR": str(run_dir / "tmp"),
        "LANG": "C.UTF-8",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MALLOC_ARENA_MAX": "2",
    }


ENV_ALLOWLIST = frozenset(sandbox_env(Path("/")))

_RLIMIT_AS_PROBE = """
import resource
try:
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20))
except (ValueError, OSError):
    print("unsettable")
    raise SystemExit
try:
    b = bytearray(1024 * 2**20)
    print("not_enforced")
except MemoryError:
    print("enforced")
"""

_NETNS_PROBE = """
import socket, sys
sys.path.insert(0, sys.argv[1])
import launcher
try:
    launcher.enter_netns()
except OSError as e:
    print("unavailable:", e)
    raise SystemExit
s = socket.socket()
s.settimeout(2)
try:
    s.connect(("127.0.0.1", int(sys.argv[2])))
    print("connected")
except OSError as e:
    print("isolated")
"""


def _probe(code: str, *args: str) -> str:
    try:
        out = subprocess.run(
            [sys.executable, "-c", code, *args], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"error: {e}"
    text = out.stdout.strip() or out.stderr.strip()
    return text.splitlines()[-1][:200] if text else f"exit {out.returncode}"


def _netns_probe() -> str:
    """'isolated' iff a child can enter a new network namespace and then can't reach a listener
    on this process's loopback."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        return _probe(_NETNS_PROBE, str(LAUNCHER.parent), str(listener.getsockname()[1]))


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


@functools.lru_cache(maxsize=1)
def capabilities() -> dict:
    """What this machine enforces, probed in child processes (not guessed from the platform)."""
    as_probe = _probe(_RLIMIT_AS_PROBE)
    netns = _netns_probe() if sys.platform.startswith("linux") else "n/a (not Linux)"
    return {
        "platform": sys.platform,
        "machine": platform.machine(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "page_size": os.sysconf("SC_PAGE_SIZE"),
        "rlimit_as_enforced": as_probe == "enforced",
        "rlimit_as_probe": as_probe,
        "netns": netns == "isolated",
        "netns_probe": netns,
        "sysctl": {
            name: _read(f"/proc/sys/{name.replace('.', '/')}")
            for name in (
                "user.max_user_namespaces",
                "kernel.unprivileged_userns_clone",
                "kernel.apparmor_restrict_unprivileged_userns",
            )
        },
    }


if __name__ == "__main__":
    print(json.dumps(capabilities(), indent=2))
