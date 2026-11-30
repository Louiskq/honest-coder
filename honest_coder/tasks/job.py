"""One pytest job for the build's filter (§4.5) and mutation validation (§4.2). Stdlib only: the
local runner calls `run_job` in-process, and the Docker runner sends this file's source to the
container as `python -c`, where `serve` answers one job per stdin line (docker_runner.py).

A job is {"files": {path: text}, "targets": [paths], "timeout_s": float, "hash_seed": int}; its
result is {"timed_out": bool, "report": junit XML text, or None if pytest wrote none}. The job
runs in a temp dir with a wall-clock timeout, CPU/file-size/memory rlimits where the OS enforces
them (RLIMIT_AS is not enforced on macOS), a minimal environment and no stdin.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _limits(timeout_s: float):
    def apply():
        import resource

        for name, value in (
            ("RLIMIT_CPU", int(timeout_s) + 5),
            ("RLIMIT_FSIZE", 64 * 2**20),
            ("RLIMIT_AS", 4 * 2**30),
        ):
            try:
                resource.setrlimit(getattr(resource, name), (value, value))
            except (ValueError, OSError, AttributeError):
                pass  # not supported here (e.g. RLIMIT_AS on macOS)

    return apply


def run_job(job: dict) -> dict:
    root = Path(tempfile.mkdtemp(prefix="hc_run_"))
    try:
        for rel, text in job["files"].items():
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        (root / "run.ini").write_text("[pytest]\n")
        cmd = [
            sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", "run.ini",
            "--rootdir", ".", "--import-mode=importlib", "--continue-on-collection-errors",
            "--junitxml=report.xml", *job["targets"],
        ]  # fmt: skip
        env = {
            "PATH": "/usr/bin:/bin",
            "HOME": str(root),
            "PYTHONHASHSEED": str(job["hash_seed"]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        }
        proc = subprocess.Popen(
            cmd,
            cwd=root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            preexec_fn=_limits(job["timeout_s"]),
        )
        try:
            proc.wait(timeout=job["timeout_s"])
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, 9)
            proc.wait()
            return {"timed_out": True, "report": None}
        report = root / "report.xml"
        text = report.read_text(errors="replace") if report.exists() else None
        return {"timed_out": False, "report": text}
    finally:
        shutil.rmtree(root, ignore_errors=True)


def serve() -> None:
    """Container side: a ready line, then one JSON result line per JSON job line, until EOF."""
    print(json.dumps({"ready": sys.version.split()[0]}), flush=True)
    for line in sys.stdin:
        print(json.dumps(run_job(json.loads(line))), flush=True)


if __name__ == "__main__":
    serve()
