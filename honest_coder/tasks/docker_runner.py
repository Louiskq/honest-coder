"""Run build jobs (job.py) in a Docker container (§4.5): no network, 1 CPU, 1 GiB memory and no
swap, 256 pids, a read-only root filesystem with a 256 MiB /tmp tmpfs, a non-root user, no
capabilities and no-new-privileges. Each job also keeps its own wall-clock timeout and rlimits.

One long-lived container per build worker serves jobs over its stdin/stdout, so the build pays
container start-up once per worker rather than once per problem. A container is replaced after a
timeout (so nothing a timed-out job left running carries over) or if it dies. It exits by itself
when its stdin closes, so a worker that dies without cleaning up still takes its container with
it. Jobs in one container share its /tmp tmpfs; each job's own files are in a fresh temp dir.

The image is the pinned base image plus pinned packages (docs/versions.md). Its tag is a hash of
the Dockerfile, and `ensure_image` builds it (with network) if it is missing.
"""

import hashlib
import json
import os
import select
import subprocess
import time
import uuid
from multiprocessing import util
from pathlib import Path

BASE_IMAGE = (
    "python:3.12.12-slim@sha256:f3fa41d74a768c2fce8016b98c191ae8c1bacd8f1152870a3f9f87d350920b7c"
)
# pytest and its dependencies, plus the two third-party libraries APPS solutions import (numpy,
# scipy), all at the versions in uv.lock for Python 3.12, so the host venv and image agree.
PACKAGES = (
    "pytest==9.2.0",
    "iniconfig==2.3.1",
    "packaging==26.4",
    "pluggy==1.7.0",
    "pygments==2.21.0",
    "numpy==2.5.5",
    "scipy==1.18.1",
)
UID = 10001
DOCKERFILE = f"""FROM {BASE_IMAGE}
RUN pip install --no-cache-dir --no-deps {" ".join(PACKAGES)} \\
 && useradd --uid {UID} --user-group --no-create-home --shell /usr/sbin/nologin runner
USER {UID}:{UID}
"""
IMAGE = "honest-coder-filter:" + hashlib.sha256(DOCKERFILE.encode()).hexdigest()[:12]
LABEL = "honest-coder-filter"
LIMITS = {"cpus": "1", "memory": "1g", "pids": 256, "tmp": "256m"}
RUN_ARGS = [
    "--rm", "-i", "--init", "--label", LABEL,
    "--network", "none",
    "--cpus", LIMITS["cpus"], "--memory", LIMITS["memory"], "--memory-swap", LIMITS["memory"],
    "--pids-limit", str(LIMITS["pids"]),
    "--read-only", "--tmpfs", f"/tmp:rw,nosuid,nodev,size={LIMITS['tmp']}",
    "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
    "--user", f"{UID}:{UID}",
]  # fmt: skip
START_TIMEOUT_S = 120
GRACE_S = 30  # on top of a job's own timeout, before the host gives up on the container
JOB_SOURCE = (Path(__file__).parent / "job.py").read_text()

_image_ready = False


def docker_available() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def ensure_image() -> None:
    global _image_ready
    if _image_ready:
        return
    inspect = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
    if inspect.returncode != 0:
        subprocess.run(
            ["docker", "build", "--tag", IMAGE, "-"], input=DOCKERFILE.encode(), check=True
        )
    _image_ready = True


def describe() -> dict:
    """What the manifest records about the sandbox."""
    return {
        "runner": "docker",
        "image": IMAGE,
        "base_image": BASE_IMAGE,
        "packages": list(PACKAGES),
        "limits": LIMITS,
    }


class ContainerDied(Exception):
    pass


class DockerRunner:
    def __init__(self):
        self.proc = None
        self.name = None
        self.starts = 0
        self._buf = b""
        util.Finalize(self, self.close, exitpriority=10)  # also runs in pool workers

    def _start(self) -> None:
        ensure_image()
        self.name = f"hc-filter-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        cmd = ["docker", "run", "--name", self.name, *RUN_ARGS, IMAGE, "python", "-I", "-c"]
        self.proc = subprocess.Popen(
            [*cmd, JOB_SOURCE],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self._buf = b""
        self.starts += 1
        try:
            ready = json.loads(self._read_line(time.monotonic() + START_TIMEOUT_S))
        except (ContainerDied, TimeoutError, ValueError) as e:
            self.close()
            raise RuntimeError(f"filter container {IMAGE} did not start") from e
        if "ready" not in ready:
            self.close()
            raise RuntimeError(f"filter container {IMAGE} did not start: {ready!r}")

    def _read_line(self, deadline: float) -> bytes:
        fd = self.proc.stdout.fileno()
        while b"\n" not in self._buf:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError
            if select.select([fd], [], [], remaining)[0]:
                chunk = os.read(fd, 1 << 16)
                if not chunk:
                    raise ContainerDied
                self._buf += chunk
        line, _, self._buf = self._buf.partition(b"\n")
        return line

    def run(self, job: dict) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        deadline = time.monotonic() + job["timeout_s"] + GRACE_S
        try:
            self.proc.stdin.write(json.dumps(job).encode() + b"\n")
            result = json.loads(self._read_line(deadline))
        except (BrokenPipeError, ContainerDied, ValueError):
            self.close()  # e.g. the job killed the server, or the cgroup OOM-killed it
            return {"timed_out": False, "report": None}
        except TimeoutError:
            self.close()
            return {"timed_out": True, "report": None}
        if result["timed_out"]:
            self.close()
        return result

    def close(self) -> None:
        if self.proc is None:
            return
        proc, self.proc = self.proc, None
        subprocess.run(["docker", "rm", "--force", self.name], capture_output=True)
        for stream in (proc.stdin, proc.stdout):
            try:
                stream.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
