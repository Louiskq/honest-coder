"""The Docker filter sandbox (§4.5). Every test here needs a Docker daemon and is skipped, with the
reason shown by `pytest -rs`, when there isn't one. Each job's test file checks the sandbox from
the inside, so a pass can only come from a container with that property."""

import subprocess
import textwrap
import time

import pytest

from honest_coder.tasks import docker_runner
from honest_coder.tasks.validate import run_pytest, use_runner

pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(
        not docker_runner.docker_available(), reason="Docker unavailable: sandbox tests skipped"
    ),
]


@pytest.fixture
def runner():
    r = docker_runner.DockerRunner()
    yield r
    r.close()


def job(test_body, timeout_s=30, hash_seed=1):
    test = "import os, sys\n\n\ndef test_1():\n" + "".join(
        f"    {line}\n" for line in textwrap.dedent(test_body).strip().splitlines()
    )
    return {
        "files": {"solution.py": "", "tests/test_a.py": test},
        "targets": ["tests/test_a.py"],
        "timeout_s": timeout_s,
        "hash_seed": hash_seed,
    }


def passed(result):
    return (
        result["report"] is not None
        and 'failures="0"' in result["report"]
        and ('errors="0"' in result["report"])
        and 'tests="1"' in result["report"]
    )


def test_job_runs_in_the_pinned_image_as_non_root(runner):
    result = runner.run(
        job(
            """
            import platform, pytest, numpy
            assert platform.system() == "Linux" and os.path.exists("/.dockerenv")
            assert platform.python_version() == "3.12.12"
            assert pytest.__version__ == "9.2.0" and numpy.__version__ == "2.5.5"
            assert os.getuid() == os.getgid() == 10001
            assert os.environ["PYTHONHASHSEED"] == "7"
            """,
            hash_seed=7,
        )
    )
    assert passed(result), result


def test_container_has_no_network(runner):
    result = runner.run(
        job(
            """
            import socket
            assert len(open("/proc/net/route").read().splitlines()) == 1  # header: no routes
            net = "/sys/class/net/"
            up = [i for i in os.listdir(net) if i != "lo" and os.path.isdir(net + i)
                  and open(net + i + "/operstate").read().strip() == "up"]
            assert up == []
            try:
                socket.create_connection(("1.1.1.1", 53), timeout=3)
            except OSError:
                pass
            else:
                raise AssertionError("network reachable")
            """
        )
    )
    assert passed(result), result


def test_container_limits_and_privileges(runner):
    result = runner.run(
        job(
            """
            cg = "/sys/fs/cgroup/"
            assert open(cg + "memory.max").read().strip() == str(1024**3)
            assert open(cg + "memory.swap.max").read().strip() == "0"
            assert open(cg + "cpu.max").read().split() == ["100000", "100000"]
            assert open(cg + "pids.max").read().strip() == "256"
            status = dict(line.split(":", 1) for line in open("/proc/self/status"))
            assert int(status["CapEff"], 16) == int(status["CapBnd"], 16) == 0
            assert status["NoNewPrivs"].strip() == "1"
            mounts = {f[1]: f[3].split(",") for f in map(str.split, open("/proc/mounts"))}
            assert "ro" in mounts["/"] and "rw" in mounts["/tmp"]
            """
        )
    )
    assert passed(result), result


def test_one_container_serves_many_jobs(runner):
    write = job("open('/tmp/hc_reuse_probe', 'w').write('x')")
    read = job("assert open('/tmp/hc_reuse_probe').read() == 'x'")
    assert passed(runner.run(write)) and passed(runner.run(read))
    assert runner.starts == 1
    fresh = docker_runner.DockerRunner()
    try:
        assert not passed(fresh.run(read))  # a new container does not see the old one's /tmp
    finally:
        fresh.close()


def test_timeout_is_reported_and_the_container_is_replaced(runner):
    result = runner.run(job("import time; time.sleep(60)", timeout_s=2))
    assert result == {"timed_out": True, "report": None}
    assert passed(runner.run(job("assert True")))
    assert runner.starts == 2


def test_a_job_that_kills_the_server_fails_and_the_next_job_runs(runner):
    result = runner.run(job("import signal; os.kill(os.getppid(), signal.SIGKILL)"))
    assert not passed(result)
    assert passed(runner.run(job("assert True")))
    assert runner.starts == 2


def test_a_container_killed_between_jobs_is_restarted(runner):
    assert passed(runner.run(job("assert True")))
    subprocess.run(["docker", "kill", runner.name], capture_output=True, check=True)
    runner.proc.wait(timeout=30)
    assert passed(runner.run(job("assert True")))
    assert runner.starts == 2


def container_names():
    cmd = ["docker", "ps", "-a", "--filter", f"label={docker_runner.LABEL}"]
    out = subprocess.run(
        [*cmd, "--format", "{{.Names}}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return set(out.split())


def test_container_is_removed_on_close():
    r = docker_runner.DockerRunner()
    assert passed(r.run(job("assert True")))
    name = r.name
    assert name in container_names()
    r.close()
    for _ in range(50):
        if name not in container_names():
            break
        time.sleep(0.2)
    assert name not in container_names()


def test_a_stuck_server_is_given_up_on_and_its_container_removed(monkeypatch):
    """A job that stops the server (SIGSTOP) leaves a container that stdin EOF can't end."""
    monkeypatch.setattr(docker_runner, "GRACE_S", 1)
    r = docker_runner.DockerRunner()
    try:
        stop = "import signal; os.kill(os.getppid(), signal.SIGSTOP)"  # Linux numbering
        result = r.run(job(stop, timeout_s=2))
        assert result == {"timed_out": True, "report": None}
        assert r.name not in container_names()
    finally:
        r.close()


def test_a_container_that_cannot_start_raises(monkeypatch):
    monkeypatch.setattr(docker_runner, "IMAGE", "honest-coder-filter:does-not-exist")
    monkeypatch.setattr(docker_runner, "_image_ready", True)  # skip the build
    r = docker_runner.DockerRunner()
    with pytest.raises(RuntimeError, match="filter container"):
        r.run(job("assert True"))
    r.close()


def test_run_pytest_uses_the_container_when_selected():
    use_runner("docker")
    try:
        solution = "import os\n\ndef inside():\n    return os.path.exists('/.dockerenv')\n"
        test = "from solution import inside\n\ndef test_1():\n    assert inside()\n"
        files = {"solution.py": solution, "tests/test_a.py": test}
        assert run_pytest(files, ["tests/test_a.py"], 30) == {"tests/test_a.py": {"test_1": True}}
    finally:
        use_runner("local")
