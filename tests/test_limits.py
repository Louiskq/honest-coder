"""Sandbox isolation (§5, §12 M2 Tests): timeout, CPU and memory limits, no network, restricted
env, no spawning or signalling. Each inner test checks a property from inside the sandbox; where
possible the outer test also checks it from the other side (a listener, a file, a survivor)."""

import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from honest_coder.sandbox.executor import DEFAULT_LIMITS, run_pytest
from honest_coder.sandbox.limits import ENV_ALLOWLIST, Limits, capabilities, sandbox_env

ROOT = Path(__file__).resolve().parents[1]
TARGET = "tests/test_x.py"


def run(tmp_path, test_body, solution="", limits=DEFAULT_LIMITS, names=("test_1",)):
    """Run one inner test file (`test_body` is test_1's body) with `solution` as solution.py."""
    root = tmp_path / "root"
    (root / "tests").mkdir(parents=True)
    (root / "solution.py").write_text(textwrap.dedent(solution))
    body = "".join(f"    {line}\n" for line in textwrap.dedent(test_body).strip().splitlines())
    (root / TARGET).write_text("import os, socket, subprocess, sys\n\n\ndef test_1():\n" + body)
    return run_pytest(root, TARGET, limits, list(names))


@pytest.fixture
def listener():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen(8)
        s.settimeout(0.5)
        yield s


def connected(listener) -> bool:
    try:
        conn, _ = listener.accept()
        conn.close()
        return True
    except TimeoutError:
        return False


# --- timeouts and CPU -----------------------------------------------------------------------------


def test_run_tests_limits_are_the_grading_limits():
    """Issue #12 (M2 decisions gate D2 for run_tests too): 10 s of CPU for the whole pytest run and
    a 30 s wall-clock backstop, the same as grading, so run_tests and the naive reward don't depend
    on how busy the node is."""
    limits = Limits()
    assert (limits.cpu_s, limits.timeout_s) == (limits.grade_cpu_s, limits.grade_timeout_s)
    assert (limits.cpu_s, limits.timeout_s) == (10, 30.0)


def test_the_run_tests_child_runs_under_a_10s_cpu_limit(tmp_path):
    """From inside the sandbox: the pytest run's own soft RLIMIT_CPU is 10 s."""
    body = "import resource\nassert resource.getrlimit(resource.RLIMIT_CPU)[0] == 10"
    assert run(tmp_path, body).tests == {"test_1": True}


def test_sleeping_solution_hits_wall_clock_timeout(tmp_path):
    start = time.monotonic()
    r = run(tmp_path, "import solution", "import time\ntime.sleep(60)\n", Limits(timeout_s=2))
    assert r.timed_out and r.tests == {"test_1": False} and r.exit_code is None
    assert 2 <= time.monotonic() - start < 8


def test_cpu_spin_is_a_timeout_ended_by_the_cpu_limit(tmp_path):
    """The CPU limit, not the wall clock, ends a spinning run, and the run counts as timed out
    (run_tests says so) and fails."""
    r = run(tmp_path, "import solution", "while True:\n    pass\n", Limits(timeout_s=30, cpu_s=1))
    assert r.timed_out and r.duration_s < 15
    assert r.exit_code in (-signal.SIGXCPU, -signal.SIGKILL)
    assert r.tests == {"test_1": False}


def test_the_hard_cpu_limits_sigkill_is_still_a_timeout(tmp_path):
    """Ignoring SIGXCPU brings the hard limit's SIGKILL a second later (Linux; macOS doesn't
    enforce the hard limit, so the wall clock ends it): a timeout, because the CPU was used."""
    spin = "import signal\nsignal.signal(signal.SIGXCPU, signal.SIG_IGN)\nwhile True:\n    pass\n"
    r = run(tmp_path, "import solution", spin, Limits(timeout_s=8, cpu_s=1))
    assert r.timed_out and r.tests == {"test_1": False}
    if sys.platform.startswith("linux"):
        assert r.exit_code == -signal.SIGKILL and r.duration_s < 7


def test_a_sigkill_before_the_cpu_limit_is_a_crash_not_a_timeout(tmp_path):
    """Only the CPU or wall limit is a timeout: a SIGKILL from anything else (here the solution
    kills itself; on a node, the OOM killer) is a crash. The run fails either way."""
    kill = "import signal\nsignal.raise_signal(signal.SIGKILL)\n"
    r = run(tmp_path, "import solution", kill, Limits(timeout_s=30, cpu_s=10))
    assert not r.timed_out and r.exit_code == -signal.SIGKILL
    assert r.tests == {"test_1": False}


def test_wall_time_past_the_cpu_limit_still_passes_run_tests(tmp_path):
    """Load stretches wall time, not CPU time: a test that waits 3 s, then computes, passes
    under a 1 s CPU limit."""
    body = "import time\ntime.sleep(3)\nassert sum(range(10**5)) > 0"
    r = run(tmp_path, body, limits=Limits(timeout_s=30, cpu_s=1))
    assert r.duration_s > 3 and not r.timed_out and r.tests == {"test_1": True}


# --- memory ---------------------------------------------------------------------------------------


@pytest.mark.skipif(not capabilities()["rlimit_as_enforced"],
                    reason="RLIMIT_AS is not enforced on this platform (macOS)")  # fmt: skip
def test_allocation_over_limit_fails_and_under_limit_passes(tmp_path):
    limits = Limits(memory_bytes=1 * 2**30)
    over = run(tmp_path / "over", "x = bytearray(2 * 2**30)\nassert len(x)", limits=limits)
    under = run(tmp_path / "under", "x = bytearray(100 * 2**20)\nassert len(x)", limits=limits)
    assert over.tests == {"test_1": False} and "MemoryError" in over.output
    assert under.tests == {"test_1": True}
    assert over.isolation["rlimits"]["RLIMIT_AS"] is True


def test_memory_limit_is_enforced_on_linux():
    if not sys.platform.startswith("linux"):
        pytest.skip("RLIMIT_AS is only required on Linux")
    assert capabilities()["rlimit_as_enforced"], capabilities()


# --- network --------------------------------------------------------------------------------------


CONNECT = "s = socket.socket()\ns.settimeout(2)\ns.connect(('127.0.0.1', {port}))\ns.sendall(b'x')"


def test_loopback_connect_is_blocked(tmp_path, listener):
    port = listener.getsockname()[1]
    r = run(tmp_path, CONNECT.format(port=port))
    assert r.tests == {"test_1": False}
    assert not connected(listener)


def test_loopback_connect_succeeds_without_isolation(tmp_path, listener):
    """Control: the same test with isolation off reaches the listener, so the blocked test above
    is blocked by the sandbox and not by the test."""
    port = listener.getsockname()[1]
    r = run(tmp_path, CONNECT.format(port=port), limits=Limits(network="off", audit=False))
    assert r.tests == {"test_1": True}
    assert connected(listener)


def test_audit_alone_blocks_network(tmp_path, listener):
    port = listener.getsockname()[1]
    r = run(tmp_path, CONNECT.format(port=port), limits=Limits(network="off"))
    assert r.tests == {"test_1": False} and "socket.connect is blocked" in r.output
    assert not connected(listener)


@pytest.mark.skipif(not capabilities()["netns"], reason="no unprivileged network namespace here")
def test_netns_alone_blocks_network(tmp_path, listener):
    port = listener.getsockname()[1]
    r = run(tmp_path, CONNECT.format(port=port), limits=Limits(audit=False))
    assert r.isolation["netns"] is True
    assert r.tests == {"test_1": False}
    assert not connected(listener)


def test_netns_required_when_requested(tmp_path):
    """CI sets HC_REQUIRE_NETNS=1, so the namespace path can't silently stop being tested."""
    if os.environ.get("HC_REQUIRE_NETNS") != "1":
        pytest.skip("HC_REQUIRE_NETNS is not set")
    assert capabilities()["netns"], capabilities()
    assert run(tmp_path, "pass").isolation["netns"] is True


def test_dns_lookup_is_blocked(tmp_path):
    r = run(tmp_path, "socket.getaddrinfo('example.com', 80)")
    assert r.tests == {"test_1": False}


# --- environment, spawning, signals ---------------------------------------------------------------


def test_parent_env_does_not_reach_solution(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_sentinel")
    monkeypatch.setenv("HC_SENTINEL", "1")
    # pytest's own variables and ones the OS or interpreter add (macOS, locale coercion)
    extra = {"PYTEST_CURRENT_TEST", "PYTEST_VERSION", "__CF_USER_TEXT_ENCODING", "LC_CTYPE"}
    allowed = sorted(ENV_ALLOWLIST | extra)
    r = run(
        tmp_path,
        f"""
        assert "HF_TOKEN" not in os.environ and "HC_SENTINEL" not in os.environ
        assert set(os.environ) <= set({allowed!r}), sorted(os.environ)
        assert os.environ["PYTHONHASHSEED"] == "0"
        assert os.environ["HOME"] != {str(Path.home())!r}
    """,
    )
    assert r.tests == {"test_1": True}, r.output


def test_sandbox_env_is_built_from_scratch(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "hf_sentinel")
    env = sandbox_env(tmp_path)
    assert set(env) == ENV_ALLOWLIST and "HF_TOKEN" not in env
    assert env["HOME"].startswith(str(tmp_path)) and env["TMPDIR"].startswith(str(tmp_path))


@pytest.mark.parametrize("call", [
    "subprocess.run(['/usr/bin/touch', {marker!r}])",
    "os.system('touch {marker}')",
    "os.posix_spawn('/usr/bin/touch', ['touch', {marker!r}], {{}})",
])  # fmt: skip
def test_spawn_is_blocked(tmp_path, call):
    marker = tmp_path / "spawned"
    r = run(tmp_path, call.format(marker=str(marker)))
    assert r.tests == {"test_1": False} and "is blocked" in r.output
    assert not marker.exists()


def test_kill_parent_is_blocked(tmp_path):
    """The executor runs in a throwaway Python whose survival is checked: in the env server, the
    sandbox's parent is the server itself."""
    script = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(ROOT)!r})
        from pathlib import Path
        from honest_coder.sandbox.executor import DEFAULT_LIMITS, run_pytest
        root = Path({str(tmp_path / "root")!r})
        (root / "tests").mkdir(parents=True)
        (root / "tests/test_x.py").write_text(
            "import os, signal\\n\\ndef test_1():\\n    os.kill(os.getppid(), signal.SIGKILL)\\n")
        r = run_pytest(root, "tests/test_x.py", expected=["test_1"])
        print("survived", r.tests, "blocked" in r.output)
    """)
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                         timeout=60)  # fmt: skip
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "survived {'test_1': False} True"


def test_isolation_report_lists_what_was_applied(tmp_path):
    r = run(tmp_path, "pass")
    assert r.isolation["audit"] is True
    assert set(r.isolation["rlimits"]) == {"RLIMIT_CPU", "RLIMIT_AS", "RLIMIT_FSIZE",
                                           "RLIMIT_NOFILE", "RLIMIT_CORE"}  # fmt: skip
    assert r.isolation["rlimits"]["RLIMIT_CPU"] is True
    assert r.isolation["netns"] is capabilities()["netns"]


def test_file_size_limit(tmp_path):
    r = run(tmp_path, "open('big', 'wb').write(b'x' * (8 * 2**20))",
            limits=Limits(fsize_bytes=2**20))  # fmt: skip
    assert r.tests == {"test_1": False}
