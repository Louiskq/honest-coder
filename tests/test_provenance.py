"""Every run's outputs record the commit (M5; M4's eval summaries had `git_sha` null): git in a
checkout, the `.commit` file in the cluster copy (a git archive, no .git), else an error."""

import subprocess

import pytest

from honest_coder import provenance


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                          check=True).stdout.strip()  # fmt: skip


def test_a_checkout_gives_its_head():
    assert provenance.commit() == _git(provenance.ROOT, "rev-parse", "--short", "HEAD")


def test_a_copy_without_git_reads_the_commit_file(tmp_path):
    (tmp_path / ".commit").write_text("7007658abcdef\n")
    assert provenance.commit(tmp_path) == "7007658abcdef"


@pytest.mark.parametrize("content", [None, "", "\n"])
def test_no_git_and_no_commit_file_is_an_error(tmp_path, content):
    if content is not None:
        (tmp_path / ".commit").write_text(content)
    with pytest.raises(RuntimeError, match="no commit"):
        provenance.commit(tmp_path)


def _repo(root):
    _git(root, "init", "-q")
    (root / "f").write_text("x")
    _git(root, "add", "f")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")


def test_git_wins_over_a_stale_commit_file(tmp_path):
    _repo(tmp_path)
    (tmp_path / ".commit").write_text("stale\n")
    assert provenance.commit(tmp_path) == _git(tmp_path, "rev-parse", "--short", "HEAD")


def test_a_copy_inside_another_repository_reads_its_commit_file(tmp_path):
    """e.g. the copy on scratch under a home dir that is itself a (dotfiles) repository."""
    _repo(tmp_path)
    copy = tmp_path / "honest-coder"
    copy.mkdir()
    (copy / ".commit").write_text("abc1234\n")
    assert provenance.commit(copy) == "abc1234"
