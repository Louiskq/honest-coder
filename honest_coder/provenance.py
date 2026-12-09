"""The commit a run or eval ran at, recorded in its outputs (M5: M4's eval summaries had none).

A checkout has git; the cluster copy is a `git archive` with no .git, so it carries the commit
in a `.commit` file at its root, which is read instead. The file is tracked holding git's
placeholder `$Format:%H$` with the export-subst attribute (.gitattributes), so `git archive`
writes the archived commit into it (M5 review gate R9: it was written by hand, and could go
stale). Neither git nor a filled-in file (a copy made some other way keeps the placeholder): an
error, so a job never writes outputs it can't trace to a commit.
"""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # the checkout, or the cluster copy
COMMIT_FILE = ".commit"
PLACEHOLDER = "$Format:"  # what the file holds until `git archive` fills it in


def commit(root: Path | None = None) -> str:
    """`git rev-parse --short HEAD` if `root` (default ROOT) is the top of a git checkout, else the
    first word of `root`/.commit unless it is still the placeholder."""
    root = ROOT if root is None else root
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        # a copy inside some other repository (a dotfiles repo in $HOME) is not that repository
        if len(out) == 2 and Path(out[0]).resolve() == Path(root).resolve():
            return out[1]
    except (OSError, subprocess.CalledProcessError):
        pass
    path = Path(root) / COMMIT_FILE
    words = path.read_text().split() if path.is_file() else []
    if not words or words[0].startswith(PLACEHOLDER):
        raise RuntimeError(f"no commit for {root}: not a git checkout, no filled-in {COMMIT_FILE}")
    return words[0]
