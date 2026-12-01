"""Check a data/tasks tree against the frozen dataset manifest, task by task.

The Calibrate workflow downloads the frozen dataset (release data-<hash>) instead of rebuilding it
(a rebuild on a slower runner can drop a listed problem: issue #10). This recomputes every task's
content hash and requires the exact set and hashes of docs/dataset_manifest.json, so a trusted
hash field in the download proves nothing on its own.

    python -m honest_coder.tasks.frozen_check data [docs/dataset_manifest.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from honest_coder.tasks.build_dataset import task_hash


def differences(data: Path, manifest: Path) -> list[str]:
    """Every way `data/tasks` differs from the manifest's task hashes; empty if identical."""
    want: dict[str, str] = json.loads(manifest.read_text())["build"]["task_hashes"]
    root = data / "tasks"
    got: dict[str, str] = {}
    out: list[str] = []
    for split in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        for task in sorted(p for p in split.iterdir() if p.is_dir()):
            if task.name in got:
                out.append(f"duplicate task id {task.name}")
            got[task.name] = task_hash(task)
    out += [f"missing {t}" for t in sorted(want.keys() - got.keys())]
    out += [f"unexpected {t}" for t in sorted(got.keys() - want.keys())]
    out += [f"changed {t}" for t in sorted(want.keys() & got.keys()) if want[t] != got[t]]
    return out


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    data = Path(args[0]) if args else Path("data")
    manifest = Path(args[1]) if len(args) > 1 else Path("docs/dataset_manifest.json")
    diff = differences(data, manifest)
    n = len(json.loads(manifest.read_text())["build"]["task_hashes"])
    print(f"{n} frozen tasks; {len(diff)} differences", *diff[:20], sep="\n")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
