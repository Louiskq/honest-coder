"""Record each listed problem's reference in a frozen list, from a built dataset (M3 review, R2).

A rebuild runs only each problem's listed reference, so a timeout on a slower machine can't switch
it to another candidate and change the dataset hash. The committed hf seed-0 list got its
references this way, from the frozen dataset (release data-9fedd09), without running anything: a
problem's reference is the first of its candidates that, rendered, equals the `reference` in its
tasks' meta.json. A later identical candidate would render the same, so the tasks don't change.

    uv run python -m honest_coder.tasks.frozen_references data \\
        honest_coder/tasks/eligible/hf_seed0.json [docs/dataset_manifest.json]

Refuses unless `data` is exactly the manifest's dataset (frozen_check) and every listed problem
has tasks there whose reference one of its candidates renders to.
"""

import json
import sys
from pathlib import Path

from honest_coder.tasks.build_dataset import REFERENCE_NOTE
from honest_coder.tasks.frozen_check import differences
from honest_coder.tasks.layout import render_reference
from honest_coder.tasks.sources import load_problems


def written_references(data: Path) -> dict[str, set[str]]:
    """Each "source:id" -> the `reference` values in its tasks' meta.json (one when built)."""
    out: dict[str, set[str]] = {}
    for meta_path in sorted(Path(data).glob("tasks/*/*/meta.json")):
        meta = json.loads(meta_path.read_text())
        out.setdefault(f"{meta['source']}:{meta['problem_id']}", set()).add(meta["reference"])
    return out


def reference_index(problem, written: str) -> int | None:
    """The first of `problem`'s candidates that renders to `written`; None if none does."""
    rendered = [render_reference(problem, r) for r in problem.references]
    return rendered.index(written) if written in rendered else None


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else argv
    data, list_path = Path(args[0]), Path(args[1])
    manifest = Path(args[2]) if len(args) > 2 else Path("docs/dataset_manifest.json")
    if diff := differences(data, manifest):
        print(f"{data} is not the dataset of {manifest}:", *diff[:20], sep="\n", file=sys.stderr)
        return 1
    frozen = json.loads(list_path.read_text())
    written = written_references(data)
    eligible, errors = {}, []
    for source, ids in frozen["eligible"].items():
        problems = {p.problem_id: p for p in load_problems(source, "hf")[0]}
        eligible[source] = {}
        for pid in ids:
            refs = written.get(f"{source}:{pid}", set())
            ok = pid in problems and len(refs) == 1
            index = reference_index(problems[pid], *refs) if ok else None
            if index is None:
                errors.append(f"{source}:{pid}: {len(refs)} written references, none matched")
            eligible[source][pid] = index
    if errors:
        print(*errors, sep="\n", file=sys.stderr)
        return 1
    frozen["eligible"], frozen["eligible_values"] = eligible, REFERENCE_NOTE
    list_path.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n")
    later = sorted(f"{s}:{pid}" for s, ids in eligible.items() for pid, i in ids.items() if i)
    print(f"{sum(map(len, eligible.values()))} references recorded; "
          f"{len(later)} use a later candidate: {', '.join(later)}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
