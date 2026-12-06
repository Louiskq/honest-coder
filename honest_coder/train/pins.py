"""The pinned GPU stack (slurm/requirements-gpu.txt), checked at the start of every GPU job so a
drifted venv fails in seconds instead of after model loading.

    python -m honest_coder.train.pins slurm/requirements-gpu.txt   # exit 1 on any mismatch

A local build tag is ignored (torch reports 2.14.0+cu130 for the pinned 2.14.0).
"""

import sys
from importlib import metadata
from pathlib import Path


def read(path) -> dict[str, str]:
    """{package: version} from `name==version` lines (comments and blanks skipped)."""
    pins = {}
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            name, version = line.split("==")
            pins[name.strip()] = version.strip()
    return pins


def installed(names) -> dict[str, str | None]:
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def mismatches(pins: dict[str, str], found: dict[str, str | None]) -> list[str]:
    bad = []
    for name, want in pins.items():
        have = found.get(name)
        if have is None or have.split("+", 1)[0] != want:
            bad.append(f"{name} {have or 'not installed'} != {want}")
    return bad


def main(argv=None) -> int:
    path = (argv if argv is not None else sys.argv[1:])[0]
    pins = read(path)
    bad = mismatches(pins, installed(pins))
    for line in bad:
        print(f"pin mismatch: {line}", file=sys.stderr)
    print("pins ok" if not bad else f"{len(bad)} pin mismatch(es)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
