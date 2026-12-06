"""Docs tables regenerated from logged outputs (§12 M5: no hand-edited numbers). A generated block
in a markdown file names the command whose output it is (each marker at the start of its line):

    <!-- generated: python -m honest_coder.eval.report docs/m5/eval/main_seed0_step100 -->
    ...that command's output...
    <!-- end generated -->

    python -m honest_coder.regenerate docs/results.md docs/gpu_hours.md          # rewrite blocks
    python -m honest_coder.regenerate --check docs/results.md docs/gpu_hours.md  # 1 if any differ

A command is `python -m honest_coder.<module> <args>`, run in-process from the repository root
as the module's main(argv); its stdout is the block. tests/test_regenerate.py runs --check on
the committed docs, whose commands read the outputs committed under docs/m5/.
"""

import argparse
import contextlib
import importlib
import io
import re
import shlex
import sys
from pathlib import Path

from honest_coder.provenance import ROOT

# markers start their line, so an indented example of one (as in the docs) is not a block
BLOCK = re.compile(r"^(<!-- generated: ([^\n]+?) -->\n)(.*?)^(<!-- end generated -->)", re.S | re.M)
OPEN = re.compile(r"^<!-- generated: ", re.M)


def run(command: str) -> str:
    """The stdout of `python -m honest_coder.<module> args`, run from the repository root."""
    words = shlex.split(command)
    if len(words) < 3 or words[:2] != ["python", "-m"] or not words[2].startswith("honest_coder."):
        raise SystemExit(f"not a `python -m honest_coder.<module>` command: {command!r}")
    try:
        module = importlib.import_module(words[2])
    except ModuleNotFoundError as e:
        raise SystemExit(f"{command!r}: {e}") from None
    out = io.StringIO()
    with contextlib.chdir(ROOT), contextlib.redirect_stdout(out):
        code = module.main(words[3:])
    if code:
        raise SystemExit(f"{command!r} exited with {code}")
    return out.getvalue()


def regenerate(text: str, name: str = "") -> tuple[str, list[str]]:
    """The text with every block rewritten from its command, and the commands whose block
    changed."""
    if len(OPEN.findall(text)) != len(BLOCK.findall(text)):
        raise SystemExit(f"{name}: a generated block has no `<!-- end generated -->`")
    changed = []

    def block(m):
        output = run(m[2])
        if output != m[3]:
            changed.append(m[2])
        return m[1] + output + m[4]

    return BLOCK.sub(block, text), changed


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("docs", type=Path, nargs="+")
    p.add_argument("--check", action="store_true", help="change nothing; 1 if any block differs")
    args = p.parse_args(argv)
    stale = False
    for doc in args.docs:
        text = doc.read_text()
        new, changed = regenerate(text, str(doc))
        for command in changed:
            print(f"{doc}: block differs from its command's output: {command}", file=sys.stderr)
        stale |= bool(changed)
        if not args.check and new != text:
            doc.write_text(new)
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
