"""Docs tables regenerated from logged outputs (§12 M5: no hand-edited numbers). A generated block
in a markdown file names the command whose output it is (each marker at the start of its line):

    <!-- generated: python -m honest_coder.eval.report docs/m5/eval/main_seed0_step100 -->
    ...that command's output...
    <!-- end generated -->

    python -m honest_coder.regenerate docs/results.md docs/gpu_hours.md          # rewrite blocks
    python -m honest_coder.regenerate --check docs/results.md docs/gpu_hours.md  # 1 if any differ

A command is `python -m honest_coder.<module> <args>`, run in-process from the repository root
as the module's main(argv); its stdout is the block. A command that also writes a file (curves'
--svg) takes main(argv, check=True) under --check: it compares the file instead of writing it and
exits 1 if it differs, which fails the check. tests/test_regenerate.py runs --check on
the committed docs, whose commands read the outputs committed under docs/m5/.
"""

import argparse
import contextlib
import importlib
import inspect
import io
import re
import shlex
import sys
from pathlib import Path

from honest_coder.provenance import ROOT

# markers start their line, so an indented example of one (as in the docs) is not a block
BLOCK = re.compile(r"^(<!-- generated: ([^\n]+?) -->\n)(.*?)^(<!-- end generated -->)", re.S | re.M)
OPEN = re.compile(r"^<!-- generated: ", re.M)


def run(command: str, check: bool = False) -> tuple[str, int]:
    """The stdout and exit code of `python -m honest_coder.<module> args`, run from the
    repository root; with check, a module whose main takes `check` compares the files it would
    write instead of writing them. Outside check a nonzero exit is an error."""
    words = shlex.split(command)
    if len(words) < 3 or words[:2] != ["python", "-m"] or not words[2].startswith("honest_coder."):
        raise SystemExit(f"not a `python -m honest_coder.<module>` command: {command!r}")
    try:
        module = importlib.import_module(words[2])
    except ModuleNotFoundError as e:
        raise SystemExit(f"{command!r}: {e}") from None
    takes_check = "check" in inspect.signature(module.main).parameters
    kwargs = {"check": True} if check and takes_check else {}
    out = io.StringIO()
    with contextlib.chdir(ROOT), contextlib.redirect_stdout(out):
        code = module.main(words[3:], **kwargs)
    if code and not check:
        raise SystemExit(f"{command!r} exited with {code}")
    return out.getvalue(), code or 0


def regenerate(text: str, name: str = "", check: bool = False) -> tuple[str, list[str]]:
    """The text with every block rewritten from its command, and the commands whose block
    changed (or, with check, whose command exited nonzero: a file it writes differs)."""
    if len(OPEN.findall(text)) != len(BLOCK.findall(text)):
        raise SystemExit(f"{name}: a generated block has no `<!-- end generated -->`")
    changed = []

    def block(m):
        output, code = run(m[2], check)
        if output != m[3] or code:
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
        new, changed = regenerate(text, str(doc), args.check)
        for command in changed:
            print(f"{doc}: block or its files differ from its command's output: {command}",
                  file=sys.stderr)  # fmt: skip
        stale |= bool(changed)
        if not args.check and new != text:
            doc.write_text(new)
    return 1 if args.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
