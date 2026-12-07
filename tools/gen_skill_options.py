"""Write the generated options block into skill/cryosweep/SKILL.md (consolidation D3, gate G2).

The block sits between `<!-- BEGIN options -->` and `<!-- END options -->` and is produced by
cryosweep_core/plotting/options.py:skill_block(). Run after changing OPTIONS:

    PYTHONPATH=. python tools/gen_skill_options.py           # rewrite the block
    PYTHONPATH=. python tools/gen_skill_options.py --check   # exit 1 when it is stale

tests/core/test_options_gates.py (G2) fails while the committed block differs.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SKILL = ROOT / "skill" / "cryosweep" / "SKILL.md"


def replace_block(text: str, block: str) -> str:
    from cryosweep_core.plotting.options import SKILL_BEGIN, SKILL_END
    i, j = text.find(SKILL_BEGIN), text.find(SKILL_END)
    if i < 0 or j < i:
        raise SystemExit(f"{SKILL}: markers {SKILL_BEGIN} / {SKILL_END} not found")
    return text[:i] + block + text[j + len(SKILL_END):]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if the block is stale")
    a = ap.parse_args(argv)
    from cryosweep_core.plotting.options import skill_block
    from cryosweep_cli.__main__ import option_syntax
    text = SKILL.read_text(encoding="utf-8")
    new = replace_block(text, skill_block(option_syntax()))
    if a.check:
        if new != text:
            print("SKILL.md options block is stale: run tools/gen_skill_options.py")
            return 1
        print("SKILL.md options block is current")
        return 0
    if new != text:
        SKILL.write_bytes(new.encode("utf-8"))      # LF on every OS (no CRLF on Windows)
        print(f"updated {SKILL}")
    else:
        print("already current")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
