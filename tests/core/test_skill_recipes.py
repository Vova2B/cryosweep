"""Gate G3 (consolidation stage D): every TASK -> RECIPE row in skill/cryosweep/SKILL.md runs.

The rows sit between `<!-- BEGIN recipes -->` and `<!-- END recipes -->`, one per line:
`| task | `cryosweep ...` | `<exit> <checks...>` |`. Each command runs in-process (main(argv),
cwd = the repository root, `--out` redirected into tmp_path) on examples/ or committed files only,
so a recipe in the skill cannot rot: a renamed flag, a changed default exit code or a figure that
stops drawing fails here. No local data, no skips.
"""
import json
import pathlib
import re
import shlex

import pytest

from cryosweep_cli.__main__ import main

ROOT = pathlib.Path(__file__).resolve().parents[2]
SKILL_DIR = ROOT / "skill" / "cryosweep"
SKILL = SKILL_DIR / "SKILL.md"
BEGIN, END = "<!-- BEGIN recipes -->", "<!-- END recipes -->"
ROW = re.compile(r"^\| (?P<task>[^|]+?) \| `(?P<cmd>cryosweep [^`]+)` \| `(?P<expect>[^`]+)` \|$")
CHECKS = {"plot", "plots", "declined", "no-effect", "deprecated", "unknown-key", "no-series", "json",
          "coarse-bins"}
MAX_SKILL_LINES = 310


def _recipes():
    text = SKILL.read_text(encoding="utf-8")
    i, j = text.find(BEGIN), text.find(END)
    assert 0 <= i < j, "SKILL.md has no recipe markers"
    rows = []
    for line in text[i + len(BEGIN):j].strip().splitlines():
        if line.startswith("| task |") or line.startswith("|---"):
            continue
        m = ROW.match(line)
        assert m, f"recipe row does not parse: {line!r}"
        rows.append(m.groupdict())
    return rows


RECIPES = _recipes()


def test_recipe_table_shape():
    assert len(RECIPES) >= 30, len(RECIPES)
    assert len({r["task"] for r in RECIPES}) == len(RECIPES), "duplicate task names"
    for r in RECIPES:
        code, *checks = r["expect"].split()
        assert code.isdigit(), r
        assert checks and set(checks) <= CHECKS, r


def test_skill_stays_short_and_links_resolve():
    text = SKILL.read_text(encoding="utf-8")
    assert len(text.splitlines()) <= MAX_SKILL_LINES
    for target in re.findall(r"\]\((reference/[^)#]+)\)", text):
        assert (SKILL_DIR / target).is_file(), target
    for ref in (SKILL_DIR / "reference").glob("*.md"):
        assert f"reference/{ref.name}" in text, f"{ref.name} is not linked from SKILL.md"
    used = " ".join(r["cmd"] for r in RECIPES)
    for f in (SKILL_DIR / "recipes").glob("*.json"):
        assert f"skill/cryosweep/recipes/{f.name}" in used, f"{f.name} is not used by a recipe"


def _argv(cmd, tmp_path):
    argv = shlex.split(cmd)[1:]                       # drop the console-script name
    for k, a in enumerate(argv):
        if a == "--out":
            argv[k + 1] = str(tmp_path / argv[k + 1])
        elif a.startswith(("examples/", "skill/")):
            assert (ROOT / a).is_file(), f"recipe names a missing file: {a}"
    return argv


@pytest.mark.parametrize("recipe", RECIPES, ids=[r["task"] for r in RECIPES])
def test_recipe_runs(recipe, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    code_s, *checks = recipe["expect"].split()
    try:
        code = main(_argv(recipe["cmd"], tmp_path))
    except SystemExit as e:                           # argparse usage errors
        code = e.code
    out = capsys.readouterr().out.strip()
    assert code == int(code_s), (recipe["cmd"], code, out[-2000:])
    env = json.loads(out.splitlines()[-1])
    data = env.get("data") or {}
    warnings = env.get("warnings") or []
    if "plot" in checks:
        assert data.get("plot") and pathlib.Path(data["plot"]).is_file(), warnings
    if "plots" in checks:
        assert data.get("plots") and all(pathlib.Path(p).is_file() for p in data["plots"])
    if "declined" in checks:
        assert data.get("plot") is None
        assert any("declined" in w for w in warnings), warnings
    if "no-series" in checks:
        assert data.get("plot") is None
        assert any("no series selected" in w for w in warnings), warnings
    if "no-effect" in checks:
        assert any(w.startswith("no effect:") for w in warnings), warnings
    if "deprecated" in checks:
        assert data.get("deprecations"), data.get("deprecations")
        assert any(w.startswith("deprecated:") for w in warnings), warnings
    if "coarse-bins" in checks:
        assert any("too coarse" in w and "kept the default" in w for w in warnings), warnings
        assert not any(w.startswith("no effect:") for w in warnings), warnings
    if "unknown-key" in checks:
        assert any("unknown key(s) ignored" in w for w in warnings), warnings
    if "json" in checks:
        assert env.get("status") in (None, "ok") and not env.get("errors"), env.get("errors")
