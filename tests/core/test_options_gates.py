"""Consolidation gates G1, G1b, G2 (stage A): the OPTIONS registry stays in step with the
hand-written parser, the plotting models, the named presets and the skill.

No local data: everything here runs on the code and the committed examples/ only (the CI skip
ceiling must not move).
"""
import json
import pathlib
import subprocess
import sys
import typing

import pytest

from cryosweep_cli.__main__ import build_parser
from cryosweep_core.plotting import options as O
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec, RoleStyle

ROOT = pathlib.Path(__file__).resolve().parents[2]
SKILL = ROOT / "skill" / "cryosweep" / "SKILL.md"


def _actions():
    return [a for a in build_parser()._actions if a.option_strings]


def _action_by_flag():
    return {s: a for a in _actions() for s in a.option_strings}


# ------------------------------------------------------------------ G1: parser <-> OPTIONS
def test_g1_parser_flags_are_options_or_declared_non_options():
    parser_flags = set(_action_by_flag())
    opt_flags = [f for o in O.OPTIONS for f in o.cli]
    assert len(opt_flags) == len(set(opt_flags)), "a CLI flag is claimed by two OPTIONS entries"
    both = set(opt_flags) & set(O.CLI_NOT_OPTIONS)
    assert not both, f"flags both in OPTIONS and CLI_NOT_OPTIONS: {sorted(both)}"
    missing = parser_flags - set(opt_flags) - set(O.CLI_NOT_OPTIONS)
    assert not missing, (f"parser flags with no OPTIONS entry (add one to "
                         f"cryosweep_core/plotting/options.py, or to CLI_NOT_OPTIONS with a "
                         f"reason): {sorted(missing)}")
    stale = (set(opt_flags) | set(O.CLI_NOT_OPTIONS)) - parser_flags
    assert not stale, f"OPTIONS / CLI_NOT_OPTIONS name flags the parser lacks: {sorted(stale)}"


def test_g1_dest_matches_parser():
    by_flag = _action_by_flag()
    for o in O.OPTIONS:
        if not o.cli:
            continue
        acts = {id(by_flag[f]) for f in o.cli}
        assert len(acts) == 1, f"{o.name}: its flags {o.cli} are different parser actions"
        assert by_flag[o.cli[0]].dest == o.dest, (o.name, by_flag[o.cli[0]].dest, o.dest)


def test_g1_choices_equal_literal_values():
    by_flag = _action_by_flag()
    for o in O.OPTIONS:
        lv = O.literal_values(o)
        if not o.cli:
            continue
        ch = by_flag[o.cli[0]].choices
        if lv is None:
            assert ch is None, f"{o.cli[0]}: parser choices {ch} but the model field is no Literal"
        else:
            assert ch is not None and sorted(map(str, ch)) == sorted(map(str, lv)), (
                f"{o.cli[0]}: parser choices {ch} != {o.name} Literal values {lv}")


def _covered(target_set):
    return {f for o in O.OPTIONS if o.target in target_set for f in o.fields}


@pytest.mark.parametrize("model,targets,prefix", [
    (PlotSpec, {"spec"}, "PlotSpec"),
    (GlobalStyle, {"style"}, "GlobalStyle"),
    (RoleStyle, {"style.tdep", "role"}, "RoleStyle"),
])
def test_g1_every_model_field_is_an_option_or_waived(model, targets, prefix):
    covered = _covered(targets)
    missing = [f for f in model.model_fields
               if f not in covered and f"{prefix}.{f}" not in O.MODEL_WAIVERS]
    assert not missing, (f"{prefix} fields without an OPTIONS entry or a MODEL_WAIVERS reason: "
                         f"{missing}")
    both = [f for f in model.model_fields if f in covered and f"{prefix}.{f}" in O.MODEL_WAIVERS]
    assert not both, f"{prefix} fields both covered and waived: {both}"


def test_g1_every_role_has_the_same_style_entries():
    per_role = {r: {o.name.split(".", 2)[2] for o in O.OPTIONS
                    if o.name.startswith(f"style.{r}.")} for r in ("tdep", "loop", "sparse")}
    assert per_role["loop"] == per_role["sparse"]
    assert per_role["loop"] <= per_role["tdep"]


def test_g1_entries_resolve_and_are_well_formed():
    from cryosweep_core.registry import build_default_registry
    kinds = {k.key: k.probe for k in build_default_registry()._plotkinds.values()}
    probes = set(kinds.values())
    names = [o.name for o in O.OPTIONS]
    assert len(names) == len(set(names))
    for o in O.OPTIONS:
        d = O.as_dict(o)                                # every field exists on its model
        json.dumps(d, allow_nan=False)
        assert o.target in O.TARGETS and o.tier in O.TIERS, o.name
        assert o.help, f"{o.name}: no help text"
        if o.cli:
            assert o.layout_only is None, f"{o.name}: has a flag and a layout-only waiver"
        else:
            assert o.layout_only, f"{o.name}: no CLI flag and no layout_only waiver reason"
        for k in o.kinds:
            ok = k == O.ALL or k in kinds or (k.startswith("probe:") and k[6:] in probes)
            assert ok, f"{o.name}: unknown kind token {k!r}"
        for f in o.fields:
            m, _ = O._model_for(o)
            assert f in m.model_fields, f"{o.name}: {f} is not a field of {m.__name__}"


# ------------------------------------------------------------------ G1b: presets
def test_g1b_preset_keys_are_options():
    table = O.preset_table()
    for group in ("size", "style"):
        for name, p in table[group].items():
            unknown = [k for k in p["keys"] if k not in O.BY_NAME]
            assert not unknown, f"{group} preset {name!r} sets keys that are not OPTIONS: {unknown}"
            assert sorted(p["values"]) == p["keys"]


def test_g1b_every_named_preset_is_listed():
    from cryosweep_core.plotting import sizing, stylepreset
    table = O.preset_table()
    assert sorted(table["size"]) == sorted(sizing.PRESET_NAMES)
    assert sorted(table["style"]) == sorted(stylepreset.STYLE_PRESET_NAMES)
    assert sorted(table["size"]) == sorted(typing.get_args(
        GlobalStyle.model_fields["size_preset"].annotation))


# ------------------------------------------------------------------ G2: the skill block
def test_g2_skill_options_block_is_current():
    text = SKILL.read_text(encoding="utf-8")
    i, j = text.find(O.SKILL_BEGIN), text.find(O.SKILL_END)
    assert 0 <= i < j, "SKILL.md has no options block markers"
    committed = text[i:j + len(O.SKILL_END)]
    from cryosweep_cli.__main__ import option_syntax
    assert committed == O.skill_block(option_syntax()), (
        "skill/cryosweep/SKILL.md options block is stale: run "
        "`PYTHONPATH=. python tools/gen_skill_options.py` and commit")


# ------------------------------------------------------------------ the CLI surfaces
def _run(*args):
    return subprocess.run([sys.executable, "-m", "cryosweep_cli", *args], capture_output=True,
                          text=True, encoding="utf-8", cwd=ROOT)


def test_options_json_envelope_is_byte_stable():
    a, b = _run("options", "--json"), _run("options", "--json")
    assert a.returncode == 0, a.stderr
    assert a.stdout == b.stdout
    d = json.loads(a.stdout)
    assert d["status"] == "ok" and d["errors"] == [] and d["count"] == len(O.OPTIONS)
    assert a.stdout == json.dumps(d, sort_keys=True, ensure_ascii=False) + "\n"
    assert set(d["presets"]["style"]["project"]["keys"]) <= {o["name"] for o in d["options"]}


def test_options_kind_filter_and_unknown_kind():
    d = json.loads(_run("options", "--kind", "resistivity_mr_pct", "--json").stdout)
    names = {o["name"] for o in d["options"]}
    assert {"spec.mr_display", "spec.mr_parts", "config.resistivity.mr_rho0_baseline"} <= names
    assert "spec.cp_fits" not in names and d["probe"] == "resistivity"
    r = _run("options", "--kind", "no_such_kind", "--json")
    assert r.returncode == 2 and json.loads(r.stdout)["status"] == "error"


def test_options_human_table():
    r = _run("options")
    assert r.returncode == 0 and "--mr-display" in r.stdout and "spec.mr_display" in r.stdout


def test_plots_file_lists_options_and_curves():
    r = _run("plots", str(ROOT / "examples" / "resistivity_superconductor.dat"))
    d = json.loads(r.stdout)
    for p in d["plots"]:
        assert {"key", "label", "probe", "default_xscale", "default_yscale", "available",
                "options", "curves"} == set(p)
        assert p["options"] == O.names_for_kind(p["key"], p["probe"])
        assert bool(p["curves"]) == p["available"]
    rho = next(p for p in d["plots"] if p["key"] == "resistivity_rho_t")
    assert rho["curves"] and "spec.annotation" in rho["options"]
