"""Consolidation verify round 1 (S4, S5, N2), through the CLI in-process:
- a split with an empty side draws one panel AND warns (Q5, signed off);
- an unknown flag or layout/style key gets a near-miss suggestion (exit codes unchanged);
- an option that changed nothing says so even when the renderer consulted it.

No local data: examples/ only.
"""
import json
import pathlib

import pytest

from cryosweep_cli.__main__ import main

ROOT = pathlib.Path(__file__).resolve().parents[2]
HALL = str(ROOT / "examples" / "hall_field_sweeps.dat")
HC = str(ROOT / "examples" / "heat_capacity.dat")


def _run(argv, capsys):
    try:
        code = main(argv)
    except SystemExit as e:
        code = e.code
    out = capsys.readouterr().out.strip()
    return code, json.loads(out.splitlines()[-1])


def test_split_with_an_empty_side_warns(tmp_path, capsys):
    code, env = _run(["plot", HALL, "--plot-kind", "resistivity_mr_pct", "--mr-split-t", "500",
                      "--out", str(tmp_path / "s")], capsys)
    assert env["data"]["plot"]
    w = [x for x in env["warnings"] if x.startswith("split at 500 K:")]
    assert w == ["split at 500 K: no loops at T > 500 K — drew one panel"], env["warnings"]


def test_split_with_both_sides_does_not_warn(tmp_path, capsys):
    code, env = _run(["plot", HALL, "--plot-kind", "resistivity_mr_pct", "--mr-split-t", "50",
                      "--out", str(tmp_path / "s")], capsys)
    assert env["data"]["plot"]
    assert not [x for x in env["warnings"] if x.startswith("split at")], env["warnings"]


def test_unknown_flag_near_miss(tmp_path, capsys):
    code, env = _run(["plot", HALL, "--plot-kind", "resistivity_mr_pct", "--split-t", "50",
                      "--out", str(tmp_path / "s")], capsys)
    assert code == 2
    assert env["errors"] == ["unrecognized arguments: --split-t 50 (did you mean --mr-split-t?)"]


def test_unknown_flag_without_a_near_miss(tmp_path, capsys):
    code, env = _run(["plot", HALL, "--zzqq", "--out", str(tmp_path / "s")], capsys)
    assert code == 2
    assert env["errors"] == ["unrecognized arguments: --zzqq"]


def test_unknown_layout_key_near_miss(tmp_path, capsys):
    lay = tmp_path / "l.json"
    lay.write_text(json.dumps({"plots": [{"kind": "cp_over_t", "spec": {"fitline": False}}]}),
                   encoding="utf-8")
    code, env = _run(["plot", HC, "--plot-kind", "cp_over_t", "--layout-file", str(lay),
                      "--out", str(tmp_path / "c")], capsys)
    assert code == 0
    w = [x for x in env["warnings"] if x.startswith("--layout-file: unknown key(s) ignored")]
    assert w and "plots[0].spec.fitline (did you mean fit_line?)" in w[0], env["warnings"]


def test_unknown_style_key_near_miss(tmp_path, capsys):
    st = tmp_path / "s.json"
    st.write_text(json.dumps({"font_size": 11}), encoding="utf-8")
    code, env = _run(["plot", HC, "--plot-kind", "cp_vs_t", "--style-file", str(st),
                      "--out", str(tmp_path / "c")], capsys)
    assert code == 0
    w = [x for x in env["warnings"] if x.startswith("--style-file: unknown key(s) ignored")]
    assert w and "font_size (did you mean font_pt?)" in w[0], env["warnings"]


def test_no_fit_lines_without_fits_says_no_effect(tmp_path, capsys):
    code, env = _run(["plot", HC, "--plot-kind", "cp_over_t", "--cp-fits", "none",
                      "--no-fit-lines", "--out", str(tmp_path / "c")], capsys)
    assert code == 0
    assert any(w.startswith("no effect: --no-fit-lines") for w in env["warnings"]), env["warnings"]
    code, env = _run(["plot", HC, "--plot-kind", "cp_over_t", "--no-fit-lines",
                      "--out", str(tmp_path / "d")], capsys)
    assert not any(w.startswith("no effect: --no-fit-lines") for w in env["warnings"])
