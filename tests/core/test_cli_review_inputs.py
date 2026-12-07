"""CLI input validation and silent output loss found by the 2026-11-14 review (D4, D8-D10).

In-process (main(argv) + capsys): the subprocess CLI tests are the ones that fail for
environment reasons on Windows, and these must not hide behind that.

- D4: a negative --thickness flipped the carrier type with status ok; a negative
  --molar-mass / --mass-mg / geometry returned ok. Such an input is not a measurement of the
  sample: the run gates on it, naming the flag, exactly as a missing input does.
- D10: --plot-kind nonsense and --dpi 0 exited 0.
- D9: an --out stem with a dot lost its tail (run_0.5T -> run_0.png).
- D8: plot --all dropped kinds without a word.
"""
import json
import pathlib

import pytest

from cryosweep_cli.__main__ import main

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _run(capsys, *argv):
    code = main([str(a) for a in argv])
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1, out
    return code, json.loads(out[0])


@pytest.mark.parametrize("argv, flag", [
    (["hall", EX / "hall_field_sweeps.dat", "--hall-channel", "1", "--thickness", "-1"],
     "--thickness"),
    (["hall", EX / "hall_field_sweeps.dat", "--hall-channel", "1", "--thickness", "0"],
     "--thickness"),
    (["analyze", EX / "magnetization_vsm.dat", "--molar-mass", "-5"], "--molar-mass"),
    (["analyze", EX / "magnetization_vsm.dat", "--mass-mg", "-1"], "--mass-mg"),
    (["analyze", EX / "resistivity_superconductor.dat", "--width-mm", "-1",
      "--thickness-mm", "0.1", "--length-mm", "1"], "--width-mm"),
])
def test_non_positive_sample_input_gates_on_its_flag(capsys, argv, flag):
    code, env = _run(capsys, *argv)
    assert code == 10 and env["status"] == "gated"
    g = next(g for g in env["gate"] if g["remedy"].get("flag") == flag)
    assert "> 0" in g["reason"]


def test_non_positive_temp_interval_is_an_error(capsys):
    code, env = _run(capsys, "hall-tdep", EX / "hall_temperature_dependence.dat",
                     "--hall-channel", "1", "--temp-interval", "-3")
    assert code == 2 and env["status"] == "error"
    assert any("--temp-interval" in e for e in env["errors"])


def test_partial_geometry_warns(capsys):
    code, env = _run(capsys, "analyze", EX / "resistivity_superconductor.dat",
                     "--width-mm", "1")
    assert any("geometry" in w and "--thickness-mm" in w for w in env["warnings"])


def test_unknown_plot_kind_is_an_error(capsys, tmp_path):
    code, env = _run(capsys, "plot", EX / "heat_capacity.dat", "--plot-kind", "nonsense",
                     "--out", tmp_path / "p")
    assert code == 2 and env["status"] == "error"
    assert any("nonsense" in e for e in env["errors"])


def test_dpi_zero_is_an_error(capsys, tmp_path):
    code, env = _run(capsys, "plot", EX / "heat_capacity.dat", "--dpi", "0",
                     "--out", tmp_path / "p")
    assert code == 2 and env["status"] == "error"
    assert any("--dpi" in e for e in env["errors"])


def test_plot_stem_with_a_dot_keeps_its_tail(capsys, tmp_path):
    code, env = _run(capsys, "plot", EX / "heat_capacity.dat", "--out", tmp_path / "run_0.5T")
    assert code == 0
    assert (tmp_path / "run_0.5T.png").exists()
    assert not (tmp_path / "run_0.png").exists()


def test_plot_all_prefix_with_a_dot_keeps_its_tail(capsys, tmp_path):
    code, env = _run(capsys, "plot", EX / "heat_capacity.dat", "--all",
                     "--out", tmp_path / "run_0.5T")
    assert env["data"]["plots"]
    assert all(pathlib.Path(p).name.startswith("run_0.5T_") for p in env["data"]["plots"])


def test_export_stem_with_a_dot_keeps_its_tail(capsys, tmp_path):
    code, env = _run(capsys, "export", EX / "resistivity_superconductor.dat",
                     "--out", tmp_path / "exp.v1.2")
    names = {pathlib.Path(p).name for p in env["data"]["exported"].values()}
    assert names and all(n.startswith("exp.v1.2.") for n in names), names


def test_plot_all_names_every_skipped_kind(capsys, tmp_path):
    code, env = _run(capsys, "plot", EX / "hall_temperature_dependence.dat", "--all",
                     "--probe", "hall_tdep", "--hall-channel", "1", "--thickness", "0.5",
                     "--out", tmp_path / "h")
    skipped = [w for w in env["warnings"] if "not drawn" in w]
    assert skipped, env["warnings"]
    # mobility needs a longitudinal source, which this run does not give
    assert any("hall_tdep_mobility_T" in w for w in skipped)


def test_plot_all_on_a_gated_file_says_why_nothing_was_drawn(capsys, tmp_path):
    code, env = _run(capsys, "plot", EX / "magnetization_mpms.dat", "--all",
                     "--out", tmp_path / "m")
    assert env["data"]["plots"] == []
    assert any("not drawn" in w for w in env["warnings"])
