"""`report` gaps found by the 2026-11-14 CLI review (D7).

`report` was empty (four header lines) for acms, tto and hall_tdep, never printed
warnings[], printed no gate remedy for Hall, no sigma for Hall/resistivity, no window spread
for VSM, never showed E_a or T_c for resistivity, broke its Markdown MR table with `|H|max`,
and marked the chosen HC model with an emoji.
"""
import pathlib

import pytest

from cryosweep_cli.__main__ import main

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _report(capsys, *argv):
    code = main(["report", *[str(a) for a in argv]])
    return code, capsys.readouterr().out


def _section_rows(md, title):
    lines = md.splitlines()
    i = lines.index(title)
    rows = []
    for ln in lines[i + 1:]:
        if ln.startswith("## "):
            break
        if ln.startswith("|") and not ln.startswith("|---"):
            rows.append(ln)
    return rows[1:]                                   # drop the header row


def test_acms_report_has_the_transition(capsys):
    _, md = _report(capsys, EX / "ac_susceptibility.dat")
    assert "T_c" in md and "5.00" in md and "5.44" in md       # mid / onset
    assert "χ″ peak" in md


def test_tto_report_has_kappa_ph_rrr_and_zt(capsys):
    _, md = _report(capsys, EX / "thermal_transport.dat")
    assert "κ_ph" in md and "2.96" in md
    assert "spread 1.1" in md and "window_sensitive" in md
    assert "RRR" in md and "1.96" in md
    assert "ZT" in md and "edge" in md


def test_hall_tdep_report_lists_every_point_and_the_warnings(capsys):
    code, md = _report(capsys, EX / "hall_mixed_sweeps.dat", "--probe", "hall_tdep",
                       "--hall-channel", "1", "--thickness", "0.07")
    rows = _section_rows(md, "## Hall vs temperature")
    assert len(rows) == 146          # time-gap guard (stack3): 146 temperatures, see test_example_hall_real
    assert "## Warnings" in md and "146/146 R_H(T) points" in md


@pytest.mark.parametrize("argv", [
    [EX / "magnetization_vsm_multifield.dat"],
    [EX / "heat_capacity_multifield.dat"],
    [EX / "hall_mixed_sweeps.dat", "--probe", "hall_tdep", "--hall-channel", "1",
     "--thickness", "0.07"],
])
def test_every_warning_is_printed(capsys, argv):
    import json
    main(["analyze", *[str(a) for a in argv]])
    warnings = json.loads(capsys.readouterr().out)["warnings"]
    assert warnings
    _, md = _report(capsys, *argv)
    for w in warnings:
        assert w in md, w


def test_gated_vsm_report_names_the_flags(capsys):
    code, md = _report(capsys, EX / "magnetization_mpms.dat")
    assert code == 10
    assert "--molar-mass 200.0" in md and "--mass-mg 5.0" in md


def test_gated_hall_report_names_the_flag(capsys):
    code, md = _report(capsys, EX / "hall_field_sweeps.dat", "--probe", "hall",
                       "--hall-channel", "1")
    assert code == 10
    assert "--thickness" in md


def test_vsm_report_gives_sigma_and_window_spread(capsys):
    _, md = _report(capsys, EX / "magnetization_vsm_multifield.dat")
    assert "θ" in md or "theta" in md
    assert "window spread" in md and "σ_stat" in md


def test_hall_report_gives_sigma_on_r_h(capsys):
    _, md = _report(capsys, EX / "hall_field_sweeps.dat", "--probe", "hall",
                    "--hall-channel", "1", "--thickness", "0.5")
    rows = _section_rows(md, "## Hall vs temperature")
    assert rows and all("±" in r for r in rows)


def test_resistivity_report_shows_tc_and_activation_energy(capsys):
    _, md = _report(capsys, EX / "resistivity_superconductor.dat")
    assert "T_c" in md and "8.03" in md
    _, md = _report(capsys, EX / "resistivity_semiconductor.dat")
    assert "E_a" in md and "60.0" in md


def test_markdown_tables_are_not_broken_and_no_emoji(capsys):
    _, md = _report(capsys, EX / "resistivity_superconductor.dat")
    assert "|H|max" not in md
    _, md = _report(capsys, EX / "heat_capacity.dat")
    assert "⭐" not in md
