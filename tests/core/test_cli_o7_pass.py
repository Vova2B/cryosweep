"""CLI fix pass (2026-11-14 reviews): D10b, D10c, D8c, D15, 4.2, 4.9, AHE m5, Q15.

In-process (main(argv) + capsys), like test_cli_review_inputs.py.
"""
import json
import pathlib

import pytest

from cryosweep_cli.__main__ import main

EX = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _stdout_envelopes(capsys):
    return [json.loads(l) for l in capsys.readouterr().out.strip().splitlines()]


def _run(capsys, *argv):
    code = main([str(a) for a in argv])
    out = _stdout_envelopes(capsys)
    assert len(out) == 1, out
    return code, out[0]


def _usage_error(capsys, *argv):
    with pytest.raises(SystemExit) as ei:
        main([str(a) for a in argv])
    out = _stdout_envelopes(capsys)
    assert len(out) == 1, out
    return ei.value.code, out[0]


# ---- D10b: usage errors are JSON envelopes -------------------------------------------------
def test_unknown_command_is_a_json_envelope(capsys):
    code, env = _usage_error(capsys, "frobnicate")
    assert code == 2 and env["status"] == "error" and env["errors"]


def test_bad_schema_name_is_a_json_envelope_and_keeps_exit_3(capsys):
    code, env = _run(capsys, "schema", "nonsense")
    assert code == 3 and env["status"] == "error"
    assert "run" in " ".join(env["errors"])          # the valid names are listed


def test_run_without_a_file_is_a_json_envelope(capsys):
    code, env = _run(capsys, "run")
    assert code == 2 and env["status"] == "error"


def test_file_command_without_a_file_is_a_json_envelope(capsys):
    code, env = _run(capsys, "analyze")
    assert code == 2 and env["status"] == "error"


# ---- AHE m5 -------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["garbage", "150", "150:x"])
def test_bad_ahe_hc_is_a_json_envelope(capsys, bad):
    code, env = _usage_error(capsys, "hall", EX / "hall_field_sweeps.dat", "--ahe-hc", bad)
    assert code == 2 and env["status"] == "error"
    assert "--ahe-hc" in env["errors"][0]


def test_negative_ahe_hc_is_not_a_config_error(capsys):
    code, env = _usage_error(capsys, "hall", EX / "hall_field_sweeps.dat",
                             "--ahe-hc", "150:-0.1")
    assert code == 2 and env["status"] == "error"
    assert "--ahe-hc" in env["errors"][0] and "--config" not in env["errors"][0]


# ---- D10c ---------------------------------------------------------------------------------
def test_run_error_envelope_is_additive(capsys, tmp_path):
    code, env = _run(capsys, "run", tmp_path / "missing.json")
    assert code == 2
    assert env["status"] == "error" and env["errors"] and env["error"] and env["results"] == []


def test_run_ok_envelope_has_status_and_empty_errors(capsys, tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"steps": [{"command": "detect",
                                        "file": str(EX / "magnetization_vsm.dat")}]}))
    code, env = _run(capsys, "run", p)
    assert code == 0 and env["status"] == "ok" and env["errors"] == []
    assert "exit" in env and env["results"][0]["command"] == "detect"


def test_run_step_error_is_collected(capsys, tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"steps": [{"command": "detect", "file": str(tmp_path / "nope.dat")}]}))
    code, env = _run(capsys, "run", p)
    assert env["status"] == "error" and len(env["errors"]) == 1


def test_schema_run_documents_the_pipeline_envelope(capsys):
    code, env = _run(capsys, "schema", "run")
    assert code == 0
    props = env["properties"]
    assert {"results", "exit", "status", "errors", "error"} <= set(props)


# ---- 4.9 ----------------------------------------------------------------------------------
def test_config_error_has_no_pydantic_url_or_type_names(capsys, tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps({"unit_system": "XX"}))
    code, env = _run(capsys, "detect", EX / "magnetization_vsm.dat", "--config", cfg)
    assert code == 2
    txt = " ".join(env["errors"])
    assert "errors.pydantic.dev" not in txt and "input_type" not in txt and "type=" not in txt
    assert "unit_system" in txt


# ---- 4.2 ----------------------------------------------------------------------------------
def test_export_overwrite_is_warned(capsys, tmp_path):
    out = tmp_path / "run"
    code, first = _run(capsys, "export", EX / "magnetization_vsm.dat", "--out", out)
    assert not [w for w in first["warnings"] if "overwr" in w]
    code, second = _run(capsys, "export", EX / "magnetization_vsm.dat", "--out", out)
    assert [w for w in second["warnings"] if "overwr" in w.lower()]


# ---- D8c ----------------------------------------------------------------------------------
def test_layout_collapse_warning_is_surfaced(capsys, tmp_path, monkeypatch):
    import warnings
    import cryosweep_core.plotting.render as render
    real = render.render_kind

    def noisy(*a, **k):
        warnings.warn("constrained_layout not applied because axes sizes collapsed to zero",
                      UserWarning)
        return real(*a, **k)

    monkeypatch.setattr(render, "render_kind", noisy)
    code, env = _run(capsys, "plot", EX / "magnetization_vsm.dat", "--out", tmp_path / "f")
    assert any("layout" in w.lower() and "collapse" in w.lower() for w in env["warnings"]), \
        env["warnings"]


# ---- D15 ----------------------------------------------------------------------------------
def test_help_describes_every_command(capsys):
    with pytest.raises(SystemExit) as ei:
        main(["--help"])
    assert ei.value.code == 0
    txt = capsys.readouterr().out
    for c in ("detect", "analyze", "fit", "export", "report", "plot", "probes", "fits", "plots",
              "observables", "schema", "run", "hall", "hall-tdep"):
        assert f"\n  {c} " in txt or f"\n  {c}\n" in txt, c
    for f in ("--molar-mass", "--width-mm", "--thickness-mm", "--out"):
        assert f in txt


# ---- Q15: the gate lives in core ----------------------------------------------------------
def test_core_gates_negative_thickness_for_every_front_end():
    from cryosweep_core.analyzers.dispatch import analyze_file
    from cryosweep_core.config import RunConfig
    from cryosweep_core.io.loader import load_dat
    from cryosweep_core.registry import build_default_registry
    rt = load_dat(EX / "hall_field_sweeps.dat")
    cfg = RunConfig(hall={"hall_channel": 1, "thickness_mm": -1.0}, probe_override="hall")
    res = analyze_file(rt, cfg, build_default_registry())
    assert res.status == "gated"
    assert [g.need for g in res.gate] == ["sample_thickness"]
    assert res.gate[0].remedy["flag"] == "--thickness"


def test_core_gates_negative_user_molar_mass():
    from cryosweep_core.analyzers.dispatch import analyze_file
    from cryosweep_core.config import RunConfig
    from cryosweep_core.io.header import apply_sample_inputs
    from cryosweep_core.io.loader import load_dat
    from cryosweep_core.registry import build_default_registry
    rt = apply_sample_inputs(load_dat(EX / "magnetization_vsm.dat"), {"molar_mass": -5.0})
    res = analyze_file(rt, RunConfig(), build_default_registry())
    assert res.status == "gated" and res.gate[0].need == "molar_mass"


def test_geometry_sign_still_reverses_wiring(capsys):
    code, env = _run(capsys, "hall", EX / "hall_field_sweeps.dat", "--hall-channel", "1",
                     "--thickness", "0.5", "--geometry-sign", "-1")
    assert env["status"] != "gated"
