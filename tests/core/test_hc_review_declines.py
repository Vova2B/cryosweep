"""Heat-capacity decline gaps found by the 2026-11-14 CLI review (D3).

- The single-field low-T fit published gamma and theta_D with `sigma = {}`.
- The full Debye-Einstein fit published theta_E1/theta_E2 while both Einstein weights sat at
  the zero bound (the example has no Einstein term).
- Multi-field fits kept theta_D = 206 +- 326 K (and beta, T0, A with sigma >> value) in JSON
  and the field-dependence CSV, and drew them.

Owner decision: no exception for heat capacity -- sigma >= |value| or a railed parameter is
null in JSON, blank in CSV, kept under `withheld`, and not drawn. Unphysical-but-resolved
values (gamma < 0, theta_D drift) stay a warning only; the status does not drop.
"""
import csv
import pathlib

import pytest

from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.loader import load_dat
from cryosweep_core.registry import build_default_registry

import csv as _csvmod

# 0.8.0 export contract: value-bearing CSVs of a run with warnings open with a '#' block
# (python's csv module has no comment support), and that block is UTF-8.
def _nc(f):
    if hasattr(f, "name") and isinstance(getattr(f, "name"), str):
        f = open(f.name, newline="", encoding="utf-8")
    return (ln for ln in f if not ln.startswith("#"))


def _DR(f, *a, **k):
    return _csvmod.DictReader(_nc(f), *a, **k)


def _R(f, *a, **k):
    return _csvmod.reader(_nc(f), *a, **k)


EXAMPLES = pathlib.Path(__file__).resolve().parents[2] / "examples"


def _res(name):
    return analyze_file(load_dat(str(EXAMPLES / name)), RunConfig(), build_default_registry())


def _published(params, sigma):
    for k, v in params.items():
        s = (sigma or {}).get(k)
        if v is not None and s is not None:
            yield k, v, s


def test_single_field_lowt_fit_carries_sigma():
    fit = _res("heat_capacity.dat").data["fit"]
    for k in ("gamma", "beta", "theta_D"):
        assert fit["params"][k] is not None
        assert fit["sigma"].get(k) is not None and 0 < fit["sigma"][k] < abs(fit["params"][k])


def test_full_fit_withholds_einstein_terms_with_no_weight():
    ff = _res("heat_capacity.dat").data["full_fit"]
    assert ff["ok"]
    for k in ("m1", "m2", "theta_E1", "theta_E2"):
        assert ff["params"][k] is None, (k, ff["params"][k])
        assert k in ff["withheld"]["params"]
    assert ff["params"]["theta_D"] == pytest.approx(226.7, abs=1.0)
    assert ff["sigma"]["theta_D"] is not None
    assert any(f.startswith("m") and ("unresolved" in f or "at_bound" in f)
               for f in ff["quality_flags"])


def test_multifield_publishes_no_value_its_sigma_swamps():
    res = _res("heat_capacity_multifield.dat")
    bad = []
    for g in res.data["field_groups"]:
        for f in g["fits"]:
            if not f.get("ok"):
                continue
            for k, v, s in _published(f["params"], f.get("sigma")):
                if s >= abs(v):
                    bad.append((g["field_oe"], f["key"], k, v, s))
            if f.get("theta_D") is not None:
                assert f["params"].get("theta_D") is not None
    assert not bad, bad
    g5 = next(g for g in res.data["field_groups"] if abs(g["field_oe"] - 5e4) < 100)
    dt3 = next(f for f in g5["fits"] if f["key"] == "debye_t3")
    assert dt3["params"]["theta_D"] is None and dt3["theta_D"] is None
    assert dt3["withheld"]["params"]["theta_D"] == pytest.approx(205.7, abs=0.5)


def test_multifield_csv_has_no_unresolved_cells(tmp_path):
    from cryosweep_cli.__main__ import main
    stem = tmp_path / "hc"
    main(["export", str(EXAMPLES / "heat_capacity_multifield.dat"), "--out", str(stem)])
    rows = list(_DR(open(f"{stem}.field_dependence.csv", encoding="utf-8")))
    assert rows
    for r in rows:
        if r["value"] and r["sigma"]:
            assert float(r["sigma"]) < abs(float(r["value"])), r


def test_unphysical_but_resolved_values_warn_without_lowering_status():
    res = _res("heat_capacity_multifield.dat")
    assert res.status == "ok"
    assert any("gamma(H) goes negative" in w for w in res.warnings)
    assert any("theta_D drift" in w for w in res.warnings)
