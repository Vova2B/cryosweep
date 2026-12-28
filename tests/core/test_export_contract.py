"""The 0.8.0 export contract (export_contract 1), checked on every shipped example.

Every written CSV header is declared in cryosweep_core.io.export_contract (so every exported name
maps to a JSON key and a unit), every probe writes the same meta.json core keys and a
capabilities.csv, a table with no rows still has its header, direction cells use one
vocabulary, the '#' warning block sits only on value-bearing tables, and --legacy-names
restores the pre-0.8 headers for one release.
"""
import csv, io, json, pathlib
from contextlib import redirect_stdout

import pytest

from cryosweep_cli.__main__ import main

ROOT = pathlib.Path(__file__).resolve().parents[2]
EX = ROOT / "examples"
EXAMPLES = sorted(p.name for p in EX.glob("*.dat"))
META_CORE = {"export_contract", "cryosweep_version", "probe", "status", "confidence",
             "warnings", "source_name", "sha256", "instrument_app_version", "config",
             "files", "columns"}
DIRECTIONS = {"up", "down", "both", ""}


def _export(path, out, *extra):
    buf = io.StringIO()
    with redirect_stdout(buf):
        main(["export", str(path), "--out", str(out), *extra])
    return json.loads(buf.getvalue())


def _header_and_rows(p):
    lines = [ln for ln in pathlib.Path(p).read_text(encoding="utf-8").splitlines()
             if not ln.startswith("#")]
    rows = list(csv.reader(lines))
    return rows[0] if rows else [], rows[1:]


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    base = tmp_path_factory.mktemp("contract")
    out = {}
    for name in EXAMPLES:
        env = _export(EX / name, base / pathlib.Path(name).stem)
        out[name] = env
    return out


def test_twelve_examples_exported(exports):
    assert len(EXAMPLES) == 12
    for name, env in exports.items():
        assert "exported" in env["data"], (name, env.get("errors"))


@pytest.mark.parametrize("name", EXAMPLES)
def test_meta_core_keys_and_no_path(exports, name):
    files = exports[name]["data"]["exported"]
    meta = json.loads(pathlib.Path(files["meta"]).read_text(encoding="utf-8"))
    assert META_CORE <= set(meta), META_CORE - set(meta)
    assert meta["export_contract"] == 1
    assert "source" not in meta and "app_version" not in meta
    assert meta["source_name"] == name                       # basename, never a path
    assert all("/" not in v and "\\" not in v for v in meta["files"].values())
    assert set(meta["files"]) == set(files)
    assert meta["probe"] == exports[name]["data"]["probe"]


@pytest.mark.parametrize("name", EXAMPLES)
def test_every_header_declared(exports, name):
    from cryosweep_core.io.export_contract import lookup
    files = exports[name]["data"]["exported"]
    meta = json.loads(pathlib.Path(files["meta"]).read_text(encoding="utf-8"))
    probe = meta["probe"]
    assert "capabilities" in files
    for table, p in files.items():
        if not p.endswith(".csv"):
            continue
        header, _rows = _header_and_rows(p)
        assert header and header != [""], f"{name}:{table} has no header"
        undeclared = [h for h in header if lookup(probe, table, h) is None]
        assert not undeclared, f"{name}:{table} undeclared columns {undeclared}"
        assert list(meta["columns"][table]) == header
        for h in header:
            assert "old_name" in meta["columns"][table][h]


@pytest.mark.parametrize("name", EXAMPLES)
def test_direction_vocabulary(exports, name):
    for table, p in exports[name]["data"]["exported"].items():
        if not p.endswith(".csv"):
            continue
        header, rows = _header_and_rows(p)
        if "direction" in header:
            i = header.index("direction")
            assert {r[i] for r in rows if r} <= DIRECTIONS, (name, table)


@pytest.mark.parametrize("name", EXAMPLES)
def test_warning_block_only_on_value_tables(exports, name):
    env = exports[name]
    files = env["data"]["exported"]
    cap = pathlib.Path(files["capabilities"]).read_text(encoding="utf-8")
    assert not cap.startswith("#")
    meta = json.loads(pathlib.Path(files["meta"]).read_text(encoding="utf-8"))
    for table, p in files.items():
        if not p.endswith(".csv") or table == "capabilities":
            continue
        first = pathlib.Path(p).read_text(encoding="utf-8").split("\n", 1)[0]
        assert first.startswith("# cryosweep:") == bool(meta["warnings"]), (name, table)


def test_resistivity_renames_and_direction(exports):
    files = exports["resistivity_superconductor.dat"]["data"]["exported"]
    header, rows = _header_and_rows(files["curves"])
    assert header == ["channel", "curve_type", "held_field (Oe)", "held_temperature (K)",
                      "direction", "x", "x_unit", "rho (Ohm*cm)"]
    rt = [r for r in rows if r[1] == "rho_T"]
    assert rt and {r[4] for r in rt} <= {"up", "down", ""}
    rh = [r for r in rows if r[1] == "rho_H"]
    assert all(r[4] == "both" for r in rh)


def test_legacy_names_restore_pre_08_headers(tmp_path):
    env = _export(EX / "resistivity_superconductor.dat", tmp_path / "r", "--legacy-names")
    files = env["data"]["exported"]
    header, rows = _header_and_rows(files["curves"])
    assert header == ["bridge", "curve_type", "held_field_oe", "held_temp_k",
                      "direction", "x", "x_unit", "rho_ohm_cm"]
    assert {r[4] for r in rows} <= {"1", "-1", "0"}          # old integer encoding
    meta = json.loads(pathlib.Path(files["meta"]).read_text(encoding="utf-8"))
    assert meta["legacy_names"] is True
    assert meta["columns"]["curves"]["bridge"]["old_name"] == "bridge"
    env = _export(EX / "ac_susceptibility.dat", tmp_path / "a", "--legacy-names")
    header, _ = _header_and_rows(env["data"]["exported"]["chi"])
    assert header[:5] == ["frequency_hz", "amplitude_oe", "field_oe", "direction", "T"]


def test_acms_and_tto_have_meta_and_capabilities(exports):
    for name in ("ac_susceptibility.dat", "thermal_transport.dat"):
        files = exports[name]["data"]["exported"]
        assert pathlib.Path(files["meta"]).exists()
        assert pathlib.Path(files["capabilities"]).exists()


def test_vsm_t_blocks_and_loops_match_json(tmp_path):
    from cryosweep_core.io.export import export_result
    from cryosweep_core.io.loader import load_dat
    from cryosweep_core.analyzers.mag import VSMAnalyzer
    from cryosweep_core.config import RunConfig
    res = VSMAnalyzer().analyze(load_dat(EX / "magnetization_vsm_multifield.dat"),
                                RunConfig.load())
    out = export_result(res, tmp_path / "v")
    blocks = res.data["t_blocks"]
    assert blocks
    header, rows = _header_and_rows(out["t_blocks"])
    assert len(rows) == sum(len(b["temperature"]) for b in blocks)
    assert "fitted" not in header            # the JSON does not record which block was fitted
    loops = res.data.get("loops") or []
    if loops:
        _h, lrows = _header_and_rows(out["loops"])
        assert len(lrows) == sum(len(L["field_oe"]) for L in loops)


def test_vsm_zero_rows_still_has_header(tmp_path):
    from cryosweep_core.io.export import export_result
    from cryosweep_core.io.export_contract import VSM_POINTS_EMPTY
    from cryosweep_core.result import Result, Provenance
    res = Result(status="gated", data={"probe": "vsm"},
                 provenance=Provenance(file="x.dat", sha256="", app_version=None, config={}))
    out = export_result(res, tmp_path / "g")
    header, rows = _header_and_rows(out["points"])
    assert header == VSM_POINTS_EMPTY and rows == []
    fh, _ = _header_and_rows(out["fit_params"])
    assert fh == ["param", "value", "sigma", "unit"]          # B9: no ladder -> 4 columns


def test_hall_curves_hold_only_json_arrays(tmp_path):
    env = _export(EX / "hall_field_sweeps.dat", tmp_path / "h", "--probe", "hall", "--hall-channel", "1",
                  "--thickness", "0.5", "--thickness-unit", "mm")
    files = env["data"]["exported"]
    header, rows = _header_and_rows(files["curves"])
    assert header == ["temperature (K)", "curve_type", "field (T)", "R (Ohm)"]
    assert not any("sigma" in h for h in header)
    types = {r[1] for r in rows}
    assert types <= {"R_xy_raw", "R_xy_antisym", "R_xx_raw"}
    assert "hall_ahe_down" not in files                       # AHE off -> no file
    pts = env["data"]["points"]
    assert sum(1 for r in rows if r[1] == "R_xy_raw") == sum(len(p["R_xy_raw"]) for p in pts)
    assert sum(1 for r in rows if r[1] == "R_xy_antisym") == sum(len(p["R_asym"]) for p in pts)
    assert sum(1 for r in rows if r[1] == "R_xx_raw") == sum(len(p["R_xx_raw"]) for p in pts)


def test_hall_ahe_down_rows_match_json(tmp_path):
    env = _export(EX / "hall_field_sweeps.dat", tmp_path / "h", "--probe", "hall",
                  "--hall-channel", "1", "--thickness", "0.5", "--thickness-unit", "mm", "--ahe-branch")
    files = env["data"]["exported"]
    downs = [p["ahe"]["down"] for p in env["data"]["points"]
             if p.get("ahe") and p["ahe"].get("down")]
    n = sum(len(d["field_T"]) for d in downs)
    if not n:
        assert "hall_ahe_down" not in files
        return
    header, rows = _header_and_rows(files["hall_ahe_down"])
    assert header == ["temperature (K)", "field (T)", "R_xy_asym (Ohm)", "virgin_derived"]
    assert len(rows) == n


# --- --legacy-names reproduces 0.7 (dfe5b3d) -----------------------------------------------
# fixtures/legacy_names_0_7.json was built from a 0.7 export of all 12 examples (same flags as
# LEGACY_FLAGS) by hashing each CSV's leading bytes ('#' lines + header row) and each meta.json
# value. Hashes only for meta: one example is an anonymized real measurement. The one documented
# exception is meta `source` (the input path), dropped in 0.8 for privacy.
# 2026-11-15 (owner decision): --legacy-names promises 0.7 NAMES and file layout, not 0.7
# analysis results -- a new warning (e.g. the HC low-T window ladder's) or a corrected value
# (the CODATA mu_eff constants) legitimately changes the text. So each CSV is compared by
# STRUCTURE: the header row exactly, whether a '#' block is present, its first (read-hint)
# line, and that every block line is a '# ' comment -- not the warning text inside the block.
# The structure was taken from the then-current --legacy-names export only after every file's
# leading bytes matched the 0.7 hash, so it is 0.7's. Meta `warnings` is checked as a list,
# not by content; every other meta key keeps its 0.7 hash, taken over _canon(value): floats
# rounded to 6 significant figures. The same commit and package versions gave a different
# full-precision hash on CI than locally: last-bit differences in the fitted values between
# machines, and a hash of full-precision floats would pin that. The digests were re-derived only
# after each key's full-precision hash had matched the 0.7 digest on the deriving machine.
# heat_capacity `comparison`: the full-range Debye-Einstein fit (the `full` entries) has flat
# directions (degenerate Einstein terms) that amplify last-bit differences in exp/quad between C
# runtimes to ~2e-5 relative in gamma.full -- measured: Windows, Linux and CI each give a
# different 6th significant figure, and a one-ulp shift of every cp value moves gamma.full by
# 2.3e-5 relative on one machine (its own sigma is ~8 %). So, like `warnings`, the `full` entries
# are checked for keys and type (float or null), and in addition their values against the 0.7
# values stored under the example's "meta_full_fit" (6 significant figures, rel tolerance 1e-3,
# ~40x the measured machine spread; heat_capacity.dat is synthetic, so values may be stored).
# The rest of `comparison` (the low-T fit, identical on all machines) keeps a hash, taken with
# the `full` entries removed; that digest was derived after the full hash had matched the
# 0.7 digest on the deriving machine.
LEGACY_FLAGS = {
    "hall_field_sweeps.dat": ["--probe", "hall", "--hall-channel", "1", "--thickness", "0.5",
                              "--thickness-unit", "mm"],
    "hall_mixed_sweeps.dat": ["--probe", "hall", "--hall-channel", "1", "--thickness", "0.5",
                              "--thickness-unit", "mm", "--ahe-branch"],
    "hall_temperature_dependence.dat": ["--probe", "hall_tdep", "--hall-channel", "1",
                                        "--thickness", "0.5", "--thickness-unit", "mm"]}


def _canon(v):
    """A meta value with every float rounded to 6 significant figures, for hashing."""
    if isinstance(v, float):
        return float(f"{v:.6g}")
    if isinstance(v, dict):
        return {k: _canon(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_canon(x) for x in v]
    return v


def _leading(b):
    keep = []
    for ln in b.splitlines(keepends=True):
        keep.append(ln)
        if not ln.startswith(b"#"):
            break
    return b"".join(keep)


@pytest.mark.parametrize("name", EXAMPLES)
def test_legacy_names_reproduce_0_7_leading_bytes(tmp_path, name):
    import hashlib
    fx = json.loads((ROOT / "tests/core/fixtures/legacy_names_0_7.json").read_text())
    want = fx[pathlib.Path(name).stem]
    stem = tmp_path / pathlib.Path(name).stem
    _export(EX / name, stem, *LEGACY_FLAGS.get(name, []), "--legacy-names")
    for rest, st in want["csv"].items():
        p = pathlib.Path(f"{stem}.{rest}")
        assert p.exists(), f"0.7 wrote {rest}; --legacy-names did not"
        lines = _leading(p.read_bytes()).decode("utf-8").splitlines()
        block = [ln for ln in lines if ln.startswith("#")]
        header = [ln for ln in lines if not ln.startswith("#")]
        assert (header[0] if header else "") == st["header"], f"{name}:{rest} header differs from 0.7"
        assert bool(block) == st["comment_block"], f"{name}:{rest} '#' block presence differs from 0.7"
        if block:
            assert block[0] == st["comment_first_line"], f"{name}:{rest} '#' block opens differently"
            assert all(ln.startswith("# ") for ln in block), f"{name}:{rest} malformed '#' line"
    if want["meta"]:
        meta = json.loads(pathlib.Path(f"{stem}.meta.json").read_text(encoding="utf-8"))
        for k, digest in want["meta"].items():
            assert k in meta, f"{name}: legacy meta lost 0.7 key {k}"
            if k == "warnings":                  # analysis content, not a name: see above
                assert isinstance(meta[k], list), f"{name}: legacy meta warnings is not a list"
                continue
            value = meta[k]
            stored = want.get("meta_full_fit", {}).get(k)
            if stored is not None:               # full-range fit values: see above
                assert set(value) == set(stored), f"{name}: legacy meta[{k}] params differ from 0.7"
                for param, ref in stored.items():
                    full = value[param].get("full", "missing")
                    assert full is None or isinstance(full, float), \
                        f"{name}: legacy meta[{k}][{param}].full is {full!r}, not a float or null"
                    if ref is None:
                        assert full is None, f"{name}: legacy meta[{k}][{param}].full is not null"
                    else:
                        assert full == pytest.approx(ref, rel=1e-3), \
                            f"{name}: legacy meta[{k}][{param}].full = {full} differs from 0.7 ({ref})"
                value = {p: {kk: x for kk, x in d.items() if kk != "full"} for p, d in value.items()}
            got = hashlib.sha256(json.dumps(_canon(value), sort_keys=True).encode()).hexdigest()
            assert got == digest, f"{name}: legacy meta[{k}] differs from 0.7"


def test_direction_labels_come_from_the_json():
    from cryosweep_core.io.export_contract import direction_word, loop_direction_word
    assert loop_direction_word([1, -1]) == "both"
    assert loop_direction_word([1]) == "up" and loop_direction_word([-1]) == "down"
    assert loop_direction_word([]) == "" and loop_direction_word([0]) == ""
    # ACMS/TTO "mixed" = a group the ramp split did not divide: not a measured direction
    assert direction_word("mixed") == ""
    assert direction_word(1) == "up" and direction_word(-1) == "down" and direction_word(0) == ""
    assert direction_word("warming") == "up" and direction_word("cooling") == "down"


def test_one_way_field_sweep_is_not_labelled_both(tmp_path):
    from cryosweep_core.io.export import export_result
    from cryosweep_core.result import Result, Provenance
    curve = {"held_temp_k": 10.0, "direction": 0, "directions": [1], "field": [0.0, 1.0],
             "rho": [1.0, 1.1], "mr_percent_at_max_field": 10.0, "max_abs_field_oe": 1.0,
             "low_confidence": False}
    res = Result(status="ok", data={"probe": "resistivity", "bridges": [
        {"channel": 1, "rho_source": "", "classification": "unknown", "rho_t_curves": [],
         "rho_h_curves": [curve]}]},
        provenance=Provenance(file="x.dat", sha256="", app_version=None, config={}))
    out = export_result(res, tmp_path / "r")
    _h, rows = _header_and_rows(out["curves"])
    assert {r[4] for r in rows} == {"up"}
    _h, mr = _header_and_rows(out["mr_percent"])
    assert mr[0][3] == "up"


def test_hall_tdep_odd_part_columns_declared(tmp_path):
    """KNOWN-ISSUES 57: the hall-tdep odd-part columns (points.csv verdicts and the
    <stem>.odd_part.csv sibling) are declared in the contract registry like every other
    column, and --legacy-names keeps them out of 0.7's points header."""
    from cryosweep_core.io.export_contract import lookup
    args = ["--probe", "hall_tdep", "--hall-channel", "1", "--thickness", "0.5",
            "--thickness-unit", "mm"]
    env = _export(EX / "hall_temperature_dependence.dat", tmp_path / "t", *args)
    files = env["data"]["exported"]
    assert "odd_part" in files
    meta = json.loads(pathlib.Path(files["meta"]).read_text(encoding="utf-8"))
    for table in ("points", "odd_part"):
        header, _rows = _header_and_rows(files[table])
        undeclared = [h for h in header if lookup("hall_tdep", table, h) is None]
        assert not undeclared, f"{table} undeclared columns {undeclared}"
        assert list(meta["columns"][table]) == header
    assert {"odd_linearity", "odd_slope_rel_spread", "pair_flags"} <= set(
        _header_and_rows(files["points"])[0])
    legacy = _export(EX / "hall_temperature_dependence.dat", tmp_path / "l", *args,
                     "--legacy-names")
    lh = _header_and_rows(legacy["data"]["exported"]["points"])[0]
    assert not {"odd_linearity", "odd_slope_rel_spread", "pair_flags"} & set(lh)
