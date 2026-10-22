"""Exports are written as UTF-8 regardless of the platform's locale encoding.

Found on Windows 11: `cryosweep hall <file> --out ...` failed with
"'charmap' codec can't encode character '\\u03c3'" whenever a run warning contained σ,
because export.py opened every output without an encoding and Windows used the ANSI
codepage (cp1252). The test forces that codepage as the default text encoding so it
reproduces on any OS, not only on a Windows box without PYTHONUTF8=1."""
import ast, builtins, csv, io, json, os, pathlib, subprocess, sys
import pytest
from cryosweep_core.io.loader import load_dat
from cryosweep_core.config import RunConfig
from cryosweep_core.analyzers.hall import HallAnalyzer
from cryosweep_core.io.export import export_result

_REAL_OPEN = io.open
ROOT = pathlib.Path(__file__).resolve().parents[2]


def _cp1252_default_open(file, mode="r", buffering=-1, encoding=None, *a, **k):
    # What a Windows interpreter without UTF-8 mode does: text I/O with no explicit
    # encoding falls back to the ANSI codepage.
    if "b" not in mode and encoding is None:
        encoding = "cp1252"
    return _REAL_OPEN(file, mode, buffering, encoding, *a, **k)


@pytest.fixture
def cp1252_locale(monkeypatch):
    monkeypatch.setattr(io, "open", _cp1252_default_open)          # pathlib.Path.open/write_text
    monkeypatch.setattr(builtins, "open", _cp1252_default_open)


def test_hall_export_with_sigma_warning_under_cp1252(tmp_path, hall_synth_path, cp1252_locale):
    res = HallAnalyzer().analyze(load_dat(hall_synth_path), RunConfig.load(
        hall={"hall_channel": 1, "thickness_mm": 0.1, "longitudinal_channel": 2}))
    warning = "R_H σ withheld: σ ≥ |R_H| at 2.0 K (n < 3 points)"
    res.warnings.append(warning)
    out = export_result(res, str(tmp_path / "hall"), fmt="csv")
    wtxt = pathlib.Path(out["warnings"]).read_bytes().decode("utf-8")
    assert warning in wtxt
    pts = pathlib.Path(out["points"]).read_bytes().decode("utf-8").replace("\r\n", "\n")
    assert f"# {warning}\n" in pts
    rows = list(csv.DictReader(ln for ln in pts.splitlines(keepends=True) if not ln.startswith("#")))
    assert rows and "R_H (m^3/C)" in rows[0]


def test_every_text_writer_in_export_names_an_encoding():
    """Guard for the writers this test cannot reach through a Hall result: every text-mode
    `.open(...)`, `open(...)` and `.write_text(...)` / `.read_text(...)` in the export
    module passes `encoding=` explicitly."""
    src = pathlib.Path(__file__).resolve().parents[2] / "cryosweep_core" / "io" / "export.py"
    missing = []
    for node in ast.walk(ast.parse(src.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
        if name not in {"open", "write_text", "read_text"}:
            continue
        mode = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else ""
        if isinstance(mode, str) and "b" in mode:
            continue
        if not any(kw.arg == "encoding" for kw in node.keywords):
            missing.append(f"line {node.lineno}: {name}")
    assert not missing, missing


def _run_cp1252(*args):
    # A Windows interpreter writing to a pipe: no UTF-8 mode, stdio in the ANSI codepage.
    # PYTHONIOENCODING forces the same codepage on Linux/macOS so the test runs anywhere.
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"}
    return subprocess.run([sys.executable, "-m", "cryosweep_cli", *args],
                          capture_output=True, cwd=ROOT, env=env)


def test_cli_hall_export_succeeds_under_cp1252(tmp_path):
    """The JSON envelope (sigma/rho in field descriptions and warnings) and every export
    must come out as UTF-8 on a cp1252 box, and the run must not degrade to status error."""
    r = _run_cp1252("hall", "examples/hall_field_sweeps.dat", "--hall-channel", "1",
                    "--thickness", "0.5", "--long-channel", "2", "--out", str(tmp_path / "h"))
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    env = json.loads(r.stdout.decode("utf-8"))
    assert env["status"] != "error", env


def test_cli_probes_stdout_is_utf8_under_cp1252():
    r = _run_cp1252("probes")
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    assert json.loads(r.stdout.decode("utf-8"))["probes"]
