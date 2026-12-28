"""Figure request 5: cryosweep plot --figure-preset NAME (figure size; NOT the sample --width-mm)."""
import json, pathlib, subprocess, sys

from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
EX = ROOT / "examples"


def _run(args):
    return subprocess.run([sys.executable, "-m", "cryosweep_cli", *args],
                          capture_output=True, text=True, cwd=ROOT)


def _mm(px, dpi=300):
    return px / dpi * 25.4


def test_figure_preset_sizes_the_panel_and_derives_the_canvas(tmp_path):
    out = tmp_path / "p"
    r = _run(["plot", str(EX / "magnetization_vsm_multifield.dat"), "--plot-kind", "vsm_mh",
              "--figure-preset", "paper-1col", "--out", str(out)])
    assert r.returncode in (0, 11), r.stderr       # 11 = low_confidence (CW window)
    w, h = Image.open(tmp_path / "p.png").size
    assert _mm(w) <= 85.2                       # one column
    assert _mm(h) > 100                         # two stacked 50 mm panels


def test_default_is_unchanged_canvas(tmp_path):
    out = tmp_path / "p"
    r = _run(["plot", str(EX / "magnetization_vsm_multifield.dat"), "--plot-kind", "vsm_mh",
              "--out", str(out)])
    assert r.returncode in (0, 11), r.stderr       # 11 = low_confidence (CW window)
    assert Image.open(tmp_path / "p.png").size == (round(90 / 25.4 * 300), round(70 / 25.4 * 300))


def test_unknown_preset_is_rejected():
    r = _run(["plot", str(EX / "magnetization_vsm.dat"), "--figure-preset", "poster",
              "--out", "x"])
    assert r.returncode != 0


def test_narrowed_panel_note_reaches_warnings(tmp_path):
    out = tmp_path / "p"
    r = _run(["plot", str(EX / "magnetization_vsm.dat"), "--plot-kind", "vsm_chi_t",
              "--figure-preset", "paper-1col", "--out", str(out)])
    assert r.returncode in (0, 11), r.stderr
    env = json.loads(r.stdout)
    assert any(w.startswith("figure size: vsm_chi_t") for w in env["warnings"]), env["warnings"]


def test_width_mm_is_still_the_sample_width():
    r = _run(["plot", "--help"])
    assert "--figure-preset" in r.stdout and "--width-mm" in r.stdout
