"""Contact sheets of the style-role variants, for the owner to pick defaults from (O6i step 4).

Dev tool, not shipped. Renders shipped examples (and one synthetic test fixture) through the
real `render_kind` with variants of the role styles, one PNG per role, plus a sheet of kinds
whose role the label guess misses (today vs a declared role). Nothing here changes a default.

    python tools/style_preview.py OUT_DIR

Sheets: tdep_sheet.png, loop_sheet.png, sparse_sheet.png, candidates_sheet.png.
"""
from __future__ import annotations

import io
import pathlib
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cryosweep_core.analyzers.dispatch import analyze_file  # noqa: E402
from cryosweep_core.config import HallCfg, RunConfig  # noqa: E402
from cryosweep_core.io.loader import load_dat  # noqa: E402
from cryosweep_core.plotting import catalog  # noqa: E402
from cryosweep_core.plotting.render import render_kind  # noqa: E402
from cryosweep_core.plotting.spec import GlobalStyle  # noqa: E402
from cryosweep_core.registry import build_default_registry  # noqa: E402

EX = ROOT / "examples"
FX = ROOT / "tests" / "core" / "fixtures"
_REG = build_default_registry()
_CACHE: dict = {}


def _result(path, probe=None):
    key = (str(path), probe)
    if key not in _CACHE:
        cfg = RunConfig.load()
        if probe:   # the examples README settings for the Hall tabs (synthetic geometry)
            cfg = cfg.model_copy(update={"probe_override": probe,
                                         "hall": HallCfg(hall_channel=1, thickness_mm=0.5)})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _CACHE[key] = analyze_file(load_dat(str(path)), cfg, _REG)
    return _CACHE[key]


def _role(base, **kw):
    return base.model_copy(update=kw)


def _style(tdep=None, loop=None, sparse=None, **kw):
    s = GlobalStyle()
    upd = {k: v for k, v in (("tdep", tdep and _role(s.tdep, **tdep)),
                             ("loop", loop and _role(s.loop, **loop)),
                             ("sparse", sparse and _role(s.sparse, **sparse))) if v}
    upd.update(kw)
    return s.model_copy(update=upd)


def _png(result, kind, style, declared=None):
    old = dict(catalog.STYLE_ROLES)
    if declared is not None:
        catalog.STYLE_ROLES[kind] = declared
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fig = render_kind([result], kind, style=style)
        buf = io.BytesIO(); fig.savefig(buf, dpi=110); plt.close(fig)
    finally:
        catalog.STYLE_ROLES.clear(); catalog.STYLE_ROLES.update(old)
    buf.seek(0)
    return plt.imread(buf)


def _sheet(path, title, rows, cols):
    """rows: list of (row_label, [(variant_label, image), ...])."""
    fig, axs = plt.subplots(len(rows), cols, figsize=(4.2 * cols, 3.6 * len(rows)),
                            squeeze=False)
    for i, (rlab, cells) in enumerate(rows):
        for j in range(cols):
            ax = axs[i][j]; ax.axis("off")
            if j < len(cells):
                lab, img = cells[j]
                ax.imshow(img); ax.set_title(f"{rlab}\n{lab}", fontsize=9)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / (3.6 * len(rows))))
    fig.savefig(path, dpi=100); plt.close(fig)
    print("wrote", path)


def tdep_sheet(out):
    cases = [("vsm_moment_t", _result(EX / "magnetization_vsm.dat")),
             ("cp_vs_t", _result(EX / "heat_capacity.dat"))]
    variants = []
    for ms in (5.0, 4.0):
        for bk in (2.0, 1.0):
            for fill in ("open", "filled"):
                lab = f"{ms:g} pt, {bk:g} K bins, {fill}" + ("  [SHIPPED]" if (ms, bk, fill) == (5.0, 2.0, "open") else "")
                variants.append((lab, _style(tdep=dict(marker_size=ms, bin_k=bk, marker_fill=fill))))
    rows = []
    for kind, r in cases:
        for half in (variants[:4], variants[4:]):
            rows.append((kind, [(lab, _png(r, kind, st)) for lab, st in half]))
    # R_H(T) mixes a hollow fallback estimator with the trusted one, so the role leaves the
    # whole axes as drawn (the fill carries meaning): every variant is identical
    r = _result(EX / "hall_mixed_sweeps.dat", "hall_tdep")
    rows.append(("hall_tdep_RH_T (role skipped: fill carries meaning)",
                 [(lab, _png(r, "hall_tdep_RH_T", st)) for lab, st in variants[:4]]))
    _sheet(out / "tdep_sheet.png", "T-dependence role: marker size x bin width x fill", rows, 4)


def loop_sheet(out):
    cases = [("vsm_mh (synthetic fixture, 59/61 pts)", "vsm_mh", _result(FX / "vsm_mh_only_synth.dat")),
             ("hall_rxy_vs_B (159-162 pts)", "hall_rxy_vs_B", _result(EX / "hall_field_sweeps.dat", "hall"))]
    rows = []
    for rlab, kind, r in cases:
        rows.append((rlab, [(f"line {lw:g}" + ("  [SHIPPED]" if lw == 1.0 else ""),
                             _png(r, kind, _style(loop=dict(line_width=lw)))) for lw in (1.0, 0.75)]))
    _sheet(out / "loop_sheet.png", "Loop role (dense field sweeps): line width", rows, 2)


def sparse_sheet(out):
    cases = [("vsm_mh (21-22 pts)", "vsm_mh", _result(EX / "magnetization_vsm_multifield.dat")),
             ("hall_rxy_vs_B (46-52 pts)", "hall_rxy_vs_B", _result(EX / "hall_mixed_sweeps.dat", "hall")),
             ("vsm_mh (synthetic, 59/61 pts: at the threshold)", "vsm_mh", _result(FX / "vsm_mh_only_synth.dat"))]
    rows = []
    for rlab, kind, r in cases:
        cells = []
        for lw in (0.5, 1.0):
            for mx in (60, 120):
                lab = f"4 pt, line {lw:g}, sparse below {mx} pts" + ("  [SHIPPED]" if (lw, mx) == (0.5, 60) else "")
                cells.append((lab, _png(r, kind, _style(sparse=dict(line_width=lw), sparse_max_points=mx))))
        rows.append((rlab, cells))
    _sheet(out / "sparse_sheet.png", "Sparse role (field sweeps < N points): line width x threshold", rows, 4)


def candidates_sheet(out):
    cases = [("hall_asym_vs_B  (x = |B|)", "hall_asym_vs_B", _result(EX / "hall_field_sweeps.dat", "hall"), "field"),
             ("hall_raw_vs_asym  (x = |B|)", "hall_raw_vs_asym", _result(EX / "hall_field_sweeps.dat", "hall"), "field"),
             ("cp_over_t  (x = T^2)", "cp_over_t", _result(EX / "heat_capacity.dat"), "tdep")]
    rows = []
    for rlab, kind, r, cand in cases:
        cells = [("today: no role (label not recognised)", _png(r, kind, GlobalStyle())),
                 (f"if declared '{cand}'" + (" (bins in T^2 units!)" if cand == "tdep" else ""),
                  _png(r, kind, GlobalStyle(), declared=cand))]
        rows.append((rlab, cells))
    _sheet(out / "candidates_sheet.png", "Kinds the label guess misses: today vs a declared role", rows, 2)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = pathlib.Path(argv[0] if argv else "style_preview"); out.mkdir(parents=True, exist_ok=True)
    tdep_sheet(out); loop_sheet(out); sparse_sheet(out); candidates_sheet(out)


if __name__ == "__main__":
    main()
