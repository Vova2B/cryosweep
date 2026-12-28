#!/usr/bin/env python
"""Figure-size gate (figure request 5): 12 kinds x {paper-1col, report, slide} in panel mode on the
shipped examples. Prints each main panel box (mm), the canvas, the size notes and the smallest
text; writes the PNGs and one contact sheet per preset (1 mm = 3 px) to look at. Exit 1 when a
main panel is off P by more than 3 % (a panel narrowed WITH a note is allowed) or any text is
below 7 pt.

    PYTHONPATH=. python tools/figure_size_probe.py OUTDIR [preset,preset,...]
"""
import functools, pathlib, sys, warnings
warnings.filterwarnings("ignore")
import matplotlib; matplotlib.use("Agg")
import matplotlib.text
from PIL import Image, ImageDraw
from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.io.header import apply_sample_inputs
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting import sizing
from cryosweep_core.plotting.export import save_figure
from cryosweep_core.plotting.render import render_kind
from cryosweep_core.plotting.spec import GlobalStyle, PlotSpec
from cryosweep_core.registry import build_default_registry

out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
EX = pathlib.Path("examples")


@functools.lru_cache(maxsize=None)
def res(name, po=None):
    rt = apply_sample_inputs(load_dat(EX / name), {"molar_mass": 200.0, "mass_mg": 10.0})
    kw = {"probe_override": po, "hall": {"thickness_mm": 0.5, "hall_channel": 1}} if po else {}
    return analyze_file(rt, RunConfig.load(**kw), build_default_registry())


KINDS = [("resistivity_rho_t", "hall_mixed_sweeps.dat", None),
         ("resistivity_mr_pct", "hall_mixed_sweeps.dat", None),
         ("resistivity_mr_pct_t", "hall_mixed_sweeps.dat", None),
         ("hall_asym_vs_B", "hall_field_sweeps.dat", "hall"),
         ("hall_rh_t", "hall_field_sweeps.dat", "hall"),
         ("hall_raw_vs_asym", "hall_field_sweeps.dat", "hall"),
         ("vsm_chi_t", "magnetization_vsm.dat", None),
         ("inverse_chi", "magnetization_vsm.dat", None),
         ("vsm_mh", "magnetization_vsm_multifield.dat", None),
         ("vsm_moment_t", "magnetization_vsm.dat", None),
         ("cp_over_t", "heat_capacity.dat", None),
         ("hc_full_cp_t", "heat_capacity.dat", None)]
PRESETS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["paper-1col", "report", "slide"]
fails = []
for preset in PRESETS:
    p = sizing.PRESETS[preset]
    st = GlobalStyle(size_preset=preset, font_family="Times New Roman")
    files = []
    for kind, name, po in KINDS:
        try:
            fig = render_kind(res(name, po), kind, PlotSpec(), st)
        except Exception as e:
            print(f"{preset:10s} {kind:22s} NOT RENDERED: {e}"); fails.append((preset, kind, "render")); continue
        boxes = sizing.panel_boxes_mm(fig)
        notes = getattr(fig, "_cryosweep_size_notes", [])
        texts = [t for t in fig.findobj(matplotlib.text.Text)
                 if t.get_text().strip() and t.get_visible()]
        small = min((t.get_fontsize(), t.get_text()[:20]) for t in texts)
        okp = all(abs(h - p.panel_h_mm) <= 0.03 * p.panel_h_mm and
                  (abs(w - p.panel_w_mm) <= 0.03 * p.panel_w_mm or any("narrowed" in n for n in notes))
                  for w, h in boxes)
        okt = small[0] >= 7.0
        if not (okp and okt):
            fails.append((preset, kind, "panel" if not okp else "text"))
        cw, ch = fig._cryosweep_canvas_mm
        print(f"{preset:10s} {kind:22s} canvas {cw:6.1f}x{ch:6.1f}  panels "
              + " ".join(f"{w:5.1f}x{h:4.1f}" for w, h in boxes)
              + f"  min text {small[0]:.1f}pt  {'OK' if okp and okt else 'FAIL'}  {'; '.join(notes)}")
        f = save_figure(fig, out / f"{preset}_{kind}.png", st)
        files.append((kind, f, (cw, ch)))
        import matplotlib.pyplot as plt; plt.close(fig)
    # contact sheet at a common mm scale (1 mm = 3 px), so sizes compare by eye
    scale = 3.0 / (300 / 25.4)
    ims = []
    for kind, f, _ in files:
        im = Image.open(f).convert("RGB")
        ims.append((kind, im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))))))
    cols = 4 if preset != "slide" else 3
    rows = [ims[i:i + cols] for i in range(0, len(ims), cols)]
    W = max(sum(im.width + 20 for _, im in r) for r in rows) + 20
    H = sum(max(im.height for _, im in r) + 40 for r in rows) + 40
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    d.text((10, 8), f"panel mode, preset {preset}: P = {p.panel_w_mm:g} x {p.panel_h_mm:g} mm, "
                    f"{p.font_pt:g} pt, cap {p.max_width_mm:g} mm (1 mm = 3 px)", fill="black")
    y = 40
    for r in rows:
        x = 20
        for kind, im in r:
            d.text((x, y - 14), kind, fill="black")
            sheet.paste(im, (x, y)); d.rectangle((x - 1, y - 1, x + im.width, y + im.height), outline="#bbbbbb")
            x += im.width + 20
        y += max(im.height for _, im in r) + 40
    sheet.save(out / f"sheet-{preset}.png")
print("FAILS:", fails)
sys.exit(1 if fails else 0)
