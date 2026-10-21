# tests/core/fixtures/make_rho_units.py
"""Generate unit twins: one measurement written once in Ohm-m and once in Ohm-cm.

Quantum Design MultiVu writes the resistivity and per-row std-dev columns in whatever unit
the sample was configured with (`INFO, Ohm-cm, SampleN Units`): `Bridge N Resistivity
(Ohm-cm)` / `Bridge N Std. Dev. (Ohm-cm)` as readily as the `(Ohm-m)` spelling. A twin
pair differs ONLY in that unit -- the Ohm-cm cells are the Ohm-m cells x 100 -- so every
physical result (rho in Ohm*cm, rho_xx in Ohm*m, mobility, instrument sigma) must come out
identical from both. The resistance columns (Ohm) are the same in both files.

Files written:

  rho_units_ohm_m_synth.dat / rho_units_ohm_cm_synth.dat
      Field-sweep Hall + longitudinal file. Two +-2 T field loops (10 K, 50 K) with ramp
      separators at 2 T, then a zero-field warming ramp 60 -> 300 K.
        ch1 (Hall):  R1 = 1e-3 + 5e-4*B + 2e-7*sin(H/1300)   (Ohm)
                     rho1 = R1 / RATIO_OHM_M                  (Ohm-m)
                     std1 = SD1_OHM_M                         (Ohm-m)  -> sigma_R = 1e-8 Ohm
        ch2 (long.): R2 = 1e-3 * (1 + T/100)                  (Ohm)
                     rho2 = R2 / RATIO_OHM_M                  (Ohm-m)   rho2(300 K) = 4e-6 Ohm-m
                     std2 = SD2_OHM_M                         (Ohm-m)       = 4e-4 Ohm*cm
  hall_tdep_std_ohm_cm_synth.dat
      hall_tdep_std_synth.dat (make_hall_tdep_std.py) re-labelled Ohm-cm, its resistivity
      and std cells x 100. Its Ohm-m twin is the committed hall_tdep_std_synth.dat.
  rho_units_unrecognized_synth.dat
      The Ohm-m twin with its resistivity/std columns labelled `(Ohm-in)`, a unit the reader
      does not know: rho must come from R + user geometry or gate.
  rho_resistance_only_synth.dat
      The same rows with only the `Bridge N Resistance (Ohms)` columns.
      Geometry that reproduces the Ohm-m column exactly: A/L = 1 mm (RATIO_OHM_M = 1000 /m),
      e.g. width 1 mm x thickness 0.5 mm (A = 0.5 mm^2), length 0.5 mm.
  tto_ohm_cm_synth.dat
      tto_synth.dat with `Resistivity (Ohm-m)` relabelled `(Ohm-cm)`, its rho and rho-std cells
      x 100.
"""
import pathlib

import numpy as np

from make_hall_tdep import FIELDS_OE, TEMPS, TEMPS_EXT, _EXTENDED, rxy, rxx, rho2
from make_hall_tdep_std import RATIO, STD_OHM_M

RATIO_OHM_M = 1000.0      # R / rho[Ohm-m]: constant -> passes the instrument-sigma ratio gate
SD1_OHM_M = 1e-11         # ch1 per-row std (Ohm-m) -> sigma_R = 1e-8 Ohm
SD2_OHM_M = 1e-10         # ch2 per-row std (Ohm-m)
SCALE = {"Ohm-m": 1.0, "Ohm-cm": 100.0}   # Ohm-m value -> cell value in that unit


def _header(unit, name):
    lines = ["[Header]", "TITLE, default name", "BYAPP, Resistivity, 2.1, 1.0",
             f"INFO, {name}, SAMPLE"]
    for ch in (1, 2):
        lines += [f"INFO, 1, Sample{ch} Cross Section", f"INFO, 1, Sample{ch} Length",
                  f"INFO, {unit}, Sample{ch} Units"]
    return "\n".join(lines + ["[Data]", ""])


def _r1(B_oe):
    return 1e-3 + 5e-4 * (B_oe / 1e4) + 2e-7 * np.sin(B_oe / 1300.0)


def _r2(T):
    return 1e-3 * (1.0 + T / 100.0)


def rows_field_sweeps():
    """(T, B_oe) pairs: two field loops with ramp separators, then a zero-field ramp."""
    out = []
    for T in (10.0, 50.0):
        out += [(T, b) for b in np.arange(-20000.0, 20000.1, 250.0)]
        out += [(t, 20000.0) for t in np.arange(T + 1, T + 40, 2.0)]
    out += [(t, 0.0) for t in np.arange(60.0, 300.1, 2.0)]
    return out


def write_field_sweeps(path, unit, label=None, resistance_only=False):
    """label: the unit as WRITTEN in the column names (default = unit). A label the reader
    does not recognise (e.g. 'Ohm-in') keeps the Ohm-m cell values. resistance_only drops
    the resistivity and std columns altogether."""
    s = SCALE.get(unit, 1.0)
    lab = label or unit
    if resistance_only:
        cols = ("Temperature (K),Magnetic Field (Oe),"
                "Bridge 1 Resistance (Ohms),Bridge 2 Resistance (Ohms)")
    else:
        cols = ("Temperature (K),Magnetic Field (Oe),"
                f"Bridge 1 Resistivity ({lab}),Bridge 1 Std. Dev. ({lab}),"
                f"Bridge 2 Resistivity ({lab}),Bridge 2 Std. Dev. ({lab}),"
                "Bridge 1 Resistance (Ohms),Bridge 2 Resistance (Ohms)")
    rows = [cols]
    for T, B in rows_field_sweeps():
        r1, r2 = _r1(B), _r2(T)
        if resistance_only:
            rows.append(f"{T:.4f},{B:.1f},{r1:.10e},{r2:.10e}")
        else:
            rows.append(f"{T:.4f},{B:.1f},{r1 / RATIO_OHM_M * s:.10e},{SD1_OHM_M * s:.10e},"
                        f"{r2 / RATIO_OHM_M * s:.10e},{SD2_OHM_M * s:.10e},{r1:.10e},{r2:.10e}")
    pathlib.Path(path).write_text(_header(lab, "rho_units_synth") + "\n".join(rows) + "\n")


def write_tto_ohm_cm(src, dst):
    """tto_synth.dat with its `Resistivity (Ohm-m)` / `Resist Std.Dev.` cells x 100 and the
    resistivity column relabelled `Resistivity (Ohm-cm)`. Everything else byte-identical."""
    lines = pathlib.Path(src).read_text(encoding="latin-1").splitlines()
    i = lines.index("[Data]")
    cols = lines[i + 1].split(",")
    j_rho, j_sd = cols.index("Resistivity (Ohm-m)"), cols.index("Resist Std.Dev.")
    cols[j_rho] = "Resistivity (Ohm-cm)"
    out = lines[:i + 1] + [",".join(cols)]
    for line in lines[i + 2:]:
        c = line.split(",")
        for j in (j_rho, j_sd):
            if j < len(c) and c[j].strip():
                c[j] = f"{float(c[j]) * 100.0:.8e}"
        out.append(",".join(c))
    pathlib.Path(dst).write_text("\n".join(out) + "\n", encoding="latin-1")


def write_tdep_ohm_cm(path):
    """hall_tdep_std_synth.dat, row for row, in Ohm-cm."""
    s = SCALE["Ohm-cm"]
    rows = ["Temperature (K),Magnetic Field (Oe),Bridge 1 Resistance (Ohms),"
            "Bridge 1 Resistivity (Ohm-cm),Bridge 1 Std. Dev. (Ohm-cm),"
            "Bridge 2 Resistance (Ohms),Bridge 2 Resistivity (Ohm-cm)"]
    for B_oe in FIELDS_OE:
        temps = TEMPS_EXT if B_oe in _EXTENDED else TEMPS
        for T in temps:
            r1 = rxy(T, B_oe)
            rows.append(f"{T:.4f},{B_oe:.1f},{r1:.10e},{r1 / RATIO * s:.10e},"
                        f"{STD_OHM_M * s:.10e},{rxx(T):.10e},{rho2(T) * s:.10e}")
    hdr = "[Header]\nBYAPP, Resistivity\nINFO, hall_tdep_synth, SAMPLE\n[Data]\n"
    pathlib.Path(path).write_text(hdr + "\n".join(rows) + "\n")


def main():
    here = pathlib.Path(__file__).parent
    write_field_sweeps(here / "rho_units_ohm_m_synth.dat", "Ohm-m")
    write_field_sweeps(here / "rho_units_ohm_cm_synth.dat", "Ohm-cm")
    write_tdep_ohm_cm(here / "hall_tdep_std_ohm_cm_synth.dat")
    write_field_sweeps(here / "rho_units_unrecognized_synth.dat", "Ohm-m", label="Ohm-in")
    write_field_sweeps(here / "rho_resistance_only_synth.dat", "Ohm-m", resistance_only=True)
    write_tto_ohm_cm(here / "tto_synth.dat", here / "tto_ohm_cm_synth.dat")
    print("wrote rho_units_{ohm_m,ohm_cm,unrecognized}_synth.dat, rho_resistance_only_synth.dat, "
          "hall_tdep_std_ohm_cm_synth.dat, tto_ohm_cm_synth.dat")


if __name__ == "__main__":
    main()
