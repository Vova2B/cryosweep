"""Synthetic Hall file with the SAME loop temperatures measured in two series, hours apart.

Synthetic file shape for repeated-measurement handling (two measurement series of one
sample written into one file):

* series 1 is a loop sequence on cooling, one loop per held temperature; series 2 repeats
  (some of) the same temperatures after a long pause -- here 12 h with no rows at all -- at a
  different excitation, so its offset and Hall slope differ;
* optionally, a short block of bad first-contact rows at the first temperature, followed by
  the same long pause before series 1 starts;
* between the loops of one series there are no temperature-ramp rows, only a short pause with
  no rows.

Loop patterns (a "loop" is the sweep sequence measured at one held temperature):

* "virgin":     0 -> +B, +B -> -B, -B -> 0
* "no_virgin":  +B -> -B, -B -> +B
* "unipolar":   0 -> +B, +B -> 0             (no negative field: no antisymmetrisation)
* "pos_half" / "neg_half": 0 -> +B / 0 -> -B (one half of a loop)

`pattern` may also be a tuple with one pattern per series.

Both bridges carry a Hall-like signal (bridge 2 at a different slope) so the analysis can be
run on either channel. Nothing here is derived from a measured file.
"""
import numpy as np

B_MAX_T = 5.0
STEP_T = 0.25
DT_S = 20.0                    # one reading every 20 s
PAUSE_S = 900.0                # row-free pause between the loops of one series (> 600 s)
GAP_S = 12 * 3600.0            # row-free pause between the series

# per-series truth: slope (Ohm/T) of bridge 1, even offset (Ohm); bridge 2 = BRIDGE2_FACTOR x
SERIES = ({"slope": 4.0e-4, "offset": 1.0e-3},
          {"slope": 9.0e-4, "offset": 6.0e-3})
BRIDGE2_FACTOR = -0.5
NOISE_OHM = 2.0e-6
BAD_ROW_OFFSET_OHM = 40.0      # first-contact rows: a reading, but of nothing physical

_HEADER = """[Header]
TITLE,hall_repeat_loops_synth
BYAPP, Resistivity, 2.0, 1.0
INFO, , Sample1 Name
INFO, 1, Sample1 Cross Section
INFO, 1, Sample1 Length
[Data]
"""

_COLS = ("Comment,Time Stamp (sec),Status (code),Temperature (K),Magnetic Field (Oe),"
         "Sample Position (degrees),Bridge 1 Resistivity (Ohm-m),Bridge 2 Resistivity (Ohm-m),"
         "Number of Readings,Bridge 1 Resistance (Ohms),Bridge 2 Resistance (Ohms)\n")


def _ramp(a, b, step=STEP_T):
    n = int(round(abs(b - a) / step)) + 1
    return np.linspace(a, b, n)


def loop_fields(pattern="virgin", b_max=B_MAX_T):
    """Field values (tesla) of one loop, in measurement order; turnaround readings are not
    repeated."""
    if pattern == "virgin":
        legs = [_ramp(0.0, b_max), _ramp(b_max, -b_max), _ramp(-b_max, 0.0)]
    elif pattern == "no_virgin":
        legs = [_ramp(b_max, -b_max), _ramp(-b_max, b_max)]
    elif pattern == "unipolar":
        legs = [_ramp(0.0, b_max), _ramp(b_max, 0.0)]
    elif pattern == "pos_half":
        legs = [_ramp(0.0, b_max)]
    elif pattern == "neg_half":
        legs = [_ramp(0.0, -b_max)]
    else:
        raise ValueError(pattern)
    out = [legs[0]] + [leg[1:] for leg in legs[1:]]
    return np.concatenate(out)


def write_hall_repeat_loops(path, series_temps=((300.0, 200.0, 100.0), (300.0, 200.0, 100.0)),
                            pattern="virgin", lead_bad_rows=0, gap_s=GAP_S, pause_s=PAUSE_S,
                            series=SERIES, seed=0, time_column=True):
    """Write the file; return the ground truth.

    series_temps: one tuple of held temperatures per series, in measurement order.
    lead_bad_rows: number of bad first-contact rows at series_temps[0][0] before the first
        series (0 = none). They ramp the field up part of the way, and
        sit `gap_s` before series 1.
    gap_s: row-free pause before each series after the first (and after the bad rows).
    pause_s: row-free pause between loops inside a series.
    time_column: False writes 0 in every Time Stamp cell (no timing information).
    series: per-series {"slope", "offset"[, "excitation_ua"]}; an "excitation_ua" in any
        series adds Bridge 1/2 Excitation (uA) columns.
    """
    rng = np.random.default_rng(seed)
    with_exc = any("excitation_ua" in s for s in series)
    cols = (_COLS.rstrip("\n") + ",Bridge 1 Excitation (uA),Bridge 2 Excitation (uA)\n"
            if with_exc else _COLS)
    lines = [_HEADER, cols]
    t = 0.0
    truth = {"series": [], "lead_bad": None, "pattern": pattern}
    exc_now = [series[0].get("excitation_ua", 0.0)]

    def row(t_s, T, B, r1, r2):
        ts = t_s if time_column else 0.0
        tail = f",{exc_now[0]:.3f},{exc_now[0]:.3f}" if with_exc else ""
        return (f",{ts:.2f},,{T + 0.005 * rng.standard_normal():.4f},{B * 1e4:.4f},90.0,"
                f"{r1:.8e},{r2:.8e},25,{r1:.8e},{r2:.8e}{tail}\n")

    if lead_bad_rows:
        T0 = series_temps[0][0]
        ramp_up = np.linspace(0.0, 0.6 * B_MAX_T, lead_bad_rows)
        t_first = t
        for B in ramp_up:
            r = BAD_ROW_OFFSET_OHM * (1.0 + 0.3 * rng.standard_normal())
            lines.append(row(t, T0, B, r, r))
            t += DT_S
        truth["lead_bad"] = {"temperature": T0, "n_rows": lead_bad_rows,
                             "t_start_h": t_first / 3600.0}
        t += gap_s - DT_S
    for k, temps in enumerate(series_temps):
        if k > 0:
            t += gap_s - pause_s
        par = series[k % len(series)]
        exc_now[0] = par.get("excitation_ua", 0.0)
        pat = pattern if isinstance(pattern, str) else pattern[k]
        loops = []
        for T in temps:
            t_start = t
            for B in loop_fields(pat):
                r1 = par["slope"] * B + par["offset"] + NOISE_OHM * rng.standard_normal()
                r2 = (BRIDGE2_FACTOR * par["slope"] * B + 2.0 * par["offset"]
                      + NOISE_OHM * rng.standard_normal())
                lines.append(row(t, T, B, r1, r2))
                t += DT_S
            loops.append({"temperature": T, "t_start_h": t_start / 3600.0})
            t += pause_s - DT_S
        truth["series"].append({"slope": par["slope"], "offset": par["offset"],
                                "slope_ch2": BRIDGE2_FACTOR * par["slope"], "loops": loops})
    with open(path, "w") as f:
        f.writelines(lines)
    return truth


if __name__ == "__main__":
    import pathlib, tempfile
    p = pathlib.Path(tempfile.gettempdir()) / "hall_repeat_loops_synth.dat"
    print(p, write_hall_repeat_loops(p, lead_bad_rows=10))
