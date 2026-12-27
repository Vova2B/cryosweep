"""Synthetic ferromagnetic Hall loops with KNOWN ordinary and anomalous terms, a small
hysteresis and a linear time drift -- the ground truth for the branch-resolved AHE path.

R_xy(B, t) = (R0/d) B + (rho_AHE/d) m(B) + c B^2 + offset + k (t - t_mid) + noise

with m(B) = tanh((B -+ Bc)/w) on the up/down branches (Bc = coercive field) and tanh(B/w)
on a virgin sweep from the demagnetised state. Two protocols:

* "virgin": 0 -> +Bmax (coarse) -> -Bmax (fine) -> 0 (coarse), the PPMS sequence the
  method was validated on. The first virgin reading is a settling spike (it sits right after
  the temperature change and must be dropped). The positive-field up branch is only ever
  measured as the virgin curve here, so the coercive field cannot be measured.
* "loop": +Bmax -> -Bmax -> +Bmax, a full saturated loop, so both coercive fields are
  measured on true branches.
* "aborted": a virgin sweep and a down sweep abandoned at 0.5 T, then the "virgin" sequence
  resumed from there -- the same field interval measured twice in one direction at one
  temperature (a partial repeat, as on a real file).
* "mirror": the virgin sweep goes to -Bmax (fine), then -Bmax -> +Bmax (fine) -> 0 (coarse).
  The only down sweeps below zero field are the virgin curve and nothing else, so a switch
  on B < 0 was never measured on a true down branch.
* "virgin_fine": the "virgin" sequence with the virgin sweep on the fine mirror grid, the
  same sample measured the standard way (the comparison for "mirror").

Generated into tmp_path by the tests; nothing here is real data.
"""
import numpy as np

R0 = 2.0e-9          # m^3/C  (holes)
RHO_AHE = 5.0e-7     # Ohm*m  (50 uOhm*cm)
THICK_M = 1.0e-4     # m
BC = 0.2             # T, coercive field
W = 0.08             # T, switching width
EVEN = 3.0e-4        # Ohm/T^2, even-in-B (magnetoresistive) admixture
OFFSET = 2.0e-3      # Ohm, misalignment offset
DRIFT = 1.5e-3 / 3600 # Ohm/s (1.5 mOhm/h, the top of the range seen on real data)
NOISE = 2.0e-6       # Ohm
DT = 60.0            # s per reading
SPIKE = 5.0e-2       # Ohm, settling first reading of a virgin sweep
BMAX = 5.0           # T

_HEADER = """[Header]
TITLE,hall_ahe_synth
BYAPP, Resistivity, 2.0, 1.0
INFO, , Sample1 Name
INFO, 1, Sample1 Cross Section
INFO, 1, Sample1 Length
[Data]
"""
_COLS = ("Comment,Time Stamp (sec),Status (code),Temperature (K),Magnetic Field (Oe),"
         "Sample Position (degrees),Bridge 1 Resistivity (Ohm-m),Bridge 2 Resistivity (Ohm-m),"
         "Number of Readings,Bridge 1 Resistance (Ohms),Bridge 2 Resistance (Ohms)\n")


def _sweeps(protocol):
    """[(B array, branch)] in measurement order; branch in {virgin, down, up}."""
    coarse, fine = 0.5, 0.2      # real sequences: coarse virgin/return, fine down
    if protocol == "virgin":
        return [(np.arange(0.0, BMAX + 1e-9, coarse), "virgin"),
                (np.arange(BMAX, -BMAX - 1e-9, -fine), "down"),
                (np.arange(-BMAX, 1e-9, coarse), "up")]
    if protocol == "loop":
        return [(np.arange(BMAX, -BMAX - 1e-9, -fine), "down"),
                (np.arange(-BMAX, BMAX + 1e-9, fine), "up")]
    if protocol == "aborted":
        return [(np.arange(0.0, BMAX + 1e-9, coarse), "virgin"),
                (np.arange(BMAX, 0.5 - 1e-9, -coarse), "down"),
                (np.arange(0.5, BMAX + 1e-9, coarse), "up"),
                (np.arange(BMAX, -BMAX - 1e-9, -fine), "down"),
                (np.arange(-BMAX, 1e-9, coarse), "up")]
    if protocol == "mirror":
        return [(np.arange(0.0, -BMAX - 1e-9, -0.1), "virgin"),
                (np.arange(-BMAX, BMAX + 1e-9, fine), "up"),
                (np.arange(BMAX, -1e-9, -coarse), "down")]
    if protocol == "virgin_fine":
        return [(np.arange(0.0, BMAX + 1e-9, 0.1), "virgin"),
                (np.arange(BMAX, -BMAX - 1e-9, -fine), "down"),
                (np.arange(-BMAX, 1e-9, coarse), "up")]
    raise ValueError(protocol)


def _m(B, branch, bc, w=W):
    if branch == "virgin":
        return np.tanh(B / w)
    return np.tanh((B + bc) / w) if branch == "down" else np.tanh((B - bc) / w)


def loop_rows(T, protocol="virgin", drift=DRIFT, bc=BC, rho_ahe=RHO_AHE, spike=True,
              t0=0.0, seed=0, r0=R0, w=W, glitch=None, noise=NOISE):
    rng = np.random.default_rng(seed)
    parts = []
    for i, (B, branch) in enumerate(_sweeps(protocol)):
        if i > 0:
            B = B[1:]                       # the turning point is read once, not twice
        parts.append((B, branch))
    n = sum(B.size for B, _ in parts)
    t = t0 + DT * np.arange(n)
    t_mid = t.mean()
    rows, j = [], 0
    for B, branch in parts:
        r = (r0 / THICK_M * B + rho_ahe / THICK_M * _m(B, branch, bc, w) + EVEN * B ** 2
             + OFFSET + drift * (t[j:j + B.size] - t_mid)
             + noise * rng.standard_normal(B.size))
        if spike and branch == "virgin":
            r[0] += SPIKE
        if glitch is not None and branch == "down":
            r[int(np.argmin(np.abs(B - glitch[0])))] += glitch[1]
        for b, ts, rr in zip(B, t[j:j + B.size], r):
            rows.append(f",{ts:.1f},,{T:.4f},{b * 1e4:.4f},90.0,{rr:.10e},1.0e-6,25,"
                        f"{rr:.10e},1.0e-6\n")
        j += B.size
    return rows, float(t[-1] + DT)


def _ramp_rows(T_from, T_to, field_T, t0, n=40, hold=20):
    """Temperature change at held field between loops, with a settle hold either side (as
    a PPMS sequence logs it). No Hall reading on these rows."""
    Ts = np.concatenate([np.full(hold, T_from), np.linspace(T_from, T_to, n), np.full(hold, T_to)])
    n = Ts.size
    rows = []
    for k, T in enumerate(Ts):
        rows.append(f",{t0 + DT * k:.1f},,{T:.4f},{field_T * 1e4:.4f},90.0,,1.0e-6,25,,1.0e-6\n")
    return rows, t0 + DT * n


def write_hall_ahe(path, temps=(150.0, 200.0), protocol="virgin", drift=DRIFT, bc=BC,
                   rho_ahe=RHO_AHE, spike=True, r0=R0, w=W, glitch=None, noise=NOISE):
    """r0 overrides the ordinary Hall coefficient: a large |r0| makes the ordinary slope
    comparable to the anomalous step, which is where an estimator that ignores it fails.
    w is the switching width (T); a w wider than the step windows (1 T) is a switch the
    step estimator cannot resolve. glitch=(B, amplitude) adds one outlier reading to the
    down sweep at the field nearest B. noise=0 writes exact (noiseless) readings."""
    lines, t0 = [_HEADER, _COLS], 0.0
    for i, T in enumerate(temps):
        if i:
            ramp, t0 = _ramp_rows(temps[i - 1], T, _sweeps(protocol)[0][0][0], t0)
            lines += ramp
        rows, t0 = loop_rows(T, protocol, drift, bc, rho_ahe, spike, t0, seed=i, r0=r0, w=w, glitch=glitch, noise=noise)
        lines += rows
    with open(path, "w") as f:
        f.writelines(lines)
    return {"R0": r0, "rho_ahe": rho_ahe, "thickness_m": THICK_M, "bc": bc,
            "drift": drift, "slope": r0 / THICK_M, "step_ohm": rho_ahe / THICK_M,
            "remanence_ohm": rho_ahe / THICK_M * np.tanh(bc / w)}
