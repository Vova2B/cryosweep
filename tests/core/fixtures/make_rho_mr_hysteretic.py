"""Generate the synthetic magnetoresistance fixtures for the branch-paired odd/even separation
of longitudinal channels (`rho_mr_*_synth.dat`).

Physics (one held temperature, B in tesla, R in ohm):

    R(B, t) = R0 * [1 + mr_even(B)] + odd(B, M) + k * t + noise

* `mr_even(B)` - the true, even magnetoresistance the analysis must recover;
* `odd(B, M) = ALPHA * (R0H * B + RS * M(B))` - Hall pickup of misaligned voltage contacts,
  odd under (B, M) -> (-B, -M) and hysteretic through M;
* M(B) - hysteretic ferromagnet with coercive field HC:
  down branch (+B_max -> -B_max)  M = tanh((B + HC) / W),
  up branch   (-B_max -> +B_max)  M = tanh((B - HC) / W),
  virgin curve (0 -> +B_max)      M = tanh(B / W)  (demagnetised start);
* k - linear time drift.

Files (all channels share one time axis, 90 s per reading):

* `rho_mr_fm_synth.dat` - 40 K, virgin 0 -> +5 T (0.625 T steps), down +5 -> -5 T
  (0.25 T), return -5 -> 0 T (0.625 T): a generic virgin / full-loop / return protocol.
  Bridge 1 = ferromagnet with a negative pickup coefficient (one of the two possible signs;
  with it the raw one-branch MR has the wrong sign)
  and drift; Bridge 2 = non-hysteretic paramagnet, no pickup,
  no drift (legacy and branch-paired MR must agree).
* `rho_mr_novirgin_synth.dat` - Bridge 1 ferromagnet, full loop +5 -> -5 -> +5 T, no virgin
  curve (the run starts at saturation).
* `rho_mr_unipolar_synth.dat` - Bridge 1, 0 -> +5 -> 0 T only: odd/even separation is not
  possible and must be reported as not applicable.
* `rho_mr_nozero_synth.dat` - as the FM file but every field reading is offset by 0.1 T from a
  grid point, so no branch has a reading at |B| <= 50 Oe (the return stops at +0.1 T): rho(0)
  must fall back to a per-branch interpolation to B = 0 and be flagged.
* `rho_mr_dwell_synth.dat` - as the FM file, but the return arrives at B = 0 with a reading at
  +3 Oe and then dwells at 0 T for DWELL_N more readings (field jitter -2, +1, 0 Oe). During the
  dwell the remanent magnetisation of Bridge 1 relaxes (magnetic viscosity,
  M(t) = M_arr * [1 - VISC * ln(1 + n)] after n readings), so its pickup moves; Bridge 2
  (paramagnet) does not relax. The time-reversal mirror of the down branch's zero-field reading
  (taken mid-sweep) is the return's ARRIVAL at 0, not the relaxed dwell reading that happens to
  lie nearest 0 Oe: the two rho(0) baselines differ on Bridge 1 and agree on Bridge 2.
* `rho_mr_noreturn0_synth.dat` - as the FM file, but the return stops at -0.625 T: no return
  reading at or across B = 0, so rho(0) (either baseline) is missing.
* `rho_mr_steep_synth.dat` - Bridge 1 only (Bridge 2 flat): the FM loop plus a hysteretic but
  time-reversal-even domain term that is steep through B = 0 on the down branch,
  steep_down(B) = STEEP_AMP * R0 * tanh(-B / STEEP_W) * exp(-(B / STEEP_B0)^2) and, on the
  return, steep_return(B) = steep_down(-B) (zero at B = 0 and at saturation, so the true even
  rho(0) is still R0). The down branch is offset by STEEP_OFFSET_T (readings at +0.21 and
  -0.04 T bracket 0; the nearest reading, -0.04 T = 400 Oe, is inside the 500 Oe tolerance),
  so the nearest-reading down(0) carries steep_down(-0.04 T) and the interpolated one only the
  chord error - both computable from `steep_down` (the oracle in the tests).

The resistivity column is written in Ohm-m with unset header geometry, so the analyzer's
rho (Ohm*cm) is 100 x the resistance values below; the tests compare ratios.

Ground-truth constants are importable (`from make_rho_mr_hysteretic import ...`) so the
oracles in `tests/core/test_resistivity_mr_symmetrization.py` are computed, not typed.
Run from this directory: `python make_rho_mr_hysteretic.py`.
"""
import pathlib

import numpy as np

T_HELD = 40.0
DT_S = 90.0
R0 = 1.0                # ohm (header geometry unset -> resistivity column == resistance)
MR_SLOPE = -0.0100      # mr_even = MR_SLOPE*|B| -> MR(5 T) = -5 %
ALPHA = -1.0            # pickup sign (negative: raw MR comes out positive)
RS = 0.08               # anomalous pickup amplitude (fraction of R0) -> odd part +-8 %
R0H = 0.001             # ordinary-Hall pickup per tesla (fraction of R0)
HC = 0.3                # T, coercive field
W = 0.1                 # T, reversal width
DRIFT_PER_S = 0.003 / 3600.0   # 0.3 % of R0 per hour
NOISE = 2.0e-5          # fraction of R0
PM_QUAD = 0.002         # paramagnet: mr_even = PM_QUAD*B^2 -> +5 % at 5 T
DWELL_N = 3             # dwell readings at 0 T after the return arrives (dwell file)
DWELL_FIELDS_T = (0.0003, -0.0002, 0.0001, 0.0)   # arrival + dwell jitter (3, -2, 1, 0 Oe)
VISC = 0.05             # remanent relaxation per ln(1 + n) during the dwell (Bridge 1)
STEEP_AMP = 0.25        # steep-file domain term amplitude (fraction of R0)
STEEP_W = 0.5           # T, its tanh width (slope at 0: STEEP_AMP / STEEP_W per T)
STEEP_B0 = 0.3          # T, Gaussian envelope: gone at saturation (drift fit unaffected)
STEEP_OFFSET_T = -0.04  # down-branch grid offset in the steep file
OUT = pathlib.Path(__file__).resolve().parent


def mr_even_fm(B):
    return MR_SLOPE * np.abs(B)


def mr_even_pm(B):
    return PM_QUAD * B ** 2


def _magnetisation(B, branch):
    if branch == "down":
        return np.tanh((B + HC) / W)
    if branch == "up":
        return np.tanh((B - HC) / W)
    return np.tanh(B / W)          # virgin


def _magnetisation_dwell(B, n):
    """Remanent state of the return branch, relaxed for n readings after arriving at 0 T."""
    return _magnetisation(B, "up") * (1.0 - VISC * np.log1p(n))


def steep_down(B):
    """Steep-file domain term on the down branch (fraction of R0); the return carries
    steep_down(-B), its time-reversal mirror."""
    B = np.asarray(B, float)
    return STEEP_AMP * np.tanh(-B / STEEP_W) * np.exp(-(B / STEEP_B0) ** 2)


def _fm(B, branch, t, rng, dwell_n=None):
    M = (_magnetisation(B, branch) if dwell_n is None
         else _magnetisation_dwell(B, dwell_n))
    odd = ALPHA * R0 * (R0H * B + RS * M)
    return (R0 * (1.0 + mr_even_fm(B)) + odd + DRIFT_PER_S * R0 * t
            + NOISE * R0 * rng.standard_normal(B.size))


def _pm(B, t, rng):
    return R0 * (1.0 + mr_even_pm(B)) + NOISE * R0 * rng.standard_normal(B.size)


_HEADER = """[Header]
TITLE,{title}
BYAPP, Resistivity, 2.0, 1.0
INFO, , Sample1 Name
INFO, 1, Sample1 Cross Section
INFO, 1, Sample1 Length
INFO, 1, Sample2 Cross Section
INFO, 1, Sample2 Length
[Data]
Comment,Time Stamp (sec),Status (code),Temperature (K),Magnetic Field (Oe),Sample Position (degrees),Bridge 1 Resistivity (Ohm-m),Bridge 2 Resistivity (Ohm-m),Number of Readings,Bridge 1 Resistance (Ohms),Bridge 2 Resistance (Ohms)
"""


def _write(name, legs, seed, with_pm=True, steep=False):
    """legs = [(fields_T, branch), ...] in time order."""
    rng = np.random.default_rng(seed)
    B = np.concatenate([np.asarray(f, float) for f, _ in legs])
    br = np.concatenate([[b] * len(f) for f, b in legs])
    t = np.arange(B.size) * DT_S
    r1 = np.empty(B.size)
    for b in ("virgin", "down", "up"):
        m = br == b
        if m.any():
            r1[m] = _fm(B[m], b, t[m], rng)
    m = br == "dwell"                       # after the return's arrival: relaxing remanence
    if m.any():
        r1[m] = _fm(B[m], "dwell", t[m], rng, dwell_n=np.arange(1, int(m.sum()) + 1))
    if steep:
        r1 = r1 + R0 * np.where(br == "down", steep_down(B),
                                np.where(br == "up", steep_down(-B), 0.0))
    r2 = _pm(B, t, rng) if with_pm else np.full(B.size, R0)
    Tk = T_HELD + 0.01 * rng.standard_normal(B.size)
    lines = [_HEADER.format(title=name)]
    for ti, Ti, Bi, a, c in zip(t, Tk, B, r1, r2):
        lines.append(f",{ti:.1f},0,{Ti:.4f},{Bi * 1e4:.4f},90.0,{a:.8e},{c:.8e},25,{a:.8e},{c:.8e}\n")
    (OUT / f"{name}.dat").write_text("".join(lines), encoding="utf-8")


def _grid(a, b, step):
    n = int(round(abs(b - a) / step))
    return np.round(np.linspace(a, b, n + 1), 6)


VIRGIN = _grid(0.0, 5.0, 0.625)
DOWN = _grid(4.75, -5.0, 0.25)
RETURN = _grid(-4.375, 0.0, 0.625)
STEEP_DOWN = np.concatenate([np.round(_grid(4.75, -4.75, 0.25) + STEEP_OFFSET_T, 6), [-5.0]])


def main():
    _write("rho_mr_fm_synth", [(VIRGIN, "virgin"), (DOWN, "down"), (RETURN, "up")], seed=11)
    full_up = _grid(-4.375, 5.0, 0.625)
    _write("rho_mr_novirgin_synth",
           [(np.concatenate([[5.0], DOWN]), "down"), (full_up, "up")], seed=12, with_pm=False)
    _write("rho_mr_unipolar_synth",
           [(VIRGIN, "virgin"), (_grid(4.375, 0.0, 0.625), "virgin")], seed=13, with_pm=False)
    off = 0.1
    _write("rho_mr_nozero_synth",
           [(VIRGIN[1:] - off, "virgin"),
            (np.concatenate([_grid(4.85, -4.9, 0.25), [-5.0]]), "down"),
            (_grid(-4.275, 0.1, 0.625), "up")], seed=14)
    # appended last so the files above keep their random streams byte for byte
    _write("rho_mr_dwell_synth",
           [(VIRGIN, "virgin"), (DOWN, "down"),
            (np.concatenate([RETURN[:-1], DWELL_FIELDS_T[:1]]), "up"),
            (np.asarray(DWELL_FIELDS_T[1:1 + DWELL_N]), "dwell")], seed=15)
    _write("rho_mr_noreturn0_synth",
           [(VIRGIN, "virgin"), (DOWN, "down"), (RETURN[:-1], "up")], seed=16)
    _write("rho_mr_steep_synth",
           [(VIRGIN, "virgin"), (STEEP_DOWN, "down"), (RETURN, "up")], seed=17,
           with_pm=False, steep=True)


if __name__ == "__main__":
    main()
