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


def _fm(B, branch, t, rng):
    odd = ALPHA * R0 * (R0H * B + RS * _magnetisation(B, branch))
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


def _write(name, legs, seed, with_pm=True):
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


if __name__ == "__main__":
    main()
