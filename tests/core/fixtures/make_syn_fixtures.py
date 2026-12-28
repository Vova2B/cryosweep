"""Generate the synthetic oracle fixtures `syn_*.dat` and their truth files.

Every fixture is a QD MultiVu-format file built from a physical model with generic parameters
(the `PARAMS` table: one entry per constant, each tagged with the physical role it plays). The
truth file next to it holds the model parameters, every injected event and the expected result
of the analyses, computed from the noiseless model -- never by running cryosweep. Tests then
assert against the truth (`tests/core/test_syn_fixtures.py` and the per-feature tests).

Models
------
* Magnetisation: Weiss mean field for S = 1/2. m_eq(B, T) solves m = tanh((T_C m + b)/T) with
  b = mu_B B / k_B; continuous through T_C, |m| <= 1, beta = 1/2, theta = T_C. Below T_C the
  loop branches are m_eq(|B|, T) tanh((B +- H_c(T))/w(T)) with H_c = H_c0 (1-t)^{3/2} and
  w = w0 (1-t)^{1/2} (t = T/T_C), so both vanish at T_C and the branches join m_eq(B, T).
  The virgin branch starts at m = 0 and joins the up branch above H_c.
* Longitudinal resistivity: rho0 + a_ph T^5/(T^4 + T_ph^4) (phonons: linear at high T, a T^5
  plateau at low T, so rho(T -> 0) = rho0 and RRR = rho(300 K)/rho0 is a physical number) +
  rho_sd (1 - m_eq^2) (spin disorder) + a small domain term rho_dw (1 - (m_branch/m_eq)^2)
  (the butterfly) - a negative MR peaking at T_C + a positive orbital MR at low T.
  R_xx = rho L/A + eps R_xy (contact misalignment pickup).
* Hall: R_xy = (R0 B + rho_AHE m_branch)/d + c_even.
* Readings: per-loop drift (linear; one quadratic loop that a linear correction cannot
  remove), Gaussian noise clipped at 2.5 sigma (asserted negatives keep a margin), thermal lag
  at chosen loop starts (the sample relaxes to the setpoint while the thermometer already reads
  it), excitation limited by compliance through a rising contact resistance, mixed currents, a
  collapsed-current block, injected jumps.
* VSM: mass M_s m + chi_dia B, quadrature proportional to the moment while attached; after a
  collapse the moment sits at a floor and the quadrature jumps; a transient dip; an orientation
  change after which the easy-axis projection and a hard-axis (Stoner-Wohlfarth, linear below
  H_K) part are measured.

Truth labels that need a detection threshold use the spec's margin: a positive is asserted
only where the noiseless signal is >= `margin_sigma` times the channel noise; below that the
label says `undetectable` (thermal lag per channel) or `False` (butterfly).

Determinism: see `_synth_io.py`. This module uses only the allowed operations; the lint in
`test_syn_fixtures.py` enforces it, and that no float constant appears outside `PARAMS` or
`ROOT_CONSTS`.

    python tests/core/fixtures/make_syn_fixtures.py            # (re)write fixtures + truth + manifest
    python tests/core/fixtures/make_syn_fixtures.py --check    # regenerate in memory, compare all bytes
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from _synth_io import Rng, exp_, fmt, fmt_fixed, ipow, pow_real, tanh_, write_lf  # noqa: E402

GENERATOR_VERSION = 2
MAX_BYTES = 400_000
MAX_SET_BYTES = 1_500_000

#: every numeric constant of the fixtures: name -> (role, value, unit). The role names what the
#: value is physically, so a local check can compare like with like; "none" marks a constant
#: with no physical counterpart (noise levels, seeds, shape widths) -- the local guard accepts
#: a "none" only for names on its own list.
PARAMS = {
    # physical constant
    "mu_B_over_k_B": ("constant", 0.6717138, "K/T"),
    "emu_per_mol_per_mu_B": ("constant", 5584.9, "emu/mol"),
    "e_charge": ("constant", 1.602176634e-19, "C"),
    # sample A (Hall bar and MR bar of one material)
    "A_T_C": ("T_C", 95.0, "K"),
    "A_H_c0": ("H_c_zero_T", 1.25, "T"),
    "A_w0": ("none", 0.08, "T"),
    "A_R0": ("R0", 2.0e-10, "m3/C"),
    "A_rho_AHE": ("rho_AHE", 1.2e-9, "Ohm*m"),
    "A_d": ("hall_thickness", 2.0e-4, "m"),
    "A_rho0": ("rho0", 20.0e-6, "Ohm*cm"),
    "A_a_ph": ("a_ph", 0.09e-6, "Ohm*cm/K"),
    "A_rho_sd": ("rho_sd", 5.0e-6, "Ohm*cm"),
    "A_rho_dw_frac": ("none", 0.005, "1"),
    "A_mr_peak": ("none", 0.008, "1"),
    "A_mr_ref_field": ("none", 3.0, "T"),
    "A_mr_width": ("none", 25.0, "K"),
    "A_orb": ("none", 0.002, "1/T2"),
    "A_orb_T": ("none", 20.0, "K"),
    "A_eps_odd": ("none", 0.04, "1"),
    "A_eps_ref": ("none", 0.01, "1"),
    "A_c_even": ("none", 3.0e-6, "Ohm"),
    "A_area_mm2": ("cross_section", 0.20, "mm2"),
    "A_length_mm": ("L", 1.50, "mm"),
    "A_ref_area_mm2": ("cross_section", 0.30, "mm2"),
    "A_ref_length_mm": ("L", 1.80, "mm"),
    # sample B (second composition)
    "B_T_C": ("T_C", 65.0, "K"),
    "B_H_c0": ("H_c_zero_T", 0.35, "T"),
    "B_w0": ("none", 0.05, "T"),
    "B_R0": ("R0", -1.2e-10, "m3/C"),
    "B_rho_AHE": ("rho_AHE", 2.4e-10, "Ohm*m"),
    "B_d": ("hall_thickness", 2.0e-4, "m"),
    "B_rho0": ("rho0", 35.0e-6, "Ohm*cm"),
    "B_a_ph": ("a_ph", 0.07e-6, "Ohm*cm/K"),
    "B_rho_sd": ("rho_sd", 3.0e-6, "Ohm*cm"),
    # sample F (thin film)
    "F_T_C": ("T_C", 45.0, "K"),
    "F_H_c0": ("H_c_zero_T", 0.01432, "T"),
    "F_w0": ("none", 0.003, "T"),
    "F_R0": ("R0", 2.0e-10, "m3/C"),
    "F_rho_AHE": ("rho_AHE", 6.0e-10, "Ohm*m"),
    "F_d": ("hall_thickness", 5.0e-8, "m"),
    "F_rho0": ("rho0", 300.0e-6, "Ohm*cm"),
    "F_a_ph": ("a_ph", 0.05e-6, "Ohm*cm/K"),
    "F_rho_sd": ("rho_sd", 3.0e-6, "Ohm*cm"),
    "F_area_mm2": ("cross_section", 5.0e-5, "mm2"),
    "F_length_mm": ("L", 2.0, "mm"),
    # phonon plateau temperature (all transport samples)
    "T_ph": ("none", 30.0, "K"),
    # sample V (magnetometry)
    "V_T_C": ("T_C", 100.0, "K"),
    "V_M_s": ("M_s", 1.0, "mu_B/f.u."),
    "V_H_c0": ("H_c_zero_T", 2.0, "T"),
    "V_w0": ("none", 0.1, "T"),
    "V_mass_mg": ("mass", 7.5, "mg"),
    "V_molar_mass": ("molar_weight", 300.0, "g/mol"),
    "V_chi_dia": ("chi_dia", -2.0e-7, "emu/(g*Oe)"),
    "V_q_att": ("none", 0.002, "1"),
    "V_q_det": ("none", 0.8, "1"),
    "V_floor_frac": ("none", 1.0e-3, "1"),
    "V_dip_frac": ("none", 0.6, "1"),
    "V_dip_n": ("none", 4, "readings"),
    "V_orient_cos": ("none", 0.3420, "1"),
    "V_orient_sin": ("none", 0.9397, "1"),
    "V_H_K": ("H_K", 8.0, "T"),
    "V_asym_frac": ("none", 0.02, "1"),
    # fields
    "tr_B_max": ("transport_field_limit", 3.5, "T"),
    "tr_step_coarse": ("field_step", 0.35, "T"),
    "tr_step_fine": ("field_step", 0.12, "T"),
    "tr_grid_offset": ("field_step", 0.04, "T"),
    "tr_ramp_field": ("fixed_field", 0.35, "T"),
    "tr_approach_step": ("field_step", 0.45, "T"),
    "tr_start_field": ("fixed_field", 1.2, "T"),
    "film_B_max": ("transport_field_limit", 0.5, "T"),
    "film_step_fine": ("field_step", 0.002, "T"),
    "film_step_coarse": ("field_step", 0.025, "T"),
    "film_fine_range": ("none", 0.05, "T"),
    "vsm_B_max": ("vsm_field_limit", 4.5, "T"),
    "vsm_step": ("field_step", 0.035, "T"),
    "vsm_mt_field": ("fixed_field", 0.3, "T"),
    # excitation and contacts
    "I_set": ("excitation", 1300.0, "uA"),
    "I_mixed": ("excitation", 300.0, "uA"),
    "I_collapsed": ("excitation", 0.02, "uA"),
    "V_collapsed": ("none", 2.0e-6, "V"),
    "R_contact": ("none", 5.0, "Ohm"),
    "R_contact_high": ("none", 8.0, "Ohm"),
    "V_compliance": ("none", 8.4e-3, "V"),
    "n_readings": ("readings_per_point", 12, "1"),
    # setpoints
    "A_setpoints": ("setpoint", (163.0, 128.0, 108.0, 93.0, 89.0, 81.0, 63.0, 36.0, 17.0, 4.3), "K"),
    "B_setpoints": ("setpoint", (133.0, 74.0, 57.0, 54.0, 41.0, 23.0, 2.3), "K"),
    "F_setpoints": ("setpoint", (58.0, 31.0, 5.3), "K"),
    "V_setpoints": ("setpoint", (61.0, 77.0, 21.0, 5.6), "K"),
    "mt_T_high": ("ramp_end", 300.0, "K"),
    "mt_T_low": ("ramp_end", 180.0, "K"),
    "mt_loss_T_high": ("event_T", 60.0, "K"),
    # timing
    "dt_loop": ("reading_interval", 7.0, "s"),
    "dt_ramp": ("reading_interval", 45.0, "s"),
    "dt_transit": ("reading_interval", 30.0, "s"),
    "dt_vsm": ("reading_interval", 3.5, "s"),
    "ramp_rate": ("ramp_rate", 1.3, "K/min"),
    "n_transit": ("none", 5, "readings"),
    "lag_dT": ("none", 1.5, "K"),
    "lag_dT_hall": ("none", 3.0, "K"),
    "lag_tau": ("none", 90.0, "s"),
    "gap_leading": ("gap", 1.7, "h"),
    "gap_series": ("gap", 14.0, "h"),
    "gap_instances": ("gap", 0.75, "h"),
    "gap_vsm": ("gap", 18.0, "h"),
    # drift (Ohm per hour; Ohm per hour^2 for the quadratic loop)
    "drift_small": ("none", 2.0e-8, "Ohm/h"),
    "drift_large": ("none", 3.0e-5, "Ohm/h"),
    "drift_quad": ("none", 3.0e-4, "Ohm/h2"),
    "drift_hall": ("none", 1.0e-6, "Ohm/h"),
    # noise
    "sig_long": ("none", 2.0e-8, "Ohm"),
    "sig_hall": ("none", 2.0e-8, "Ohm"),
    "sig_film_long": ("none", 2.0e-5, "Ohm"),
    "sig_film_hall": ("none", 2.0e-6, "Ohm"),
    "sig_T": ("none", 0.002, "K"),
    "sig_M": ("none", 2.0e-8, "emu"),
    "noise_clip": ("none", 2.5, "sigma"),
    "margin_sigma": ("none", 10.0, "sigma"),
    "rrr_k": ("none", 5, "1"),
    "ramp_hold_n": ("none", 36, "readings"),
    "spurious_step": ("none", 3.0, "sigma"),
    "spurious_field": ("none", 0.7, "T"),
    "jump_size": ("none", 30.0, "sigma"),
    "approach_T_offsets": ("none", (6.0, 4.5, 3.2, 2.0, 1.0, 0.2, 0.1, 0.04), "K"),
    "approach_settled": ("none", 3, "readings"),
    "collapse_field": ("none", 2.6, "T"),
    # truth windows (documented model inputs, not runs of cryosweep)
    "ahe_window_frac": ("none", 0.6, "1"),
    "hf_window_frac": ("none", 0.8, "1"),
    "mr_ref_dT": ("none", 1.0, "K"),
}


#: how close an analysis must come to the truth: fitted values within k sigma of their own fit
#: uncertainty, or a stated bound (spec: integer and label outcomes exact). The RRR bound is
#: derived per fixture from the endpoint span (truth `rrr.rel_tol`), not set here.
TOLERANCES = {"R_H_k_sigma": 4.0, "mr_even_abs_percent": 0.01, "curie_weiss_k_sigma": 4.0}


def P(name):
    return PARAMS[name][1]


ROOT_CONSTS = {"s_per_h": 3600.0, "s_per_min": 60.0, "oe_per_t": 1.0e4, "mg_per_g": 1000.0,
               "cm_per_mm": 0.1, "cm2_per_mm2": 0.01, "grid_eps": 1.0e-9,
               "ohm_cm_per_ohm_m": 100.0, "percent": 100.0, "bisect_steps": 60,
               "m_floor": 1.0e-12, "hc_exp": 1.5, "w_exp": 0.5, "beta_mean_field": 0.5,
               "curie_dof": 3.0, "uA_per_A": 1.0e6, "three_sigma": 3.0}


def C(name):
    return ROOT_CONSTS[name]


# ---- magnetisation --------------------------------------------------------------------------
def m_eq(B, T, T_C):
    """Weiss mean field, S = 1/2: the root of m = tanh((T_C m + b)/T), b = mu_B |B| / k_B,
    signed like B. Fixed-step bisection, so the result is bit-reproducible."""
    b = P("mu_B_over_k_B") * abs(B)
    if T >= T_C and b == 0.0:
        return 0.0
    lo, hi = C("m_floor"), 1.0
    if b > 0.0 or T >= T_C:
        lo = 0.0
    for _ in range(C("bisect_steps")):
        mid = 0.5 * (lo + hi)
        if mid - tanh_((T_C * mid + b) / T) < 0.0:
            lo = mid
        else:
            hi = mid
    m = 0.5 * (lo + hi)
    return m if B >= 0.0 else -m


def hc_w(sample, T):
    T_C = P(sample + "_T_C")
    if T >= T_C:
        return 0.0, 0.0
    t1 = 1.0 - T / T_C
    return (P(sample + "_H_c0") * pow_real(t1, C("hc_exp")),
            P(sample + "_w0") * pow_real(t1, C("w_exp")))


def m_branch(sample, B, T, branch):
    """branch: virgin | down | up | aligned (field-cooled / remanent along +, below T_C)."""
    T_C = P(sample + "_T_C")
    me = m_eq(abs(B), T, T_C)
    if T >= T_C:
        return m_eq(B, T, T_C)
    hc, w = hc_w(sample, T)
    if branch == "virgin":
        return me * tanh_(B / (hc + w))
    if branch == "down":
        return me * tanh_((B + hc) / w)
    if branch == "up":
        return me * tanh_((B - hc) / w)
    if branch == "aligned_neg":
        return -me if B <= 0.0 else m_eq(B, T, T_C)
    return me if B >= 0.0 else m_eq(B, T, T_C)          # aligned (+)


# ---- transport model ------------------------------------------------------------------------
def phonon(sample, T):
    """a_ph T^5/(T^4 + T_ph^4): a_ph T at high T, a T^5 plateau at low T."""
    t4 = ipow(T, 4)
    return P(sample + "_a_ph") * t4 * T / (t4 + ipow(P("T_ph"), 4))


def rho_xx(sample, T, B, mb, domain=True):
    """Longitudinal resistivity (Ohm*cm) of a sample, model without noise or pickup."""
    T_C = P(sample + "_T_C")
    me = m_eq(abs(B), T, T_C)
    base = P(sample + "_rho0") + phonon(sample, T) + P(sample + "_rho_sd") * (1.0 - me * me)
    out = base
    if sample == "A":
        ratio = (mb / me) if me > 0.0 else 1.0
        if domain:
            out = out + P("A_rho_dw_frac") * base * (1.0 - ratio * ratio)
        x = (T - T_C) / P("A_mr_width")
        lor = 1.0 / (1.0 + x * x)
        bb = B / P("A_mr_ref_field")
        out = out - P("A_mr_peak") * base * lor * bb * bb
        y = T / P("A_orb_T")
        out = out + P("A_orb") * base * B * B / (1.0 + ipow(y, 4))
    return out


def r_hall(sample, B, mb):
    return (P(sample + "_R0") * B + P(sample + "_rho_AHE") * mb) / P(sample + "_d")


# ---- protocol ---------------------------------------------------------------------------------
class Timeline:
    """Readings in time order. Each reading is a dict; signals are computed afterwards."""

    def __init__(self, T0, dt_default):
        self.t = 0.0
        self.T = T0
        self.rows = []
        self.loops = []
        self.events = []
        self.dt = dt_default
        self.I = {1: P("I_set"), 2: P("I_set")}
        self.Rc = P("R_contact")

    def add(self, B, branch, T_th=None, T_s=None, dt=None, **extra):
        self.t = self.t + (self.dt if dt is None else dt)
        row = {"t": self.t, "T_th": self.T if T_th is None else T_th,
               "T_s": (self.T if T_th is None else T_th) if T_s is None else T_s,
               "B": B, "branch": branch, "I1": self.I[1], "I2": self.I[2], "Rc": self.Rc}
        row.update(extra)
        self.rows.append(row)
        return row

    def pause(self, seconds):
        self.t = self.t + seconds

    def transit(self, T_to, n, dt, B=0.0, branch="aligned"):
        T_from = self.T
        for k in range(1, n + 1):
            T = T_from + (T_to - T_from) * k / n
            self.add(B, branch, T_th=T, T_s=T, dt=dt)
        self.T = T_to

    def ramp(self, T_to, dT, B, dt, branch="aligned", **extra):
        n = int(math.floor(abs(T_to - self.T) / dT + 0.5))
        T_from = self.T
        rows0 = len(self.rows)
        for k in range(1, n + 1):
            T = T_from + (T_to - T_from) * k / n
            self.add(B, branch, T_th=T, T_s=T, dt=dt, **extra)
        self.T = T_to
        return rows0, len(self.rows)


def grid_from(B_max, step, offset):
    """Field values of a symmetric grid shifted by `offset` (an offset grid misses 0 T)."""
    n = int(math.floor((B_max - offset) / step + C("grid_eps")))
    pos = [offset + step * k for k in range(0, n + 1)]
    return pos


INITIAL_STATE = {"V": "virgin_zero_field", "VO": "virgin_zero_field",
                 "F": "saturated_positive", "AD": "approach_then_descending",
                 "S": "partial_field_start"}


def _emit(tl, sample, values, branch, lag, t0, extra):
    for B in values:
        T_s = None
        if lag is not None:
            T_s = tl.T + lag[0] * exp_(-(tl.t + tl.dt - t0) / lag[1])
        tl.add(B, branch, T_s=T_s, sample=sample, loop=len(tl.loops), **extra)


def loop(tl, sample, T, pattern, B_max, step, offset=0.0, lag=None, label="", start=None,
         **extra):
    """One field loop at the current temperature. pattern: V (virgin 0->+B->-B->0),
    F (full, saturated start +B->-B->+B), VO (virgin-only 0->+B->-B), S (start at +`start`
    from the previous loop's state: +start->+B->-B->+B)."""
    r0 = len(tl.rows)
    t0 = tl.t
    pos = grid_from(B_max, step, offset)
    up_full = sorted([-b for b in pos if b > 0.0] + pos)
    down_full = list(reversed(up_full))
    if pattern in ("V", "VO"):
        _emit(tl, sample, [b for b in up_full if b >= 0.0], "virgin", lag, t0, extra)
        _emit(tl, sample, down_full[1:], "down", lag, t0, extra)
        if pattern == "V":
            _emit(tl, sample, [b for b in up_full if b <= 0.0][1:], "up", lag, t0, extra)
    elif pattern == "F":
        _emit(tl, sample, down_full, "down", lag, t0, extra)
        _emit(tl, sample, up_full[1:], "up", lag, t0, extra)
    elif pattern == "S":
        _emit(tl, sample, [b for b in up_full if b >= start - C("grid_eps")], "up", lag, t0, extra)
        _emit(tl, sample, down_full[1:], "down", lag, t0, extra)
        _emit(tl, sample, up_full[1:], "up", lag, t0, extra)
    rows = tl.rows[r0:len(tl.rows)]
    tl.loops.append({"index": len(tl.loops), "label": label, "setpoint_K": T, "pattern": pattern,
                     "rows": [r0, len(tl.rows)], "step_T": step, "offset_T": offset,
                     "B_max_T": pos[-1], "lag": lag is not None, "sample": sample,
                     "initial_state": INITIAL_STATE[pattern], "start_field_T": rows[0]["B"]})
    return tl.loops[-1]


# ---- signals --------------------------------------------------------------------------------
def model_R(kind, smp, geo, eps, row, T_s=None, domain=True):
    """Noiseless channel resistance (Ohm) of one reading, before collapse, drift and noise.
    `T_s` overrides the sample temperature (the lag-free reference for the lag labels)."""
    T = row["T_s"] if T_s is None else T_s
    mb = m_branch(smp, row["B"], T, row["branch"])
    rxy = r_hall(smp, row["B"], mb)
    if kind in ("long", "long_ref"):
        return rho_xx(smp, T, row["B"], mb, domain) / geo + eps * rxy
    return rxy + P("A_c_even")


def drift_at(lp, t):
    h = (t - lp["t0"]) / C("s_per_h")
    return lp.get("drift_ohm_per_h", 0.0) * h + lp.get("drift_quad_ohm_per_h2", 0.0) * h * h


def transport_signals(tl, layout, rng):
    """Fill R1/R2 (Ohm) per reading. layout: {ch: (kind, sample, geometry_cm, sigma, eps)}."""
    for lp in tl.loops:
        lp["t0"] = tl.rows[lp["rows"][0]]["t"]
    clip = P("noise_clip")
    for row in tl.rows:
        sample_override = row.get("sample")
        for ch, (kind, sample, geo, sigma, eps) in layout.items():
            smp = sample_override or sample
            if kind == "hall_film":
                smp = sample
            I = row["I%d" % ch]
            R = model_R(kind, smp, geo, eps, row)
            R_total_sample = R
            if row.get("collapsed"):
                R = P("V_collapsed") / (P("I_collapsed") / C("uA_per_A"))
            lp = row.get("loop")
            if lp is not None:
                R = R + drift_at(tl.loops[lp], row["t"])
            Ic = I
            if row.get("Rc_active"):
                Ic = min(I, P("V_compliance") / (R_total_sample + row["Rc"]) * C("uA_per_A"))
            row["I%d" % ch] = Ic
            n = rng.normal()
            n = clip if n > clip else (-clip if n < -clip else n)
            R = R + n * sigma * (P("I_set") / Ic) + row.get("jump%d" % ch, 0.0) * sigma
            if row.get("spurious") and kind.startswith("hall"):
                R = R + P("spurious_step") * sigma
            row["R%d" % ch] = R
            row["S%d" % ch] = sigma * (P("I_set") / Ic)
        nT = rng.normal()
        nT = clip if nT > clip else (-clip if nT < -clip else nT)
        row["T_out"] = row["T_th"] + nT * P("sig_T")


TRANSPORT_COLS = ["Comment", "Time Stamp (sec)", "Status (code)", "Temperature (K)",
                  "Magnetic Field (Oe)", "Sample Position (deg)",
                  "Bridge 1 Resistivity (Ohm-cm)", "Bridge 1 Excitation (uA)",
                  "Bridge 2 Resistivity (Ohm-cm)", "Bridge 2 Excitation (uA)",
                  "Bridge 1 Std. Dev. (Ohm-cm)", "Bridge 2 Std. Dev. (Ohm-cm)",
                  "Number of Readings", "Bridge 1 Resistance (Ohms)", "Bridge 2 Resistance (Ohms)"]


def transport_header(title, geo_mm):
    lines = ["[Header]", f"TITLE,{title}", "BYAPP, Resistivity, 2.1, 1.0",
             "INFO, APPNAME, PPMS MultiVu Application, 1.6.0.5"]
    for ch in (1, 2):
        a, l_ = geo_mm[ch]
        lines += [f"INFO, Sample{ch}, Sample{ch} Name", f"INFO, {fmt(a, 6)}, Sample{ch} Cross Section",
                  f"INFO, {fmt(l_, 6)}, Sample{ch} Length", f"INFO, Ohm-cm, Sample{ch} Units"]
    lines += ["DATATYPE, TIME, 2", "DATATYPE, COMMENT, 1", "[Data]", ",".join(TRANSPORT_COLS)]
    return lines


def transport_lines(title, tl, geo_mm):
    lines = transport_header(title, geo_mm)
    for row in tl.rows:
        g = {ch: geo_mm[ch][0] / geo_mm[ch][1] * C("cm_per_mm") for ch in (1, 2)}
        cells = [row.get("comment", ""), fmt_fixed(row["t"], 2), "0", fmt(row["T_out"], 8),
                 fmt(row["B"] * C("oe_per_t"), 8), "0",
                 fmt(row["R1"] * g[1], 10), fmt(row["I1"], 8),
                 fmt(row["R2"] * g[2], 10), fmt(row["I2"], 8),
                 fmt(row["S1"] * g[1], 6), fmt(row["S2"] * g[2], 6),
                 str(P("n_readings")), fmt(row["R1"], 10), fmt(row["R2"], 10)]
        lines.append(",".join(cells))
    return lines


# ---- truth helpers ----------------------------------------------------------------------------
def ls_fit(xs, ys):
    """Least-squares (slope, intercept)."""
    n = len(xs)
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    sxy = math.fsum([(x - mx) * (y - my) for x, y in zip(xs, ys)])
    sxx = math.fsum([(x - mx) * (x - mx) for x in xs])
    slope = sxy / sxx
    return slope, my - slope * mx


def ls_slope(xs, ys):
    return ls_fit(xs, ys)[0]


def _branch_points(rows):
    out = {}
    for r in rows:
        out[r["branch"]] = out.get(r["branch"], 0) + 1
    return dict(sorted(out.items()))


def _lag_labels(tl, lp, layout, rows):
    """Per channel: `flag` where the lag moves the noiseless signal by >= margin_sigma channel
    sigmas, `undetectable` where it does not; without a lag `clean`, or
    `thermal_lag_untestable_hysteretic` for a hysteretic low-field start below T_C."""
    out = {}
    ordered = lp["setpoint_K"] < P(lp["sample"] + "_T_C")
    for ch, (kind, smp, geo, sigma, eps) in sorted(layout.items()):
        if not lp["lag"]:
            out[str(ch)] = ("thermal_lag_untestable_hysteretic"
                            if ordered and lp["pattern"] in ("V", "VO", "AD") else "clean")
            continue
        s = smp if kind != "hall_film" else smp
        worst = 0.0
        for r in rows:
            d = abs(model_R(kind, s, geo, eps, r) - model_R(kind, s, geo, eps, r, T_s=r["T_th"]))
            worst = d if d > worst else worst
        out[str(ch)] = "flag" if worst >= P("margin_sigma") * sigma else "undetectable"
    return out


def _butterfly(lp, layout, rows):
    """Per longitudinal channel: True where the domain-wall term separates the down and up
    branches at equal B by >= margin_sigma sigmas, False below that,
    `butterfly_unresolved_field_step` where H_c is within one field step, None above T_C or
    without both branches."""
    out = {}
    T = lp["setpoint_K"]
    smp = lp["sample"]
    hc, _ = hc_w(smp, T)
    have = {r["branch"] for r in rows}
    for ch, (kind, s, geo, sigma, eps) in sorted(layout.items()):
        if kind not in ("long", "long_ref"):
            continue
        if T >= P(smp + "_T_C") or not ("down" in have and "up" in have):
            out[str(ch)] = None
            continue
        if hc <= lp["step_T"]:
            out[str(ch)] = "butterfly_unresolved_field_step"
            continue
        down = {r["B"]: r for r in rows if r["branch"] == "down"}
        contrast = 0.0
        for r in rows:
            if r["branch"] == "up" and r["B"] in down:
                a = rho_xx(smp, T, r["B"], m_branch(smp, r["B"], T, "up")) / geo
                b = rho_xx(smp, T, r["B"], m_branch(smp, r["B"], T, "down")) / geo
                contrast = abs(a - b) if abs(a - b) > contrast else contrast
        out[str(ch)] = contrast >= P("margin_sigma") * sigma
        out[str(ch) + "_contrast_ohm"] = contrast
    return out


def _drift_class(lp, layout, rows):
    """Against the butterfly gate (the domain-term contrast of the longitudinal channel):
    `none`, `below_gate` (total linear drift < half the contrast), `above_gate`, or
    `uncorrectable` (a quadratic drift a linear correction cannot remove)."""
    if lp.get("drift_quad_ohm_per_h2", 0.0) != 0.0:
        return "uncorrectable"
    k = lp.get("drift_ohm_per_h", 0.0)
    if k == 0.0:
        return "none"
    dur = (rows[-1]["t"] - rows[0]["t"]) / C("s_per_h")
    gate = 0.0
    for ch, (kind, smp, geo, sigma, eps) in layout.items():
        if kind in ("long", "long_ref"):
            base = rho_xx(lp["sample"], lp["setpoint_K"], 0.0, 0.0) / geo
            gate = P("A_rho_dw_frac") * base
    return "below_gate" if abs(k) * dur < 0.5 * gate else "above_gate"


def _ahe_truth(lp, rows):
    """High-field least-squares fit of the noiseless Hall resistance on the down branch over
    B >= ahe_window_frac * B_max: the high-field slope (R0 plus the remaining dm/dB) and the
    intercept (rho_AHE m extrapolated to 0 T), both per thickness."""
    smp, T = lp["sample"], lp["setpoint_K"]
    lo = P("ahe_window_frac") * lp["B_max_T"]
    xs = [r["B"] for r in rows if r["branch"] == "down" and r["B"] >= lo]
    if len(xs) < 3:
        return None
    ys = [r_hall(smp, b, m_branch(smp, b, T, "down")) for b in xs]
    slope, icept = ls_fit(xs, ys)
    d = P(smp + "_d")
    return {"window_T": [lo, lp["B_max_T"]], "R0_highfield_m3_per_C": slope * d,
            "rho_AHE_intercept_ohm_m": icept * d, "rho_AHE_model_ohm_m": P(smp + "_rho_AHE"),
            "m_at_window": [m_branch(smp, xs[0], T, "down"), m_branch(smp, xs[-1], T, "down")]}


def loop_truth(tl, lp, layout):
    """Per-loop expected values from the noiseless model."""
    T, smp = lp["setpoint_K"], lp["sample"]
    out = {k: v for k, v in lp.items() if k != "t0"}
    hc, w = hc_w(smp, T)
    rows = tl.rows[lp["rows"][0]:lp["rows"][1]]
    out["H_c_T"] = hc
    out["ordered"] = T < P(smp + "_T_C")
    out["hc_within_one_step"] = hc <= lp["step_T"]
    out["branch_points"] = _branch_points(rows)
    Bs = sorted({r["B"] for r in rows})
    bmax = lp["B_max_T"]
    if not out["ordered"]:
        ys = [r_hall(smp, b, m_eq(b, T, P(smp + "_T_C"))) for b in Bs]
        out["hall_slope_ohm_per_T"] = ls_slope(Bs, ys)
        # the apparent coefficient: R0 plus the paramagnetic AHE contribution rho_AHE chi
        out["R_H_apparent_m3_per_C"] = out["hall_slope_ohm_per_T"] * P(smp + "_d")
        r0 = rho_xx(smp, T, 0.0, 0.0)
        rb = rho_xx(smp, T, bmax, m_eq(bmax, T, P(smp + "_T_C")))
        out["mr_even_at_bmax_percent"] = (rb - r0) / r0 * C("percent")
    else:
        out["ahe"] = _ahe_truth(lp, rows)
    out["lag_label"] = _lag_labels(tl, lp, layout, rows)
    out["butterfly"] = _butterfly(lp, layout, rows)
    out["drift_ohm_per_h"] = lp.get("drift_ohm_per_h", 0.0)
    out["drift_quad_ohm_per_h2"] = lp.get("drift_quad_ohm_per_h2", 0.0)
    out["drift_class"] = _drift_class(lp, layout, rows)
    for ch, (kind, s, geo, sigma, eps) in sorted(layout.items()):
        if kind == "long_ref":
            top = [r for r in rows if r["B"] == max(Bs)]
            mb = m_branch(smp, top[0]["B"], T, top[0]["branch"])
            out["ref_pickup_ohm"] = {str(ch): eps * r_hall(smp, top[0]["B"], mb),
                                     "eps_ref": eps}
    return out


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def lines_bytes(lines):
    return ("\n".join(lines) + "\n").encode("latin-1")


# ---- fixtures ---------------------------------------------------------------------------------
def _approach(tl, T_set, n_unsettled_offsets, settled_offsets):
    """Cooling approach while the field rises: the first readings are still settling, the
    last ones are within the hold tolerance (an approach the segmenter does not keep)."""
    B = 0.0
    rows = []
    for off in list(n_unsettled_offsets) + list(settled_offsets):
        tl.add(B, "virgin", T_th=T_set + off, T_s=T_set + off, sample="A", loop=len(tl.loops))
        rows.append(len(tl.rows) - 1)
        B = B + P("tr_approach_step")
    return rows


def fixture_hall_fm():
    """Sample A: a Hall channel (1) and a longitudinal reference channel (2)."""
    sp = P("A_setpoints")
    tl = Timeline(sp[0], P("dt_loop"))
    lag = (P("lag_dT"), P("lag_tau"))
    lag_h = (P("lag_dT_hall"), P("lag_tau"))
    bmax, coarse, fine, off = P("tr_B_max"), P("tr_step_coarse"), P("tr_step_fine"), P("tr_grid_offset")
    dh = P("drift_hall")
    plan = [(sp[0], "V", coarse, 0.0, None, 0.0, "paramagnetic coarse", None),
            (sp[1], "V", coarse, 0.0, None, 0.0, "paramagnetic coarse, spurious low-contrast step",
             "rejected"),
            (sp[2], "V", fine, 0.0, lag, 0.0, "paramagnetic, lag at the 0 T start", None),
            (sp[3], "F", fine, off, None, 0.0, "near T_C, offset grid, full loop", "confirmed"),
            (sp[3], "VO", fine, off, None, 0.0, "near T_C, offset grid, virgin-only",
             "unconfirmed"),
            (sp[5], "F", fine, 0.0, lag_h, dh, "ordered, saturated start with a Hall-visible lag",
             None),
            (sp[7], "F", fine, 0.0, lag, -dh, "ordered, saturated start with lag", None),
            (sp[8], "V", fine, 0.0, None, dh, "ordered, low T", None),
            (sp[8], "S", fine, 0.0, None, 0.0, "ordered, sweep starting at the start field", None)]
    events = []
    prev_T = None
    for T, pat, step, offs, lg, drift, label, reversal in plan:
        if prev_T is not None and T == prev_T:
            if pat != "S":
                tl.pause(P("gap_instances") * C("s_per_h"))
        elif prev_T is not None:
            tl.transit(T, P("n_transit"), P("dt_transit"))
        lp = loop(tl, "A", T, pat, bmax, step, offs, lag=lg, label=label,
                  start=P("tr_start_field"))
        lp["drift_ohm_per_h"] = drift
        if reversal is not None:
            lp["reversal_label"] = reversal
        if "spurious" in label:
            for r in tl.rows[lp["rows"][0]:lp["rows"][1]]:
                if r["branch"] == "down" and r["B"] <= -P("spurious_field"):
                    r["spurious"] = True
            events.append({"kind": "spurious_low_contrast_step", "loop": lp["index"],
                           "field_T": -P("spurious_field"), "expected": "rejected"})
        prev_T = T
    # lowest-T loop: approach while cooling with the field rising, then the descending branch
    offs = P("approach_T_offsets")
    tl.transit(sp[9] + offs[0], P("n_transit"), P("dt_transit"))
    tl.T = sp[9]
    n_set = P("approach_settled")
    appr = _approach(tl, sp[9], offs[:-n_set], offs[-n_set:])
    r0 = len(tl.rows)
    pos = grid_from(bmax, fine, 0.0)
    for B in sorted([-b for b in pos] + pos[1:], reverse=True):
        tl.add(B, "down", sample="A", loop=len(tl.loops))
    tl.loops.append({"index": len(tl.loops), "label": "lowest T: approach + descending branch",
                     "setpoint_K": sp[9], "pattern": "AD", "rows": [r0, len(tl.rows)],
                     "step_T": fine, "offset_T": 0.0, "B_max_T": pos[-1], "lag": False,
                     "sample": "A", "approach_rows": appr, "approach_settled": n_set,
                     "initial_state": INITIAL_STATE["AD"], "start_field_T": pos[-1],
                     "hc_source_expected": "config_only"})
    events.append({"kind": "approach_sweep", "rows": appr, "settled": n_set,
                   "expected": "approach_sweep_unused"})
    # fixed-field temperature ramps at +B (current drop inside) and -B (two jumps)
    rate = P("ramp_rate") / C("s_per_min") * P("dt_ramp")
    a0, a1 = tl.ramp(sp[0], rate, P("tr_ramp_field"), P("dt_ramp"), branch="aligned")
    drop_at = a0 + (a1 - a0) * 3 // 5
    for r in tl.rows[drop_at:a1]:
        r["I1"] = P("I_mixed")
        r["I2"] = P("I_mixed")
    tl.I = {1: P("I_set"), 2: P("I_set")}
    b0, b1 = tl.ramp(sp[9], rate, -P("tr_ramp_field"), P("dt_ramp"), branch="aligned_neg")
    j1, j2 = b0 + (b1 - b0) // 3, b0 + 2 * (b1 - b0) // 3
    for r in tl.rows[j1:b1]:
        r["jump1"] = r.get("jump1", 0.0) + P("jump_size")
        r["jump2"] = r.get("jump2", 0.0) + P("jump_size")
    for r in tl.rows[j2:b1]:
        r["jump1"] = r["jump1"] + P("jump_size")
        r["jump2"] = r["jump2"] + P("jump_size")
    events += [{"kind": "excitation_drop_in_ramp", "row": drop_at, "ramp_rows": [a0, a1],
                "expected": "flag"},
               {"kind": "jump", "row": j1, "ramp_rows": [b0, b1], "expected": "detect"},
               {"kind": "jump", "row": j2, "ramp_rows": [b0, b1], "expected": "detect"}]
    ramps = [{"rows": [a0, a1], "field_T": P("tr_ramp_field"), "expected_jumps": [],
              "expected": "current_drop_flagged"},
             {"rows": [b0, b1], "field_T": -P("tr_ramp_field"), "expected_jumps": [j1, j2],
              "expected": "two_jumps"}]
    geo = {1: (1.0, 1.0), 2: (P("A_ref_area_mm2"), P("A_ref_length_mm"))}
    layout = {1: ("hall", "A", None, P("sig_hall"), 0.0),
              2: ("long_ref", "A", geo_cm(geo[2]), P("sig_long"), P("A_eps_ref"))}
    return tl, layout, geo, events, ramps


def geo_cm(g):
    """(A mm2, L mm) -> A/L in cm, the factor rho = R * A/L."""
    return g[0] * C("cm2_per_mm2") / (g[1] * C("cm_per_mm"))


def fixture_hall_repeat():
    """Sample A: a collapsed-current leading block, two series with repeated setpoints, a
    mixed-current loop; channel 2 longitudinal. Ordered instances carry different drifts."""
    sp = P("A_setpoints")
    tl = Timeline(sp[1], P("dt_loop"))
    bmax, coarse, fine = P("tr_B_max"), P("tr_step_coarse"), P("tr_step_fine")
    dh = P("drift_hall")
    tl.I = {1: P("I_collapsed"), 2: P("I_collapsed")}
    lead0 = len(tl.rows)
    for _ in range(6):
        tl.add(0.0, "aligned", collapsed=True, sample="A")
    lead1 = len(tl.rows)
    tl.I = {1: P("I_set"), 2: P("I_set")}
    tl.pause(P("gap_leading") * C("s_per_h"))
    events = [{"kind": "collapsed_current_block", "rows": [lead0, lead1], "expected": "flag"}]
    lp = loop(tl, "A", sp[1], "V", bmax, coarse, label="series 1, mixed current")
    # mixed current: from the positive turning point on, the excitation drops to I_mixed
    turn = next(i for i in range(lp["rows"][0], lp["rows"][1]) if tl.rows[i]["branch"] == "down")
    for r in tl.rows[turn:lp["rows"][1]]:
        r["I1"] = P("I_mixed")
        r["I2"] = P("I_mixed")
    events.append({"kind": "mixed_current", "loop": lp["index"], "row": turn, "expected": "flag"})
    for T, drift in ((sp[6], dh), (sp[8], 0.0)):
        tl.transit(T, P("n_transit"), P("dt_transit"))
        loop(tl, "A", T, "V", bmax, fine, label="series 1")["drift_ohm_per_h"] = drift
    tl.pause(P("gap_series") * C("s_per_h"))
    tl.transit(sp[6], P("n_transit"), P("dt_transit"))
    loop(tl, "A", sp[6], "V", bmax, fine, label="series 2")["drift_ohm_per_h"] = -dh
    tl.pause(P("gap_instances") * C("s_per_h"))
    loop(tl, "A", sp[6], "V", bmax, fine, label="series 2, repeated")["drift_ohm_per_h"] = 0.0
    tl.transit(sp[8], P("n_transit"), P("dt_transit"))
    loop(tl, "A", sp[8], "V", bmax, fine, label="series 2")["drift_ohm_per_h"] = dh
    geo = {1: (1.0, 1.0), 2: (P("A_area_mm2"), P("A_length_mm"))}
    layout = {1: ("hall", "A", None, P("sig_hall"), 0.0),
              2: ("long", "A", geo_cm(geo[2]), P("sig_long"), P("A_eps_odd"))}
    return tl, layout, geo, events, []


def fixture_hall_comp2():
    """Sample B: virgin loops, one saturated-start full loop, a mixed-current loop."""
    sp = P("B_setpoints")
    tl = Timeline(sp[0], P("dt_loop"))
    bmax, coarse, fine = P("tr_B_max"), P("tr_step_coarse"), P("tr_step_fine")
    events = []
    plan = [(sp[0], "V", coarse, 0.0), (sp[1], "V", fine, 0.0), (sp[4], "V", fine, P("drift_hall")),
            (sp[5], "V", fine, 0.0), (sp[5], "F", fine, -P("drift_hall"))]
    prev = None
    for T, pat, step, drift in plan:
        if prev is not None and T == prev:
            tl.pause(P("gap_instances") * C("s_per_h"))
        elif prev is not None:
            tl.transit(T, P("n_transit"), P("dt_transit"))
        lp = loop(tl, "B", T, pat, bmax, step, label=pat)
        lp["drift_ohm_per_h"] = drift
        if T == sp[1]:
            turn = next(i for i in range(lp["rows"][0], lp["rows"][1])
                        if tl.rows[i]["branch"] == "down")
            for r in tl.rows[turn:lp["rows"][1]]:
                r["I1"] = P("I_mixed")
                r["I2"] = P("I_mixed")
            events.append({"kind": "mixed_current", "loop": lp["index"], "row": turn,
                           "expected": "flag"})
        prev = T
    geo = {1: (1.0, 1.0), 2: (P("A_area_mm2"), P("A_length_mm"))}
    layout = {1: ("hall", "B", None, P("sig_hall"), 0.0),
              2: ("long", "B", geo_cm(geo[2]), P("sig_long"), P("A_eps_odd"))}
    return tl, layout, geo, events, []


def _film_grid():
    fine = P("film_step_fine")
    lim = P("film_fine_range")
    pos = grid_from(lim, fine, 0.0)
    b = lim
    while b < P("film_B_max") - C("grid_eps"):
        b = b + P("film_step_coarse")
        pos.append(b)
    return pos


def _film_loop(tl, T, pattern, label):
    r0 = len(tl.rows)
    pos = _film_grid()
    up = sorted([-b for b in pos])[:-1] + pos
    down = list(reversed(up))
    if pattern == "F":
        seq = [(b, "down") for b in down] + [(b, "up") for b in up[1:]]
    else:
        seq = ([(b, "virgin") for b in pos] + [(b, "down") for b in down[1:]]
               + [(b, "up") for b in [x for x in up if x <= 0.0][1:]])
    for B, br in seq:
        tl.add(B, br, sample="F", loop=len(tl.loops))
    tl.loops.append({"index": len(tl.loops), "label": label, "setpoint_K": T, "pattern": pattern,
                     "rows": [r0, len(tl.rows)], "step_T": P("film_step_fine"), "offset_T": 0.0,
                     "B_max_T": pos[-1], "lag": False, "sample": "F",
                     "initial_state": INITIAL_STATE[pattern], "start_field_T": seq[0][0]})


def fixture_film_hall():
    """Sample F, a thin film: millitesla coercive field on a fine grid near zero."""
    sp = P("F_setpoints")
    tl = Timeline(sp[0], P("dt_loop"))
    _film_loop(tl, sp[0], "V", "above T_C")
    tl.transit(sp[1], P("n_transit"), P("dt_transit"))
    _film_loop(tl, sp[1], "F", "ordered")
    tl.transit(sp[2], P("n_transit"), P("dt_transit"))
    _film_loop(tl, sp[2], "F", "ordered, low T")
    geo = {1: (1.0, 1.0), 2: (P("F_area_mm2"), P("F_length_mm"))}
    layout = {1: ("hall_film", "F", None, P("sig_film_hall"), 0.0),
              2: ("long", "F", geo_cm(geo[2]), P("sig_film_long"), 0.0)}
    return tl, layout, geo, [], []


def fixture_mr_fm():
    """Sample A MR bar: channel 1 longitudinal with header geometry and a resistivity column,
    channel 2 a Hall-wired channel with unset (1/1) geometry. Drift classes against the
    butterfly gate: two loops below, two above, one uncorrectable (quadratic)."""
    sp = P("A_setpoints")
    tl = Timeline(sp[0], P("dt_loop"))
    lag = (P("lag_dT"), P("lag_tau"))
    bmax, coarse, fine = P("tr_B_max"), P("tr_step_coarse"), P("tr_step_fine")
    plan = [(sp[0], "V", coarse, None, "small"), (sp[1], "V", coarse, None, "spurious"),
            (sp[2], "V", fine, lag, "small"), (sp[3], "V", fine, None, "large"),
            (sp[4], "V", fine, None, "compliance"), (sp[5], "V", fine, None, "compliance"),
            (sp[6], "V", fine, None, "large"), (sp[7], "F", fine, lag, "small"),
            (sp[8], "V", fine, None, "quadratic"), (sp[9], "VO", fine, None, "small")]
    events = []
    prev = None
    for T, pat, step, lg, tag in plan:
        if prev is not None:
            tl.transit(T, P("n_transit"), P("dt_transit"))
        r_before = len(tl.rows)
        lp = loop(tl, "A", T, pat, bmax, step, lag=lg, label=tag)
        lp["drift_ohm_per_h"] = P("drift_large") if tag == "large" else P("drift_small")
        if tag == "quadratic":
            lp["drift_ohm_per_h"] = 0.0
            lp["drift_quad_ohm_per_h2"] = P("drift_quad")
        if tag == "compliance":
            rows = tl.rows[r_before:len(tl.rows)]
            for k, r in enumerate(rows):
                r["Rc"] = P("R_contact") + (P("R_contact_high") - P("R_contact")) * k / (len(rows) - 1)
                r["Rc_active"] = True
            events.append({"kind": "compliance_limited", "loop": lp["index"], "expected": "flag"})
        if tag == "spurious":
            events.append({"kind": "paramagnetic_spurious_hc_loop", "loop": lp["index"],
                           "expected": "rejected"})
        prev = T
    # zero-field rho(T) ramp from the lowest setpoint to room temperature (remanent, aligned).
    # The hold before it is a known workaround: the segmenter's activity window would otherwise
    # trim the first readings after the field change (docs/changes/test-syn-fixtures.md).
    rate = P("ramp_rate") / C("s_per_min") * P("dt_ramp")
    h0 = len(tl.rows)
    for _ in range(P("ramp_hold_n")):
        tl.add(0.0, "aligned", dt=P("dt_ramp"))
    a0, a1 = tl.ramp(P("mt_T_high"), rate, 0.0, P("dt_ramp"), branch="aligned")
    events.append({"kind": "zero_field_hold", "rows": [h0, a0],
                   "reason": "segmenter activity window trims readings after a field change",
                   "expected": "not_in_ramp"})
    geo = {1: (P("A_area_mm2"), P("A_length_mm")), 2: (1.0, 1.0)}
    layout = {1: ("long", "A", geo_cm(geo[1]), P("sig_long"), P("A_eps_odd")),
              2: ("hall", "A", None, P("sig_hall"), 0.0)}
    ramps = [{"rows": [a0, a1], "field_T": 0.0, "hold_rows": [h0, a0], "expected_jumps": [],
              "expected": "metallic_rrr"}]
    return tl, layout, geo, events, ramps


# ---- VSM ------------------------------------------------------------------------------------
VSM_COLS = ["Comment", "Time Stamp (sec)", "Temperature (K)", "Magnetic Field (Oe)",
            "Moment (emu)", "M. Std. Err. (emu)", "Transport Action", "Averaging Time (sec)",
            "Frequency (Hz)", "M. Quad. Signal (emu)", "VSM Status (code)"]


def vsm_header(title):
    return ["[Header]", f"TITLE,{title}", "BYAPP,VSM,1.0,1.0",
            f"INFO,{fmt(P('V_mass_mg'), 6)},MASS:Sample Mass (mg)",
            f"INFO,{fmt(P('V_molar_mass'), 6)},MOLWGHT:Formula Weight (g/mole)",
            "INFO,1,ATOMS:Atoms per Formula Unit", "[Data]", ",".join(VSM_COLS)]


def vsm_total_ms():
    mol = P("V_mass_mg") / C("mg_per_g") / P("V_molar_mass")
    return mol * P("emu_per_mol_per_mu_B") * P("V_M_s")


def vsm_model(row):
    """Noiseless attached moment (emu) of one reading."""
    ms = vsm_total_ms()
    chi = P("V_chi_dia") * P("V_mass_mg") / C("mg_per_g")
    mb = m_branch("V", row["B"], row["T_s"], row["branch"])
    if row.get("orient"):
        m = P("V_orient_cos") * mb + P("V_orient_sin") * row["B"] / P("V_H_K")
    else:
        m = mb
    return ms * m + chi * row["B"] * C("oe_per_t") + row.get("offset", 0.0) * ms


def vsm_signals(tl, rng):
    ms = vsm_total_ms()
    clip = P("noise_clip")
    for row in tl.rows:
        moment = vsm_model(row)
        n1, n2 = rng.normal(), rng.normal()
        n1 = clip if n1 > clip else (-clip if n1 < -clip else n1)
        n2 = clip if n2 > clip else (-clip if n2 < -clip else n2)
        if row.get("detached"):
            floor = P("V_floor_frac") * ms
            moment = floor
            quad = P("V_q_det") * floor
        else:
            if row.get("dip"):
                moment = moment * P("V_dip_frac")
            quad = P("V_q_att") * moment
        row["M"] = moment + n1 * P("sig_M")
        row["Q"] = quad + n2 * P("sig_M")
        nT = rng.normal()
        nT = clip if nT > clip else (-clip if nT < -clip else nT)
        row["T_out"] = row["T_th"] + nT * P("sig_T")


def vsm_lines(title, tl):
    lines = vsm_header(title)
    for row in tl.rows:
        cells = [row.get("comment", ""), fmt_fixed(row["t"], 2), fmt(row["T_out"], 8),
                 fmt(row["B"] * C("oe_per_t"), 8), fmt(row["M"], 10), fmt(P("sig_M"), 6),
                 "1", "1", "40", fmt(row["Q"], 8), "0"]
        lines.append(",".join(cells))
    return lines


def _vsm_loop(tl, T, pattern, label):
    """A VSM loop on the dense VSM grid."""
    r0 = len(tl.rows)
    pos = grid_from(P("vsm_B_max"), P("vsm_step"), 0.0)
    up = sorted([-b for b in pos])[:-1] + pos
    down = list(reversed(up))
    if pattern == "F":
        seq = [(b, "down") for b in down] + [(b, "up") for b in up[1:]]
    else:
        seq = ([(b, "virgin") for b in pos] + [(b, "down") for b in down[1:]]
               + [(b, "up") for b in [x for x in up if x <= 0.0][1:]])
    for B, br in seq:
        tl.add(B, br, sample="V", loop=len(tl.loops))
    tl.loops.append({"index": len(tl.loops), "label": label, "setpoint_K": T, "pattern": pattern,
                     "rows": [r0, len(tl.rows)], "step_T": P("vsm_step"), "offset_T": 0.0,
                     "B_max_T": pos[-1], "lag": False, "sample": "V",
                     "initial_state": INITIAL_STATE[pattern], "start_field_T": seq[0][0]})
    return tl.loops[-1]


def _hf_slope_truth(tl, lp):
    """High-field slope of the noiseless moment on the down branch over
    B >= hf_window_frac * B_max (emu/Oe), with the model terms it should equal."""
    rows = tl.rows[lp["rows"][0]:lp["rows"][1]]
    lo = P("hf_window_frac") * lp["B_max_T"]
    pick = [r for r in rows if r["branch"] == "down" and r["B"] >= lo and not r.get("detached")]
    if len(pick) < 3:
        return None
    xs = [r["B"] * C("oe_per_t") for r in pick]
    ys = [vsm_model(r) for r in pick]
    chi = P("V_chi_dia") * P("V_mass_mg") / C("mg_per_g")
    hard = 0.0
    if pick[0].get("orient"):
        hard = P("V_orient_sin") * vsm_total_ms() / (P("V_H_K") * C("oe_per_t"))
    return {"window_T": [lo, lp["B_max_T"]], "slope_emu_per_oe": ls_slope(xs, ys),
            "chi_dia_emu_per_oe": chi, "hard_axis_emu_per_oe": hard,
            "axis": "hard" if pick[0].get("orient") else "easy"}


def fixture_vsm_detach():
    """Sample V: a paramagnetic M(T) window, two loops, two moment collapses with detached
    quadrature, a long gap, and an M(T) segment measured after the signal was lost."""
    sp = P("V_setpoints")
    tl = Timeline(P("mt_T_high"), P("dt_vsm"))
    rate = P("ramp_rate") / C("s_per_min") * P("dt_ramp")
    m0, m1 = tl.ramp(P("mt_T_low"), rate, P("vsm_mt_field"), P("dt_ramp"), branch="aligned")
    events = []
    tl.transit(sp[0], P("n_transit"), P("dt_transit"))
    lp = _vsm_loop(tl, sp[0], "V", "loop with a collapse at its turning point")
    turn = next(i for i in range(lp["rows"][0], lp["rows"][1]) if tl.rows[i]["branch"] == "down")
    for r in tl.rows[turn:lp["rows"][1]]:
        r["detached"] = True
    events.append({"kind": "moment_collapse", "row": turn, "field_T": tl.rows[turn]["B"],
                   "expected": "not_classified_turning_point"})
    events.append({"kind": "quadrature_detached", "rows": [turn, lp["rows"][1]],
                   "expected": "flag"})
    tl.pause(P("gap_vsm") * C("s_per_h"))
    tl.transit(sp[3], P("n_transit"), P("dt_transit"))
    lp2 = _vsm_loop(tl, sp[3], "F", "low-T full loop, collapse mid-sweep")
    rows2 = list(range(lp2["rows"][0], lp2["rows"][1]))
    coll = next(i for i in rows2 if tl.rows[i]["branch"] == "up"
                and tl.rows[i]["B"] >= P("collapse_field"))
    for i in rows2:
        if i >= coll:
            tl.rows[i]["detached"] = True
    hc, w = hc_w("V", sp[3])
    events.append({"kind": "moment_collapse", "row": coll, "field_T": tl.rows[coll]["B"],
                   "expected": "collapse", "switching_field_T": hc, "switching_width_T": w})
    events.append({"kind": "quadrature_detached", "rows": [coll, lp2["rows"][1]],
                   "expected": "flag"})
    events.append({"kind": "hard_magnet_loop", "loop": lp2["index"], "expected": "unflagged"})
    s0, s1 = tl.ramp(P("mt_loss_T_high"), rate, P("vsm_mt_field"), P("dt_ramp"), branch="aligned",
                     detached=True)
    events.append({"kind": "signal_loss_mt", "rows": [s0, s1], "expected": "flag_signal_loss"})
    ramps = [{"rows": [m0, m1], "field_T": P("vsm_mt_field"), "role": "curie_weiss_window",
              "expected_jumps": [], "expected": "curie_weiss"},
             {"rows": [s0, s1], "field_T": P("vsm_mt_field"), "role": "signal_lost",
              "expected_jumps": [], "expected": "signal_lost"}]
    return tl, events, ramps


def fixture_vsm_orient():
    """Sample V: an easy-axis loop, an M(T) segment with a transient dip, an orientation change
    (a marked row), a hard-axis loop and an asymmetric loop (constant background offset)."""
    sp = P("V_setpoints")
    tl = Timeline(sp[2], P("dt_vsm"))
    _vsm_loop(tl, sp[2], "V", "easy axis")
    rate = P("ramp_rate") / C("s_per_min") * P("dt_ramp")
    d0, d1 = tl.ramp(sp[1], rate, P("vsm_mt_field"), P("dt_ramp"), branch="aligned")
    dip0 = d0 + (d1 - d0) // 2
    for r in tl.rows[dip0:dip0 + P("V_dip_n")]:
        r["dip"] = True
    events = [{"kind": "transient_dip", "rows": [dip0, dip0 + P("V_dip_n")],
               "expected": "classify_dip"}]
    tl.transit(sp[2], P("n_transit"), P("dt_transit"))
    orient_row = len(tl.rows)
    lp = _vsm_loop(tl, sp[2], "V", "after the orientation change (hard-axis part)")
    for r in tl.rows[lp["rows"][0]:lp["rows"][1]]:
        r["orient"] = True
    tl.rows[orient_row]["comment"] = "orientation changed"
    events.append({"kind": "orientation_change", "row": orient_row, "expected": "detect"})
    tl.transit(sp[1], P("n_transit"), P("dt_transit"))
    lp3 = _vsm_loop(tl, sp[1], "V", "asymmetric: constant background offset")
    for r in tl.rows[lp3["rows"][0]:lp3["rows"][1]]:
        r["orient"] = True
        r["offset"] = P("V_asym_frac")
    events.append({"kind": "asymmetric_loop", "loop": lp3["index"], "expected": "flag_asymmetry"})
    ramps = [{"rows": [d0, d1], "field_T": P("vsm_mt_field"), "role": "dip", "expected_jumps": [],
              "expected": "dip_classified"}]
    return tl, events, ramps


# ---- assembly ---------------------------------------------------------------------------------
TRANSPORT = {"syn_hall_fm": (fixture_hall_fm, 11), "syn_hall_repeat": (fixture_hall_repeat, 12),
             "syn_hall_comp2": (fixture_hall_comp2, 13), "syn_film_hall": (fixture_film_hall, 14),
             "syn_mr_fm": (fixture_mr_fm, 15)}
VSM = {"syn_vsm_detach": (fixture_vsm_detach, 21), "syn_vsm_orient": (fixture_vsm_orient, 22)}
SAMPLE_OF = {"syn_hall_fm": "A", "syn_hall_repeat": "A", "syn_hall_comp2": "B",
             "syn_film_hall": "F", "syn_mr_fm": "A", "syn_vsm_detach": "V", "syn_vsm_orient": "V"}


def derived_roles(sample):
    """The physical quantities a fixture's parameters imply (for the local distance check)."""
    T_C = P(sample + "_T_C")
    out = {"T_C": ["T_C", T_C], "beta": ["critical_exponent_beta", C("beta_mean_field")]}
    if sample == "V":
        cw = curie_weiss_model()
        out.update({"theta": ["theta", cw["theta"]], "curie_C": ["curie_C", cw["C"]],
                    "mu_eff": ["mu_eff", cw["mu_eff"]],
                    "M_s": ["M_s", P("V_M_s")], "H_K": ["H_K", P("V_H_K")],
                    "H_c_low": ["H_c_low_T", hc_w("V", P("V_setpoints")[3])[0]]})
        return out
    lowT = P(sample + "_setpoints")[-1]
    rho_low = rho_xx(sample, lowT, 0.0, m_eq(0.0, lowT, T_C)) / C("ohm_cm_per_ohm_m")   # Ohm*m
    rho_300 = rho_xx(sample, P("mt_T_high"), 0.0, 0.0)
    rho_ahe = P(sample + "_rho_AHE")
    r0 = P(sample + "_R0")
    out.update({
        "RRR": ["RRR", rho_300 / P(sample + "_rho0")],
        "rho0": ["rho0", P(sample + "_rho0")], "rho_300K": ["rho_300K", rho_300],
        "a_ph": ["a_ph", P(sample + "_a_ph")], "rho_sd": ["rho_sd", P(sample + "_rho_sd")],
        "hall_angle": ["hall_angle", rho_ahe / rho_low],
        "sigma_AHE": ["sigma_AHE", rho_ahe / (rho_low * rho_low) / C("ohm_cm_per_ohm_m")],
        "sigma_xx": ["sigma_xx", 1.0 / rho_low / C("ohm_cm_per_ohm_m")],
        "R0": ["R0", r0], "carrier_density": ["carrier_density", 1.0 / (P("e_charge") * abs(r0))],
        "rho_AHE": ["rho_AHE", rho_ahe], "AHE_ratio": ["AHE_ratio", rho_ahe / abs(r0)],
        "hall_thickness": ["hall_thickness", P(sample + "_d")],
        "H_c_low": ["H_c_low_T", hc_w(sample, lowT)[0]],
    })
    if sample == "A":
        T = T_C + P("mr_ref_dT")
        r0z = rho_xx("A", T, 0.0, 0.0)
        rb = rho_xx("A", T, P("A_mr_ref_field"), m_eq(P("A_mr_ref_field"), T, T_C))
        out["MR_near_TC"] = ["MR_even_near_TC", (rb - r0z) / r0z * C("percent")]
        out["A_over_L"] = ["A_over_L", P("A_area_mm2") / P("A_length_mm")]
    return out


def curie_weiss_model():
    """The physical Curie-Weiss parameters of the Weiss model: C = N mu_B^2 g^2 S(S+1)/(3 k_B)
    per mole for S = 1/2 (in the units of PARAMS: emu K/(mol Oe)), theta = T_C,
    mu_eff = sqrt(3 C / C1) with C1 = N_A mu_B^2/k_B (so mu_eff = sqrt(3) for M_s = 1, i.e.
    g = 2, S = 1/2), and chi0 = the molar diamagnetic background."""
    c1 = P("emu_per_mol_per_mu_B") * P("mu_B_over_k_B") / C("oe_per_t")
    Cc = c1 * P("V_M_s")
    return {"C": Cc, "theta": P("V_T_C"), "mu_eff": math.sqrt(C("curie_dof") * Cc / c1),
            "chi0": P("V_chi_dia") * P("V_molar_mass")}


def build(name):
    """(lines, truth) for one fixture."""
    if name in TRANSPORT:
        fn, seed = TRANSPORT[name]
        tl, layout, geo, events, ramps = fn()
        transport_signals(tl, layout, Rng(seed))
        lines = transport_lines(name, tl, geo)
        loops = [loop_truth(tl, lp, layout) for lp in tl.loops]
        for ev in events:
            if ev["kind"] == "compliance_limited":
                lp = tl.loops[ev["loop"]]
                rows = range(lp["rows"][0], lp["rows"][1])
                lim = [i for i in rows if tl.rows[i]["I1"] < P("I_set")]
                ev["onset_row"] = lim[0] if lim else None
                ev["onset_inside_loop"] = bool(lim) and lim[0] > lp["rows"][0]
    else:
        fn, seed = VSM[name]
        tl, events, ramps = fn()
        vsm_signals(tl, Rng(seed))
        lines = vsm_lines(name, tl)
        loops = []
        for lp in tl.loops:
            d = dict(lp)
            d["H_c_T"] = hc_w("V", lp["setpoint_K"])[0]
            d["branch_points"] = _branch_points(tl.rows[lp["rows"][0]:lp["rows"][1]])
            d["high_field_slope"] = _hf_slope_truth(tl, lp)
            loops.append(d)
        geo = None
    truth = {"fixture": name, "generator_version": GENERATOR_VERSION, "sample": SAMPLE_OF[name],
             "rows": len(tl.rows), "loops": loops, "events": events, "ramps": ramps,
             "geometry_mm": ({str(k): list(v) for k, v in geo.items()} if geo else None),
             "roles": derived_roles(SAMPLE_OF[name]), "tolerances": TOLERANCES,
             "margin_sigma": P("margin_sigma")}
    if name in TRANSPORT:
        truth["channels"] = {str(ch): v[0] for ch, v in sorted(layout.items())}
    if name == "syn_vsm_detach":
        truth["curie_weiss"] = {"model": curie_weiss_model(),
                                "plain_refit": cw_plain_refit(tl, ramps[0]["rows"]),
                                "method": "model: Weiss S = 1/2 constants; plain_refit: 1/chi "
                                          "least squares of the noiseless model (carries the "
                                          "chi_dia bias)"}
    if name == "syn_mr_fm":
        truth["rrr"] = rrr_truth(tl, ramps[0]["rows"], layout, 1)
    return lines, truth


def cw_plain_refit(tl, rows):
    """Least-squares 1/chi = (T - theta)/C of the noiseless molar susceptibility over the M(T)
    block, without the diamagnetic term: biased by chi_dia (kept for comparison)."""
    mol = P("V_mass_mg") / C("mg_per_g") / P("V_molar_mass")
    Ts, inv = [], []
    for r in tl.rows[rows[0]:rows[1]]:
        H = r["B"] * C("oe_per_t")
        Ts.append(r["T_s"])
        inv.append(mol * H / vsm_model(r))
    slope, icept = ls_fit(Ts, inv)
    Cc = 1.0 / slope
    return {"C": Cc, "theta": -icept * Cc, "T_range": [min(Ts), max(Ts)]}


def _median(values):
    v = sorted(values)
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0


def rrr_truth(tl, rows, layout, ch):
    """Physical RRR = rho(mt_T_high, B = 0)/rho(T -> 0) = rho(300 K)/rho0 of the model, and a
    tolerance derived from the endpoint span: the analysis takes medians over the `rrr_k`
    readings nearest each end of the ramp, so its value may differ from the physical one by
    the model's own variation over those readings (plus a 3 sigma noise term)."""
    k = P("rrr_k")
    kind, smp, geo, sigma, eps = layout[ch]
    rr = sorted(tl.rows[rows[0]:rows[1]], key=lambda r: r["T_th"])
    rho0 = P(smp + "_rho0")
    rho_hi = rho_xx(smp, P("mt_T_high"), 0.0, 0.0)
    lo = [model_R(kind, smp, geo, eps, r) * geo for r in rr[:k]]
    hi = [model_R(kind, smp, geo, eps, r) * geo for r in rr[-k:]]
    lo_span = max(abs(x - rho0) for x in lo) / rho0
    hi_span = max(abs(x - rho_hi) for x in hi) / rho_hi
    noise = C("three_sigma") * sigma * geo / rho0
    return {"rrr_physical": rho_hi / rho0, "rel_tol": lo_span + hi_span + noise,
            "lo_span_rel": lo_span, "hi_span_rel": hi_span, "noise_rel": noise,
            "T_low": _median([r["T_th"] for r in rr[:k]]),
            "T_high": _median([r["T_th"] for r in rr[-k:]]), "channel": ch,
            "method": "rho(T_high)/rho0 of the noiseless model; tolerance = endpoint span of "
                      "the model over the median readings + 3 sigma"}


ALL = list(TRANSPORT) + list(VSM)


def _build_roles():
    """ROLES: every number of the fixtures with its role and unit -- the PARAMS entries (tuples
    also as one `set` entry; role "none" as a name-only entry the local guard checks against
    its own list), the quantities each sample's parameters imply, and the protocol quantities
    derived from PARAMS. The local distance-from-real guard compares each entry with the real
    values of the same role (CONTRIBUTING, "Synthetic fixtures"); a new generator exports its
    own ROLES."""
    out = []
    for name in sorted(PARAMS):
        role, value, unit = PARAMS[name]
        if role == "none":
            out.append({"name": name, "role": "none", "kind": "none", "unit": unit})
            continue
        if isinstance(value, tuple):
            out.append({"name": name, "role": role, "kind": "set", "values": list(value),
                        "unit": unit})
            for k, v in enumerate(value):
                out.append({"name": f"{name}[{k}]", "role": role, "value": v, "unit": unit})
        else:
            out.append({"name": name, "role": role, "value": value, "unit": unit})
    for kind, unit in (("field_step", "T"), ("excitation", "uA")):
        vals = sorted(v for r, v, _ in PARAMS.values() if r == kind)
        out.append({"name": kind + "_set", "role": kind, "kind": "set", "values": vals,
                    "unit": unit})
    for sample in ("A", "B", "F", "V"):
        for key, (role, value) in sorted(derived_roles(sample).items()):
            out.append({"name": f"{sample}:{key}", "role": role, "value": value, "unit": ""})
    out.append({"name": "ramp_T_step", "role": "ramp_T_step", "unit": "K",
                "value": P("ramp_rate") / C("s_per_min") * P("dt_ramp")})
    out.append({"name": "V:M_s_emu_g", "role": "M_s_emu_g", "unit": "emu/g",
                "value": P("V_M_s") * P("emu_per_mol_per_mu_B") / P("V_molar_mass")})
    return out


ROLES = _build_roles()


def truth_bytes(truth):
    return (json.dumps(truth, sort_keys=True, indent=1, allow_nan=False) + "\n").encode("utf-8")


def generate(out_dir):
    """Write every fixture, its truth and the manifest into out_dir; return the manifest."""
    out_dir = pathlib.Path(out_dir)
    manifest = {"generator_version": GENERATOR_VERSION, "fixtures": {}}
    total = 0
    for name in ALL:
        lines, truth = build(name)
        data = lines_bytes(lines)
        if len(data) > MAX_BYTES:
            raise SystemExit(f"{name}: {len(data)} bytes > {MAX_BYTES}")
        total = total + len(data)
        write_lf(out_dir / f"{name}.dat", lines)
        tb = truth_bytes(truth)
        (out_dir / f"{name}.truth.json").write_bytes(tb)
        manifest["fixtures"][name] = {"sha256": sha256_bytes(data), "bytes": len(data),
                                      "rows": truth["rows"], "truth_sha256": sha256_bytes(tb)}
    if total > MAX_SET_BYTES:
        raise SystemExit(f"fixture set {total} bytes > {MAX_SET_BYTES}")
    manifest["total_bytes"] = total
    (out_dir / "syn_fixtures.manifest.json").write_bytes(truth_bytes(manifest))
    return manifest


OUTPUTS = [f"{n}{s}" for n in ALL for s in (".dat", ".truth.json")] + ["syn_fixtures.manifest.json"]


if __name__ == "__main__":
    import tempfile
    if "--check" in sys.argv:
        with tempfile.TemporaryDirectory() as td:
            generate(td)
            bad = [f for f in OUTPUTS
                   if (pathlib.Path(td) / f).read_bytes() != (HERE / f).read_bytes()]
        print("identical" if not bad else f"DIFFERENT: {bad}")
        raise SystemExit(1 if bad else 0)
    man = generate(HERE)
    for n, e in man["fixtures"].items():
        print(f"{n}: {e['rows']} rows, {e['bytes']} bytes")
    print(f"total {man['total_bytes']} bytes")
