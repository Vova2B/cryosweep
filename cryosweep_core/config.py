from __future__ import annotations
from typing import Literal
from pydantic import (BaseModel, Field, NonNegativeFloat, NonNegativeInt, PositiveFloat,
                      model_validator)

class SampleGeometry(BaseModel):
    """The sample's transport geometry, shared by every probe that turns a resistance into a
    resistivity: rho = R * A / L, with A the current-carrying cross-section and L the
    voltage-contact distance. A is `cross_section_mm2` when given, else width x thickness.
    All lengths in mm, the area in mm^2 (the same units a QD header's `SampleN Cross Section`
    / `SampleN Length` use). Hall's R_H thickness is HallCfg.thickness_mm, deliberately
    separate: it is the extent along B, which need not be this thickness."""
    width_mm: float | None = None
    thickness_mm: float | None = None
    length_mm: float | None = None
    cross_section_mm2: float | None = None

    @model_validator(mode="after")
    def _area_not_contradictory(self):
        a, w, t = self.cross_section_mm2, self.width_mm, self.thickness_mm
        if a is not None and w is not None and t is not None and a > 0 and w > 0 and t > 0:
            if abs(a - w * t) > 1e-3 * a:
                raise ValueError(
                    f"geometry: cross_section_mm2 = {a} contradicts width_mm x thickness_mm = "
                    f"{w * t:g}; give one or the other")
        return self

    def area_mm2(self) -> float | None:
        if self.cross_section_mm2 is not None:
            return self.cross_section_mm2 if self.cross_section_mm2 > 0 else None
        if self.width_mm and self.thickness_mm and self.width_mm > 0 and self.thickness_mm > 0:
            return self.width_mm * self.thickness_mm
        return None

    def complete(self) -> bool:
        a = self.area_mm2()
        return a is not None and self.length_mm is not None and self.length_mm > 0

    def a_over_l_m(self) -> float | None:
        """A/L in metres (rho[Ohm*m] = R * A/L), or None when incomplete."""
        if not self.complete():
            return None
        return self.area_mm2() * 1e-6 / (self.length_mm * 1e-3)

    def echo(self) -> dict:
        """The geometry as used, for the output (what rho was computed with)."""
        return {"width_mm": self.width_mm, "thickness_mm": self.thickness_mm,
                "cross_section_mm2": self.cross_section_mm2, "area_mm2": self.area_mm2(),
                "length_mm": self.length_mm,
                "area_source": ("cross_section_mm2" if self.cross_section_mm2 is not None
                                else "width_mm*thickness_mm")}


class HallCfg(BaseModel):
    hall_channel: int | None = None          # bridge carrying the transverse (Hall) signal
    longitudinal_channel: int | None = None  # bridge for R_xx in the SAME file (mobility)
    longitudinal_file: str | None = None     # OR a separate file path for R_xx (mobility)
    thickness_mm: float | None = None        # sample thickness -> R_H magnitude
    geometry_sign: int = 1                    # +1 / -1 wiring/geometry sign
    temp_interval: float = 1.0               # common-T-grid spacing (K) for fixed-field interpolation
    # < this many distinct antisym ± pairs -> point low_confidence. Default 1 (2026-09-02,
    # KNOWN-ISSUES #18): a single symmetric ± pair IS a complete antisymmetrization (the
    # even-in-B admixture cancels exactly), so it is a trusted R_H, not a degraded one.
    # The old default 3 was calibrated when < 2 pairs meant NO antisym fit existed at all;
    # after the single-pair fit landed it would re-flag every single-pair point and pin
    # confidence at 0.0 on sparse-field files. Raise to 3 to demand enough pairs for an
    # in-point linearity check (residual sigma). Genuinely unpaired points (the "2point"
    # zero-subtracted fallback) are always low_confidence regardless of this knob.
    tdep_min_antisym_points: int = 1
    tdep_two_point_fallback: bool = True     # zero-field-subtracted 2-point R_H(T) fallback (Sub-feature B)
    # KNOWN-ISSUES 57 (odd-part integrity; docs/physics-reference.md, "Temperature-dependent
    # Hall: when the odd part is not R0*B"). n = 1/(e|R_H|) needs an odd part that is R0*B:
    # R_asym(B)/B must agree across the |B| values within this relative tolerance (or 3x the
    # per-field instrument sigma, where the file has one); otherwise n is withheld
    # (odd_part_nonlinear).
    tdep_linearity_rel_tol: float = Field(default=0.2, gt=0)
    # A non-linear odd part at ANY temperature withholds n at every temperature of the file
    # (odd_part_nonlinear_in_file): above T_C a ferromagnet's odd part is linear in B but
    # its slope is R0 + R_s*chi(T). True judges each temperature by its own test only.
    tdep_pointwise_linearity: bool = False
    # True withholds n where linearity cannot be tested (a single |B|, or the 2point
    # fallback) even when nothing in the file shows a non-linear odd part.
    tdep_require_linearity: bool = False
    # A +-B pair whose ramps differ in direction (warming vs cooling) or drive, or whose
    # field curve merges several ramps at that T, withholds n (pair_mixes_runs) unless this
    # is True (CLI --allow-mixed-pairs). The pair flags are reported either way.
    tdep_allow_mixed_pairs: bool = False
    # Some PPMS runs write a first data row taken before the bridge has settled -- not a
    # noisy reading, not a reading at all (measured: R off by 10-11 orders of magnitude
    # from the file median). "auto" (the default) drops leading rows only where they are
    # PROVABLY corrupt by that measure; an explicit integer drops exactly that many and
    # turns detection off, because the operator has already decided. 0 drops nothing.
    #
    # This defaulted to an unconditional 1 until 2026-09-14. The evidence for making the
    # threshold act rather than only warn: across every resistivity-format file available,
    # row 0 sits between 0.26x and 14.7x the file median EXCEPT on the one corrupted file,
    # where it sits at 1.16e12x and 1.32e11x. Ten empty orders of magnitude separate the
    # two populations. Dropping row 0 unconditionally cost a good row on every other file
    # -- up to 9.6% on a published R_H -- to catch a defect no good file comes near.
    skip_rows: Literal["auto"] | NonNegativeInt = "auto"
    # Branch-resolved anomalous-Hall antisymmetrisation (opt-in, 2026-10). Off by default:
    # Stage B's field-sorted antisymmetrisation averages the up and down branches, which is
    # exact without hysteresis and is what every non-magnetic file wants. On, each held-T
    # loop is ALSO split by sweep direction and paired branch against branch (see
    # docs/physics-reference.md, "Branch-resolved anomalous Hall"); the result goes to
    # point.ahe and Stage B is left untouched. ahe_b_min_T is the |B| above which M is
    # ASSERTED saturated -- the fit window and the drift window both rest on it, so it must
    # sit above the switching field (from M(H) where available). ahe_drift removes a linear
    # time drift estimated from saturated points measured twice in the same state.
    #
    # ahe_coercive_field_T maps temperature (K) -> |H_c| (T), e.g. from M(H) of the same
    # sample, matched within temp_interval. Where absent, H_c is taken from the steepest
    # switch of the raw down sweep. The fit/drift window is |B| >= max(ahe_b_min_T,
    # H_c + ahe_hc_margin_T), and the step estimator is evaluated at B = -H_c.
    ahe_branch: bool = False
    ahe_b_min_T: PositiveFloat = 1.0
    ahe_hc_margin_T: NonNegativeFloat = 0.5
    ahe_coercive_field_T: dict[float, NonNegativeFloat] = Field(default_factory=dict)
    ahe_drift: bool = True
    ahe_drop_first: bool = True     # first reading after the temperature change (settling)
    # Headline R_H fit window (2026-11-19). The Stage-B line is fitted over 0..B_max of EACH
    # loop; loops that reach different fields (e.g. +-8 T at low T, +-5 T above) then fit
    # different windows, and any curvature in R_xy(B) steps R_H(T) where B_max changes.
    # fit_bmax_T fits every loop over |B| <= this (tesla), the ladder included; None =
    # each loop's own B_max (unchanged behaviour), and the result is flagged
    # `fit_bmax_varies` when the loops' B_max differ by > 5 %.
    fit_bmax_T: PositiveFloat | None = None
    # Stage-B line through the origin. The antisymmetrised R_xy is odd by construction, so
    # its physical intercept is 0; a free intercept absorbs curvature (an S-shaped R_xy)
    # into the offset and moves the slope. Off by default so no published R_H moves; both
    # fits and the free fit's intercept are always reported (R_H_free_intercept,
    # R_H_through_origin, asym_intercept_free_ohm).
    fit_through_origin: bool = False
    # Field-sweep Hall: loops measured more than once at one temperature (a second series, a
    # different excitation, a repeat after a pause) are separate LOOP INSTANCES, each its own
    # point. Opt in to combine them -- only where the reported excitation matches and their
    # even parts agree within noise; a refused combination stays separate and is flagged.
    # Off by default: merging loops measured under different conditions can move R_H by
    # an order of magnitude from either loop alone.
    combine_repeat_loops: bool = False


class ResistivityCfg(BaseModel):
    exclude_hall_channel: bool = True         # route clear odd-in-B winner out of resistivity
    hall_channel_override: int | None = None  # force-exclude this channel (user override)
    # Branch-paired odd/even MR (field_symmetrization): the linear time drift is fitted on
    # repeated readings at |B| >= this (M saturated, no hysteresis); a "measured" rho(0) needs
    # a reading at |B| <= the zero-field tolerance on both the main and the return branch.
    # None (default) = per loop, half the main-branch field step near 0 T capped at 500 Oe
    # (coarse swept loops land a few hundred Oe from 0 T and get the cap; a 10 Oe-step loop
    # gets 5 Oe, so a reading past its coercive field cannot pass as zero-field). A number
    # overrides it. The tolerance used is reported per loop (symmetrization.zero_field_tol_oe).
    mr_symmetrization: bool = True            # False: skip it (CLI --no-mr-symmetrization)
    mr_drift_bmin_oe: float = 10000.0
    mr_zero_field_tol_oe: float | None = None
    # Even-MR zero-field baseline rho(0) (0.8.0, R9; CLI --mr-rho0). "remanent_pair" (default):
    # [down(0) + return(0)]/2, the descending branch's zero crossing and the return branch's
    # arrival at B = 0 - the time-reversal pair of remanent states. "main_post_mean": the
    # pre-R9 rule, the reading nearest 0 Oe on the main and on the return branch. Both values
    # are reported per loop (symmetrization.rho0_remanent_pair / rho0_main_post_mean).
    mr_rho0_baseline: Literal["remanent_pair", "main_post_mean"] = "remanent_pair"
    # down(0) of the remanent pair (CLI --mr-rho0-down). "interpolate" (default): linear
    # interpolation to B = 0 between the two down-branch readings that bracket 0, the nearer
    # within the zero-field tolerance, else declined (never extrapolated). "nearest": the
    # down-branch reading nearest 0 Oe (may already sit past zero, where rho(B) is steep).
    mr_rho0_down: Literal["interpolate", "nearest"] = "interpolate"
    # rho(T) power-law fit window (K; CLI --rho-fit-tmin/--rho-fit-tmax). None = the automatic
    # window (T <= 30 K on the zero-field ramp, above a detected resistive transition),
    # unchanged. Set, the power law, its cutoff ladder (rungs relative to the window) and the
    # other low-T fits use only T inside it; the transition gate still applies. A bound left
    # None keeps its automatic value (no lower bound / 30 K).
    power_law_fit_min_k: float | None = None
    power_law_fit_max_k: float | None = None
    # MR at a common field (tesla; CLI --mr-field). Loops reaching different |B|max give MR
    # values that do not compare across temperature. Every loop's MR is also evaluated at one
    # field B_c (rho_h_curves[].mr_percent_at_common_field): this value, or None = the smallest
    # |B|max among the loops. Interpolated inside each loop's data (the even part when the loop
    # was separated), never extrapolated: a loop within 5 % of B_c is evaluated at its own
    # reach, one short of that is declined (null + mr_field_short).
    mr_field_T: float | None = None


class StabilityCfg(BaseModel):
    schema_version: int = 1
    window: int = 16
    std_max: dict[str, float] = Field(default_factory=dict)
    drift_max: dict[str, float] = Field(default_factory=lambda: {"temperature": 0.25, "field": 50.0})
    cluster_rel_tol: float = 0.05
    trend_slope_max: dict[str, float] = Field(default_factory=dict)
    monotone_fraction_min: float = 0.8
    span_drift_ratio_min: float = 5.0
    min_segment_len: int = 8
    # A direction run shorter than min_segment_len is still a sweep when it is a real ramp:
    # at least short_ramp_min_len readings covering >= short_ramp_span_frac of its block's
    # swept span (a coarse -5 -> 0 T return of a +-5 T loop in 1 T steps keeps 5 readings
    # spanning 0.4: the turnaround reading belongs to the down run).
    # Turnaround overshoots and ramp jitter cover a negligible fraction and stay dropped.
    short_ramp_min_len: int = 4
    short_ramp_span_frac: float = 0.25
    activity_min: float = 1.0
    # Rows separated by more than this many seconds WITHOUT a reading in between are never
    # part of one sweep, one VSM block, or one Hall loop instance (detect/gaps.py). None or
    # <= 0 switches the guard off. Read from the file's time column ("Time Stamp (sec)" /
    # "Time"); a file without one, or with a constant one, is never split.
    # 1800 s: a file can hold runs hours apart (a second measurement series, a re-mounted
    # sample, rows logged before the contacts settled); without the guard such rows can be
    # stitched to a later loop. PPMS cadence inside a sweep is typically seconds to minutes,
    # but slow temperature ramps can pause for several minutes inside one VSM M(T) ramp.
    # 1800 s leaves a wide margin over that and still splits gaps of hours. Shorter pauses
    # between loops at different temperatures are no longer split, which changes nothing:
    # the temperature changes anyway.
    max_gap_s: float | None = 1800.0

class QualityCfg(BaseModel):
    exclude_outliers: bool = False     # opt-in: drop robust outliers from curves+fits+CSV
    outlier_k: float = 8.0             # median ± k·MAD half-width
    # DQ-B setpoint grouping / separation-sanity (defaults grounded on the real Hall/Resistivity
    # measurement files, not on synthetic data)
    setpoint_threshold_k: float = 10.0  # below: bin to nearest half-int; at/above: nearest int
    setpoint_unstable_k: float = 0.5    # flag a group whose raw per-segment setpoints span > this
    setpoint_near_dup_k: float = 0.5    # flag two adjacent groups whose raw intervals are closer

class HeatCapacityCfg(BaseModel):
    # NOTE: low-T parsimony threshold stays on RunConfig.hc_parsimony_r2 (canonical); do not re-add here.
    full_init: dict[str, float] = Field(default_factory=lambda: {
        "theta_D": 100.0, "n": 7.0, "gamma": 0.007,
        "theta_E1": 50.0, "theta_E2": 150.0, "m1": 1.0, "m2": 2.0})
    full_fixed: dict[str, bool] = Field(default_factory=lambda: {
        "theta_D": False, "n": True, "gamma": False,
        "theta_E1": False, "theta_E2": False, "m1": False, "m2": False})
    full_fit_min_k: float | None = None
    full_fit_max_k: float | None = None
    # Upper end of the DRAWN/EXPORTED Debye-Einstein curve (it always starts at 0 K). None =
    # the highest data temperature. This does not change which points are fitted.
    full_curve_max_k: float | None = None
    lowt_fit_min_k: float | None = None
    lowt_fit_max_k: float | None = None
    full_max_t_min_k: float = 50.0    # require T_max >= this for the full-range fit to be available
    full_min_points: int = 15         # points floor for the 7-param fit
    full_min_r2: float = 0.9          # full-range fit below this r² is treated as non-converged (not presented)
    # --- slice 2 multi-field engine (all inert defaults) ---
    field_bin_koe: float = 1.0          # |field| bin width for grouping (matches frozen primary path)
    min_lowt_per_field: int = 5         # a field group needs >= this many low-T points to fit
    identifiability_rel_sigma: float = 1.0   # param non-identifiable if sigma >= this * |value|
    bound_rail_frac: float = 0.01       # param "railed" if within this fraction of a finite fit bound
    corr_warn: float = 0.99             # fit degenerate if max |param correlation| >= this
    # --- slice 3: Schottky anomaly (all off/neutral by default) ---
    schottky_enabled: bool = False           # master opt-in; off => no Schottky code runs at all
    schottky_r: float = 1.0                  # g0/g1 degeneracy ratio (fixed, not fitted)
    schottky_lattice_t5: bool = False        # add delta*T^5 to the background
    schottky_include_nuclear: bool = False   # request alphaN/T^2 (still sub-gated + AICc-adopted)
    schottky_nuclear_max_tmin_k: float = 2.5 # M2 attempted only when group T_min <= this
    schottky_fit_max_k: float = 15.0         # fit window upper bound (lattice-validity vs peak coverage)
    schottky_delta_max_k: float = 100.0      # Delta upper bound (bound-rail => undetermined)
    schottky_f_max: float = 5.0              # f upper bound
    schottky_peak_corr_max: float = 0.95     # |corr(f, Delta)| gate
    schottky_delta_h_model: str = "none"     # "none" | "zeeman" | "zfs" (plot-time overlay)
    schottky_aicc_margin: float = 2.0        # non-background model must beat background AICc by >= this
    # --- slice 4: transition search (all off/neutral by default) ---
    transitions_enabled: bool = False            # master opt-in; off => no transition code runs
    transition_form: str = "lambda"              # "lambda" | "jump"
    transition_universality: str = "mean_field"  # "mean_field"(α=0,log) | "ising3d"(0.110) | "xy3d"(−0.013)
    transition_lattice_t5: bool = False          # accepted-but-inert (local wing background; advisory emitted)
    transition_wing_mask_k: float = 2.0          # minimum ± inner half-width (K) masked around the candidate
    transition_aicc_margin: float = 2.0          # form must beat background-only AICc by ≥ this
    transition_compare_forms: bool = False       # opt-in λ-vs-jump comparison
    transition_indistinguishable_band: float = 2.0  # |ΔAICc| below this ⇒ "indistinguishable"
    # --- slice 4 hardening: local wing-poly background + hard gates ---
    transition_wing_frac: float = 0.03           # inner half-width W = max(wing_mask_k, wing_frac·Tc_seed)
    transition_span_mult: float = 5.0            # local window = |T − Tc_seed| ≤ span_mult·W
    transition_wing_order: int = 3               # wing polynomial order (2 cannot follow local cubic lattice curvature)
    transition_prominence_n: float = 4.0         # anomaly must stand ≥ n × wing scatter (1.4826·MAD)
    transition_collapse_margin: float = 2.0      # residual ΔAICc ceiling after near-Tc point removal (λ only)
    transition_amp_max_frac: float = 1.0         # amplitude bound = frac × ptp(local Cp)
    # --- slice PQ-5: entropy S(T) ---
    entropy_enabled: bool = True                 # master switch; True (headless default) keeps CLI/JSON/CSV unchanged — the GUI checkbox defaults off (ROADMAP item 3)
    entropy_extrapolate: bool = True             # integrate the low-T model tail (0..T_min) into S(T)
    entropy_lattice_ref_file: str | None = None  # reference .dat whose Cp(T) defines the lattice (Task 3b)
    entropy_rln_j: float | None = None           # override Rln(2J+1) plateau J (None/0 -> auto-suggest)


class VSMCfg(BaseModel):
    # Temperature windows (K) bounding the points each fit is judged on; None = unbounded.
    # The Curie-Weiss window also bounds its window ladder. The modified CW fit
    # (chi = chi0 + C/(T - theta)) has its own window.
    cw_fit_min_k: float | None = None
    cw_fit_max_k: float | None = None
    cw_mod_fit_min_k: float | None = None
    cw_mod_fit_max_k: float | None = None
    # Upper end of both DRAWN/EXPORTED curves (each starts where it reaches 1/chi = 0, at its
    # own theta). None = the highest data temperature. Does not change which points are fitted.
    cw_curve_max_k: float | None = None
    # Curie-Weiss window ladder on the UPPER edge (K): rung k refits T <= cutoff_k. None = the
    # default T_min ladder (T >= 25/50/100/150/200 K). For a weak Curie tail on a diamagnetic
    # background, where only low-T windows mean anything: e.g. [30, 50, 100, 150, 200].
    cw_ladder_tmax_k: list[float] | None = None


class RunConfig(BaseModel):
    schema_version: int = 1
    unit_system: Literal["CGS", "SI"] = "CGS"
    stability: StabilityCfg = Field(default_factory=StabilityCfg)
    geometry: SampleGeometry = Field(default_factory=SampleGeometry)
    hall: HallCfg = Field(default_factory=HallCfg)
    resistivity: ResistivityCfg = Field(default_factory=ResistivityCfg)
    heatcapacity: HeatCapacityCfg = Field(default_factory=HeatCapacityCfg)
    quality: QualityCfg = Field(default_factory=QualityCfg)
    confidence_min: float = 0.5
    hc_parsimony_r2: float = 0.99    # heat-capacity low-T parsimony threshold (simplest model with R2>=this)
    probe_override: str | None = None
    presets: dict[str, dict] = Field(default_factory=dict)
    vsm: VSMCfg = Field(default_factory=VSMCfg)     # declared last: append-only key order

    @classmethod
    def load(cls, path=None, **overrides):
        import json, pathlib
        base = {}
        if path:
            base = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        base.update(overrides)
        return cls(**base)
