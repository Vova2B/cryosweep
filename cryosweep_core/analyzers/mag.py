from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd
from cryosweep_core.io.columns import canonicalize_columns
from cryosweep_core.io.header import sample_input_provenance
from cryosweep_core.detect.sweeps import segment_sweeps
from cryosweep_core.detect.vsm_blocks import classify_vsm_blocks, ramps_from_temps
from cryosweep_core.detect.gaps import describe_gaps, gap_warning, max_gap_s, time_seconds
from cryosweep_core.fitting.models import (CurieWeissModel, cw_curve, fit_cw_ladder,
                                           modified_cw_declined)
from cryosweep_core.grouping import cluster_field_setpoints, setpoint_key
from cryosweep_core.remedy import FIXED_PRIOR, status_from_confidence, remedy_for, cli_hint, low_confidence_warning
from cryosweep_core.result import Result, Gate, Provenance, FitResult
from cryosweep_core.registry import Need
from pydantic import BaseModel, ConfigDict

_N_A = 6.022e23
_MU_B_SI = 9.274e-24


class MHLoop(BaseModel):
    model_config = ConfigDict(extra="ignore")
    temperature: float                 # rounded loop setpoint (K)
    field_oe: list[float] = []         # raw field, row order preserved
    moment: list[float] = []           # same convention as moment_per_fu (mu_B/f.u.)
    n_points: int = 0
    # Append-only: when the branch started, in hours after the file's first timed row (None
    # without a usable time column). Two loops at one temperature -- a repeat in a
    # second session -- are told apart by this, not by their setpoint.
    t_start_h: float | None = None


class Ramp(BaseModel):
    model_config = ConfigDict(extra="ignore")
    direction: str                     # "warming" | "cooling"
    i0: int                            # inclusive index into the POST-FILTER arrays
    i1: int                            # inclusive index into the POST-FILTER arrays


class TBlock(BaseModel):
    """One monotone temperature ramp of one M(T) sweep block (ZFC/FC = two TBlocks at one
    field). Arrays use the SAME per-point math + physical-point mask as the flat exported
    arrays; lets the M(T)-family renderers split warming/cooling on real files where the flat
    arrays only carry the single widest monotone segment."""
    model_config = ConfigDict(extra="ignore")
    direction: str                     # "warming" | "cooling"
    field_oe: float                    # block's held-field setpoint (rounded like loops' T)
    temperature: list[float] = []
    moment: list[float] = []           # moment_per_fu convention (mu_B/f.u.)
    chi: list[float] = []              # unit-aware molar susceptibility (SI if cfg SI else CGS)
    inv_chi: list[float] = []          # unit-aware inverse susceptibility


class ModifiedCWWithheld(BaseModel):
    """What the D5 decline rule withheld from fit_modified: inspectable, never published."""
    params: dict[str, float | None] = {}
    sigma: dict[str, float | None] = {}
    covariance: list[list[float]] | None = None   # O9: holds sigma^2 of the withheld params


class DeclinedModifiedCW(FitResult):
    """fit_modified as PUBLISHED once the decline rule has run: declined params/sigma are
    null and the numbers behind the refusal sit under `withheld` (2026-11-14 review D5)."""
    params: dict[str, float | None]
    sigma: dict[str, float | None] = {}
    covariance: list[list[float]] | None = None   # O9: null once anything is declined
    withheld: ModifiedCWWithheld | None = None


class Capability(BaseModel):
    """One analysis this result can or cannot provide (0.8.0, D14; same shape as the
    resistivity/ACMS Capability). `remedy` is set only where a user input makes it applicable."""
    model_config = ConfigDict(extra="ignore")
    name: str
    applicable: bool
    reason: str = ""
    remedy: dict[str, str] = {}


class VSMData(BaseModel):
    model_config = ConfigDict(extra="ignore")
    probe: str = "vsm"
    temperature: list[float] = []
    field: list[float] = []
    moment_emu_per_g: list[float] = []
    moment_per_fu: list[float] = []
    chi_molar_cgs: list[float] = []
    chi_molar_si: list[float] = []
    inv_chi: list[float] = []
    inv_chi_unit: str | None = None
    fit: FitResult | None = None
    # --- PQ-3 Task 1 additive fields (declared AFTER `fit`: pydantic v2 serializes in
    # declaration order, so new keys append and the byte-identity oracle holds) ---
    loops: list[MHLoop] = []           # one per contiguous field-sweep branch
    ramps: list[Ramp] = []             # M(T) direction tags over the exported arrays
    # --- PQ-3 Task 3 additive field (declared AFTER `ramps`: append-only key order) ---
    fit_modified: FitResult | DeclinedModifiedCW | None = None  # modified CW (chi = chi0 + C/(T-theta)); None on failure
    # --- PQ-3 t_blocks additive field (declared LAST: append-only JSON key order). One entry
    # per (temperature-sweep block x monotone ramp); powers the M(T)-family warming/cooling
    # split on real ZFC/FC + multi-field files. CW fit / flat arrays / loops / ramps untouched. ---
    t_blocks: list[TBlock] = []
    # --- 2026-08-10 uncertainty-honesty additive fields (declared AFTER t_blocks: append-only
    # JSON key order). CW fit-window ladder (spec §1.2): per-rung refits, spreads = max-min over
    # fitted rungs + the full fit; None (never 0.0) when < 2 rungs fitted (U2). ---
    cw_ladder: list[dict] | None = None
    theta_spread_k: float | None = None
    mu_eff_spread: float | None = None
    # --- 0.8.0 D14 additive fields (declared LAST: append-only JSON key order). `sample_inputs`
    # was already emitted (set after model_dump); it is now declared so the schema shows it.
    # {field: {"value", "source": "header"|"user"}} for molar_mass / mass_mg / n_atoms in play.
    sample_inputs: dict | None = None
    capabilities: list[Capability] = []
    # --- 2026-10-01 fit-window additive fields (declared LAST: append-only JSON key order).
    # The drawn 1/chi curve of each fit, built by fitting.models.cw_curve: from 1/chi = 0 at
    # its own theta to the top of the data. Dicts, never top-level numeric lists -- the
    # generic exporter turns every top-level numeric list into a points.csv column. ---
    fit_curve: dict | None = None
    fit_modified_curve: dict | None = None


def _vsm_capabilities(fit, fit_modified, loops, t_blocks, no_mt_reason,
                      modified_error="") -> list[Capability]:
    """What this VSM result provides (D14). Only reached once both masses are in hand, so
    molar normalization is always applicable here; the gated path lists it as not."""
    caps = [Capability(name="molar_normalization", applicable=True,
                       reason="molar mass and sample mass supplied"),
            Capability(name="curie_weiss_fit", applicable=fit is not None,
                       reason="Curie-Weiss fit of 1/chi(T)" if fit is not None
                       else no_mt_reason),
            Capability(name="modified_curie_weiss_fit", applicable=fit_modified is not None,
                       reason=("chi = chi0 + C/(T - theta) on the same rows"
                               if fit_modified is not None
                               else (f"fit failed: {modified_error}" if modified_error
                                     else no_mt_reason))),
            Capability(name="mh_loops", applicable=bool(loops),
                       reason=f"{len(loops)} field-sweep loop(s)" if loops
                       else "no field-sweep block in this file"),
            Capability(name="mt_blocks", applicable=bool(t_blocks),
                       reason=f"{len(t_blocks)} temperature-ramp block(s)" if t_blocks
                       else "no temperature-sweep block in this file")]
    return caps


def _cw_confidence(fit) -> float:
    """Closed O1 (spec §1.3): r2 clamped to [0,1] (fixes falsy-0.0 and negative-r2 defects),
    x0.5 when the CW fit is window-sensitive — a regime-contaminated fit is no longer
    certified ok. theta itself is untouched."""
    r2c = 0.0 if fit.r2 is None else min(1.0, max(0.0, fit.r2))
    penalty = 0.5 if "window_sensitive" in fit.quality_flags else 1.0
    return r2c * penalty


def _cw_confidence_cause(fit) -> str:
    """How `_cw_confidence` got its number, in words -- from the SAME terms, so the
    low_confidence warning cannot name a part that did not set the value (VERIFY-O6F)."""
    r2c = 0.0 if fit.r2 is None else min(1.0, max(0.0, fit.r2))
    conf = _cw_confidence(fit)
    r2_words = "no r2 (scored 0)" if fit.r2 is None else f"CW fit r2 = {r2c:.3g}"
    if "window_sensitive" in fit.quality_flags:
        return (f"{r2_words} x 0.5 window_sensitive penalty (theta moves with the fit "
                f"window) = {conf:.3g}")
    return f"{r2_words} = {conf:.3g}"


def _sha256(path) -> str:
    import pathlib
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16] if path else ""


def _compute_t_blocks(blocks, temp, field, moment_per_fu, chi_unit, inv_chi):
    """Build one TBlock per (temperature-sweep block x monotone ramp).

    Reuses the already-computed flat per-point arrays (no formula duplication) and applies the
    SAME physical-point mask as the CW flat path (finite T/inv_chi/field AND |field|>1 Oe) per
    block, then splits the masked block into monotone ramps so a single ZFC/FC classifier block
    (field held, T reverses) yields separate warming + cooling TBlocks at one field setpoint.
    A field-plateau constraint (|field - block median| within the classifier's plateau
    tolerance) keeps each TBlock to ONE field setpoint even when the classifier's block boundary
    leaks a few rows of the adjacent field group in (real MPMS: the 40000 Oe ramp's first rows
    can trail the 500 Oe block) — without it those high-field rows spike the M(T) curve.
    """
    # TWO PASSES. The held-field label must be decided ACROSS blocks, not per block: two
    # blocks of one physical 40 kOe ramp had masked medians 40000.8870 and 39999.5860 and
    # setpoint_key's magnitude-blind integer rounding split them into 40001 and 40000, i.e.
    # two M(T) curves for one field. Pass 1 collects each block's masked arrays and median;
    # pass 2 labels them with a cluster shared across the whole file.
    kept: list[tuple] = []
    for blk in blocks:
        if blk.kind != "temperature":
            continue
        sl = slice(blk.start, blk.end)
        t_b, f_b = temp[sl], field[sl]
        m_b, c_b, iv_b = moment_per_fu[sl], chi_unit[sl], inv_chi[sl]
        base = (np.isfinite(t_b) & np.isfinite(iv_b) & np.isfinite(f_b) & (np.abs(f_b) > 1.0))
        if not base.any():
            continue
        med = float(np.median(f_b[base]))                   # block's held-field level
        tol = max(50.0, 0.1 * abs(med))                     # classifier field-plateau tolerance
        mask = base & (np.abs(f_b - med) <= tol)
        if not mask.any():
            continue
        t_m, f_m = t_b[mask], f_b[mask]
        kept.append((t_m, f_m, m_b[mask], c_b[mask], iv_b[mask], float(np.median(f_m))))

    labels = cluster_field_setpoints([k[5] for k in kept])
    out: list[TBlock] = []
    for (t_m, _f_m, m_m, c_m, iv_m), setp in zip([k[:5] for k in kept], labels):
        if not np.isfinite(setp):
            continue
        # min_len=5 (module default 3) merges noise turnarounds: a 3-point "warming" run
        # inside a 116-point cooling ramp at 294.8-300.0 K is instrument noise, not a
        # measurement. The module default is deliberately untouched -- other callers rely
        # on it. Measured radius: vsm_mt 7->5 blocks, vsm 23->11, mpms unchanged.
        for r in ramps_from_temps(t_m.tolist(), min_len=5):
            a, b = r["i0"], r["i1"] + 1                       # ramps indices are INCLUSIVE
            out.append(TBlock(direction=r["direction"], field_oe=float(setp),
                              temperature=t_m[a:b].tolist(), moment=m_m[a:b].tolist(),
                              chi=c_m[a:b].tolist(), inv_chi=iv_m[a:b].tolist()))
    return out

def _window(cfg, lo_key, hi_key, warnings):
    """The user's (lo, hi) fit window from cfg.vsm, or None when no bound is set.

    A bound that is not finite, or lo >= hi, is ignored with a warning naming the key
    (same rule as the heat-capacity curve limit): a typo must not silently fit nothing."""
    vcfg = getattr(cfg, "vsm", None)
    lo = getattr(vcfg, lo_key, None); hi = getattr(vcfg, hi_key, None)
    if lo is None and hi is None:
        return None
    if any(v is not None and not np.isfinite(v) for v in (lo, hi)) or (
            lo is not None and hi is not None and lo >= hi):
        warnings.append(f"vsm.{lo_key}={lo!r}, vsm.{hi_key}={hi!r} is not a valid "
                        "temperature window; ignored (the fit uses every point)")
        return None
    return (lo, hi)


def _tmax_rungs(cfg, warnings):
    """vsm.cw_ladder_tmax_k as a list of cutoffs, or None (the default T_min ladder). A list
    that is empty or holds a non-finite or non-positive value is ignored with a warning
    naming the key (a typo must not silently change which ladder ran)."""
    vals = getattr(getattr(cfg, "vsm", None), "cw_ladder_tmax_k", None)
    if vals is None:
        return None
    if not vals or any(not (np.isfinite(v) and v > 0) for v in vals):
        warnings.append(f"vsm.cw_ladder_tmax_k={list(vals)!r} is not a list of positive finite "
                        "temperatures; ignored (the default T_min ladder runs)")
        return None
    return [float(v) for v in vals]


def _in_window(T, win):
    m = np.ones(T.shape, bool)
    if win is not None:
        if win[0] is not None:
            m &= T >= win[0]
        if win[1] is not None:
            m &= T <= win[1]
    return m


def _window_failure(win, lo_key, hi_key, what, e):
    """Warning for a fit that failed under a USER window -- names the window and its keys."""
    lo = "" if win[0] is None else f"{win[0]:g}"
    hi = "" if win[1] is None else f"{win[1]:g}"
    return (f"{what} fit failed in the window [{lo}, {hi}] K (vsm.{lo_key} / "
            f"vsm.{hi_key}): {e}")


def _moment_notes(moment_source):
    """One warning when the moment came from the DC column instead of `Moment (emu)`.

    Emitted on every return path that carries data, so the provenance of the numbers is
    never lost to an early return."""
    if moment_source != "m_dc":
        return []
    return ["moment read from the DC column 'M-DC (emu)': this file's 'Moment (emu)' "
            "column is present but empty in every row (DC-mode ACMS measurement)"]


def _withhold_declined_modified_cw(data: dict) -> dict:
    """Decline rather than fabricate, at the JSON boundary (2026-11-14 review D5; the HC /
    power-law `withheld` pattern). A modified-CW parameter the fit flagged (`<p>_unresolved`,
    or any `_at_bound`, which voids the whole fit) is null in params/sigma; the numbers
    behind the refusal move to fit_modified.withheld so they can be inspected, never quoted."""
    fm = data.get("fit_modified")
    if not fm:
        return data
    names = modified_cw_declined(fm.get("quality_flags"))
    if not names:
        return data
    params, sigma = fm.get("params") or {}, fm.get("sigma") or {}
    fm["withheld"] = {"params": {k: params.get(k) for k in names},
                      "sigma": {k: sigma.get(k) for k in names}}
    for k in names:
        params[k] = None
        if k in sigma:
            sigma[k] = None
    # The covariance carries sigma^2 of the withheld parameters (and their correlations),
    # so it is withheld as a whole (O9); the published parameters keep their own sigma.
    if "covariance" in fm:
        fm["withheld"]["covariance"] = fm["covariance"]
        fm["covariance"] = None
    return data


class VSMAnalyzer:
    probe = "vsm"
    # Both masses GATE the VSM result (status "gated" without them), so they are required.
    needs = (Need("molar_mass", scope="header", required=True, units="g/mol"),
             Need("sample_mass", scope="header", required=True, units="mg"))

    def analyze(self, rawtable, cfg) -> Result:
        df, cmap = canonicalize_columns(rawtable.df, rawtable.header)
        header = rawtable.header
        mol = header.molar_mass
        mass_g = (header.mass_mg / 1000.0) if header.mass_mg else None
        prov = Provenance(file=getattr(rawtable, "path", None) or header.title or "",
                          sha256=_sha256(getattr(rawtable, "path", None)),
                          app_version=header.app_version, config=cfg.model_dump(mode="json"))
        for _k in ("field", "temperature"):
            if _k not in cmap.logical:
                return Result(status="error",
                              errors=[f"vsm needs a '{_k}' column (not found in this file)"],
                              data={"probe": "vsm"}, provenance=prov)
        # Moment source. `moment` normally, `m_dc` for DC-mode ACMS files. The test is
        # "absent OR UNUSABLE", not "absent": those files carry `Moment (emu)` in the
        # header and leave it empty in every row, so an absence-only check never fires
        # and the analyzer reports "no temperature sweep found" on a perfectly good ramp.
        # Pick the column with the MOST finite rows, not the first with >=1. A single stray
        # value decides nothing: on a DC-mode file one finite row in the otherwise-empty
        # `Moment (emu)` column flipped the source away from `m_dc` and destroyed the whole
        # result (ok + CW fit -> "insufficient physical points"). Ties keep declaration
        # order, so a normally-populated `moment` still wins over an equally-populated m_dc.
        moment, moment_source, _best = None, None, 0
        for _cand in ("moment", "m_dc"):
            if _cand not in cmap.logical:
                continue
            _arr = pd.to_numeric(df[cmap.logical[_cand]], errors="coerce").to_numpy(float)
            _n = int(np.isfinite(_arr).sum())
            if _n > _best:
                moment, moment_source, _best = _arr, _cand, _n
        if moment is None:
            _tried = [c for c in ("moment", "m_dc") if c in cmap.logical]
            return Result(
                status="error",
                errors=["vsm needs a 'moment' column (not found in this file)" if not _tried
                        else f"vsm found moment column(s) {_tried} but every row is empty"],
                data={"probe": "vsm"}, provenance=prov)
        field = pd.to_numeric(df[cmap.logical["field"]], errors="coerce").to_numpy(float)
        temp = pd.to_numeric(df[cmap.logical["temperature"]], errors="coerce").to_numpy(float)
        gates = []
        if mol is None:
            gates.append(Gate(need="molar_mass", reason="no MOLWGHT in header",
                              # `field`/`label` name the GUI box for this need, so the window
                              # can point at it instead of quoting a CLI flag at someone who
                              # has no command line. One spelling, pinned by a test.
                              remedy=remedy_for("molar_mass")))
        if mass_g is None:
            gates.append(Gate(need="sample_mass", reason="no MASS in header",
                              remedy=remedy_for("sample_mass")))
        if gates:
            _miss = [g.need for g in gates]
            caps = [Capability(name="molar_normalization", applicable=False,
                               reason="moment per formula unit and molar chi need the molar "
                               "mass and the sample mass; missing: " + ", ".join(_miss),
                               remedy=remedy_for(_miss[0])).model_dump(mode="json")]
            return Result(status="gated", confidence=0.5,
                          data={"probe": "vsm", "capabilities": caps},
                          gate=gates, provenance=prov)
        with np.errstate(divide="ignore", invalid="ignore"):
            moment_per_g = moment / mass_g
            moment_per_fu = (moment * 1e-3) * mol / (_MU_B_SI * _N_A * mass_g)
            chi_molar = moment_per_g / field * mol              # emu/(mol*Oe)  (CGS)
            chi_si = chi_molar * (4 * np.pi * 1e-6)             # m^3/mol       (SI)
            inv_chi_cgs = 1.0 / chi_molar
            inv_chi_si = 1.0 / chi_si
        # Bug 1: fit the inverse susceptibility in the REQUESTED unit system so that
        # the Curie constant C and mu_eff = k*sqrt(C) are self-consistent.
        is_si = cfg.unit_system == "SI"
        inv_chi = inv_chi_si if is_si else inv_chi_cgs
        # Dedicated per-block VSM classifier -> M(H) loops (additive). One loop per
        # contiguous field-sweep branch; same-rounded-T blocks stay separate loops;
        # row order preserved; non-finite rows dropped (JSON never carries NaN/inf).
        # Moment uses moment_per_fu (same convention as the existing moment arrays).
        blocks = classify_vsm_blocks(df, cmap, cfg)
        t_sec = time_seconds(df, cmap)
        t_org = float(np.nanmin(t_sec)) if t_sec is not None else None
        gap_warn = gap_warning(describe_gaps(df, cmap, cfg), max_gap_s(cfg) or 0.0,
                               what="M(H) loops and M(T) blocks")
        loops = []
        for blk in blocks:
            if blk.kind != "field":
                continue
            sl = slice(blk.start, blk.end)
            f_b = field[sl]; m_b = moment_per_fu[sl]; t_b = temp[sl]
            good = np.isfinite(f_b) & np.isfinite(m_b)
            if not good.any():
                continue
            t_good = t_b[np.isfinite(t_b)]
            setp = setpoint_key(float(np.median(t_good))) if t_good.size else float("nan")
            if not np.isfinite(setp):
                continue
            t_start = None
            if t_sec is not None:
                tb = t_sec[sl]
                tb = tb[np.isfinite(tb)]
                t_start = float((tb.min() - t_org) / 3600.0) if tb.size else None
            loops.append(MHLoop(temperature=float(setp),
                                field_oe=f_b[good].tolist(),
                                moment=m_b[good].tolist(),
                                n_points=int(good.sum()),
                                t_start_h=t_start))
        # Per-temperature-block M(T) arrays (additive): one TBlock per (block x monotone ramp),
        # unit-aware chi so the M(T)-family renderers can split warming/cooling on real files.
        chi_unit = chi_si if is_si else chi_molar
        t_blocks = _compute_t_blocks(blocks, temp, field, moment_per_fu, chi_unit, inv_chi)
        segs = [s for s in segment_sweeps(df, cmap, cfg) if s.swept.name == "temperature"]
        if not segs:
            # No M(T) sweep. If M(H) loops exist the file is legitimately M(H)-only ->
            # analyze ok (no CW fit). "no temperature sweep found" low_confidence is now
            # reserved for files with NEITHER sweep type.
            if loops:
                vd = VSMData(probe="vsm", inv_chi_unit="mol/m^3" if is_si else "mol*Oe/emu",
                             fit=None, loops=loops, ramps=[], t_blocks=t_blocks,
                             sample_inputs=sample_input_provenance(header),
                             capabilities=_vsm_capabilities(
                                 None, None, loops, t_blocks,
                                 "no M(T) temperature sweep in this file (M(H) loops only)"))
                _d = vd.model_dump(mode="json")
                if moment_source == "m_dc":
                    _d["moment_source"] = moment_source
                return Result(status="ok", confidence=0.6,
                              confidence_parts={"detector": 1.0, "segmentation": 1.0, "fit": None},
                              warnings=[*_moment_notes(moment_source),
                                        "M(H)-only file: field-sweep loops present, no M(T) "
                                        "temperature sweep -> Curie-Weiss fit skipped",
                                        *([gap_warn] if gap_warn else [])],
                              data=_d, provenance=prov)
            return Result(status="low_confidence", confidence=0.2,
                          warnings=[*_moment_notes(moment_source), "no temperature sweep found"],
                          data={"probe": "vsm", "reason": "no temperature sweep found",
                                **({"moment_source": moment_source} if moment_source == "m_dc" else {})},
                          provenance=prov)
        # Which ramp is THE Curie-Weiss fit. Neither point count nor field alone survives
        # contact with real data, so the choice is two-stage:
        #   1. Keep only ramps covering >=50% of the WIDEST candidate ramp's temperature
        #      span. A CW fit over a truncated window is not a CW fit -- on a real file the
        #      100 Oe ramps span just 2-50 K and fit theta = -216 K at r2 = 0.87, against
        #      -30 K at r2 = 0.99 for the full-range ramps.
        #   2. Among those, prefer the LOWEST |field| (CW wants low-field linear response;
        #      10 T is not), size only breaking ties -- on the real MPMS file the 40 kOe
        #      ramp beat the 500 Oe ramp by ONE point and silently moved theta.
        # Then walk the ranked candidates and take the first that actually SURVIVES the
        # physical-point mask. Selecting on nominal field alone loses the fit outright when
        # the lowest-|field| ramp is a nominal-zero / remanent-field ZFC run: every one of
        # its points fails |field| > 1 Oe and a perfectly good higher-field ramp goes unused.
        # Single-field files have one candidate class, so this reduces to the previous
        # behaviour and their results are unchanged.
        def _seg_span(s):
            t = temp[s.idx]
            t = t[np.isfinite(t)]
            return float(np.ptp(t)) if t.size else 0.0

        def _physical(i):
            # Bug 2: drop non-physical inv_chi: NaN/inf AND field~=0 points (chi=inf ->
            # inv_chi=0, which survives an isfinite mask but is meaningless -> flat fit).
            return i[(np.isfinite(temp[i]) & np.isfinite(inv_chi[i])
                      & np.isfinite(field[i]) & (np.abs(field[i]) > 1.0))]

        def _cw_rank(s):
            h = field[s.idx]
            h = h[np.isfinite(h)]
            return (abs(float(np.median(h))) if h.size else float("inf"), -s.idx.size)

        _widest_span = max((_seg_span(s) for s in segs), default=0.0)
        _full = [s for s in segs if _seg_span(s) >= 0.5 * _widest_span] or list(segs)
        keep = np.asarray([], dtype=int)
        _skipped_unusable = 0
        for _cand in sorted(_full, key=_cw_rank):
            _k = _physical(_cand.idx)
            if _k.size >= 3:
                keep = _k
                break
            _skipped_unusable += 1
        if keep.size < 3:
            return Result(status="low_confidence", confidence=0.2,
                          warnings=["too few physical points for Curie-Weiss fit "
                                    "(field ~ 0 or non-finite susceptibility)"],
                          data={"probe": "vsm", "reason": "insufficient physical points"}, provenance=prov)
        # User fit windows filter the points of the ramp chosen above; they take no part in
        # choosing it. The exported arrays are the whole ramp either way.
        warnings: list[str] = []
        cw_win = _window(cfg, "cw_fit_min_k", "cw_fit_max_k", warnings)
        mod_win = _window(cfg, "cw_mod_fit_min_k", "cw_mod_fit_max_k", warnings)
        T_k, inv_k = temp[keep], inv_chi[keep]
        cw_m, mod_m = _in_window(T_k, cw_win), _in_window(T_k, mod_win)
        fit, ladder, th_spread, mu_spread = None, [], None, None
        tmax_rungs = _tmax_rungs(cfg, warnings)
        try:
            fit, ladder, th_spread, mu_spread = fit_cw_ladder(
                T_k[cw_m], inv_k[cw_m], unit_system=cfg.unit_system,
                windowed=cw_win is not None, tmax_rungs=tmax_rungs)
        except (ValueError, ZeroDivisionError, np.linalg.LinAlgError) as e:
            if cw_win is None:
                return Result(status="error", confidence=0.0, errors=[f"Curie-Weiss fit failed: {e}"],
                              warnings=["Curie-Weiss fit failed"],
                              data={"probe": "vsm", "reason": "fit failure"}, provenance=prov)
            # A fit that fails because of the USER's window keeps the data: arrays, loops,
            # plots and export all survive, and the warning says which setting to change.
            warnings.append(_window_failure(cw_win, "cw_fit_min_k", "cw_fit_max_k",
                                            "Curie-Weiss", e))
        # PQ-3 Task 3: ALSO run the modified Curie-Weiss fit (chi = chi0 + C/(T-theta)) on the
        # SAME kept rows (inside its own window). Additive/non-blocking: failure ->
        # fit_modified=None + a warning, never errors the result.
        _mod_err = ""
        try:
            fit_modified = CurieWeissModel().fit(T_k[mod_m], inv_k[mod_m],
                                                 unit_system=cfg.unit_system, modified=True)
        except (ValueError, RuntimeError, ZeroDivisionError, np.linalg.LinAlgError) as e:
            fit_modified = None
            _mod_err = str(e)
            warnings.append(f"modified Curie-Weiss fit failed: {e}" if mod_win is None else
                            _window_failure(mod_win, "cw_mod_fit_min_k", "cw_mod_fit_max_k",
                                            "modified Curie-Weiss", e))
        # Drawn curves: from 1/chi = 0 at each fit's own theta to the top of the data (or
        # vsm.cw_curve_max_k), with the fitted range flagged inside them.
        top = float(np.max(T_k))
        curve_max = getattr(getattr(cfg, "vsm", None), "cw_curve_max_k", None)
        if curve_max is not None:
            if np.isfinite(curve_max) and curve_max > 0:
                top = float(curve_max)
            else:
                warnings.append(f"vsm.cw_curve_max_k={curve_max!r} is not a positive finite "
                                "temperature; the curves are drawn to the highest data "
                                "temperature instead")

        def _curve(fr, model, win):
            c = cw_curve(fr.params, model, fr.fit_range[0], fr.fit_range[1], top)
            c["window_k"] = list(win) if win is not None else [None, None]
            return c

        for fr, win in ((fit, cw_win), (fit_modified, mod_win)):
            if fr is not None and top < fr.fit_range[1]:
                where = "fit window" if win is not None else "fitted range"
                warnings.append(f"vsm.cw_curve_max_k={curve_max:g} K is below the top of the "
                                f"{fr.model} {where} ({fr.fit_range[1]:.4g} K); that curve "
                                f"is drawn to the top of the {where} instead")
        fit_curve = _curve(fit, "curie_weiss", cw_win) if fit is not None else None
        # A plain CW line that is <= 0 on its own window (C <= 0, theta inside it) or whose
        # theta lies below -T_max of it (T >> |theta| never reached) describes no Curie-Weiss
        # regime: the curve already says so; the FIT must too, so the flag reaches the CSV,
        # the GUI and the figure, and the result is not "ok".
        cw_unphysical = bool(fit_curve and fit_curve["reason"])
        if cw_unphysical:
            fit = fit.model_copy(update={"quality_flags": [*fit.quality_flags,
                                                           fit_curve["reason"]]})
        fit_modified_curve = None
        if fit_modified is not None:
            # built from the fit's own numbers (declined ones are nulled at the JSON boundary)
            fit_modified_curve = _curve(fit_modified, "curie_weiss_modified", mod_win)
            # A curve needs C, theta AND chi0 as measurements: any of them declined (the D5
            # rule of modified_cw_declined -- any _at_bound voids the whole fit) means no curve
            # at all. Stricter than the 2026-10-01 call that kept a curve with an unresolved
            # chi0: the 2026-11-14 D5 review draws no line from a declined value.
            no_curve = [f for f in fit_modified.quality_flags
                        if f.endswith("_at_bound")
                        or f in ("C_unresolved", "theta_unresolved", "chi0_unresolved")]
            if no_curve:
                fit_modified_curve.update({"t_grid": [], "inv_chi_fit": [], "in_fit_window": [],
                                           "zero_crossing": False, "reason": no_curve[0]})
            elif fit_modified_curve["reason"] == "theta_out_of_range":
                # theta far below -T_max: T >> |theta| is never reached, so these parameters
                # do not describe a Curie-Weiss regime. Flag the fit, keep its record (owner
                # call 2026-10-01), and draw only its window.
                fit_modified = fit_modified.model_copy(update={"quality_flags": [
                    *fit_modified.quality_flags, "theta_out_of_range"]})
        # Noiseless input (2026-11-14, owner decision Q6): a relative sigma below the shared
        # float-noise floor is published WITH a flag, never passed off as a measurement of
        # the scatter. Same floor as Hall (analyzers.hall.SIGMA_REL_FLOOR).
        from cryosweep_core.analyzers.hall import degenerate_residual_sigma
        _degen = [k for k in ("theta", "C") if fit is not None and k in fit.sigma and fit.params.get(k)
                  and degenerate_residual_sigma(fit.sigma[k], fit.params[k])]
        if _degen and "sigma_degenerate" not in fit.quality_flags:
            fit = fit.model_copy(update={"quality_flags": [*fit.quality_flags,
                                                           "sigma_degenerate"]})
            warnings.append(
                f"σ({', '.join(_degen)}) is at the float-noise floor (relative σ < 1e-6): the "
                "input has no scatter, so σ_stat is not an uncertainty estimate "
                "(flag sigma_degenerate)")
        # Paramagnetic-regime warning (spec §1.4): CW is asymptotic only for T >> |theta|.
        if fit is not None:
            tmin = float(fit.fit_range[0])
            abs_theta = abs(float(fit.params["theta"]))
            if tmin < abs_theta:
                warnings.append(
                    f"CW fit window extends below |theta| (T_min = {tmin:.1f} K < {abs_theta:.1f} K)"
                    " — low-T rows likely outside the paramagnetic regime; see cw_ladder")
        # Ramp-direction tags index the POST-FILTER exported arrays (temp[keep]).
        ramps = [Ramp(**r) for r in ramps_from_temps(temp[keep].tolist())]
        vd = VSMData(probe="vsm",
                     temperature=temp[keep].tolist(), field=field[keep].tolist(),
                     moment_emu_per_g=moment_per_g[keep].tolist(),
                     moment_per_fu=moment_per_fu[keep].tolist(),
                     chi_molar_cgs=chi_molar[keep].tolist(),
                     chi_molar_si=chi_si[keep].tolist(),
                     inv_chi=inv_chi[keep].tolist(),
                     inv_chi_unit="mol/m^3" if is_si else "mol*Oe/emu",
                     fit=fit, loops=loops, ramps=ramps, fit_modified=fit_modified,
                     t_blocks=t_blocks,
                     cw_ladder=ladder or None, theta_spread_k=th_spread,
                     mu_eff_spread=mu_spread,
                     sample_inputs=sample_input_provenance(header),
                     capabilities=_vsm_capabilities(
                         fit, fit_modified, loops, t_blocks,
                         "" if fit is not None else "Curie-Weiss fit failed in the user window",
                         modified_error=_mod_err),
                     fit_curve=fit_curve, fit_modified_curve=fit_modified_curve)
        data = vd.model_dump(mode="json")
        _withhold_declined_modified_cw(data)
        # Emitted ONLY on the fallback path, so a normal VSM file's JSON is unchanged
        # (these results are pinned byte-for-byte by the oracle tests).
        if moment_source == "m_dc":
            data["moment_source"] = moment_source
        # mu_eff = 2.827*sqrt(C) and C scales with molar_mass/mass_mg, so the reported moment
        # is only checkable against the numbers that produced it -- and whether a person typed
        # them. Same idiom as moment_source above.
        data["sample_inputs"] = sample_input_provenance(header)
        warnings.extend(_moment_notes(moment_source))
        if gap_warn:
            warnings.append(gap_warn)
        if fit is None:                      # failed in the user's window (see above)
            return Result(status="low_confidence", confidence=0.2,
                          confidence_parts={"detector": 1.0, "segmentation": 1.0, "fit": None},
                          warnings=warnings, data=data, provenance=prov)
        conf = _cw_confidence(fit)
        mag_parts = {"detector": 1.0, "segmentation": 1.0, "fit": fit.r2}
        status, why = status_from_confidence(conf, cfg.confidence_min, mag_parts,
                                             cause=_cw_confidence_cause(fit))
        warnings.extend(why)
        if cw_unphysical and status == "ok":
            # never a silent low_confidence: name the flag that set it
            status = "low_confidence"
            warnings.append(f"Curie-Weiss fit flagged {fit_curve['reason']}: the line describes "
                            "no Curie-Weiss regime on its window, so the result is not 'ok'")
        return Result(status=status, confidence=conf,
                      confidence_parts=mag_parts,
                      warnings=warnings, data=data, provenance=prov)
