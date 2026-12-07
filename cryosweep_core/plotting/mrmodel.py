"""D1 (consolidation stage B): the MR figure knobs and their ONE resolver.

Four knobs on PlotSpec describe an MR figure:
  WHAT    mr_parts    even | raw | odd | even+raw
          raw_style   auto | lines | markers   (styles the raw loop of even+raw only)
  HOW     mr_display  auto | mirrored | measured | paired | half | both_pairs
            measured = every main-branch point of the part at its own sign (the catalog series)
            paired   = genuine time-reversal pairs only, at their own sign, plus the B = 0 vertex
  LAYOUT  mr_layout   single | stacked (even over odd, sharing B);  split_t_K as built (split.py)

resolve_mr(spec, kind) is the only place that reads the raw knob values. Every MR entry point
(render_kind before the split, resistivity_mr_pct, its display renderer, MR(T), Kohler) calls it,
and everything downstream compares only the RESOLVED values: the CLI and the GUI write PlotSpec
with model_copy / setattr, which bypass pydantic validators, so the spec's own before-validator
(PlotSpec._mr_aliases, for files) cannot be the only normaliser.

Old spellings are aliases, value-based and unconditional (never gated on a store version):
  mr_display lines_even -> mr_parts even+raw, raw_style lines, mr_display paired
  mr_display stacked    -> mr_layout stacked, mr_display paired
  mr_parts both         -> mr_parts even+raw, raw_style markers
An explicit raw_style is kept (the alias fills raw_style only when it is unset or auto).
The two mr_display aliases apply only where mr_display does (resistivity_mr_pct, its split
composite); on MR(T) and Kohler they are dropped, so an old command draws what P0 drew.
Deprecated in 0.8.0, removed no earlier than 0.10.0 (options.DEPRECATED_VALUES).

Valid cells are exactly those with a code path in 0.8.0 before the consolidation; every other
cell is DECLINED: no figure, the reason below in the warning, plot null. New cells come later
as listed look changes with previews, never as a side effect of this resolver.
Qt-free and matplotlib-free (core invariant).
"""
from __future__ import annotations

import dataclasses

PARTS = ("even", "raw", "odd", "even+raw")
RAW_STYLES = ("auto", "lines", "markers")
DISPLAYS = ("auto", "mirrored", "measured", "paired", "half", "both_pairs")
LAYOUTS = ("single", "stacked")

LOOP_KIND = "resistivity_mr_pct"
MR_T_KIND = "resistivity_mr_pct_t"
KOHLER_KIND = "resistivity_kohler"
#: the kinds resolve_mr governs (the MR parts kinds and Kohler)
MR_KINDS = (LOOP_KIND, MR_T_KIND, KOHLER_KIND)

DEPRECATED_SINCE = "0.8.0"
DEPRECATED_REMOVED_IN = "0.10.0"
#: (field, old value) -> the new knobs it stands for
ALIASES = {
    ("mr_display", "lines_even"): {"mr_parts": "even+raw", "raw_style": "lines",
                                   "mr_display": "paired"},
    ("mr_display", "stacked"): {"mr_layout": "stacked", "mr_display": "paired"},
    ("mr_parts", "both"): {"mr_parts": "even+raw", "raw_style": "markers"},
}

_PREFIX = "MR figure declined: "


class MRDeclined(ValueError):
    """An MR knob combination without a figure (the reason is the message)."""


@dataclasses.dataclass(frozen=True)
class ResolvedMR:
    parts: str            # even | raw | odd | even+raw
    raw_style: str        # auto (no raw drawn, or the loop style for raw) | lines | markers
    display: str          # auto (the results-dependent rule, render time) | a DISPLAYS value
    layout: str           # single | stacked
    aliases: tuple        # ((field, old value), ...) spelled the old way
    declined: str | None  # the reason, or None
    spec: object          # the PlotSpec carrying the resolved values


#: the kinds on which mr_display / mr_layout are not applicable (ignored, as at P0): there a
#: display alias (lines_even, stacked) is dropped, never expanded into mr_parts / raw_style
NO_DISPLAY_KINDS = (MR_T_KIND, KOHLER_KIND)


def expand_aliases(values: dict, kind: str | None = None) -> tuple[dict, list]:
    """Apply ALIASES to a dict of knob values (the four mr_* / raw_style keys, others passed
    through). Returns (new dict, [(field, old value), ...]). Idempotent.

    With `kind` in NO_DISPLAY_KINDS (MR(T), Kohler), the display aliases are dropped instead
    of expanded: mr_display does not apply there (at P0 it was a silent no-op), so an old
    `--mr-display lines_even` must not turn into mr_parts even+raw / raw_style lines on those
    kinds. The mr_parts alias (both) stays unconditional: MR(T) honoured mr_parts at P0."""
    out = dict(values)
    used = []
    if kind in NO_DISPLAY_KINDS and (("mr_display", out.get("mr_display")) in ALIASES):
        used.append(("mr_display", out["mr_display"]))
        out["mr_display"] = None
    for field in ("mr_display", "mr_parts"):           # the display alias may set mr_parts
        key = (field, out.get(field))
        if key in ALIASES:
            used.append(key)
            for k, v in ALIASES[key].items():
                if k == "raw_style" and out.get("raw_style") not in (None, "auto"):
                    continue                           # an explicit raw_style is kept
                out[k] = v
    return out, used


def catalog_parts(spec) -> str:
    """The part token the series selection reads (catalog.select_series) for ANY spec: the
    mr_parts alias applied, None -> even. Display aliases are not applied here: they come
    through resolve_mr, which hands the selection an already-resolved spec."""
    p = getattr(spec, "mr_parts", None)
    if p == "both":
        return "even+raw"
    return p or "even"


def _decline(cell, why):
    return f"{_PREFIX}{cell}: {why}"


#: reasons, by (part, display) on the loop kind (single layout)
_LOOP_REASONS = {
    ("raw", "mirrored"): "a raw branch of a hysteretic loop is not symmetric; mirroring would "
                         "invent a -B branch that was never measured",
    ("raw", "half"): "half would crop away the -B branch and the loop's asymmetry (use "
                     "xmin/xmax to zoom)",
    ("raw", "both_pairs"): "both_pairs needs time-reversal pairs; a raw branch has none",
    ("raw", "paired"): "paired draws genuine time-reversal pairs; a raw branch is not a pair "
                       "(use mr_parts even+raw with mr_display paired)",
    ("odd", "mirrored"): "the odd part is antisymmetric in B; a copy at -B with the same sign "
                         "would be an invented point",
    ("odd", "both_pairs"): "both_pairs is a diagnostic of the even part only",
    ("odd", "half"): "no figure draws the odd part on B >= 0 yet (use mr_display measured)",
    ("odd", "paired"): "the odd part at genuine pairs is drawn only in the stacked layout "
                       "(mr_layout stacked with mr_parts even)",
    ("even", "paired"): "no figure draws the even part alone at genuine pairs yet (use mr_parts "
                        "even+raw, or mr_layout stacked)",
    ("even+raw", "mirrored"): "no figure mirrors the even part with the raw loop yet; the raw "
                              "loop is never mirrored (use mr_display measured or paired)",
    ("even+raw", "half"): "no figure crops the even part with the raw loop to B >= 0 yet (use "
                          "mr_display measured or paired)",
    ("even+raw", "both_pairs"): "both_pairs is a diagnostic of the even part only",
}
_STYLE_REASONS = {
    ("measured", "lines"): "with mr_display measured the raw loop is drawn as hollow markers "
                           "only (raw_style markers); raw lines go with mr_display paired",
    ("paired", "markers"): "with mr_display paired the raw loop is drawn as thin lines only "
                           "(raw_style lines); raw markers go with mr_display measured",
}
_STACKED_REASONS = {
    "mirrored": "the odd panel cannot be mirrored (odd is antisymmetric) and both panels share "
                "one field axis",
    "both_pairs": "both_pairs is a single-panel diagnostic of the even part",
    "half": "no stacked figure on B >= 0 yet (use mr_display paired)",
    "measured": "the stacked figure draws the genuine pairs at their own sign (use mr_display "
                "paired)",
}


def resolve_mr(spec, kind: str) -> ResolvedMR:
    """Resolve the MR knobs of `spec` for plot kind `kind` (see the module docstring).

    The auto rules: mr_parts auto = even, except mr_display paired on a single loop panel =
    even+raw (the one paired single-panel figure). mr_display auto stays the pre-consolidation
    rule, applied at render time from the results (mirrored where a loop was separated and the
    parts are even with no curves, else measured), and is layout-aware: stacked -> paired, and
    even+raw with raw_style lines -> paired. raw_style auto on even+raw = the style of its
    cell (measured: markers; paired: lines). On MR(T) and Kohler, mr_display and mr_layout do
    not apply (ignored, as before)."""
    raw = {k: getattr(spec, k, None) for k in ("mr_parts", "raw_style", "mr_display",
                                                 "mr_layout")}
    v, used = expand_aliases(raw, kind)
    parts = v["mr_parts"] or "auto"
    style = v["raw_style"] or "auto"
    display = v["mr_display"] or "auto"
    layout = v["mr_layout"] or "single"
    reason = None
    if kind == LOOP_KIND:
        if parts == "auto":
            parts = "even+raw" if (display == "paired" and layout == "single") else "even"
        if display == "auto":
            if layout == "stacked" or (parts == "even+raw" and style == "lines"):
                display = "paired"
        if parts == "even+raw" and style == "auto":
            style = "lines" if display == "paired" else "markers"
        if layout == "stacked":
            if parts != "even":
                reason = _decline(f"mr_layout stacked with mr_parts {parts}",
                                  "the stacked layout draws the even part over the odd part "
                                  "(use mr_parts even)")
            elif display in _STACKED_REASONS:
                reason = _decline(f"mr_layout stacked with mr_display {display}",
                                  _STACKED_REASONS[display])
        else:
            eff = "measured" if display == "auto" else display
            if (parts, eff) in _LOOP_REASONS:
                reason = _decline(f"mr_parts {parts} with mr_display {display}",
                                  _LOOP_REASONS[(parts, eff)])
            elif parts == "even+raw" and (eff, style) in _STYLE_REASONS:
                reason = _decline(f"mr_parts even+raw, raw_style {style} with mr_display "
                                  f"{display}", _STYLE_REASONS[(eff, style)])
    elif kind == MR_T_KIND:
        if parts == "auto":
            parts = "even"
        if getattr(spec, "mr_fields_T", None) and parts != "even":
            reason = _decline(f"{kind} at fixed fields (mr_fields_T) with mr_parts {parts}",
                              "MR(T) at fixed fields is drawn from the even part only")
        elif parts == "even+raw":
            if style == "auto":
                style = "markers"
            if style == "lines":
                reason = _decline(f"{kind} with mr_parts even+raw, raw_style lines",
                                  "MR(T) draws the raw points as hollow markers only "
                                  "(raw_style markers)")
    elif kind == KOHLER_KIND:
        if parts == "auto":
            parts = "even"
        if parts != "even":
            reason = _decline(f"{kind} with mr_parts {parts}",
                              "the Kohler plot is the even part only (Kohler's rule scales "
                              "the symmetric MR)")
    else:
        parts = catalog_parts(spec) if parts == "auto" else parts
    upd = {"mr_parts": parts, "raw_style": style, "mr_display": display, "mr_layout": layout}
    new = spec.model_copy(update=upd) if hasattr(spec, "model_copy") else spec
    return ResolvedMR(parts=parts, raw_style=style, display=display, layout=layout,
                      aliases=tuple(used), declined=reason, spec=new)


def resolved_spec(spec, kind: str, decline: bool = True):
    """The spec with its MR knobs resolved for `kind` (unchanged for other kinds). With
    `decline`, an invalid cell raises MRDeclined with its reason."""
    if kind not in MR_KINDS:
        return spec
    from cryosweep_core.plotting.spec import PlotSpec
    rm = resolve_mr(spec if spec is not None else PlotSpec(), kind)
    if decline and rm.declined:
        raise MRDeclined(rm.declined)
    return rm.spec
