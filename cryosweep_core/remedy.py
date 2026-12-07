"""Structured remedies and confidence wording shared by every analyzer (O6f).

Owner decision Q18a (2026-11-14 review D13 / GUI review U3f): core text names the CLI form,
and every gate carries a STRUCTURED `remedy` that each front end words itself. A gate's
remedy dict keeps its original keys (`flag`, `example` -- the CLI form, and `field` -- the
GUI box label) and adds `cli_flag`, `label` and `example_value` (plus `unit` where the value
has one), so a front end with no command line never has to quote a flag.

Free-text messages (warnings, capability reasons) that name a CLI command put it in a
trailing `[CLI: ...]` hint. `strip_cli_hints` drops those hints for a front end that has no
command line; the diagnosis before the hint must read whole on its own.

Owner decision Q17a (review D11b) and D11a: a low_confidence status always comes with a
warning saying why, and a confidence that is a set value rather than a measurement is
labelled `fixed_prior` in confidence_parts and named as such when it drives the status.
"""
from __future__ import annotations

import math
import re

FIXED_PRIOR = "fixed_prior"

#: need key -> (CLI flag, GUI box label, example value, unit or None, extra CLI tail)
_TABLE = {
    "hall_channel": ("--hall-channel", "Hall channel", "1", None, ""),
    "hall_thickness": ("--thickness", "Thickness", "0.07", "mm", " --thickness-unit mm"),
    "molar_mass": ("--molar-mass", "Molar mass", "200.0", None, ""),
    "sample_mass": ("--mass-mg", "Sample mass", "5.0", "mg", ""),
    "width_mm": ("--width-mm", "Width", "1.0", "mm", ""),
    "thickness_mm": ("--thickness-mm", "Thickness", "0.1", "mm", ""),
    "length_mm": ("--length-mm", "Length", "2.0", "mm", ""),
    "long_channel": ("--long-channel", "Longitudinal channel", "1", None, ""),
}


def make_remedy(cli_flag: str, label: str, example_value: str, *, unit: str | None = None,
                cli_example: str | None = None) -> dict[str, str]:
    """The structured remedy for one user input. `example` stays the full CLI form."""
    r = {"flag": cli_flag, "example": cli_example or f"{cli_flag} {example_value}",
         "field": label, "cli_flag": cli_flag, "label": label,
         "example_value": str(example_value)}
    if unit:
        r["unit"] = unit
    return r


def remedy_for(key: str, example_value: str | None = None) -> dict[str, str]:
    """The structured remedy for a known input key (see _TABLE)."""
    flag, label, ex, unit, tail = _TABLE[key]
    ex = example_value or ex
    return make_remedy(flag, label, ex, unit=unit, cli_example=f"{flag} {ex}{tail}")


def cli_hint(text: str) -> str:
    """A trailing CLI hint for free text: ' [CLI: <text>]'."""
    return f" [CLI: {text}]"


_HINT_RE = re.compile(r"\s*\[CLI: [^\]]*\]")


def strip_cli_hints(text: str) -> str:
    """Remove every `[CLI: ...]` hint (for a front end with no command line)."""
    return _HINT_RE.sub("", text or "")


# ---- confidence --------------------------------------------------------------------

_NOT_A_SCORE = {"fit_n"}          # counts, not 0..1 confidence terms


def low_confidence_warning(conf: float, confidence_min: float, parts: dict | None,
                           prior_why: str = "", cause: str = "") -> str:
    """Why a result is low_confidence: the confidence, the threshold and what bound it.

    *cause* is the analyzer's own account of how it computed *conf* (e.g. a penalty applied
    to r2); pass it whenever the confidence is not simply one of the parts. Without it a
    part is named as the cause only if its value IS the confidence (VERIFY-O6F: naming
    fit = 0.987 under a confidence of 0.493 blamed the wrong thing)."""
    parts = parts or {}
    prior = parts.get(FIXED_PRIOR)
    head = f"confidence {conf:.3g} below confidence_min {confidence_min:.3g}"
    if cause:
        return f"{head}: {cause}"
    if prior is not None and math.isclose(prior, conf):
        why = f" ({prior_why})" if prior_why else ""
        return (f"{head}: it is a fixed prior of {prior:.3g}{why}, a set value rather than "
                "a measure derived from the data")
    scored = {k: v for k, v in parts.items()
              if k not in _NOT_A_SCORE and k != FIXED_PRIOR
              and isinstance(v, (int, float)) and math.isfinite(v)}
    if not scored:
        return f"{head}: no confidence part carries a usable value"
    k = min(scored, key=scored.get)
    if math.isclose(scored[k], conf, rel_tol=1e-9, abs_tol=1e-12):
        return f"{head}: lowest confidence part is {k} = {scored[k]:.3g}"
    listed = ", ".join(f"{n} = {v:.3g}" for n, v in scored.items())
    return (f"{head}: the reported {conf:.3g} is not any single confidence part "
            f"({listed}); the analyzer derived it from them")


def status_from_confidence(conf: float, confidence_min: float, parts: dict | None,
                           prior_why: str = "", cause: str = "") -> tuple[str, list[str]]:
    """('ok', []) or ('low_confidence', [why]) -- never a silent low_confidence."""
    if conf >= confidence_min:
        return "ok", []
    return "low_confidence", [low_confidence_warning(conf, confidence_min, parts, prior_why,
                                                     cause)]
