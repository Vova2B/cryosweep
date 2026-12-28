from __future__ import annotations
import argparse, json, re, sys, hashlib, pathlib
from cryosweep_core.io.loader import load_dat, expand_user_path
from cryosweep_core.config import RunConfig
from cryosweep_core.registry import build_default_registry
from cryosweep_core.detect.probe import detect_probe
from cryosweep_core.io.columns import canonicalize_columns
from cryosweep_core.result import EXIT_CODES, Result, Provenance
from cryosweep_core.io.export import export_result
from cryosweep_core.reports import build_report
from cryosweep_core.discovery import discover
from cryosweep_core.schema import (get_schema, unknown_keys, SCHEMA_NAMES,
                                   DEPRECATED_SCHEMA_ALIASES)

def _float_list(v):
    """'30,50,100' -> [30.0, 50.0, 100.0]; a value that is not a positive finite number is
    a usage error naming the flag, not a later config-validation error."""
    import math
    try:
        out = [float(x) for x in v.split(",") if x.strip()]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected K[,K...], got {v!r}")
    if not out or not all(math.isfinite(x) and x > 0 for x in out):
        raise argparse.ArgumentTypeError(f"expected positive finite temperatures, got {v!r}")
    return out


def _ahe_hc_arg(v):
    """'150:0.1,100:0.95' -> {150.0: 0.1, 100.0: 0.95}. |H_c| is a magnitude: negative or
    non-finite values are rejected here (AHE review m5) so they surface as a usage error
    naming --ahe-hc, not as a later "--config:" validation error."""
    import math
    try:
        d = {float(t): float(h) for t, h in (kv.split(":") for kv in v.split(",") if kv)}
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected T:HC[,T:HC...], got {v!r}")
    if not all(math.isfinite(t) for t in d) or not all(math.isfinite(h) and h >= 0
                                                       for h in d.values()):
        raise argparse.ArgumentTypeError(
            f"|H_c| must be a finite value >= 0 (tesla) per finite temperature, got {v!r}")
    return d


def _skip_rows_arg(v):
    """--skip-rows accepts the word 'auto' or a non-negative integer, and nothing else.

    Parsed here rather than left to pydantic so a typo fails at the command line with the
    usage text, instead of surfacing later as a config validation error.
    """
    if v == "auto":
        return "auto"
    try:
        n = int(v)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(f"expected 'auto' or a non-negative integer, got {v!r}")
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {n}")
    return n


def _sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16]

_PYDANTIC_URL = re.compile(r"\n?\s*For further information visit \S+")
_PYDANTIC_BRACKET = re.compile(r"\s*\[type=[^\]]*\]")


def _clean_err(e) -> str:
    """Error text without pydantic's documentation URL and `[type=..., input_value=...]`
    internals (CLI review 4.9): the field path and the message stay."""
    return _PYDANTIC_BRACKET.sub("", _PYDANTIC_URL.sub("", str(e))).strip()


def _error_result(errors, file="", cfg=None) -> dict:
    return Result(status="error", errors=list(errors),
                  provenance=Provenance(file=str(file or ""), sha256="", app_version=None,
                                        config=cfg.model_dump(mode="json") if cfg else {})
                  ).model_dump(mode="json")


class _JsonArgParser(argparse.ArgumentParser):
    """Usage errors are a JSON error envelope on stdout (exit 2), like every other failure,
    so an agent never has to parse argparse usage text (CLI review D10b)."""

    def error(self, message):
        message = self._near_miss(message)
        sys.stderr.write(self.format_usage() + f"error: {message}\n")
        _emit(_error_result([message]))
        raise SystemExit(2)

    def _near_miss(self, message):
        """D3 (verify round 1, S5): an unknown flag gets "(did you mean --x?)" from difflib
        over this parser's option strings. The message and exit code are otherwise unchanged."""
        pre = "unrecognized arguments: "
        if not message.startswith(pre):
            return message
        import difflib
        known = [o for o in self._option_string_actions if o.startswith("--")]
        sugg = []
        for tok in message[len(pre):].split():
            if not tok.startswith("--"):
                continue
            hit = difflib.get_close_matches(tok.split("=", 1)[0], known, n=1, cutoff=0.6)
            if hit and hit[0] not in sugg:
                sugg.append(hit[0])
        if not sugg:
            return message
        return message + " (did you mean " + " or ".join(sugg) + "?)"


_COMMANDS = (
    ("detect", "identify the probe (VSM, ACMS, HC, TTO, resistivity, Hall, ...)"),
    ("analyze", "detect, segment and fit; one JSON envelope with status and gate[]"),
    ("fit", "alias of analyze"),
    ("export", "analyze, then write CSV/JSON tables to --out (siblings of the stem)"),
    ("report", "analyze, then print a Markdown report on stdout"),
    ("plot", "analyze, then draw --plot-kind (or every kind with --all) to --out"),
    ("probes", "list probes (with a FILE: the detected probe)"),
    ("fits", "list fits (with a FILE: those that apply)"),
    ("plots", "list plot kinds (with a FILE: per-kind availability, options, curve keys)"),
    ("options", "list figure options: options [--kind KEY] [--json]"),
    ("observables", "list observables"),
    ("schema", "print a JSON schema: schema <result|fit|config|analyze:...|run>"),
    ("run", "run a pipeline JSON: run <pipeline.json> (detect/analyze steps)"),
    ("hall", "analyze as field-sweep Hall; needs --hall-channel and --thickness"),
    ("hall-tdep", "analyze as temperature-dependent Hall; needs --hall-channel, --thickness"),
)


def _command_help() -> str:
    w = max(len(c) for c, _ in _COMMANDS)
    return "commands:\n" + "\n".join(f"  {c.ljust(w)}  {h}" for c, h in _COMMANDS) + (
        "\n\nEvery command prints exactly one JSON envelope on stdout (report prints "
        "Markdown); logs go to stderr. Exit codes: 0 ok, 2 error, 10 gated, "
        "11 low_confidence (schema with an unknown name: 3).")


def _existing_siblings(out) -> set:
    """Files already on disk that an --out stem could write over (CLI review 4.2)."""
    p = pathlib.Path(out)
    stem = p.stem if p.suffix.lower() == ".png" else p.name
    try:
        return {str(q.resolve()) for q in (p.parent if str(p.parent) else pathlib.Path("."))
                .iterdir() if q.is_file() and q.name.startswith(stem)}
    except OSError:
        return set()


def _flatten_paths(x) -> list:
    if isinstance(x, (list, tuple, set)):
        return [q for i in x for q in _flatten_paths(i)]
    if isinstance(x, dict):
        return [q for i in x.values() for q in _flatten_paths(i)]
    return [str(x)] if x else []


def _plot_deprecations(a, lay_raw) -> list:
    """Consolidation D1: the deprecated MR spellings this plot command used -- as flags, or in
    a --layout-file's plots[].spec -- once each, as options.deprecated_values() entries plus
    `where` (the flag or the file)."""
    from cryosweep_core.plotting.options import deprecation_for
    out, seen = [], set()

    def add(field, value, where):
        d = deprecation_for(field, value)
        if d is not None and (field, value) not in seen:
            seen.add((field, value))
            out.append({**d, "where": where})
    add("mr_parts", getattr(a, "mr_parts", None), "flag")
    add("mr_display", getattr(a, "mr_display", None), "flag")
    if isinstance(lay_raw, dict):
        for e in lay_raw.get("plots") or []:
            sp = e.get("spec") if isinstance(e, dict) else None
            if isinstance(sp, dict):
                for f in ("mr_parts", "mr_display"):
                    add(f, sp.get(f), "--layout-file")
    return out


class _LayoutWatch:
    """Context manager: collects matplotlib layout warnings raised while figures are drawn
    (constrained/tight layout not applied, axes collapsed: KNOWN-ISSUES 41). They used to be
    a stderr line only while the figure was listed as a success (CLI review D8c)."""

    def __enter__(self):
        import warnings
        self._cm = warnings.catch_warnings(record=True)
        self._rec = self._cm.__enter__()
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc):
        self._cm.__exit__(*exc)
        return False

    def warnings(self) -> list:
        seen, out = set(), []
        for w in self._rec:
            m = str(w.message)
            from cryosweep_core.plotting.options import OPTION_WARNING_PREFIXES
            if m.startswith(("figure size: ", "field grid: ", "MR display: ", "legend: ",
                             *OPTION_WARNING_PREFIXES)) and m not in seen:
                seen.add(m)
                out.append(m)
            elif "layout" in m.lower() and m not in seen:
                seen.add(m)
                out.append(f"plot layout problem (the figure may be unreadable): {m}")
        return out


def _overwrite_warning(before: set, written) -> list:
    hit = sorted({str(pathlib.Path(w).resolve()) for w in _flatten_paths(written)} & before)
    if not hit:
        return []
    return [f"overwrote {len(hit)} existing file(s): "
            + ", ".join(pathlib.Path(h).name for h in hit[:5]) + (" ..." if len(hit) > 5 else "")
            + " (choose a new --out to keep them)"]


_RUN_SCHEMA = {
    "title": "cryosweep run envelope",
    "description": "Printed by `cryosweep run <pipeline.json>`. The pipeline envelope is not "
                   "the Result envelope: it holds one entry per step. status/errors are "
                   "additive uniform keys; error (a string) is the legacy key, kept.",
    "type": "object",
    "required": ["results", "exit", "status", "errors"],
    "properties": {
        "results": {"type": "array", "description": "one object per step, in order: "
                    "{command, status, ...}; detect adds probe/score, analyze adds "
                    "confidence/data, a failed step adds file/error",
                    "items": {"type": "object", "required": ["command", "status"]}},
        "exit": {"type": "integer", "description": "process exit code: worst step "
                 "(0 ok, 11 low_confidence, 10 gated, 2 error)"},
        "status": {"enum": ["ok", "low_confidence", "gated", "error"],
                   "description": "worst status over the steps; error if the pipeline file "
                   "itself could not be read"},
        "errors": {"type": "array", "items": {"type": "string"},
                   "description": "every error message (pipeline file, then failed steps)"},
        "error": {"type": "string", "description": "legacy: only present when the pipeline "
                  "file could not be loaded"},
    },
}


def _run_envelope(out: dict) -> dict:
    from cryosweep_core.pipeline import _SEVERITY
    errors = [out["error"]] if "error" in out else []
    errors += [f"{r.get('file', r['command'])}: {r['error']}" for r in out["results"]
               if r.get("error")]
    status = "error" if "error" in out else max(
        (r.get("status", "error") for r in out["results"]),
        key=lambda s: _SEVERITY.get(s, 3), default="ok")
    return {**out, "status": status, "errors": errors}


def _emit(obj: dict) -> None:
    # deterministic: sorted keys, compact-but-stable separators.
    # allow_nan=False: reject bare NaN/Infinity (invalid RFC-8259 JSON that
    # strict agent parsers reject). Raises ValueError if a non-finite slips
    # through; the main() try/except degrades to an error envelope.
    sys.stdout.write(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")

def _load(path, molar_mass=None, mass_mg=None):
    from cryosweep_core.io.header import apply_sample_inputs
    # apply_sample_inputs ignores None entries, so passing both flags unconditionally does
    # not mark an untouched input as user-supplied.
    return apply_sample_inputs(load_dat(path),
                               {"molar_mass": molar_mass, "mass_mg": mass_mg})

def _analyze(rt, cfg):
    from cryosweep_core.analyzers.dispatch import analyze_file
    return analyze_file(rt, cfg, build_default_registry())

def _utf8_stdio() -> None:
    # The envelope is JSON (RFC 8259: UTF-8) and carries sigma/rho/... unescaped. On Windows
    # a piped stdout/stderr defaults to the ANSI codepage (cp1252), which cannot encode them
    # and turned whole runs into status "error". A no-op where stdio is already UTF-8.
    for s in (sys.stdout, sys.stderr):
        enc = (getattr(s, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        if enc != "utf8" and hasattr(s, "reconfigure"):
            try:
                s.reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass

def build_parser() -> argparse.ArgumentParser:
    """The `cryosweep` argument parser (hand-written; stage A of the consolidation only factored
    it out of main). Defaults stay None where a flag must override a --config / --style-file /
    --layout-file value only when typed. Figure and analysis options are described, not
    generated, by cryosweep_core/plotting/options.py; tests/core/test_options_gates.py keeps
    the two in step (G1)."""
    ap = _JsonArgParser(prog="cryosweep", description="PPMS/MPMS .dat analysis.",
                        epilog=_command_help(),
                        formatter_class=argparse.RawDescriptionHelpFormatter)
    # --version fires during parsing, before the required `command` positional is checked,
    # so `cryosweep --version` works with no subcommand. Single-sourced from the package:
    # tests/core/test_version_consistency.py keeps that in step with pyproject/CITATION.
    from cryosweep_core import __version__ as _v
    ap.add_argument("--version", action="version", version=f"cryosweep {_v}")
    ap.add_argument("command", choices=["detect", "analyze", "fit", "export", "report", "plot",
                                        "probes", "fits", "plots", "observables", "schema", "run",
                                        "hall", "hall-tdep", "options"], metavar="command",
                    help="what to do; see the command list below")
    ap.add_argument("file", nargs="?", default=None,
                    help="the .dat file (run: pipeline.json; schema: a schema name)")
    ap.add_argument("--out", default="cryosweep_out",
                    help="export/plot: output stem (siblings are written next to it; "
                         "existing files are overwritten, with a warning)")
    # default None (not "CGS") so a --config file's unit_system is only overridden when the
    # flag is actually typed; RunConfig itself still defaults to CGS.
    ap.add_argument("--legacy-names", action="store_true", default=False,
                    help="export: write the pre-0.8 CSV column names and direction encoding "
                         "(0.8.x only; see CHANGELOG 0.8.0)")
    ap.add_argument("--unit-system", default=None, choices=["CGS", "SI"],
                    help="CGS (default) or SI")
    ap.add_argument("--config", default=None,
                    help="RunConfig JSON file (schema: `cryosweep schema config`); "
                         "explicit flags override it per key")
    ap.add_argument("--molar-mass", type=float, default=None,
                    help="molar mass in g/mol (VSM: mu_eff and per-mole quantities)")
    ap.add_argument("--mass-mg", type=float, default=None,
                    help="sample mass in mg (VSM/HC: per-gram and per-mole quantities)")
    # Sample geometry (RunConfig.geometry), one model for every probe: rho = R*A/L with
    # A = --area-mm2 or --width-mm x --thickness-mm, L = --length-mm (voltage-contact
    # distance). Complete geometry takes precedence over the file's resistivity column.
    ap.add_argument("--width-mm", type=float, default=None,
                    help="sample width (mm); A = width x thickness")
    ap.add_argument("--thickness-mm", type=float, default=None,
                    help="sample thickness (mm) for rho = R*A/L (Hall's R_H uses --thickness)")
    ap.add_argument("--length-mm", type=float, default=None,
                    help="voltage-contact distance L (mm) for rho = R*A/L")
    ap.add_argument("--area-mm2", type=float, default=None,
                    help="current-carrying cross-section A (mm^2), instead of width x thickness")
    ap.add_argument("--probe", default=None, help="override detected probe (e.g. hall)")
    ap.add_argument("--hall-channel", type=int, default=None,
                    help="hall/hall-tdep: bridge channel carrying the Hall signal")
    ap.add_argument("--long-channel", type=int, default=None,
                    help="hall: bridge channel carrying R_xx (for mobility)")
    ap.add_argument("--long-file", default=None,
                    help="hall: separate file holding R_xx (for mobility)")
    ap.add_argument("--thickness", type=float, default=None,
                    help="hall/hall-tdep: sample thickness (unit: --thickness-unit); must be > 0")
    ap.add_argument("--thickness-unit", default="mm", choices=["mm", "um", "nm"],
                    help="unit of --thickness (default mm)")
    ap.add_argument("--geometry-sign", type=int, default=None, choices=[1, -1],
                    help="hall: -1 reverses the wiring sign (a negative --thickness is invalid)")
    ap.add_argument("--temp-interval", type=float, default=None,
                    help="hall-tdep: temperature match interval in K; must be > 0")
    ap.add_argument("--skip-rows", type=_skip_rows_arg, default=None,
                    metavar="auto|N",
                    help="leading data rows to drop before Hall analysis "
                         "(HallCfg.skip_rows; default 'auto' drops only rows that are "
                         "provably corrupt; an explicit N drops exactly N and turns "
                         "detection off; 0 drops none)")
    ap.add_argument("--ahe-branch", action=argparse.BooleanOptionalAction, default=None,
                    help="hall: also run branch-resolved anomalous-Hall antisymmetrisation "
                         "(HallCfg.ahe_branch; for hysteretic/ferromagnetic samples)")
    ap.add_argument("--ahe-bmin", type=float, default=None, metavar="TESLA",
                    help="hall --ahe-branch: |B| above which M is saturated; fit and drift "
                         "window (HallCfg.ahe_b_min_T, default 1.0)")
    ap.add_argument("--no-ahe-drift", action="store_true", default=None,
                    help="hall --ahe-branch: skip the linear time-drift removal")
    ap.add_argument("--ahe-hc", type=_ahe_hc_arg, default=None, metavar="T:HC,...",
                    help="hall --ahe-branch: |H_c| in tesla per temperature, e.g. "
                         "'150:0.1,100:0.95' (HallCfg.ahe_coercive_field_T; from M(H))")
    ap.add_argument("--ahe-hc-margin", type=float, default=None, metavar="TESLA",
                    help="hall --ahe-branch: fit/drift window starts at H_c + this "
                         "(HallCfg.ahe_hc_margin_T, default 0.5)")
    ap.add_argument("--hall-fit-bmax", type=float, default=None, metavar="TESLA",
                    help="hall: fit R_H over |B| <= this in EVERY loop (HallCfg.fit_bmax_T; "
                         "default: each loop's own B_max). Use it when loops reach different "
                         "fields, or R_H(T) steps where B_max changes")
    ap.add_argument("--hall-fit-through-origin", action=argparse.BooleanOptionalAction, default=None,
                    help="hall: fit the antisymmetrised R_xy through the origin "
                         "(HallCfg.fit_through_origin); both fits are reported either way")
    ap.add_argument("--ahe-keep-first", action="store_true", default=None,
                    help="hall --ahe-branch: keep the first reading after a temperature change")
    # Curie-Weiss fit windows (K) and the upper end of the drawn curves -> cfg.vsm.*
    ap.add_argument("--cw-tmin", type=float, default=None,
                    help="Curie-Weiss fit: lowest temperature fitted (K)")
    ap.add_argument("--cw-tmax", type=float, default=None,
                    help="Curie-Weiss fit: highest temperature fitted (K)")
    ap.add_argument("--cw-mod-tmin", type=float, default=None,
                    help="modified Curie-Weiss fit: lowest temperature fitted (K)")
    ap.add_argument("--cw-mod-tmax", type=float, default=None,
                    help="modified Curie-Weiss fit: highest temperature fitted (K)")
    ap.add_argument("--cw-ladder-tmax", type=_float_list, default=None, metavar="K,K,...",
                    help="Curie-Weiss window ladder on the UPPER edge: refit T <= each cutoff, "
                         "e.g. '30,50,100,150,200' (vsm.cw_ladder_tmax_k; default: the "
                         "T >= 25..200 K ladder). For a weak Curie tail on a diamagnetic "
                         "background")
    ap.add_argument("--cw-curve-max", type=float, default=None,
                    help="upper end of the drawn/exported Curie-Weiss curves (K; "
                         "default: highest data temperature; a value below a fit "
                         "window's top is raised to it, with a warning)")
    ap.add_argument("--max-gap-s", type=float, default=None, metavar="SECONDS",
                    help="never join sweeps, VSM blocks or Hall loops across a pause this "
                         "long without a reading (StabilityCfg.max_gap_s; default 1800; "
                         "0 switches the guard off)")
    ap.add_argument("--combine-repeat-loops", action=argparse.BooleanOptionalAction, default=None,
                    help="Hall: combine loops repeated at one temperature into one point when "
                         "the excitation matches and their even parts agree within noise "
                         "(flagged); default keeps every loop instance separate")
    ap.add_argument("--rho-fit-tmin", type=float, default=None, metavar="K",
                    help="resistivity: lowest temperature of the rho(T) power-law fit "
                         "(resistivity.power_law_fit_min_k; default: automatic window)")
    ap.add_argument("--rho-fit-tmax", type=float, default=None, metavar="K",
                    help="resistivity: highest temperature of the rho(T) power-law fit "
                         "(resistivity.power_law_fit_max_k; default: 30 K)")
    ap.add_argument("--mr-field", type=float, default=None, metavar="TESLA",
                    help="resistivity: evaluate every field loop's MR at this |B| "
                         "(resistivity.mr_field_T; default: the smallest |B|max among the "
                         "loops); a loop that stops short of it is declined, not extrapolated")
    ap.add_argument("--no-mr-symmetrization", action="store_true",
                    help="resistivity: skip the branch-paired odd/even separation of field "
                         "loops (ResistivityCfg.mr_symmetrization = false); the one-branch MR "
                         "is then reported with mr_odd_contaminated = null")
    ap.add_argument("--mr-rho0", default=None, choices=["remanent_pair", "main_post_mean"],
                    help="resistivity: zero-field baseline rho(0) of the even MR "
                         "(resistivity.mr_rho0_baseline; default remanent_pair = "
                         "[down(0) + return(0)]/2, the descending branch's zero crossing and "
                         "the return's arrival at 0 T; main_post_mean = the reading nearest "
                         "0 Oe on each branch, the pre-0.8.0 rule)")
    ap.add_argument("--mr-rho0-down", default=None, choices=["interpolate", "nearest"],
                    help="resistivity: down(0) of the remanent-pair rho(0) "
                         "(resistivity.mr_rho0_down; default interpolate = linear "
                         "interpolation to 0 T between the two down-branch readings that "
                         "bracket 0, the nearer within the zero-field tolerance, else "
                         "declined; nearest = the reading nearest 0 Oe)")
    ap.add_argument("--allow-mixed-pairs", action="store_true", default=None,
                    help="hall-tdep: publish carrier densities from +/-B pairs that mix "
                         "runs (warming vs cooling, a changed drive, merged ramps); the "
                         "pair flags are still reported (HallCfg.tdep_allow_mixed_pairs)")
    ap.add_argument("--plot-kind", default=None, help="plot kind key (default: probe's default kind)")
    ap.add_argument("--style-file", default=None, help="GlobalStyle JSON (deterministic styling)")
    ap.add_argument("--layout-file", default=None, help="PlotLayout JSON (per-plot specs; reconciled)")
    ap.add_argument("--format", default="png", help="comma list of plot formats: png,pdf,svg")
    ap.add_argument("--all", action="store_true",
                    help="plot: export every kind in the layout (--out = dir/prefix)")
    ap.add_argument("--mr-parts", default=None, choices=["even", "raw", "odd", "even+raw", "both"],
                    help="plot: WHAT -- which part of each resistivity field loop the MR "
                         "figures draw (PlotSpec.mr_parts; default even: the branch-paired even "
                         "part where the loop was separated, the raw loop where not; even+raw = "
                         "both; Kohler: even only). 'both' is deprecated (= even+raw with "
                         "--raw-style markers)")
    ap.add_argument("--raw-style", default=None, choices=["auto", "lines", "markers"],
                    help="plot: how --mr-parts even+raw draws the raw loop (PlotSpec.raw_style): "
                         "lines (thin, under the even symbols; with --mr-display paired) or "
                         "markers (hollow; with measured). Default auto: the display's style")
    ap.add_argument("--mr-display", default=None,
                    choices=["auto", "mirrored", "measured", "paired", "half", "both_pairs",
                             "lines_even", "stacked"],
                    help="plot: HOW -- MR loop display on resistivity_mr_pct "
                         "(PlotSpec.mr_display). Default auto: mirrored where the loop was "
                         "separated = the even part at the genuine pairs down(+B)/return(-B), "
                         "mirrored to -B with a caption (stacked layout: paired); half = B >= 0 "
                         "only; both_pairs = a closed loop's even part on both signs (else "
                         "mirrored + flag); paired = genuine pairs at their own sign; measured = "
                         "every point of the --mr-parts part. Combinations without a figure are "
                         "declined with the reason. Deprecated: lines_even (= --mr-parts "
                         "even+raw --raw-style lines --mr-display paired), stacked (= "
                         "--mr-layout stacked --mr-display paired)")
    ap.add_argument("--mr-layout", default=None, choices=["single", "stacked"],
                    help="plot: LAYOUT on resistivity_mr_pct (PlotSpec.mr_layout): single, or "
                         "stacked = even MR over the odd part, sharing B")
    ap.add_argument("--mr-fields", default=None, metavar="B1,B2,...",
                    help="plot: MR(T) at these fields in tesla on resistivity_mr_pct_t, one "
                         "series per field, from the even part (PlotSpec.mr_fields_T; a loop "
                         "that does not reach a field is declined)")
    ap.add_argument("--mr-loops-t", default=None, metavar="LO:HI",
                    help="plot: MR loop kinds, MR(T) and Kohler: only the loops whose held "
                         "temperature lies in LO..HI K (PlotSpec.mr_loops_T; loops left out "
                         "are named in the figure note and a warning)")
    ap.add_argument("--mr-exclude-loops", default=None, metavar="I,J,...",
                    help="plot: MR loop kinds, MR(T) and Kohler: leave out these loops, by "
                         "0-based position in each bridge's rho_h_curves (the JSON order; "
                         "PlotSpec.mr_exclude_loops; named in the figure note and a warning)")
    ap.add_argument("--mr-split-t", default=None, type=float, metavar="T",
                    help="plot: MR loop kinds and Kohler: ONE figure, two panels side by side, "
                         "(a) loops with held T <= T K and (b) > T K, each with its own legend "
                         "and y scale (PlotSpec.split_t_K; after --mr-loops-t / "
                         "--mr-exclude-loops; an empty side is declined with a note)")
    ap.add_argument("--cp-fits", default=None, choices=["best", "all", "none"],
                    help="plot: low-T fits drawn on cp_over_t (PlotSpec.cp_fits). best "
                         "(default) = one fit, the model the analysis selected; all = "
                         "every fit; none = no fit. Every fit stays in the JSON/CSV")
    ap.add_argument("--lines-only", action=argparse.BooleanOptionalAction, default=None,
                    help="plot: draw the MR field loops and the Kohler plot as lines without "
                         "markers (PlotSpec.loop_lines_only)")
    ap.add_argument("--mr-raw-fallback", action=argparse.BooleanOptionalAction, default=None,
                    help="plot: on an even MR figure, draw loops without an even part as their "
                         "raw loop (hollow, dashed, legend 'raw, no even part'; "
                         "PlotSpec.mr_raw_fallback). Default: left out and named in a note")
    ap.add_argument("--tight", action=argparse.BooleanOptionalAction, default=None,
                    help="plot: tight-crop bbox (overrides exact mm size)")
    ap.add_argument("--fit-lines", action=argparse.BooleanOptionalAction, default=None, dest="fit_line",
                    help="plot: draw the fit curves (PlotSpec.fit_line; default on). "
                         "--no-fit-lines draws none; the fit values stay in the JSON/CSV")
    ap.add_argument("--title", default=None, metavar="TEXT",
                    help="plot: figure title (PlotSpec.title)")
    ap.add_argument("--legend", action=argparse.BooleanOptionalAction, default=None, dest="legend",
                    help="plot: legend on/off (PlotSpec.legend_on; default: the style's, on)")
    ap.add_argument("--annotation", action=argparse.BooleanOptionalAction, default=None,
                    help="plot: the fit/value text block on every kind that draws one "
                         "(PlotSpec.annotation; default on): Cp/T gamma/beta/theta_D, "
                         "Curie-Weiss, Arrhenius, rho(T) values, entropy; its window-"
                         "sensitive spread lines go with it. The values stay in the JSON/CSV")
    ap.add_argument("--dpi", type=int, default=None, help="plot: override style dpi (PNG)")
    ap.add_argument("--figure-preset", default=None,
                    choices=["paper-1col", "paper-2col", "report", "slide", "custom"],
                    help="plot: figure size preset (overrides the style file's size_preset). "
                         "Any preset but 'custom' sizes every data panel equally (66x50 mm at "
                         "9 pt; slide 120x80 mm at 16 pt) and derives the canvas; NOT the "
                         "sample --width-mm")
    ap.add_argument("--style-preset", default=None, choices=["default", "project"],
                    help="plot: named style preset (overrides the style file's style_preset). "
                         "project = Okabe-Ito + legend for <= 7 curves (viridis + colour bar "
                         "above), no minor ticks, open markers, 0.8 lines, field in T, the "
                         "field grid 1:0.1,2:0.25,14:0.5 on MR and Kohler, whole-kelvin legend labels sorted by "
                         "T; a style-file value that differs from the default wins")
    ap.add_argument("--thin", type=int, default=None, metavar="N",
                    help="plot: draw every Nth marker of each data series (PlotSpec.thin, "
                         "N >= 2; markers only -- lines, fits and exports keep every point)")
    ap.add_argument("--axes-from-zero", default=None, choices=["y", "x", "xy"],
                    help="plot: start the axis at 0 when its plotted data are one-signed "
                         "(PlotSpec.axes_from_zero); an explicit limit wins")
    ap.add_argument("--field-grid", default=None, metavar="BMAX:STEP,...",
                    help="plot: symmetric field grid for loop plots, e.g. '2:0.1,9:0.5' = "
                         "0.1 T bins up to 2 T, 0.5 T above (PlotSpec.field_grid; display "
                         "only: each branch is averaged into the bins, the same for +B and -B; "
                         "never denser than the measured step)")
    ap.add_argument("--bin-segments", default=None, metavar="T_LO:T_HI:WIDTH,...",
                    help="plot: adaptive temperature bins for the tdep role, e.g. "
                         "'2:20:0.5,20:300:2' (RoleStyle.bin_segments; display only, replaces "
                         "the single bin_k; readings outside every segment are drawn as measured)")
    ap.add_argument("--bin-fine", default=None, metavar="T_C:HALFWIDTH:WIDTH",
                    help="plot: a fine temperature-bin segment centred on T_C (tdep role; "
                         "RoleStyle.bin_fine_center_K / _halfwidth_K / _width_K)")
    ap.add_argument("--channel-label", action="append", default=None, metavar="N=TEXT",
                    help="plot: display name for bridge channel N in the resistivity and "
                         "Hall legends and the rho(T) inset (repeatable; "
                         "GlobalStyle.channel_labels). Never written to exports or JSON")
    ap.add_argument("--fit-color", default=None, metavar="COLOUR",
                    help="plot: one colour for every fit line (GlobalStyle.fit_color; any "
                         "matplotlib colour). Default: a fit keeps its series colour, and "
                         "turns red where its own markers hide it")
    return ap


def option_syntax() -> dict:
    """Flag -> its value syntax on the command line, read from build_parser(): the choices
    list, the metavar, or "switch" for a flag that takes no value. Feeds the generated skill
    block (cryosweep_core.plotting.options.skill_block; tools/gen_skill_options.py)."""
    out = {}
    for act in build_parser()._actions:
        for flag in act.option_strings:
            if act.choices:
                out[flag] = list(act.choices)
            elif act.nargs == 0:
                out[flag] = "switch"
            elif act.metavar:
                out[flag] = act.metavar
    return out


def _options_main(argv) -> int:
    """`cryosweep options [--kind KEY] [--json]`: the figure-option registry
    (cryosweep_core/plotting/options.py). --json prints one envelope (sorted keys, byte-stable);
    without it, a short table for humans."""
    op = _JsonArgParser(prog="cryosweep options",
                        description="List the figure options (CLI flag, layout/style key, "
                                    "default, kinds, tier) and the named presets.")
    op.add_argument("--kind", default=None, metavar="KEY",
                    help="only the options that apply to this plot kind")
    op.add_argument("--json", action="store_true", help="one JSON envelope on stdout")
    a = op.parse_args(argv)
    from cryosweep_core.plotting import options as _opts
    if a.kind is not None:
        _known = sorted(k.key for k in build_default_registry()._plotkinds.values())
        if a.kind not in _known:
            _m = f"--kind {a.kind!r} is not a plot kind; known: {', '.join(_known)}"
            sys.stderr.write(f"error: {_m}\n")
            _emit(_error_result([_m]))
            return 2
    if a.json:
        _emit(_opts.options_payload(a.kind))
    else:
        sys.stdout.write(_opts.human_table(a.kind) + "\n")
    return 0


def main(argv=None):
    _utf8_stdio()
    _argv = list(sys.argv[1:] if argv is None else argv)
    if _argv and _argv[0] == "options":
        return _options_main(_argv[1:])
    ap = build_parser()
    a = ap.parse_args(argv)
    # ~ expansion happens ONCE, at the argv boundary, for every path-valued arg
    # (the shell masks this interactively; agent/subprocess callers pass raw strings).
    # `schema` reuses the file slot for a schema name — never ~-leading, so a no-op.
    for _pathattr in ("file", "out", "long_file", "style_file", "layout_file", "config"):
        _v = getattr(a, _pathattr)
        if _v is not None:
            setattr(a, _pathattr, expand_user_path(_v))
    if a.all and a.plot_kind:
        ap.error("--all and --plot-kind are mutually exclusive")
    geom = {k: v for k, v in (("width_mm", a.width_mm),
                               ("thickness_mm", a.thickness_mm),
                               ("length_mm", a.length_mm),
                               ("cross_section_mm2", a.area_mm2)) if v is not None}
    _UNIT_MM = {"mm": 1.0, "um": 1e-3, "nm": 1e-6}
    hall = {}
    if a.hall_channel is not None: hall["hall_channel"] = a.hall_channel
    if a.long_channel is not None: hall["longitudinal_channel"] = a.long_channel
    if a.long_file is not None: hall["longitudinal_file"] = a.long_file
    if a.thickness is not None: hall["thickness_mm"] = a.thickness * _UNIT_MM[a.thickness_unit]
    if a.geometry_sign is not None: hall["geometry_sign"] = a.geometry_sign
    if a.temp_interval is not None: hall["temp_interval"] = a.temp_interval
    if a.skip_rows is not None: hall["skip_rows"] = a.skip_rows
    if a.ahe_branch is not None: hall["ahe_branch"] = a.ahe_branch
    if a.ahe_bmin is not None: hall["ahe_b_min_T"] = a.ahe_bmin
    if a.no_ahe_drift: hall["ahe_drift"] = False
    if a.ahe_hc is not None: hall["ahe_coercive_field_T"] = a.ahe_hc
    if a.ahe_hc_margin is not None: hall["ahe_hc_margin_T"] = a.ahe_hc_margin
    if a.ahe_keep_first: hall["ahe_drop_first"] = False
    if a.hall_fit_bmax is not None: hall["fit_bmax_T"] = a.hall_fit_bmax
    if a.hall_fit_through_origin is not None: hall["fit_through_origin"] = a.hall_fit_through_origin
    vsm = {k: v for k, v in (("cw_fit_min_k", a.cw_tmin), ("cw_fit_max_k", a.cw_tmax),
                             ("cw_mod_fit_min_k", a.cw_mod_tmin),
                             ("cw_mod_fit_max_k", a.cw_mod_tmax),
                             ("cw_curve_max_k", a.cw_curve_max),
                             ("cw_ladder_tmax_k", a.cw_ladder_tmax)) if v is not None}
    if a.combine_repeat_loops is not None: hall["combine_repeat_loops"] = a.combine_repeat_loops
    if a.allow_mixed_pairs: hall["tdep_allow_mixed_pairs"] = True
    overrides = {}
    if a.max_gap_s is not None:
        overrides["stability"] = {"max_gap_s": (a.max_gap_s if a.max_gap_s > 0 else None)}
    if a.unit_system is not None: overrides["unit_system"] = a.unit_system
    if vsm: overrides["vsm"] = vsm
    if geom: overrides["geometry"] = geom
    if hall: overrides["hall"] = hall
    res = {k: v for k, v in (("power_law_fit_min_k", a.rho_fit_tmin),
                             ("power_law_fit_max_k", a.rho_fit_tmax),
                             ("mr_field_T", a.mr_field)) if v is not None}
    if a.no_mr_symmetrization: res["mr_symmetrization"] = False
    if a.mr_rho0 is not None: res["mr_rho0_baseline"] = a.mr_rho0
    if a.mr_rho0_down is not None: res["mr_rho0_down"] = a.mr_rho0_down
    if res: overrides["resistivity"] = res
    probe_override = a.probe or ("hall" if a.command == "hall" else ("hall_tdep" if a.command == "hall-tdep" else None))
    if probe_override: overrides["probe_override"] = probe_override
    from pydantic import ValidationError
    cfg_warnings: list = []
    try:
        if a.config:
            base = json.loads(pathlib.Path(a.config).read_text(encoding="utf-8"))
            if not isinstance(base, dict):
                raise ValueError("--config must hold a JSON object (RunConfig; "
                                 "see `cryosweep schema config`)")
            _unk = unknown_keys(RunConfig, base)
            if _unk:
                _w = "--config: unknown key(s) ignored: " + ", ".join(_unk)
                cfg_warnings.append(_w)
                sys.stderr.write(_w + "\n")
            # explicit flags override the file, PER KEY inside the nested sub-configs, so a
            # config file's hall.temp_interval survives adding --hall-channel on the CLI.
            for k, v in overrides.items():
                if isinstance(v, dict) and isinstance(base.get(k), dict):
                    base[k] = {**base[k], **v}
                else:
                    base[k] = v
            cfg = RunConfig(**base)
        else:
            cfg = RunConfig.load(**overrides)
    except (FileNotFoundError, OSError, UnicodeError, ValueError, ValidationError) as e:
        _lbl = "--config" if a.config else "invalid options"
        _msg = f"{_lbl}: {_clean_err(e)}"
        sys.stderr.write(f"error: {_msg}\n")
        _emit(_error_result([_msg], a.file))
        return 2

    # discovery / schema commands: no file needed. WITH a file they become file-aware
    # (KNOWN-ISSUES #10): the dump's `plots` filters to the detected probe and carries
    # per-kind `available`, so an agent can ask which kinds this file can actually draw.
    if a.command in ("probes", "fits", "plots", "observables"):
        if a.file:
            from cryosweep_core.discovery import discover_for
            try:
                res = _analyze(_load(a.file, a.molar_mass, a.mass_mg), cfg)
            except (FileNotFoundError, OSError, UnicodeError, ValueError, KeyError,
                    ValidationError) as e:
                sys.stderr.write(f"error: {_clean_err(e)}\n")
                _emit(Result(status="error", errors=[_clean_err(e)],
                             provenance=Provenance(file=str(a.file), sha256="", app_version=None,
                                                   config=cfg.model_dump(mode="json"))).model_dump(mode="json"))
                return 2
            d = discover_for(build_default_registry(), res)
            d["file"] = str(a.file)
            _emit(d); return 0
        _emit(discover(build_default_registry())); return 0
    if a.command == "schema":
        _names = (*SCHEMA_NAMES, "run")
        if not a.file or a.file not in _names:
            _m = f"usage: cryosweep schema <{'|'.join(_names)}>"
            sys.stderr.write(_m + "\n")
            _emit(_error_result([_m], a.file)); return 3
        if a.file in DEPRECATED_SCHEMA_ALIASES:
            sys.stderr.write(f"warning: schema name '{a.file}' is deprecated; use "
                             f"'{DEPRECATED_SCHEMA_ALIASES[a.file]}' (removed after 0.8.x)\n")
        _emit(_RUN_SCHEMA if a.file == "run" else get_schema(a.file)); return 0
    if a.command == "run":
        if not a.file:
            _m = "usage: cryosweep run <pipeline.json>"
            sys.stderr.write(_m + "\n"); _emit(_error_result([_m])); return 2
        from cryosweep_core.pipeline import run_pipeline
        out = _run_envelope(run_pipeline(a.file, cfg)); _emit(out); return out.get("exit", 0)

    if not a.file:
        _m = f"cryosweep {a.command} requires a FILE argument"
        sys.stderr.write(f"error: {_m}\n"); _emit(_error_result([_m], cfg=cfg)); return 2

    # 2026-11-14 review D4: a non-positive sample dimension or mass is not a measurement of
    # the sample (a negative thickness flipped the carrier type with status ok). It gates on
    # its flag exactly as a missing input does; a bad numeric option is an error.
    bad_args = [f"{flag} must be > 0, got {v:g}" for flag, v in
                (("--temp-interval", cfg.hall.temp_interval), ("--dpi", a.dpi))
                if v is not None and not v > 0]
    if bad_args:
        for e in bad_args:
            sys.stderr.write(f"error: {e}\n")
        _emit(Result(status="error", errors=bad_args,
                     provenance=Provenance(file=str(a.file), sha256="", app_version=None,
                                           config=cfg.model_dump(mode="json"))
                     ).model_dump(mode="json"))
        return 2
    from cryosweep_core.io.header import invalid_input_gates
    gates = invalid_input_gates(cfg, a.molar_mass, a.mass_mg)
    if gates:
        _emit(Result(status="gated", confidence=0.0, gate=gates,
                     data={"invalid_inputs": [g.need for g in gates]},
                     provenance=Provenance(file=str(a.file), sha256="", app_version=None,
                                           config=cfg.model_dump(mode="json"))
                     ).model_dump(mode="json"))
        return EXIT_CODES["gated"]
    g = cfg.geometry
    _given = [n for n, v in (("--width-mm", g.width_mm), ("--thickness-mm", g.thickness_mm),
                             ("--length-mm", g.length_mm)) if v is not None]
    if 0 < len(_given) < 3 and a.command not in ("hall", "hall-tdep") \
            and (a.probe or "") not in ("hall", "hall_tdep"):
        _missing = [n for n in ("--width-mm", "--thickness-mm", "--length-mm")
                    if n not in _given]
        _w = (f"partial sample geometry ({', '.join(_given)}) is not used: rho from geometry "
              f"needs all three; add {', '.join(_missing)}")
        cfg_warnings.append(_w)
        sys.stderr.write(_w + "\n")

    # Contract: EVERY file-requiring command emits exactly one JSON envelope.
    # Any load/analyze/serialize failure (missing/unreadable file, bad bytes,
    # validation error, non-finite JSON) degrades to a `status="error"` Result
    # with exit 2 instead of an uncaught traceback.
    from pydantic import ValidationError
    try:
        rt = _load(a.file, a.molar_mass, a.mass_mg)
        if a.command == "detect":
            df, cmap = canonicalize_columns(rt.df, rt.header)
            score, key = detect_probe(rt.header, set(df.columns), build_default_registry())
            prov = Provenance(file=str(a.file), sha256=_sha(a.file), app_version=rt.header.app_version, config=cfg.model_dump(mode="json"))
            res = Result(status="ok", confidence=score, data={"probe": key, "score": score}, provenance=prov)
        elif a.command in ("analyze", "fit", "hall", "hall-tdep"):
            res = _analyze(rt, cfg)
        elif a.command == "export":
            res = _analyze(rt, cfg)
            _before = _existing_siblings(a.out)
            paths = export_result(res, a.out, fmt="csv", legacy_names=a.legacy_names)
            res = res.model_copy(update={"data": {**res.data, "exported": paths},
                                         "warnings": [*res.warnings,
                                                      *_overwrite_warning(_before, paths)]})
        elif a.command == "report":
            res = _analyze(rt, cfg)
            rep = build_report(res)
            sys.stdout.write(rep["markdown"] + "\n"); return EXIT_CODES.get(res.status, 2)
        elif a.command == "plot":
            import pathlib as _pl
            from cryosweep_core.plotting.spec import PlotSpec, GlobalStyle, PlotLayout, PlotEntry
            from cryosweep_core.plotting.render import render_kind, default_kind_for
            from cryosweep_core.plotting.presets import reconcile_layout
            from cryosweep_core.plotting.export import save_figure, export_plots, _FORMATS
            from cryosweep_core.plotting.options import no_effect_warnings, typed_options
            res = _analyze(rt, cfg)
            # Unknown keys in the two option files WARN instead of passing silently: pydantic
            # ignores extras, so a typo'd key or a spec boolean at the wrong nesting level
            # otherwise yields exit 0 and a figure without the requested feature. Warn, never
            # reject — presets/sidecars written against other versions must keep loading.
            _optfile_warnings = []
            if a.style_file:
                _style_raw = json.loads(_pl.Path(a.style_file).read_text(encoding="utf-8"))
                if isinstance(_style_raw, dict):           # schema < 2: old defaults -> auto
                    from cryosweep_core.plotting.spec import migrate_style_dict
                    _style_raw = migrate_style_dict(_style_raw)
                style = GlobalStyle.model_validate(_style_raw)
                _unk = unknown_keys(GlobalStyle, _style_raw, hint=True)
                if _unk:
                    _optfile_warnings.append("--style-file: unknown key(s) ignored: "
                                             + ", ".join(_unk))
            else:
                style = GlobalStyle()
            if a.dpi is not None:
                style = style.model_copy(update={"dpi": a.dpi})
            if a.figure_preset is not None:
                style = style.model_copy(update={"size_preset": a.figure_preset})
            if a.style_preset is not None:
                style = style.model_copy(update={"style_preset": a.style_preset})
            if a.channel_label:
                _cl = dict(style.channel_labels)
                for _item in a.channel_label:
                    _n, _sep, _txt = _item.partition("=")
                    if not _sep or not _n.strip().lstrip("-").isdigit() or not _txt.strip():
                        raise ValueError(f"--channel-label: expected N=TEXT, got {_item!r}")
                    _cl[int(_n)] = _txt.strip()
                style = style.model_copy(update={"channel_labels": _cl})
            if a.bin_segments is not None or a.bin_fine is not None:
                _td = style.tdep.model_dump()
                if a.bin_segments is not None:
                    from cryosweep_core.plotting.roles import parse_bin_segments
                    _td["bin_segments"] = parse_bin_segments(a.bin_segments)
                if a.bin_fine is not None:
                    _bf = a.bin_fine.split(":")
                    if len(_bf) != 3:
                        raise ValueError(f"--bin-fine: expected T_C:HALFWIDTH:WIDTH, got "
                                         f"{a.bin_fine!r}")
                    _td.update(bin_fine_center_K=float(_bf[0]),
                               bin_fine_halfwidth_K=float(_bf[1]),
                               bin_fine_width_K=float(_bf[2]))
                from cryosweep_core.plotting.spec import RoleStyle
                style = style.model_copy(update={"tdep": RoleStyle(**_td)})
            if a.fit_color is not None:
                from matplotlib.colors import is_color_like
                if not is_color_like(a.fit_color):
                    raise ValueError(f"--fit-color: not a colour: {a.fit_color!r}")
                style = style.model_copy(update={"fit_color": a.fit_color})
            if not (style.dpi or 0) > 0:
                raise ValueError(f"--style-file: dpi must be > 0, got {style.dpi}")
            formats = [f.strip().lower() for f in a.format.split(",") if f.strip()]
            bad = [f for f in formats if f not in _FORMATS]
            if bad or not formats:
                raise ValueError(f"--format: unsupported {bad or ['(empty)']}; allowed {'/'.join(_FORMATS)}")
            probe = (res.data or {}).get("probe")
            lay = None
            if a.layout_file:
                _lay_raw = json.loads(_pl.Path(a.layout_file).read_text(encoding="utf-8"))
                raw_lay = PlotLayout.model_validate(_lay_raw)
                _unk = unknown_keys(PlotLayout, _lay_raw, hint=True)
                if _unk:
                    _optfile_warnings.append(
                        "--layout-file: unknown key(s) ignored: " + ", ".join(_unk)
                        + ' — expected shape {"plots": [{"kind": "...", "spec": {...}}]}')
                # a user-supplied layout file is deliberate (like a named preset): exact, no
                # newly-backed kinds appended
                lay = reconcile_layout(raw_lay, res, build_default_registry(),
                                       add_newly_backed=False, warnings=_optfile_warnings)
                if raw_lay.plots and not lay.plots:
                    res = res.model_copy(update={"warnings": [*res.warnings,
                          f"--layout-file has no plots for probe '{probe}' (ignored)"]})
            if _optfile_warnings:
                for _w in _optfile_warnings:
                    sys.stderr.write(_w + "\n")
                res = res.model_copy(update={"warnings": [*res.warnings, *_optfile_warnings]})
            _spec_upd = {k: v for k, v in (("thin", a.thin),
                                           ("axes_from_zero", a.axes_from_zero)) if v is not None}
            if a.mr_raw_fallback is not None:
                _spec_upd["mr_raw_fallback"] = a.mr_raw_fallback
            if a.lines_only is not None:
                _spec_upd["loop_lines_only"] = a.lines_only
            if a.fit_line is not None:
                _spec_upd["fit_line"] = a.fit_line
            if a.title is not None:
                _spec_upd["title"] = a.title
            if a.legend is not None:
                _spec_upd["legend_on"] = a.legend
            if a.annotation is not None:
                _spec_upd["annotation"] = a.annotation
            if a.thin is not None and a.thin < 2:
                raise ValueError(f"--thin must be >= 2, got {a.thin}")
            if a.mr_fields is not None:
                _mf = [float(v) for v in a.mr_fields.split(",") if v.strip()]
                if not _mf or any(not (v > 0) for v in _mf):
                    raise ValueError(f"--mr-fields: positive fields in tesla, got "
                                     f"{a.mr_fields!r}")
                _spec_upd["mr_fields_T"] = _mf
            if a.mr_display is not None:
                _spec_upd["mr_display"] = a.mr_display
            if a.raw_style is not None:
                _spec_upd["raw_style"] = a.raw_style
            if a.mr_layout is not None:
                _spec_upd["mr_layout"] = a.mr_layout
            if a.mr_split_t is not None:
                _spec_upd["split_t_K"] = a.mr_split_t
            if a.cp_fits is not None:
                _spec_upd["cp_fits"] = a.cp_fits
            if a.mr_loops_t is not None:
                _lo, _sep, _hi = a.mr_loops_t.partition(":")
                try:
                    _spec_upd["mr_loops_T"] = (float(_lo), float(_hi))
                except ValueError:
                    raise ValueError("--mr-loops-t: expected LO:HI in kelvin, got "
                                     f"{a.mr_loops_t!r}") from None
            if a.mr_exclude_loops is not None:
                try:
                    _spec_upd["mr_exclude_loops"] = [int(v) for v in
                                                     a.mr_exclude_loops.split(",") if v.strip()]
                except ValueError:
                    raise ValueError("--mr-exclude-loops: expected 0-based indices I,J,..., "
                                     f"got {a.mr_exclude_loops!r}") from None
            if a.field_grid is not None:
                from cryosweep_core.plotting.fieldgrid import parse_field_grid
                _spec_upd["field_grid"] = parse_field_grid(a.field_grid)
            if a.all:
                if lay is None:      # no layout file: every kind known for this probe
                    lay = PlotLayout(plots=[PlotEntry(kind=k.key) for k in
                                            build_default_registry().plot_kinds_for(probe)])
                if a.mr_parts is not None:
                    lay = lay.model_copy(update={"plots": [
                        e.model_copy(update={"spec": e.spec.model_copy(
                            update={"mr_parts": a.mr_parts})}) for e in lay.plots]})
                if _spec_upd:
                    lay = lay.model_copy(update={"plots": [
                        e.model_copy(update={"spec": e.spec.model_copy(update=_spec_upd)})
                        for e in lay.plots]})
                out = _pl.Path(a.out)
                skipped: list = []
                _acted_by_kind: dict = {}
                _before = _existing_siblings(out)
                with _LayoutWatch() as _lw:
                    paths = export_plots(res, lay, style, out.parent if out.parent != _pl.Path("") else _pl.Path("."),
                                         out.name, formats=formats, tight=bool(a.tight), skipped=skipped,
                                         acted=_acted_by_kind)
                _drawn = [(k, probe, s) for k, s in _acted_by_kind.items()]
                # 2026-11-14 review D8: --all used to drop kinds without a word.
                skip_w = [f"plot kind '{k}' not drawn: {why}" for k, why in skipped]
                if not lay.plots:
                    skip_w.append(f"no plot kinds for probe '{probe}' (status {res.status}); "
                                  "nothing drawn" + (" - see gate[]" if res.gate else ""))
                res = res.model_copy(update={"data": {**res.data, "plots": [str(p) for p in paths]},
                                             "warnings": [*res.warnings, *skip_w,
                                                          *_lw.warnings(),
                                                          *_overwrite_warning(_before, paths),
                                                          *no_effect_warnings(
                                                              typed_options(a, ap), _drawn)]})
            else:
                kind = a.plot_kind or default_kind_for(probe)
                _known = [k.key for k in build_default_registry().plot_kinds_for(probe)]
                if a.plot_kind and kind not in _known:
                    # 2026-11-14 review D10: an unknown kind exited 0 with plot: null
                    raise ValueError(f"--plot-kind {kind!r} is not a plot kind for probe "
                                     f"{probe!r}; known: {', '.join(_known)}")
                spec = (next((e.spec for e in lay.plots if e.kind == kind), PlotSpec())
                        if lay is not None else PlotSpec())
                if a.mr_parts is not None:
                    spec = spec.model_copy(update={"mr_parts": a.mr_parts})
                if _spec_upd:
                    spec = spec.model_copy(update=_spec_upd)
                stem = _pl.Path(a.out if not a.out.endswith(".png") else a.out[:-4])
                try:
                    _before = _existing_siblings(stem)
                    from cryosweep_core.plotting.acted import track
                    with _LayoutWatch() as _lw, track() as _seen:
                        fig = render_kind(res, kind, spec, style)
                        paths = [str(save_figure(fig, stem, style, spec=spec, fmt=f,
                                                 tight=bool(a.tight))) for f in formats]
                    res = res.model_copy(update={"data": {**res.data, "plot": paths[0],
                                                          "plots": paths},
                                                 "warnings": [*res.warnings, *_lw.warnings(),
                                                              *_overwrite_warning(_before, paths),
                                                              *no_effect_warnings(
                                                                  typed_options(a, ap),
                                                                  [(kind, probe, _seen)])]})
                except (ValueError, KeyError) as e:
                    res = res.model_copy(update={"data": {**res.data, "plot": None},
                                                 "warnings": [*res.warnings, f"plot kind '{kind}' unavailable: {e}"]})
        if a.command == "plot":
            _deps = _plot_deprecations(a, locals().get("_lay_raw"))
            if _deps:
                from cryosweep_core.plotting.options import deprecation_warning
                res = res.model_copy(update={
                    "data": {**(res.data or {}), "deprecations": _deps},
                    "warnings": [*res.warnings, *(deprecation_warning(d) for d in _deps)]})
        if cfg_warnings:
            res = res.model_copy(update={"warnings": [*res.warnings, *cfg_warnings]})
        _emit(res.model_dump(mode="json"))
        return EXIT_CODES.get(res.status, 2)
    except (FileNotFoundError, OSError, UnicodeError, ValueError, KeyError, ValidationError) as e:
        sys.stderr.write(f"error: {_clean_err(e)}\n")
        res = Result(status="error", errors=[_clean_err(e)],
                     provenance=Provenance(file=str(a.file or ""), sha256="",
                                           app_version=None, config=cfg.model_dump(mode="json")))
        _emit(res.model_dump(mode="json"))
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
