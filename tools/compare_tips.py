"""Render two source trees in ONE venv and compare the figures pixel by pixel (consolidation
gates G4/G7; a tool, not a pytest: it needs a second checkout and minutes of rendering).

Each tree's own CLI runs as `python -m cryosweep_cli` with PYTHONPATH set to that tree, on the
SAME input files (taken from --tip), so only the code differs. For every input file and every
variant it runs `plot --all` (every kind of the file's probe, default specs) and compares:
  - the set of files written and the plot warnings (paths normalised);
  - every PNG as a decoded RGBA pixel array (not bytes: PNG metadata may differ);
  - with --json (default on), the `analyze` envelope, ignoring keys that name a version or a
    timestamp.

Typical use (the reference tree is a detached worktree of the baseline tag):

    git worktree add --detach ../cryosweep-p0 consol-P0
    PYTHONUTF8=1 python tools/compare_tips.py --ref ../cryosweep-p0 --out <scratch dir>
    git worktree remove ../cryosweep-p0

Variants: --variant NAME=ARGS (repeatable) replaces the defaults
`canvas=` (the default canvas) and `paper-1col=--figure-preset paper-1col`. A later stage
can render old-spelling vs new-spelling pairs with --ref-args / --tip-args, or add a variant:
`--variant 'half=--mr-display half'`. Exit 0 only when everything is identical.

G4 (stage B): --mr-matrix renders, over the MR fixtures (and the resistivity examples), every OLD
MR spelling (--mr-parts even|raw|both|odd and none x --mr-display measured|mirrored|half|
both_pairs|lines_even|stacked and none) with the OLD spelling on --ref (the consol-P0 tree) and
the NEW spelling (new_values: written out here from the plan, not imported from the code) on
--tip, per kind in a layout file (the mr_display aliases are dropped on MR(T) and Kohler, where
mr_display does not apply; the mr_parts alias is unconditional). A figure the ref drew and the tip DECLINES (warning "MR figure declined: ...") is a
declared behaviour change: listed with its reason, not counted as a difference. Every other
figure must be pixel-identical, with identical plot warnings.

Stage C declared look changes (DECLARED_LOOKS; plan v3 "Text-in-figure decisions" and L4):
the tip's renderer writes, per drawn kind, the declared changes the figure carries into
CRYOSWEEP_LOOK_LOG (render._look). A tag alone does NOT excuse a difference (verify round 1,
S2: a whitelist by tag hid a caption regression). Both trees run the CLI through
tools/fig_fingerprint.py, which records what each saved figure shows independently of the
layout; a figure that differs in pixels and carries a tag is DECLARED only when
  - its fingerprint body (data, styles, limits, labels, every other text) is identical, and the
    legend / colour bar too unless the tag is T4 (which may replace the key), and
  - its caption text keeps every statement the ref's caption/note made visibly
    (CAPTION_STATEMENTS: mirrored, rho(0), left out, ...);
otherwise it is a difference, with the reason. A tip warning that is itself a declared change
("legend: ... no legend drawn", T4) is listed, not counted.

HC2 (O8H, 2026-12-03) is DATA-driven, not a renderer tag: the HC low-T ladder flag now fires on
3 sigma alone (floor only for a degenerate sigma), so a file can GAIN gamma_/theta_D_window_sensitive.
The same change rewords every ladder warning to quote sigma_max. A file's differences are
declared only when (judge_hc2 / _hc2_json / _hc2_warnings)
  - the flag set CHANGED: at least one ladder flag gained, none lost (unchanged flags with
    changed text is a difference -- verify C2);
  - the analyze envelopes differ ONLY by those flags added to data.fit.quality_flags and, in
    .warnings, a "low-T ... is window-sensitive (flag F)" warning added for each gained F or
    reworded for an F both trees flag (no other warning added or removed), each new warning
    in the sigma_max phrase shape with its spread, sigma_max and multiple (or percentage)
    matching the tip envelope's lowt_ladder to the digits printed;
  - the plot warnings differ in the same way only;
  - a figure that differs has an identical fingerprint (legend, colour bar, suptitle, caption,
    body) except its fit annotation, whose text is the ref's (separators aside) followed only by
    lines for the GAINED flags' symbols (gamma / theta_D) quoting a "window spread", whose
    value, sigma and spread match the tip envelope's fit and ladder to the digits printed.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_FILES = ("examples/*.dat", "tests/core/fixtures/rho_mr_*_synth.dat")
DEFAULT_VARIANTS = ("canvas=", "paper-1col=--figure-preset paper-1col")
_IGNORED_KEY = re.compile(r"(version|timestamp|generated_at)", re.I)
MR_FILES = ("tests/core/fixtures/rho_mr_*_synth.dat", "examples/resistivity_*.dat")
MR_KINDS = ("resistivity_mr", "resistivity_mr_pct", "resistivity_mr_pct_t", "resistivity_kohler")
OLD_PARTS = (None, "even", "raw", "both", "odd")
OLD_DISPLAYS = (None, "measured", "mirrored", "half", "both_pairs", "lines_even", "stacked")
_DECLINED = re.compile(r"plot kind '([^']+)' not drawn: (MR figure declined: .*)$")
#: stage C: the declared look changes (tags the tip's renderer logs per figure)
DECLARED_LOOKS = {
    "T1": "MR loops / MR(T) / Kohler: one caption below the figure (mode, rho(0), loop "
          "filter) instead of the note above the frame + the mirror caption",
    "L4": "a binned or gridded figure says so in one caption clause",
    "T4": "the 'N series (no legend; see CSV)' box: a T colour bar for a temperature family, "
          "otherwise 'key: see CSV' in the caption strip (and a 'legend:' warning)",
    "fallback": "a fit block left on data by the final layout is placed again (corner, else "
                "below the axes)",
    "W2": "a caption whose clauses do not all fit one line wraps to two lines (every clause "
          "at its shortest, broken between clauses) instead of dropping an optional clause "
          "(owner 2026-11-28/29)",
    "K1": "a short key (at most three entries) that names a fit model is drawn below the axes "
          "(labels wrapped if need be) instead of 'key: see CSV'; the fit block moves out of "
          "its way (fontfix 2026-11-29)",
    "R1": "an ordered family's colour bar is placed by the canvas width in ems (right unless "
          "narrower than 22 em), not by measured text widths: the same side at any font "
          "(owner 2026-11-29)",
    "HC2": "heat capacity: a file that gains gamma_/theta_D_window_sensitive (the low-T ladder "
           "flag fires on 3 sigma alone unless sigma is degenerate, O8H 2026-12-03) gains that "
           "flag, its warning, and the flagged value's 'window spread' line in the fit "
           "annotation (data-driven: checked against the analyze envelopes, not a renderer tag)",
    "K2": "a short key (at most three entries) of marker entries (the +B / -B / asym key "
          "beside a T colour bar) takes K1's corner-or-below placement instead of "
          "'key: see CSV' (owner 2026-12-03)",
    "V1C": "viridis colouring (the heat-capacity field colours, a user's colormap viridis) "
           "is cut at 0.9 like the ordered families: no series in the pale-yellow end "
           "(owner 2026-12-03)",
    "SB1": "Hall T-dependence: the '±1σ' entry reads '±1σ (smaller than markers)' (shorter "
           "'±1σ (< markers)' where the key needs it) when every bar on the figure is hidden by "
           "its marker (owner 2026-12-03, P3); only that entry's text may change",
}
DECLARED_LOOKS["HC2S"] = (
    "heat capacity, small canvas: the low-T fit block below the axes takes a narrow form (each "
    "value once, a flagged value with its σ and its window spread beside it) instead of the "
    "stacked block that repeated them; where that still leaves the plot under 30 % of the "
    "canvas height, the values + verdict with 'σ and window spread: see JSON', at the last "
    "level the --no-annotation one-liner (O8P, 2026-12-03; judge_hc2s checks every number)")
#: SB1: the '±1σ' entry's hidden-bar wordings (render.SIGMA_BAR_LADDER minus the plain rung)
_SB1_WORDINGS = ("±1σ (smaller than markers)", "±1σ (< markers)")
#: HC2: the ladder flags that may be gained, the warning each adds, the annotation symbol
_HC2_FLAGS = {"gamma_window_sensitive": "γ", "theta_D_window_sensitive": "θ_D"}
_HC2_WARNING = re.compile(r"^low-T (γ|gamma|θ_D) is window-sensitive")
#: statements a ref caption / MR note made visibly that the tip's caption must keep (S2)
CAPTION_STATEMENTS = ("mirrored", "ρ(0)", "left out", "raw", "odd", "B ≥ 0", "both pairs",
                      "split", "one panel", "bins", "grid")
#: the same statement in other words (a regular expression the tip's caption may match instead)
CAPTION_SYNONYMS = {"both pairs": r"both (\S+ )?pairs"}
#: ...except the clauses the caption drops by design at a small canvas (stage C: the rho(0)
#: baseline is optional; its full wording stays in the export metadata): listed, not counted
CAPTION_OPTIONAL = ("ρ(0)",)
OPTIONAL_DROPPED: list = []
FINGERPRINT = pathlib.Path(__file__).resolve().parent / "fig_fingerprint.py"
#: tip warnings that are a declared change themselves
_DECLARED_WARNING = re.compile(r"^legend: \d+ series do not fit beside the plot")


def old_args(parts, display):
    return [*(["--mr-parts", parts] if parts else []),
            *(["--mr-display", display] if display else [])]


#: kinds where mr_display / mr_layout do not apply (ignored at P0): the display aliases are
#: dropped there, not expanded (the mr_parts alias stays unconditional)
NO_DISPLAY_KINDS = ("resistivity_mr_pct_t", "resistivity_kohler")


def new_values(parts, display, kind=None):
    """The plan's aliases (PLAN-CONSOLIDATION-v3 D1), value-based; the two mr_display aliases
    apply only on kinds that honour mr_display (dropped on MR(T) and Kohler)."""
    v = {"mr_parts": parts, "raw_style": None, "mr_display": display, "mr_layout": None}
    if kind in NO_DISPLAY_KINDS and display in ("lines_even", "stacked"):
        v["mr_display"] = None
    elif display == "lines_even":
        v.update(mr_parts="even+raw", raw_style="lines", mr_display="paired")
    elif display == "stacked":
        v.update(mr_layout="stacked", mr_display="paired")
    if v["mr_parts"] == "both":
        v.update(mr_parts="even+raw", raw_style=v["raw_style"] or "markers")
    return v


def new_args(parts, display, kind=None):
    """new_values as CLI flags (one kind's spelling)."""
    v = new_values(parts, display, kind)
    flags = {"mr_parts": "--mr-parts", "raw_style": "--raw-style", "mr_display": "--mr-display",
             "mr_layout": "--mr-layout"}
    return [x for k, f in flags.items() if v[k] for x in (f, v[k])]


def _run(python, tree, args, cwd, look_log=None, fp=None):
    env = dict(os.environ, PYTHONPATH=str(tree), PYTHONUTF8="1", MPLBACKEND="Agg",
               QT_QPA_PLATFORM="offscreen")
    env.pop("CRYOSWEEP_LOOK_LOG", None)
    if look_log is not None:
        env["CRYOSWEEP_LOOK_LOG"] = str(look_log)
        pathlib.Path(look_log).unlink(missing_ok=True)
    for _attempt in range(2):
        cmd = ([python, str(FINGERPRINT), str(fp), *args] if fp is not None
               else [python, "-m", "cryosweep_cli", *args])
        r = subprocess.run(cmd, cwd=cwd, env=env,
                           capture_output=True, text=True, encoding="utf-8")
        # a Windows access violation (0xC0000005) of the interpreter under heavy parallel
        # load, seen on both trees at random cells; it never reproduced: run once more
        if r.returncode != 0xC0000005:
            break
    try:
        env_json = json.loads(r.stdout)
    except ValueError:
        env_json = {"_unparsed_stdout": r.stdout[-2000:], "_stderr": r.stderr[-2000:]}
    return r.returncode, env_json


def _pixels(path):
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


def _diff_paths(a, b, path=""):
    """Paths where two JSON values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            p = f"{path}.{k}"
            if k not in a or k not in b:
                out.append(p)
            else:
                out += _diff_paths(a[k], b[k], p)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}[len {len(a)} != {len(b)}]"]
        return [q for i, (x, y) in enumerate(zip(a, b)) for q in _diff_paths(x, y, f"{path}[{i}]")]
    return [] if a == b else [path]


def _load_fp(path):
    try:
        return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


#: axis limits a caption strip may move by re-flowing the layout (a pixel-based headroom or
#: margin on a shorter axes): within this fraction of the span they count as the same view
LIMIT_TOL = 0.03


def _layout_free(body, recolour=False):
    """The fingerprint body without the axis limits (_lims_close compares them) and,
    when a T4 colour bar was added (`recolour`), the line/marker/collection colours dropped:
    the bar maps every curve to its own T, so their colours follow the bar."""
    import copy
    b = copy.deepcopy(body)

    def walk(x):
        if isinstance(x, dict):
            if "lim" in x and isinstance(x["lim"], list) and len(x["lim"]) == 4:
                x["lim"] = "*"                        # compared by _lims_close
            if recolour:
                for ln in x.get("lines", []):
                    ln[2] = ln[7] = "*"
                for c in x.get("collections", []):
                    c[3] = "*"
            for v_ in x.values():
                walk(v_)
        elif isinstance(x, list):
            for v_ in x:
                walk(v_)
    walk(b)
    return b


def _lims(body):
    out = []

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("lim"), list) and len(x["lim"]) == 4:
                out.append([float(t) for t in x["lim"]])
            for v_ in x.values():
                walk(v_)
        elif isinstance(x, list):
            for v_ in x:
                walk(v_)
    walk(body)
    return out


def _lims_close(a, b):
    la, lb = _lims(a), _lims(b)
    if len(la) != len(lb):
        return False
    for u, v in zip(la, lb):
        for i in (0, 2):
            span = max(abs(u[i + 1] - u[i]), 1e-300)
            if abs(u[i] - v[i]) > LIMIT_TOL * span or abs(u[i + 1] - v[i + 1]) > LIMIT_TOL * span:
                return False
    return True


#: K1 / K2 keys have at most this many entries (render.SHORT_FIT_KEY_MAX)
SHORT_KEY_MAX = 3
_WARN_N = re.compile(r"^legend: (\d+) series")


def _warning_count(w):
    m = _WARN_N.match(w)
    return int(m.group(1)) if m else None


def _viridis_pos(hexcol):
    """(position 0..1 on the full viridis map, distance) of a colour, or None."""
    import numpy as np
    from matplotlib import colormaps
    from matplotlib.colors import to_rgb
    try:
        rgb = np.asarray(to_rgb(hexcol))
    except (ValueError, TypeError):
        return None
    lut = colormaps["viridis"](np.linspace(0.0, 1.0, 1001))[:, :3]
    d = np.linalg.norm(lut - rgb, axis=1)
    i = int(np.argmin(d))
    return i / 1000.0, float(d[i])


def _v1c_along_cut(a, b):
    """True when the ref colour `a` and the tip colour `b` are the same point of viridis
    before and after the 0.9 cut (tip position = 0.9 x ref position, either direction)."""
    pa, pb = _viridis_pos(a), _viridis_pos(b)
    if pa is None or pb is None or pa[1] > 0.02 or pb[1] > 0.02:
        return False
    return abs(pb[0] - 0.9 * pa[0]) <= 0.01


def _v1c_align(br, bt):
    """V1C: mask the line / marker-face colours that moved along the viridis cut (and the
    series' collection colours, hashed in the fingerprint, on an axes where a line moved);
    any other colour change is left for the comparison to catch. Returns (ref, tip, [why])."""
    import copy
    br, bt = copy.deepcopy(br), copy.deepcopy(bt)
    bad = []

    def walk(x, y):
        if isinstance(x, dict) and isinstance(y, dict):
            lx, ly = x.get("lines"), y.get("lines")
            moved = False
            if isinstance(lx, list) and isinstance(ly, list) and len(lx) == len(ly):
                for u, v in zip(lx, ly):
                    for i in (2, 7):
                        if u[i] != v[i] and _v1c_along_cut(u[i], v[i]):
                            u[i] = v[i] = "*"
                            moved = True
            if moved:
                for u, v in zip(x.get("collections", []), y.get("collections", [])):
                    u[3] = v[3] = "*"
            for k in x:
                if k in y:
                    walk(x[k], y[k])
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for u, v in zip(x, y):
                walk(u, v)
    walk(br, bt)
    return br, bt, bad


def judge_declared(fr, ft, tags):
    """S2: why a tagged figure is NOT just its declared change ([] = it is). fr/ft = the
    ref's and the tip's fingerprints (tools/fig_fingerprint.py) of the same figure."""
    if not fr or not ft:
        return ["no fingerprint to check the declared change against"]
    out = []
    recolour = "T4" in tags and ft.get("cbar", 0) > fr.get("cbar", 0)
    if "K2" in tags and ft.get("cbar", 0) < fr.get("cbar", 0):
        out.append(f"colour bar lost: {fr.get('cbar')} -> {ft.get('cbar')} (K2 may not cost it)")
    if "K2" in tags or "K1" in tags:              # a short key may appear, never take others
        tip_entries = {e for leg in ft.get("legend", []) for e in leg}
        lost = [e for leg in fr.get("legend", []) for e in leg if e not in tip_entries]
        if lost and "T4" not in tags and "see CSV" not in " ".join(ft.get("declared", [])):
            out.append(f"legend entries lost: {lost[:5]}")
    if "V1C" in tags and not recolour:
        fr, ft = dict(fr), dict(ft)
        fr["body"], ft["body"], bad = _v1c_align(fr.get("body"), ft.get("body"))
        out += bad
    for key in ("body", "suptitle") + (() if "T4" in tags else ("cbar",)) + (
            () if ("T4" in tags or "K1" in tags or "K2" in tags) else ("legend",)):
        a_, b_ = fr.get(key), ft.get(key)
        if key == "legend" and "SB1" in tags:     # SB1: only the '±1σ' entry's text
            b_ = [["±1σ" if e in _SB1_WORDINGS else e for e in leg] for leg in (b_ or [])]
        if key == "body":
            if not _lims_close(a_, b_):
                out.append("axis limits moved by more than "
                           f"{LIMIT_TOL:.0%} of the span: {_lims(a_)} -> {_lims(b_)}")
            a_, b_ = _layout_free(a_, recolour), _layout_free(b_, recolour)
        if a_ != b_:
            where = _diff_paths(a_, b_, key)
            out.append(f"{key} differs outside the caption at {where[:3]}")
    ref_txt, tip_txt = " ".join(fr.get("declared", [])), " ".join(ft.get("declared", []))
    lost = [k for k in CAPTION_STATEMENTS if k in ref_txt and k not in tip_txt
            and not (k in CAPTION_SYNONYMS and re.search(CAPTION_SYNONYMS[k], tip_txt))]
    opt = [k for k in lost if k in CAPTION_OPTIONAL]
    if opt:
        OPTIONAL_DROPPED.append(f"{opt}: ref {fr.get('declared')} -> tip {ft.get('declared')}")
    lost = [k for k in lost if k not in CAPTION_OPTIONAL]
    if lost:
        out.append(f"caption lost {lost}: ref {fr.get('declared')} -> tip {ft.get('declared')}")
    return out


def _hc2_gained(env_r, env_t):
    """HC2: the ladder flags the tip's analyze envelope gained over the ref's (a set), or None
    when the flags differ in any other way (something removed, or another flag added)."""
    def flags(env):
        return set((((env or {}).get("data") or {}).get("fit") or {}).get("quality_flags") or [])
    fr, ft = flags(env_r), flags(env_t)
    gained = ft - fr
    if fr - ft or not gained or not gained <= set(_HC2_FLAGS):
        return None                     # verify C2: no flag change explains changed text
    return gained


_HC2_KEYS = {"gamma_window_sensitive": ("gamma", "sigma_gamma", "gamma_spread", "gamma"),
             "theta_D_window_sensitive": ("theta_D_k", "sigma_theta_D_k", "theta_D_spread_k",
                                          "theta_D")}
_HC2_PHRASE = re.compile(r"spread (\S+) .*?= (\S+) σ_max \(σ_max = (\S+) .*?largest resolved-rung")
_HC2_PHRASE_DEG = re.compile(r"spread (\S+) .*?= (\S+) % of the value \(σ_max = (\S+) .*?"
                             r"degenerate, so the 5 % floor applies\)")


def _num_ok(txt, expected):
    """HC2: `txt` is `expected` printed to the significant digits it shows."""
    import math
    try:
        x = float(txt)
    except ValueError:
        return False
    if expected is None or not math.isfinite(expected):
        return False
    mant = txt.lower().split("e")[0].lstrip("+-").replace(".", "").lstrip("0") or "0"
    sig = max(len(mant), 1)
    mag = math.floor(math.log10(abs(x))) if x else 0
    return abs(x - expected) <= 0.5 * 10 ** (mag - sig + 1) * (1 + 1e-9) + 1e-300


def _hc2_verdict(env, flag):
    """HC2: spread, sigma_max, value0 of a ladder flag recomputed from the tip envelope."""
    key, skey, spkey, _ = _HC2_KEYS[flag]
    d = (env or {}).get("data") or {}
    good = [r for r in d.get("lowt_ladder") or []
            if r.get(key) is not None and r.get(skey) is not None]
    if len(good) < 2:
        return None
    return {"spread": d.get(spkey), "sigma_max": max(abs(r[skey]) for r in good),
            "value0": good[0][key]}


def _hc2_text_ok(w, flag, env):
    """HC2: [] when the ladder warning `w` quotes the envelope's numbers for `flag`."""
    v = _hc2_verdict(env, flag)
    if v is None or v["spread"] is None:
        return [f"no ladder in the envelope to check '{w[:60]}' against"]
    m = _HC2_PHRASE.search(w)
    if m:
        sp, mult, sm = m.groups()
        bad = [n for n, ok in (("spread", _num_ok(sp, v["spread"])),
                               ("σ_max", _num_ok(sm, v["sigma_max"])),
                               ("multiple", v["sigma_max"] > 0 and _num_ok(
                                   mult, v["spread"] / v["sigma_max"]))) if not ok]
        if not bad and float(mult) == 3.0:
            bad = ["multiple printed as the threshold"]
        return [f"{', '.join(bad)} do not match the envelope: {w[:100]}"] if bad else []
    m = _HC2_PHRASE_DEG.search(w)
    if m:
        sp, pct, sm = m.groups()
        bad = [n for n, ok in (("spread", _num_ok(sp, v["spread"])),
                               ("σ_max", _num_ok(sm, v["sigma_max"])),
                               ("percentage", bool(v["value0"]) and _num_ok(
                                   pct, 100 * v["spread"] / abs(v["value0"])))) if not ok]
        return [f"{', '.join(bad)} do not match the envelope: {w[:100]}"] if bad else []
    return [f"not the sigma_max phrase: {w[:100]}"]


def _hc2_flag_of(w):
    """HC2: the ladder flag a "low-T ... is window-sensitive (flag F)" warning names, else None."""
    if not _HC2_WARNING.match(w):
        return None
    return next((f for f in _HC2_FLAGS if f"(flag {f})" in w), None)


def _hc2_warnings(wa, wb, gained, env_t):
    """HC2: (problems, declared) for two warning lists. A warning only the tip has must be the
    ladder warning of a gained flag, or the rewording of a ladder warning only the ref has for
    the same flag, and must quote the tip envelope's numbers; anything else is a problem. No
    gained flag: every difference is a problem (verify C2)."""
    if not gained:
        return ([f"warnings differ with no ladder flag gained"] if list(wa) != list(wb)
                else []), []
    removed, added = list(wa), []
    for w in wb:
        if w in removed:
            removed.remove(w)
        else:
            added.append(w)
    problems, declared = [], []
    for w in removed:
        f = _hc2_flag_of(w)
        twin = next((x for x in added if f and _hc2_flag_of(x) == f), None)
        if twin is None:
            problems.append(f"warning removed: {w[:80]}")
        else:
            added.remove(twin)
            bad = _hc2_text_ok(twin, f, env_t)
            problems += bad
            if not bad:
                declared.append(f"reworded ({f}): {twin}")
    for w in added:
        f = _hc2_flag_of(w)
        if f in gained:
            bad = _hc2_text_ok(w, f, env_t)
            problems += bad
            if not bad:
                declared.append(f"added ({f}): {w}")
        else:
            problems.append(f"warning added that is not an HC2 ladder warning: {w[:80]}")
    return problems, declared


def _hc2_json(env_r, env_t, gained):
    """HC2: [] when the envelopes differ only by the gained flags and the ladder warnings."""
    import copy
    if not gained:
        return ["no ladder flag gained"]
    a, b = copy.deepcopy(env_r), copy.deepcopy(env_t)
    fb = (b.get("data") or {}).get("fit") or {}
    if "quality_flags" in fb:
        fb["quality_flags"] = [f for f in fb["quality_flags"] if f not in gained]
    problems, _ = _hc2_warnings(a.get("warnings") or [], b.get("warnings") or [], gained,
                                env_t)
    if problems:
        return problems
    a.pop("warnings", None); b.pop("warnings", None)
    left = [q for q in _diff_paths(a, b) if not _ignorable(q)]
    return [f"envelope differs beyond HC2 at {left[:4]}"] if left else []


def _norm_annotation(t):
    return re.sub(r"\s+", " ", t.replace(",", " ")).strip()


def _hc2_line_ok(rest, gained, env_t):
    """HC2: [] when each added annotation line ("θ_D = v ± s K (window spread x K)") is for a
    gained flag and quotes the tip envelope's fit value, fit sigma and window spread."""
    by_sym = {_HC2_FLAGS[f]: f for f in gained}
    parts = re.split(r"(?:^| )(?=(?:γ|θ_D) = )", rest.strip())
    out = []
    d = (env_t or {}).get("data") or {}
    fit = d.get("fit") or {}
    for part in [x for x in parts if x]:
        m = re.match(r"(γ|θ_D) = (\S+)(?: ± (\S+))? .*?\(window spread (\S+) ", part)
        if not m or m.group(1) not in by_sym:
            out.append(f"annotation line not for a gained flag: {part[:80]}")
            continue
        sym, val, sig, sp = m.groups()
        pk = _HC2_KEYS[by_sym[sym]][3]
        checks = [("value", val, (fit.get("params") or {}).get(pk)),
                  ("window spread", sp, d.get(_HC2_KEYS[by_sym[sym]][2]))]
        if sig is not None:
            checks.append(("σ", sig, (fit.get("sigma") or {}).get(pk)))
        bad = [n for n, t, e in checks if not _num_ok(t, e)]
        if bad:
            out.append(f"annotation {', '.join(bad)} do not match the envelope: {part[:80]}")
    return out


def judge_hc2(fr, ft, gained, env_t=None):
    """HC2: why a figure is NOT just the gained flags' annotation lines ([] = it is)."""
    import copy
    if not fr or not ft:
        return ["no fingerprint to check HC2 against"]
    out = []
    for key in ("suptitle", "cbar", "legend", "declared"):
        if fr.get(key) != ft.get(key):
            out.append(f"{key} differs")
    if not _lims_close(fr.get("body"), ft.get("body")):
        out.append("axis limits moved")
    a, b = _layout_free(fr.get("body")), _layout_free(ft.get("body"))
    a, b = copy.deepcopy(a), copy.deepcopy(b)
    syms = {_HC2_FLAGS[f] for f in gained}
    for ax_a, ax_b in zip(a or [], b or []):
        ta = [t for t in ax_a.get("texts", []) if t and t[0] == "annotation"]
        tb = [t for t in ax_b.get("texts", []) if t and t[0] == "annotation"]
        if len(ta) != len(tb):
            continue                                     # caught by the body compare below
        for x, y in zip(ta, tb):
            ra, rb = _norm_annotation(x[1]), _norm_annotation(y[1])
            if ra == rb:
                continue
            rest = rb[len(ra):] if rb.startswith(ra) else None
            starts = re.findall(r"(?:^| )(γ|θ_D) = ", rest or "")
            if (syms and rest and "window spread" in rest and starts
                    and set(starts) <= syms and len(starts) == rest.count("window spread")):
                bad = _hc2_line_ok(rest, gained, env_t)
                out += bad
                y[1] = x[1]                              # the declared addition (if not bad)
            else:
                out.append(f"annotation changed beyond the HC2 lines: {rb[len(ra) - 20:][:120]}")
    if a != b:
        out.append(f"body differs outside the annotation at {_diff_paths(a, b, 'body')[:3]}")
    return out


_HC2S_SYMS = ("γ", "β", "θ_D")
_HC2S_FLAG = {"γ": ("gamma_window_sensitive", "gamma", "gamma_spread"),
              "θ_D": ("theta_D_window_sensitive", "theta_D", "theta_D_spread_k")}


def _hc2s_annotation_ok(ref_txt, tip_txt, env_t):
    """HC2S: [] when the tip's block is one of the declared small-canvas forms of the ref's:
    every value the ref quotes is quoted with the same digits, each once (or, in the
    one-liner, pointed to the JSON); the verdicts (unphysical, WINDOW-SENSITIVE) stay; every
    σ the tip quotes is a flagged value's, matches the envelope and has its window spread
    beside it (matching too), with the line saying which is which; a pointer quotes no σ."""
    r, t = " ".join(ref_txt.split()), " ".join(tip_txt.split())
    d = (env_t or {}).get("data") or {}
    fit = d.get("fit") or {}
    qf = set(fit.get("quality_flags") or [])
    out = []
    unphys = "unphysical" in r
    # a window verdict only where the ref states one AND the envelope carries a window flag
    win = "WINDOW-SENSITIVE" in r
    win_ok = win and any(str(f).endswith("_window_sensitive") for f in qf)
    if " = " not in t:                                       # the --no-annotation one-liner
        if "(see JSON)" not in t or (win and "window-sensitive" not in t):
            out.append(f"one-liner without its verdict / pointer: {t[:80]}")
        if "window-sensitive" in t and not win_ok:
            out.append("a window-sensitive verdict the ref / envelope does not carry")
        if unphys != ("γ unphysical" in t):
            out.append("the γ verdict changed")
        return out
    for sym in _HC2S_SYMS:
        ref_v = re.findall(rf"(?:^| ){re.escape(sym)} = (\S+)", r)
        tip_v = re.findall(rf"(?:^| ){re.escape(sym)} = (\S+)", t)
        if ref_v and (len(tip_v) != 1 or tip_v[0] != ref_v[0]):
            out.append(f"{sym}: ref {ref_v[:1]} -> tip {tip_v}")
    if unphys != ("unphysical" in t):
        out.append("the γ verdict changed")
    if win and "WINDOW-SENSITIVE" not in t:
        out.append("the WINDOW-SENSITIVE verdict is gone")
    if "WINDOW-SENSITIVE" in t and not win_ok:
        out.append("a WINDOW-SENSITIVE verdict the ref / envelope does not carry")
    if "see JSON" in t:
        if "±" in t or re.search(r"window spread \d", t):
            out.append("a pointer form quotes a σ or a spread")
        return out
    if not ("± is σ" in t and "across fit windows" in t):
        out.append("no line saying which is σ and which is the spread")
    elif t.rstrip().endswith(":") or t.find("± is σ") < max(t.rfind("window spread"),
                                                             t.rfind("β = ")):
        out.append("the σ / spread explanation does not close the values (or dangles a colon)")
    parts = re.split(rf"(?:^| )(?=(?:{'|'.join(map(re.escape, _HC2S_SYMS))}) = )", t)
    for sym, (flag, _pk, _spk) in _HC2S_FLAG.items():    # no pointer: every flagged value
        if flag in qf and re.search(rf"(?:^| ){re.escape(sym)} = ", r):  # keeps σ + spread
            mine = [x for x in parts if x.startswith(f"{sym} = ")]
            if not mine or "±" not in mine[0] or "window spread" not in mine[0]:
                out.append(f"{sym} is flagged but quoted without its σ / spread or a JSON pointer")
    for part in [x for x in parts if x]:
        if "±" not in part:
            continue
        m = re.match(r"(γ|θ_D) = \S+ ± (\S+) .*?\(window spread (\S+) ", part + " ")
        if not m or _HC2S_FLAG[m.group(1)][0] not in qf:
            out.append(f"σ without a flagged value and its spread: {part[:80]}")
            continue
        _f, pk, spk = _HC2S_FLAG[m.group(1)]
        if not _num_ok(m.group(2), (fit.get("sigma") or {}).get(pk)):
            out.append(f"{m.group(1)} σ does not match the envelope: {part[:60]}")
        if not _num_ok(m.group(3), d.get(spk)):
            out.append(f"{m.group(1)} window spread does not match the envelope: {part[:60]}")
    return out


def judge_hc2s(fr, ft, env_t):
    """HC2S: why a figure tagged HC2S is NOT just its fit block in a small-canvas form
    ([] = it is). Everything else -- legend, colour bar, caption, labels, data, x limits --
    must be the ref's; the y limits are compared like any figure's."""
    import copy
    if not fr or not ft:
        return ["no fingerprint to check HC2S against"]
    out = [f"{k} differs" for k in ("suptitle", "cbar", "legend", "declared")
           if fr.get(k) != ft.get(k)]
    if not _lims_close(fr.get("body"), ft.get("body")):
        out.append(f"axis limits moved: {_lims(fr.get('body'))} -> {_lims(ft.get('body'))}")
    a = copy.deepcopy(_layout_free(fr.get("body")))
    b = copy.deepcopy(_layout_free(ft.get("body")))
    for ax_a, ax_b in zip(a or [], b or []):
        ta = [x for x in ax_a.get("texts", []) if x and x[0] == "annotation"]
        tb = [x for x in ax_b.get("texts", []) if x and x[0] == "annotation"]
        if len(ta) != len(tb):
            continue                                     # caught by the body compare below
        for x, y in zip(ta, tb):
            if x[1] != y[1]:
                bad = _hc2s_annotation_ok(x[1], y[1], env_t)
                out += bad
                y[1] = x[1]
    if a != b:
        out.append(f"body differs outside the annotation at {_diff_paths(a, b, 'body')[:3]}")
    return out


def _ignorable(p):
    last = re.split(r"[.\[]", p)[-1]
    return bool(_IGNORED_KEY.search(last))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", required=True, help="the reference tree (e.g. a consol-P0 worktree)")
    ap.add_argument("--tip", default=str(ROOT), help="the tree under test (default: this one)")
    ap.add_argument("--out", required=True, help="scratch directory for the renders")
    ap.add_argument("--python", default=sys.executable, help="interpreter (one venv for both)")
    ap.add_argument("--files", nargs="*", default=None,
                    help=f"input globs relative to --tip (default: {' '.join(DEFAULT_FILES)})")
    ap.add_argument("--variant", action="append", default=None, metavar="NAME=ARGS",
                    help="extra plot args per variant (repeatable)")
    ap.add_argument("--ref-args", default="", help="extra args for the reference tree only")
    ap.add_argument("--tip-args", default="", help="extra args for the tree under test only")
    ap.add_argument("--no-json", action="store_true", help="skip the analyze envelope check")
    ap.add_argument("--jobs", type=int, default=max(2, (os.cpu_count() or 4) - 2))
    ap.add_argument("--mr-matrix", action="store_true",
                    help="G4: every old MR spelling (ref) vs its new spelling (tip), MR files")
    a = ap.parse_args(argv)
    if a.mr_matrix:
        return mr_matrix(a)

    ref, tip, out = (pathlib.Path(p).resolve() for p in (a.ref, a.tip, a.out))
    files = sorted({pathlib.Path(f).resolve() for g in (a.files or DEFAULT_FILES)
                    for f in glob.glob(str(tip / g))})
    variants = [v.split("=", 1) for v in (a.variant or DEFAULT_VARIANTS)]
    trees = {"ref": (ref, shlex.split(a.ref_args)), "tip": (tip, shlex.split(a.tip_args))}

    jobs = {}
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for f in files:
            for vname, vargs in variants:
                for tname, (tree, targs) in trees.items():
                    d = out / tname / vname / f.stem
                    d.mkdir(parents=True, exist_ok=True)
                    args = ["plot", str(f), "--all", "--out", str(d / "fig"),
                            *shlex.split(vargs), *targs]
                    log = d / "looks.jsonl" if tname == "tip" else None
                    jobs[("plot", f.name, vname, tname)] = ex.submit(_run, a.python, tree, args,
                                                                     d, log, d / "fp.json")
            if not a.no_json:
                for tname, (tree, _t) in trees.items():
                    jobs[("analyze", f.name, "", tname)] = ex.submit(
                        _run, a.python, tree, ["analyze", str(f)], out)
        res = {k: v.result() for k, v in jobs.items()}

    report = {"ref": str(ref), "tip": str(tip), "files": len(files),
              "variants": [v[0] for v in variants], "renders": 0, "identical": 0,
              "differences": [], "json_compared": 0, "json_identical": 0,
              "declared_looks": {}, "declared_list": DECLARED_LOOKS}
    for f in files:
        hc2 = None                     # the gained flags (a set) when HC2 applies, else None
        if not a.no_json:
            env_r_, env_t_ = (res[("analyze", f.name, "", "ref")][1],
                              res[("analyze", f.name, "", "tip")][1])
            hc2 = _hc2_gained(env_r_, env_t_)
            if hc2 is not None and _hc2_json(env_r_, env_t_, hc2):
                hc2 = None                               # not ONLY the HC2 change
        env_t_hc2 = env_t_ if hc2 is not None else None
        for vname, _v in variants:
            dr, dt = out / "ref" / vname / f.stem, out / "tip" / vname / f.stem
            (rc_r, env_r), (rc_t, env_t) = res[("plot", f.name, vname, "ref")], \
                res[("plot", f.name, vname, "tip")]
            tag = f"{f.name} [{vname}]"
            if rc_r != rc_t:
                report["differences"].append(f"{tag}: exit {rc_r} != {rc_t}")
            w_r = [str(w).replace(str(dr), "<out>") for w in env_r.get("warnings", [])]
            w_t = [str(w).replace(str(dt), "<out>") for w in env_t.get("warnings", [])]
            looks = {}
            lf = dt / "looks.jsonl"
            if lf.exists():
                for line in lf.read_text(encoding="utf-8").splitlines():
                    e = json.loads(line)
                    looks.setdefault(e["kind"], set()).update(e["looks"])
            tagged = set().union(*looks.values()) if looks else set()
            # a NEW tip "legend: N series do not fit" warning: T4's (stage C, against a ref
            # without T4) only where no K2 / V1C change is in play; K2's only for a short key
            # (N <= SHORT_KEY_MAX) that gave way to the pointer. Anything else -- a family
            # that lost its colour bar, say -- stays a difference.
            for w in [w for w in w_t if _DECLARED_WARNING.match(w) and w not in w_r]:
                n_ = _warning_count(w)
                if "K2" in tagged and n_ is not None and n_ <= SHORT_KEY_MAX:
                    label = "K2 (warning)"
                elif "T4" in tagged and not tagged & {"K2", "V1C"}:
                    label = "T4 (warning)"
                else:
                    continue
                report["declared_looks"].setdefault(label, []).append(f"{tag}: {w}")
                w_t.remove(w)
            # K1/K2: a short fit / marker key the ref left out ("legend: ... no legend drawn")
            # is drawn now -- only a short one's warning (N <= SHORT_KEY_MAX)
            kk = [k for k in ("K1", "K2") if k in tagged]
            if kk:
                for w in [w for w in w_r if _DECLARED_WARNING.match(w) and w not in w_t
                          and (_warning_count(w) or 99) <= SHORT_KEY_MAX]:
                    report["declared_looks"].setdefault(f"{'+'.join(kk)} (warning)",
                                                        []).append(f"{tag}: {w}")
                    w_r.remove(w)
            # a figure that carries a declared change may be sized differently: its own
            # "figure size: <kind>: ..." note is part of that change
            def _sized(w, looks=looks):
                return any(w.startswith(f"figure size: {k}:") for k, t in looks.items() if t)
            for w in sorted(set(w_r) ^ set(w_t)):
                if _sized(w):
                    report["declared_looks"].setdefault("size note (warning)", []).append(
                        f"{tag}: {w}")
            w_r = [w for w in w_r if not _sized(w)]
            w_t = [w for w in w_t if not _sized(w)]
            if hc2 is not None and w_r != w_t:
                probs, decl = _hc2_warnings(w_r, w_t, hc2, env_t_hc2)
                if not probs:
                    for d_ in decl:
                        report["declared_looks"].setdefault("HC2 (warning)", []).append(
                            f"{tag}: {d_}")
                    w_t = list(w_r)
            if w_r != w_t:
                report["differences"].append(f"{tag}: plot warnings differ: "
                                             f"{sorted(set(w_r) ^ set(w_t))[:4]}")
            pr = sorted(p.name for p in dr.glob("*.png"))
            pt = sorted(p.name for p in dt.glob("*.png"))
            if pr != pt:
                report["differences"].append(f"{tag}: files differ: "
                                             f"{sorted(set(pr) ^ set(pt))}")
            for name in sorted(set(pr) & set(pt)):
                report["renders"] += 1
                x, y = _pixels(dr / name), _pixels(dt / name)
                if x.shape == y.shape and (x == y).all():
                    report["identical"] += 1
                else:
                    n = int((x != y).any(axis=-1).sum()) if x.shape == y.shape else -1
                    what = (f"{n} pixels differ" if n >= 0 else f"shape {x.shape} != {y.shape}")
                    kind = name[len("fig_"):-len(".png")] if name.startswith("fig_") else name
                    tags = sorted(looks.get(kind, ()))
                    why = (judge_declared(_load_fp(dr / "fp.json").get(name),
                                          _load_fp(dt / "fp.json").get(name), tags)
                           if tags else ["no declared change"])
                    if why and "HC2S" in tags and not a.no_json:
                        # HC2S judges the whole figure itself (fingerprint identical except the
                        # fit block's small-canvas form, every number checked)
                        why_s = judge_hc2s(_load_fp(dr / "fp.json").get(name),
                                           _load_fp(dt / "fp.json").get(name), env_t_)
                        if not why_s:
                            why = []
                        else:
                            why = why + [f"HC2S: {w_}" for w_ in why_s]
                    if why and hc2:
                        # HC2 judges the whole figure itself (fingerprint identical except the
                        # gained annotation lines), whatever renderer tags it also carries
                        why2 = judge_hc2(_load_fp(dr / "fp.json").get(name),
                                         _load_fp(dt / "fp.json").get(name), hc2, env_t_hc2)
                        if not why2:
                            why, tags = [], ["HC2"]
                    if not why:
                        report["declared_looks"].setdefault("+".join(tags), []).append(
                            f"{tag} {name}: {what}")
                    else:
                        report["differences"].append(
                            f"{tag} {name}: {what}" + (f" [tags {'+'.join(tags)}: "
                                                       f"{'; '.join(why)}]" if tags else ""))
        if not a.no_json:
            (rc_r, env_r), (rc_t, env_t) = res[("analyze", f.name, "", "ref")], \
                res[("analyze", f.name, "", "tip")]
            report["json_compared"] += 1
            diffs = [p for p in _diff_paths(env_r, env_t) if not _ignorable(p)]
            if rc_r == rc_t and not diffs:
                report["json_identical"] += 1
            elif rc_r == rc_t and hc2 is not None:
                report["declared_looks"].setdefault("HC2 (json)", []).append(
                    f"{f.name} analyze: gained {sorted(hc2)}; ladder warnings added/reworded")
            else:
                report["differences"].append(f"{f.name} analyze: exit {rc_r}/{rc_t}, "
                                             f"differs at {diffs[:6]}")
    report["optional_caption_clauses_dropped"] = list(OPTIONAL_DROPPED)
    (out / "compare_tips.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"optional caption clauses dropped (rho(0), by design): {len(OPTIONAL_DROPPED)} figures"
          + (f"  e.g. {OPTIONAL_DROPPED[0]}" if OPTIONAL_DROPPED else ""))
    print(f"renders identical: {report['identical']}/{report['renders']} "
          f"({len(files)} files x {len(variants)} variants)")
    if not a.no_json:
        print(f"analyze JSON identical: {report['json_identical']}/{report['json_compared']}")
    n_decl = sum(len(v) for k, v in report["declared_looks"].items()
                 if "warning" not in k and "(json)" not in k)        # figures only
    print(f"declared look changes (stage C): {n_decl} figures")
    for k, v in sorted(report["declared_looks"].items()):
        print(f"DECLARED {k}: {len(v)}" + (f"  e.g. {v[0]}" if v else ""))
    for d in report["differences"]:
        print("DIFF", d)
    ok = (not report["differences"] and report["identical"] + n_decl == report["renders"]
          and report["renders"] > 0)
    print("RESULT:", ("IDENTICAL (except the declared list)" if n_decl else "IDENTICAL")
          if ok else "DIFFERENT")
    return 0 if ok else 1


def mr_matrix(a) -> int:
    ref, tip, out = (pathlib.Path(p).resolve() for p in (a.ref, a.tip, a.out))
    files = sorted({pathlib.Path(f).resolve() for g in (a.files or MR_FILES)
                    for f in glob.glob(str(tip / g))})
    variants = [v.split("=", 1) for v in (a.variant or DEFAULT_VARIANTS)]
    combos = [(p, d) for p in OLD_PARTS for d in OLD_DISPLAYS if (p, d) != (None, None)]
    # only the kinds that read an MR knob (the default run covers every kind): --all over a
    # layout of these, default specs (the same specs --all uses)
    out.mkdir(parents=True, exist_ok=True)
    lay = out / "mr_kinds_layout.json"
    lay.write_text(json.dumps({"plots": [{"kind": k} for k in MR_KINDS]}), encoding="utf-8")
    # the tip's new spelling is per kind (the display aliases do not apply on MR(T)/Kohler), so
    # it goes in a per-spelling layout file carrying each kind's spec, not in global flags
    tip_lay = {}
    for p_, d_ in combos:
        tag = f"{p_ or 'none'}-{d_ or 'none'}"
        tl = out / f"mr_layout_tip_{tag}.json"
        tl.write_text(json.dumps({"plots": [
            {"kind": k, "spec": {kk: vv for kk, vv in new_values(p_, d_, k).items() if vv}}
            for k in MR_KINDS]}), encoding="utf-8")
        tip_lay[(p_, d_)] = tl
    jobs = {}
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for f in files:
            for vname, vargs in variants:
                for p_, d_ in combos:
                    tag = f"{p_ or 'none'}-{d_ or 'none'}"
                    for tname, tree, extra, lf in (("ref", ref, old_args(p_, d_), lay),
                                                   ("tip", tip, [], tip_lay[(p_, d_)])):
                        d = out / "mr" / tname / vname / tag / f.stem
                        d.mkdir(parents=True, exist_ok=True)
                        args = ["plot", str(f), "--all", "--layout-file", str(lf),
                                "--out", str(d / "fig"),
                                *shlex.split(vargs), *extra]
                        jobs[(f.name, vname, p_, d_, tname)] = ex.submit(
                            _run, a.python, tree, args, d,
                            d / "looks.jsonl" if tname == "tip" else None, d / "fp.json")
        res = {k: v.result() for k, v in jobs.items()}
    report = {"ref": str(ref), "tip": str(tip), "files": [f.name for f in files],
              "variants": [v[0] for v in variants], "combos": len(combos), "renders": 0,
              "identical": 0, "differences": [], "declared": {}, "declared_looks": {},
              "declared_list": DECLARED_LOOKS}
    for f in files:
        for vname, _v in variants:
            for p_, d_ in combos:
                tag = f"{p_ or 'none'}-{d_ or 'none'}"
                dr = out / "mr" / "ref" / vname / tag / f.stem
                dt = out / "mr" / "tip" / vname / tag / f.stem
                rc_r, env_r = res[(f.name, vname, p_, d_, "ref")]
                rc_t, env_t = res[(f.name, vname, p_, d_, "tip")]
                label = f"{f.name} [{vname}] old {' '.join(old_args(p_, d_))}"
                if rc_r != rc_t:
                    report["differences"].append(f"{label}: exit {rc_r} != {rc_t}")
                declined = {}
                for w in env_t.get("warnings", []):
                    m = _DECLINED.match(str(w))
                    if m:
                        declined[m.group(1)] = m.group(2)
                pr = {q.name for q in dr.glob("*.png")}
                pt = {q.name for q in dt.glob("*.png")}
                looks = {}
                lf_ = dt / "looks.jsonl"
                if lf_.exists():
                    for line in lf_.read_text(encoding="utf-8").splitlines():
                        e_ = json.loads(line)
                        looks.setdefault(e_["kind"], set()).update(e_["looks"])
                for name in sorted(pr - pt):
                    kind = name[len("fig_"):-len(".png")]
                    if kind in declined:
                        key = f"{kind} | old {' '.join(old_args(p_, d_))}"
                        e = report["declared"].setdefault(
                            key, {"reason": declined[kind], "count": 0})
                        e["count"] += 1
                    else:
                        report["differences"].append(f"{label}: {name} drawn at ref only")
                for name in sorted(pt - pr):
                    report["differences"].append(f"{label}: {name} drawn at tip only")
                for name in sorted(pr & pt):
                    report["renders"] += 1
                    x, y = _pixels(dr / name), _pixels(dt / name)
                    if x.shape == y.shape and (x == y).all():
                        report["identical"] += 1
                    else:
                        n = int((x != y).any(axis=-1).sum()) if x.shape == y.shape else -1
                        what = (f"{n} pixels differ" if n >= 0
                                else f"shape {x.shape} != {y.shape}")
                        tags = sorted(looks.get(name[len("fig_"):-len(".png")], ()))
                        why = (judge_declared(_load_fp(dr / "fp.json").get(name),
                                              _load_fp(dt / "fp.json").get(name), tags)
                               if tags else ["no declared change"])
                        if not why:                    # stage C: a declared look change only
                            report["declared_looks"].setdefault("+".join(tags), []).append(
                                f"{label} {name}: {what}")
                        else:
                            report["differences"].append(
                                f"{label} {name}: {what}" + (f" [tags {'+'.join(tags)}: "
                                                             f"{'; '.join(why)}]" if tags else ""))
                # warnings: identical, except the tip's decline lines and the warnings the
                # ref emitted while drawing a figure the tip declines (kind named or MR display)
                w_r = [str(w).replace(str(dr), "<out>") for w in env_r.get("warnings", [])]
                w_t = [str(w).replace(str(dt), "<out>") for w in env_t.get("warnings", [])
                       if not _DECLINED.match(str(w))]
                w_t = [w for w in w_t if not (_DECLARED_WARNING.match(w) and w not in w_r)]
                # a figure that carries a declared look change may be sized differently
                sized = tuple(f"figure size: {k}:" for k, t in looks.items() if t)
                if sized:
                    w_r = [w for w in w_r if not w.startswith(sized)]
                    w_t = [w for w in w_t if not w.startswith(sized)]
                if declined:
                    # a declined kind: the ref's warnings about drawing it (MR display, figure
                    # size) or about having nothing to draw ("no series selected": the tip
                    # names the decline instead -- a message change, counted) are not compared
                    def _about_declined(w):
                        return (w.startswith("MR display: ")
                                or any(w.startswith((f"figure size: {k}:",
                                                     f"plot kind '{k}' not drawn: "))
                                       for k in declined))
                    for k in declined:
                        if f"fig_{k}.png" not in pr:
                            report["declined_where_ref_drew_nothing"] = \
                                report.get("declined_where_ref_drew_nothing", 0) + 1
                    w_r = [w for w in w_r if not _about_declined(w)]
                    w_t = [w for w in w_t if not _about_declined(w)]
                if w_r != w_t:
                    report["differences"].append(f"{label}: plot warnings differ: "
                                                 f"{sorted(set(w_r) ^ set(w_t))[:4]}")
    report["optional_caption_clauses_dropped"] = list(OPTIONAL_DROPPED)
    (out / "compare_tips_mr.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"optional caption clauses dropped (rho(0), by design): {len(OPTIONAL_DROPPED)} figures"
          + (f"  e.g. {OPTIONAL_DROPPED[0]}" if OPTIONAL_DROPPED else ""))
    print(f"MR matrix: {len(files)} files x {len(variants)} variants x {len(combos)} old "
          f"spellings, plot --all")
    print(f"renders identical: {report['identical']}/{report['renders']}")
    print(f"declared behaviour changes (drawn at ref, declined at tip): "
          f"{len(report['declared'])} kind/spelling cells")
    for k, e in sorted(report["declared"].items()):
        print(f"DECLARED {k} (x{e['count']}): {e['reason']}")
    n_decl = sum(len(v) for v in report["declared_looks"].values())
    print(f"declared look changes (stage C): {n_decl} figures")
    for k, v in sorted(report["declared_looks"].items()):
        print(f"DECLARED-LOOK {k}: {len(v)}  e.g. {v[0]}")
    for d in report["differences"]:
        print("DIFF", d)
    ok = (not report["differences"] and report["renders"] > 0
          and report["identical"] + n_decl == report["renders"])
    print("RESULT:", "IDENTICAL (except the declared list)" if ok else "DIFFERENT")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
