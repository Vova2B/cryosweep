from __future__ import annotations
import dataclasses


# 0.8.0 (D14): the unit of every input an analyzer declares, so an agent can supply it without
# reading the flag help. "" = unitless (a channel number, a count, a file). An analyzer's own
# Need.units wins; this table only fills a None.
NEED_UNITS = {"molar_mass": "g/mol", "sample_mass": "mg", "n_atoms": "",
              "hall_channel": "", "longitudinal_channel": "", "longitudinal_file": "",
              "thickness_mm": "mm", "sample_width_mm": "mm", "sample_thickness_mm": "mm",
              "sample_length_mm": "mm"}


def _need_dict(n):
    d = dataclasses.asdict(n) if dataclasses.is_dataclass(n) else dict(n)
    if d.get("units") is None and d.get("key") in NEED_UNITS:
        d["units"] = NEED_UNITS[d["key"]]
    return d


def discover(registry) -> dict:
    probes = []
    seen = set()
    for key in registry.detector_keys():
        a = registry.get_analyzer(key)
        needs = [_need_dict(n) for n in getattr(a, "needs", ())] if a else []
        probes.append({"key": key, "has_analyzer": a is not None, "has_detector": True, "needs": needs,
                       "observables": _obs_for(registry, key)})
        seen.add(key)
    for key in registry.analyzer_keys():            # analyzers with no detector (e.g. hall)
        if key in seen:
            continue
        a = registry.get_analyzer(key)
        needs = [_need_dict(n) for n in getattr(a, "needs", ())]
        probes.append({"key": key, "has_analyzer": True, "has_detector": False, "needs": needs,
                       "observables": _obs_for(registry, key)})
    fits = [{"key": m.key, "params": list(getattr(m, "params", []))} for m in registry.fitmodels()]
    plots = sorted(
        [{"key": p.key, "label": p.label, "probe": p.probe,
          "default_xscale": p.default_xscale, "default_yscale": p.default_yscale}
         for p in registry._plotkinds.values()],
        key=lambda p: p["key"])
    return {"probes": probes,
            "fits": sorted(fits, key=lambda f: f["key"]),
            "plots": plots,
            "observables": [_obs_dict(registry, k) for k in registry.observable_keys()]}


def _obs_for(registry, probe) -> list:
    f = getattr(registry, "observables_for", None)
    return f(probe) if f else []


def _obs_dict(registry, key) -> dict:
    """0.8.0 (D14, additive): `key` as before, plus `units` (None = read from the column name
    per file), `probes` and `description`."""
    o = registry.get_observable(key) if hasattr(registry, "get_observable") else None
    if o is None:
        return {"key": key}
    return {"key": key, "units": getattr(o, "units", None),
            "probes": list(getattr(o, "probes", ()) or ()),
            "description": getattr(o, "description", "")}


def discover_for(registry, result) -> dict:
    """File-aware discovery (KNOWN-ISSUES #10): the global `discover` dump filtered to the
    file actually in hand. `plots` keeps only the detected probe's kinds, each carrying
    `available` — whether its series builder yields anything against THIS analyzed result,
    the same predicate `reconcile_layout` uses for "backed". That answers the question a
    render refusal poses ("plot kind 'X' unavailable: no series selected") without guessing.
    `probes`/`fits`/`observables` stay the global registry facts — they do not depend on the
    file — and the no-file `discover` dump is untouched (byte-identical for existing callers).
    Consolidation stage A (additive): each kind also carries `options`, the OPTIONS names that
    apply to it (plotting/options.py; `cryosweep options --json` describes them), and `curves`,
    the series keys a layout's `curves` list may name for THIS file (empty when unavailable).
    """
    from cryosweep_core.plotting.options import names_for_kind
    d = discover(registry)
    probe = (getattr(result, "data", None) or {}).get("probe")
    plots = []
    for k in registry.plot_kinds_for(probe):
        try:
            series = k.series(result)
            available = bool(series)
        except Exception:            # a builder that cannot even run on this file: not drawable
            series, available = [], False
        curves = []
        for s in series or []:
            if s.key not in curves:
                curves.append(s.key)
        plots.append({"key": k.key, "label": k.label, "probe": k.probe,
                      "default_xscale": k.default_xscale, "default_yscale": k.default_yscale,
                      "available": available, "options": names_for_kind(k.key, k.probe),
                      "curves": curves})
    d["plots"] = sorted(plots, key=lambda p: p["key"])
    d["probe"] = probe
    return d
