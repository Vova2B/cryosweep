from __future__ import annotations
import json, os, pathlib
from pydantic import BaseModel, Field, ValidationError
from cryosweep_core.plotting.spec import (GlobalStyle, PlotLayout, PlotEntry, STYLE_SCHEMA,
                                          migrate_layout_dict, migrate_style_dict)

class NamedPreset(BaseModel):
    name: str
    probe: str
    layout: PlotLayout

_JOURNAL_KINDS = {
    "vsm": ["vsm_moment_t", "vsm_chi_t", "vsm_mh"],
    "resistivity": ["resistivity_rho_t", "resistivity_mr_pct"],
    "hall": ["hall_asym_vs_B", "hall_rh_t"],
    "heatcapacity": ["hc_full_cp_t", "cp_over_t", "hc_entropy_vs_t"],
    "acms": ["acms_chi_prime_t", "acms_chi_dprime_t"],
    "tto": ["tto_kappa_t", "tto_seebeck_t", "tto_zt_t"],
}


def _all_kinds(probe):
    from cryosweep_core.plotting.catalog import BUILTIN_PLOTKINDS
    return [k.key for k in BUILTIN_PLOTKINDS if k.probe == probe]


def _preset(name, probe, kinds):
    return NamedPreset(name=name, probe=probe,
                       layout=PlotLayout(plots=[PlotEntry(kind=k) for k in kinds]))


def _build_builtins():
    out: dict[str, list[NamedPreset]] = {}
    for probe in ("vsm", "resistivity", "hall", "heatcapacity", "hall_tdep", "acms", "tto"):
        presets = []
        if probe in _JOURNAL_KINDS:
            presets.append(_preset("Journal", probe, _JOURNAL_KINDS[probe]))
        presets.append(_preset("All plots", probe, _all_kinds(probe)))
        out[probe] = presets
    return out


BUILTIN_PRESETS: dict[str, list[NamedPreset]] = _build_builtins()


def builtin_presets(probe: str) -> list[NamedPreset]:
    """Return deep copies of the built-in presets for `probe` (empty list if none)."""
    return [p.model_copy(deep=True) for p in BUILTIN_PRESETS.get(probe, [])]


def drawable_layout(layout: PlotLayout, results, registry) -> PlotLayout:
    """Keep only the entries whose kind has data behind it in at least one of *results*
    (GUI review D13/U4d): a preset is a wish list, and an entry the loaded file cannot draw
    is an empty card on screen and a file the export never writes. Order, specs and `known`
    are kept; with no results nothing is filtered (there is nothing to judge against)."""
    if not results:
        return layout
    probe = (results[0].data or {}).get("probe")
    by_key = {k.key: k for k in registry.plot_kinds_for(probe)}
    keep = [e for e in layout.plots
            if e.kind in by_key and any(by_key[e.kind].series(r) for r in results)]
    return layout.model_copy(update={"plots": keep})


class PresetStore(BaseModel):
    # 2 since 2026-11-15 (O6i G1): marker_size / connect_lines None = auto. load_store migrates
    # a v1 store's old defaults (3.0 / True) to auto once; everything else loads as before.
    # 4 since the consolidation (S1): a new file (presets_io.default_store_path), the MR aliases
    # migrated on every load, and nothing dropped silently (see load_store).
    version: int = STYLE_SCHEMA
    global_style: GlobalStyle = Field(default_factory=GlobalStyle)
    last_used: dict[str, PlotLayout] = Field(default_factory=dict)
    presets: list[NamedPreset] = Field(default_factory=list)
    # S1: entries load_store could neither validate nor salvage, kept VERBATIM ({"where":
    # "presets[3]" | "last_used.<probe>", "raw": <the entry as read>}) so a save never loses
    # them; a later build that understands them can recover them by hand.
    unreadable: list[dict] = Field(default_factory=list)
    # Verify round 1 (S3): keys this build does not know (a newer build's options), split off
    # at load and written back in place by save_store -- never dropped. {"global_style": node,
    # "last_used": {probe: node}, "presets": {"<probe>/<name>": node}}; a node is
    # {"keys": {unknown key: value}, "sub": {field or "#<list index>": node}}.
    extras: dict = Field(default_factory=dict)


#: store paths whose unreadable content could not be backed up: save_store never replaces them
_NO_OVERWRITE: set = set()


def _model_of(ann):
    from typing import get_args
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        return ann
    for arg in get_args(ann):
        if isinstance(arg, type) and issubclass(arg, BaseModel):
            return arg
    return None


def _item_model_of(ann):
    from typing import get_args, get_origin
    for cand in (ann, *get_args(ann)):
        if get_origin(cand) is list and get_args(cand):
            return _model_of(get_args(cand)[0])
    return None


def _split_unknown(model, data):
    """(data without the keys `model` does not know, the extras node or None). Recurses into
    sub-models and lists of sub-models (the rule of schema.unknown_keys)."""
    if not isinstance(data, dict):
        return data, None
    fields = model.model_fields
    clean, keys, sub = {}, {}, {}
    for k, v in data.items():
        if k not in fields:
            keys[k] = v
            continue
        ann = fields[k].annotation
        m = _model_of(ann)
        im = _item_model_of(ann)
        if m is not None and isinstance(v, dict):
            v, node = _split_unknown(m, v)
            if node:
                sub[k] = node
        elif im is not None and isinstance(v, list):
            items, nodes = [], {}
            for i, el in enumerate(v):
                el2, node = _split_unknown(im, el)
                items.append(el2)
                if node:
                    nodes[f"#{i}"] = node
            v = items
            if nodes:
                sub[k] = {"sub": nodes}
        clean[k] = v
    node = {}
    if keys:
        node["keys"] = keys
    if sub:
        node["sub"] = sub
    return clean, (node or None)


def _node_paths(node, prefix=""):
    """Dotted paths of the keys in an extras node (for the warning)."""
    out = [prefix + k for k in (node.get("keys") or {})]
    for k, n in (node.get("sub") or {}).items():
        if k.startswith("#"):
            out += _node_paths(n, f"{prefix.rstrip('.')}[{k[1:]}].")
        else:
            out += _node_paths(n, f"{prefix}{k}.")
    return out


def _inject(target, node):
    """Write an extras node back into the dumped dict/list `target`, where it still fits."""
    if not node or target is None:
        return
    if isinstance(target, dict):
        for k, v in (node.get("keys") or {}).items():
            target.setdefault(k, v)
    for k, n in (node.get("sub") or {}).items():
        if k.startswith("#") and isinstance(target, list):
            i = int(k[1:])
            if i < len(target):
                _inject(target[i], n)
        elif isinstance(target, dict) and k in target:
            _inject(target[k], n)


def _note_extras(where, node, warns):
    if node:
        warns.append(f"{where}: unknown key(s) kept, not used by this build: "
                     + ", ".join(_node_paths(node)))


def _backup_unreadable(path, why, warns):
    """S3: a store file that exists but cannot be read as a store is copied next to itself
    before anything can overwrite it; if the copy fails, save_store will not replace it."""
    import shutil
    import time
    p = pathlib.Path(path)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    bak = p.with_name(f"{p.stem}.corrupt-{stamp}.json")
    n = 1
    while bak.exists():
        n += 1
        bak = p.with_name(f"{p.stem}.corrupt-{stamp}-{n}.json")
    try:
        shutil.copy2(p, bak)
    except OSError as e:
        _NO_OVERWRITE.add(str(p.resolve()))
        warns.append(f"preset store {p.name} is unreadable ({why}) and could not be backed up "
                     f"({e}); starting empty, and the file will not be overwritten")
        return
    warns.append(f"preset store {p.name} is unreadable ({why}); a copy is kept as {bak.name}; "
                 f"starting empty")


def _del_path(obj, loc) -> bool:
    """Delete the key at `loc` (a pydantic error location) from nested dicts/lists. False when
    the location is not a dict key (the root, or a list element): nothing safe to remove."""
    cur = obj
    for k in loc[:-1]:
        try:
            cur = cur[k]
        except (KeyError, IndexError, TypeError):
            return False
    if isinstance(cur, dict) and loc and loc[-1] in cur:
        del cur[loc[-1]]
        return True
    return False


def _resettable(model, loc) -> bool:
    """Only a LEAF option may be reset: a GlobalStyle field (or a role block's field), or a
    field of a plots[].spec. A structural key (plots, layout, name, probe, kind) is never
    removed -- that would empty the entry; such an entry is kept verbatim instead."""
    if model is GlobalStyle:
        return len(loc) >= 1
    return "spec" in loc and loc.index("spec") == len(loc) - 2


def _salvage(model, raw, where, warns):
    """Validate `raw` as `model` (a dict, already alias-migrated). On a ValidationError, reset
    each invalid field to its default (removing its key) and retry -- the entry is KEPT, with a
    warning naming the fields. Returns the model, or None when nothing salvageable remains."""
    import copy
    data = copy.deepcopy(raw)
    dropped = []
    for _ in range(50):
        try:
            obj = model.model_validate(data)
        except ValidationError as e:
            errs = e.errors()
            locs = [tuple(er["loc"]) for er in errs]
            # a Literal / union error is reported once per branch: strip to the field key
            done = False
            for loc in locs:
                key = tuple(k for k in loc if not (isinstance(k, str) and (
                    k.startswith(("literal[", "function-", "list[", "tuple[")) or k in ("none",))))
                for cand in (key, loc):
                    if _resettable(model, cand) and _del_path(data, cand):
                        dropped.append(".".join(str(k) for k in cand))
                        done = True
                        break
                if done:
                    break
            if not done:
                return None
            continue
        if dropped:
            warns.append(f"{where}: kept, with unreadable value(s) reset to the default: "
                         + ", ".join(dict.fromkeys(dropped)))
        return obj
    return None


def load_store(path, warnings: list | None = None) -> PresetStore:
    """Best-effort, element-wise tolerant load. Never raises.

    S1 (consolidation): nothing is dropped silently. Every layout goes through the value-based
    alias hook first (spec.migrate_layout_dict: old MR spellings -> the new knobs, on EVERY
    load, never gated on the store's version). An entry that still does not validate is kept
    with its invalid fields reset to the default, or -- when nothing is salvageable -- kept
    verbatim in PresetStore.unreadable; each case appends one line to `warnings` (if given)."""
    warns = warnings if warnings is not None else []
    p = pathlib.Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return PresetStore()                           # first run: nothing to keep
    except (OSError, ValueError) as e:
        _NO_OVERWRITE.add(str(p.resolve()))
        warns.append(f"preset store {p.name} could not be read ({e}); starting empty, and the "
                     f"file will not be overwritten")
        return PresetStore()
    try:
        raw = json.loads(text)
    except ValueError as e:
        _backup_unreadable(p, f"not JSON: {e}", warns)    # S3: never lost to an autosave
        return PresetStore()
    if not isinstance(raw, dict):
        _backup_unreadable(p, f"a JSON {type(raw).__name__}, not an object", warns)
        return PresetStore()
    store = PresetStore()
    v = raw.get("version") if isinstance(raw.get("version"), int) else 1
    store.version = STYLE_SCHEMA
    gs = raw.get("global_style") or {}
    gs = migrate_style_dict(gs, schema=v) if isinstance(gs, dict) else {}
    gs, node = _split_unknown(GlobalStyle, gs)        # S3: kept, written back by save_store
    _note_extras("global style", node, warns)
    if node:
        store.extras["global_style"] = node
    store.global_style = _salvage(GlobalStyle, gs, "global style", warns) or GlobalStyle()
    for probe, lay in (raw.get("last_used") or {}).items():
        where = f"last-used layout '{probe}'"
        obj = None
        if isinstance(lay, dict):
            lay2, node = _split_unknown(PlotLayout, migrate_layout_dict(lay))
            obj = _salvage(PlotLayout, lay2, where, warns)
            if obj is not None and node:
                _note_extras(where, node, warns)
                store.extras.setdefault("last_used", {})[str(probe)] = node
        if obj is None:
            warns.append(f"{where}: unreadable, kept as is (not drawn)")
            store.unreadable.append({"where": f"last_used.{probe}", "raw": lay})
        else:
            store.last_used[str(probe)] = obj
    for i, item in enumerate(raw.get("presets") or []):
        name = item.get("name") if isinstance(item, dict) else None
        where = f"preset '{name}'" if name else f"preset #{i + 1}"
        obj = None
        if isinstance(item, dict):
            mig = dict(item)
            if isinstance(mig.get("layout"), dict):
                mig["layout"] = migrate_layout_dict(mig["layout"])
            mig, node = _split_unknown(NamedPreset, mig)
            obj = _salvage(NamedPreset, mig, where, warns)
            if obj is not None and node:
                _note_extras(where, node, warns)
                store.extras.setdefault("presets", {})[f"{obj.probe}/{obj.name}"] = node
        if obj is None:
            warns.append(f"{where}: unreadable, kept as is (not offered)")
            store.unreadable.append({"where": f"presets[{i}]", "raw": item})
        else:
            store.presets.append(obj)
    for u in raw.get("unreadable") or []:              # carried forward, never dropped
        if isinstance(u, dict):
            store.unreadable.append(u)
    return store


def _dump_with_extras(store: PresetStore) -> dict:
    """The store as JSON data, with the unknown keys load_store kept put back in place."""
    out = store.model_dump(mode="json", exclude={"extras"})
    ex = store.extras or {}
    _inject(out.get("global_style"), ex.get("global_style"))
    for probe, node in (ex.get("last_used") or {}).items():
        _inject((out.get("last_used") or {}).get(probe), node)
    by_key = {f"{p.get('probe')}/{p.get('name')}": p for p in out.get("presets") or []}
    for key, node in (ex.get("presets") or {}).items():
        _inject(by_key.get(key), node)          # a deleted preset takes its extras with it
    return out


def save_store(store: PresetStore, path) -> bool:
    """Atomic best-effort write (temp + os.replace). OSError -> False, never raises;
    cleans up the temp file if the write/replace fails partway. Refuses (False) a path whose
    unreadable content load_store could not back up (S3)."""
    p = pathlib.Path(path)
    if str(p.resolve()) in _NO_OVERWRITE:
        return False
    tmp = p.with_suffix(p.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(_dump_with_extras(store), indent=2, ensure_ascii=False),
                       encoding="utf-8")
        os.replace(tmp, p)
        return True
    except OSError:
        try:
            tmp.unlink(missing_ok=True)          # no stray .tmp left behind
        except OSError:
            pass
        return False

def reconcile_overlay_layout(layout: PlotLayout, results, registry, overlay,
                             add_newly_backed: bool = True) -> PlotLayout:
    """Overlay-aware reconcile: validate each entry's spec.curves (file-qualified keys) against the
    UNION of f'{file_id}::{s.key}' over all results; reset to None when stale; drop unknown kinds.
    add_newly_backed as in reconcile_layout (False for deliberate named-preset subsets)."""
    probe = (results[0].data or {}).get("probe") if results else None
    kinds = registry.plot_kinds_for(probe)
    by_key = {k.key: k for k in kinds}
    out = []
    for e in layout.plots:
        kind = by_key.get(e.kind)
        if kind is None:
            continue
        valid = set()
        for r, of in zip(results, overlay):
            valid |= {f"{of.file_id}::{s.key}" for s in kind.series(r)}
        spec = e.spec
        if spec.curves is not None and not set(spec.curves) <= valid:
            spec = spec.model_copy(update={"curves": None})
        out.append(PlotEntry(kind=e.kind, spec=spec))
    backed = [k.key for k in kinds if any(k.series(r) for r in results)]
    if add_newly_backed:
        _append_newly_backed(out, layout, backed)
    return PlotLayout(plots=out, known=backed)

def _append_newly_backed(out: list, layout: PlotLayout, backed: list[str]) -> None:
    """Append a default entry for every kind backed NOW but not known at save time (e.g. the
    R_H(T)/mobility kinds once a thickness is supplied). known=None (stores predating the field)
    can't distinguish 'unbacked then' from 'user unchecked', so recover by treating the saved
    plots as the known set — missing backed kinds reappear once, then the refreshed known
    records any deliberate uncheck."""
    known = layout.known if layout.known is not None else [e.kind for e in layout.plots]
    have = {e.kind for e in out}
    out.extend(PlotEntry(kind=k) for k in backed if k not in known and k not in have)

def reconcile_layout(layout: PlotLayout, result, registry, add_newly_backed: bool = True,
                     warnings: list | None = None) -> PlotLayout:
    """Drop each entry's curve keys this result does not have (curve keys are file-specific)
    and name them in `warnings` (R9 round 7: one unknown key used to reset the WHOLE list to
    None, i.e. draw everything); with no listed key left the entry draws nothing
    (curves = []) and says so -- never "all". Drop entries
    whose kind isn't known for this result's probe. Keeps unbacked-but-known kinds (placeholder);
    appends kinds that became backed since the layout was saved (see _append_newly_backed) —
    pass add_newly_backed=False for curated named presets, whose subset is deliberate."""
    probe = (result.data or {}).get("probe")
    kinds = registry.plot_kinds_for(probe)
    by_key = {k.key: k for k in kinds}                            # registry has no get_plotkind()
    out = []
    for e in layout.plots:
        kind = by_key.get(e.kind)
        if kind is None:
            continue
        valid = {s.key for s in kind.series(result)}
        spec = e.spec
        if spec.curves is not None and not set(spec.curves) <= valid:
            keep = [k for k in spec.curves if k in valid]
            gone = [k for k in spec.curves if k not in valid]
            if warnings is not None:
                warnings.append(
                    f"layout: plot '{e.kind}' lists curve key(s) this file does not have: "
                    + ", ".join(gone) + ("; dropped" if keep else
                                         "; no listed curve is left, so nothing is drawn"))
            spec = spec.model_copy(update={"curves": keep})
        out.append(PlotEntry(kind=e.kind, spec=spec))
    backed = [k.key for k in kinds if k.series(result)]
    if add_newly_backed:
        _append_newly_backed(out, layout, backed)
    return PlotLayout(plots=out, known=backed)
