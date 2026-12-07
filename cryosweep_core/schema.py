from __future__ import annotations
from cryosweep_core.result import Result, FitResult
from cryosweep_core.config import RunConfig
from cryosweep_core.analyzers.mag import VSMData
from cryosweep_core.analyzers.hc import HCData
from cryosweep_core.analyzers.resistivity import ResistivityData
from cryosweep_core.analyzers.hall import HallData
from cryosweep_core.analyzers.hall_tempdep import HallTempDepData
from cryosweep_core.analyzers.acms import ACMSData
from cryosweep_core.analyzers.tto import TTOData

# 0.8.0 (D14): one `analyze:<probe>` name per probe key. `analyze:hc` predates the probe key
# `heatcapacity`; it still resolves (same schema) but the CLI warns -- removal after 0.8.x.
SCHEMA_NAMES = ("result", "fit", "config", "analyze:vsm", "analyze:hc", "analyze:resistivity",
                "analyze:hall", "analyze:hall_tdep", "analyze:acms", "analyze:tto",
                "analyze:heatcapacity")
DEPRECATED_SCHEMA_ALIASES = {"analyze:hc": "analyze:heatcapacity"}


def unknown_keys(model_cls, data, prefix: str = "", hint: bool = False) -> list[str]:
    """Dotted paths of keys in *data* that no field of *model_cls* accepts.

    Pydantic's default is to IGNORE extra keys, which turns a typo'd option file
    (``{"errorband": true}``) or a wrong shape (a spec boolean on the entry instead of
    under ``"spec"``) into a silent no-op. Callers use this to warn — never to reject:
    option files written against other versions must keep loading.

    Recurses into fields whose annotation is (or contains) a BaseModel, and into
    ``list[BaseModel]`` fields; plain dict-valued fields (e.g. RunConfig's
    ``heatcapacity.full_init``) are accepted as-is. Non-dict *data* yields [].
    hint=True appends " (did you mean <field>?)" to a key with a near miss among the fields of
    the model it sits in (difflib; "-" read as "_"), for the CLI's option-file warnings.
    """
    from typing import get_args, get_origin
    from pydantic import BaseModel

    def _model_of(ann):
        if isinstance(ann, type) and issubclass(ann, BaseModel):
            return ann
        for arg in get_args(ann):                      # Optional[Model] and unions
            if isinstance(arg, type) and issubclass(arg, BaseModel):
                return arg
        return None

    def _list_item_model_of(ann):
        anns = [ann, *get_args(ann)]                   # list[...] possibly inside Optional
        for cand in anns:
            if get_origin(cand) is list:
                args = get_args(cand)
                if args:
                    return _model_of(args[0])
        return None

    if not isinstance(data, dict):
        return []
    out: list[str] = []
    fields = model_cls.model_fields
    for key, value in data.items():
        if key not in fields:
            near = None
            if hint:
                import difflib
                k = str(key).replace("-", "_").lower()
                cand = difflib.get_close_matches(k, list(fields), n=5, cutoff=0.5)
                # a candidate sharing the first word wins (font_size -> font_pt, not tick_size)
                same = [c for c in cand if c.split("_")[0] == k.split("_")[0]]
                good = [c for c in cand
                        if difflib.SequenceMatcher(None, k, c).ratio() >= 0.6]
                near = (same or good or [None])[0]
            out.append(prefix + key + (f" (did you mean {near}?)" if near else ""))
            continue
        ann = fields[key].annotation
        sub = _model_of(ann)
        if sub is not None and isinstance(value, dict):
            out += unknown_keys(sub, value, f"{prefix}{key}.", hint)
            continue
        item = _list_item_model_of(ann)
        if item is not None and isinstance(value, list):
            for i, el in enumerate(value):
                out += unknown_keys(item, el, f"{prefix}{key}[{i}].", hint)
    return out


def get_schema(name: str) -> dict:
    table = {"result": Result, "fit": FitResult, "config": RunConfig,
             "analyze:vsm": VSMData, "analyze:hc": HCData,
             "analyze:resistivity": ResistivityData,
             "analyze:hall": HallData,
             "analyze:hall_tdep": HallTempDepData,
             "analyze:acms": ACMSData, "analyze:tto": TTOData,
             "analyze:heatcapacity": HCData}
    if name not in table:
        raise KeyError(f"unknown schema '{name}'; known: {sorted(table)}")
    return table[name].model_json_schema()
