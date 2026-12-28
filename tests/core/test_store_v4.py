"""S1 (consolidation): the schema-4 preset store loads every entry -- migrated, salvaged with
a warning, or kept verbatim -- and never drops one silently. Every test writes into tmp_path:
nothing here touches the user's home directory."""
import json

from cryosweep_core.plotting.presets import PresetStore, load_store, save_store
from cryosweep_core.plotting.spec import STYLE_SCHEMA


def _write(tmp_path, obj, name="store.json"):
    p = tmp_path / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def test_schema_is_4():
    assert STYLE_SCHEMA == 4
    assert PresetStore().version == 4


def test_invalid_field_is_reset_and_entry_kept_with_warning(tmp_path):
    p = _write(tmp_path, {"version": 3, "presets": [
        {"name": "mine", "probe": "resistivity",
         "layout": {"plots": [{"kind": "resistivity_mr_pct",
                               "spec": {"mr_display": "spiral", "title": "keep me"}}]}}]})
    warns = []
    st = load_store(p, warnings=warns)
    assert [x.name for x in st.presets] == ["mine"]
    spec = st.presets[0].layout.plots[0].spec
    assert spec.title == "keep me" and spec.mr_display is None
    assert any("preset 'mine'" in w and "mr_display" in w for w in warns), warns


def test_unsalvageable_entry_kept_verbatim_and_saved_back(tmp_path):
    bad = {"name": "broken", "probe": 7, "layout": "not a layout"}
    p = _write(tmp_path, {"version": 3, "presets": [bad],
                          "last_used": {"vsm": ["nonsense"]}})
    warns = []
    st = load_store(p, warnings=warns)
    assert st.presets == []
    assert {u["where"] for u in st.unreadable} == {"presets[0]", "last_used.vsm"}
    assert len([w for w in warns if "unreadable, kept as is" in w]) == 2
    out = tmp_path / "out.json"
    assert save_store(st, out)
    again = load_store(out)
    assert any(u.get("raw") == bad for u in again.unreadable), "a save lost the unreadable entry"


def test_invalid_global_style_field_reset_not_whole_style(tmp_path):
    p = _write(tmp_path, {"version": 3, "global_style": {"font_pt": 13, "field_unit": "furlong"}})
    warns = []
    st = load_store(p, warnings=warns)
    assert st.global_style.font_pt == 13
    assert any("global style" in w and "field_unit" in w for w in warns), warns


def test_old_version_number_is_written_as_4(tmp_path):
    p = _write(tmp_path, {"version": 2})
    st = load_store(p)
    out = tmp_path / "o.json"
    save_store(st, out)
    assert json.loads(out.read_text(encoding="utf-8"))["version"] == 4
