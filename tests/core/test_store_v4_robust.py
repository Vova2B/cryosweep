"""Verify round 1 (S3): the v4 preset store keeps what this build does not understand.
Unknown keys (a newer build's options) are carried through a save with a warning; a corrupt or
non-dict store file is backed up before anything can overwrite it. tmp_path only: nothing here
touches the user's home directory."""
import json

import pytest

from cryosweep_core.plotting.presets import load_store, save_store


def _write(tmp_path, obj, name="store.json"):
    p = tmp_path / name
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj), encoding="utf-8")
    return p


def test_unknown_keys_are_kept_through_a_save_with_a_warning(tmp_path):
    p = _write(tmp_path, {"version": 4,
                          "global_style": {"font_pt": 12, "future_knob": "x",
                                           "tdep": {"bin_k": 3, "future_role": 1}},
                          "last_used": {"vsm": {"plots": [
                              {"kind": "vsm_moment_t", "spec": {"title": "t", "new_opt": [1, 2]}}]}},
                          "presets": [{"name": "mine", "probe": "vsm", "layout": {"plots": [
                              {"kind": "vsm_mh", "spec": {"later": True}}]}}]})
    warns = []
    st = load_store(p, warnings=warns)
    assert st.global_style.font_pt == 12 and st.global_style.tdep.bin_k == 3
    assert any("global style" in w and "future_knob" in w and "tdep.future_role" in w
               for w in warns), warns
    assert any("last-used layout 'vsm'" in w and "new_opt" in w for w in warns), warns
    assert any("preset 'mine'" in w and "later" in w for w in warns), warns
    out = tmp_path / "out.json"
    assert save_store(st, out)
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["global_style"]["future_knob"] == "x"
    assert raw["global_style"]["tdep"]["future_role"] == 1
    assert raw["global_style"]["font_pt"] == 12
    assert raw["last_used"]["vsm"]["plots"][0]["spec"]["new_opt"] == [1, 2]
    assert raw["last_used"]["vsm"]["plots"][0]["spec"]["title"] == "t"
    assert raw["presets"][0]["layout"]["plots"][0]["spec"]["later"] is True
    again = load_store(out)                       # and they survive a second round trip
    assert save_store(again, tmp_path / "out2.json")
    raw2 = json.loads((tmp_path / "out2.json").read_text(encoding="utf-8"))
    assert raw2["global_style"]["future_knob"] == "x"
    assert raw2["presets"][0]["layout"]["plots"][0]["spec"]["later"] is True


@pytest.mark.parametrize("content", ["{not json", "[1, 2, 3]", '"a string"'])
def test_corrupt_store_is_backed_up_and_reported(tmp_path, content):
    p = _write(tmp_path, content)
    warns = []
    st = load_store(p, warnings=warns)
    assert st.presets == []
    backups = list(tmp_path.glob("store.corrupt-*.json"))
    assert len(backups) == 1 and backups[0].read_text(encoding="utf-8") == content
    assert any("unreadable" in w and backups[0].name in w for w in warns), warns
    assert p.read_text(encoding="utf-8") == content       # the original is untouched by load
    assert save_store(st, p)                              # autosave may now replace it ...
    assert backups[0].read_text(encoding="utf-8") == content   # ... the backup stays


def test_store_that_cannot_be_backed_up_is_never_overwritten(tmp_path, monkeypatch):
    p = _write(tmp_path, "{not json")
    import shutil
    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(shutil, "copy2", boom)
    warns = []
    st = load_store(p, warnings=warns)
    assert any("not be backed up" in w for w in warns), warns
    assert save_store(st, p) is False
    assert p.read_text(encoding="utf-8") == "{not json"


def test_missing_store_is_silently_empty(tmp_path):
    warns = []
    st = load_store(tmp_path / "absent.json", warnings=warns)
    assert st.presets == [] and warns == []
    assert not list(tmp_path.iterdir())
