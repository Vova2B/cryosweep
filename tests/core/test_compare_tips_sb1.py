"""tools/compare_tips.py SB1 (P3): a figure tagged SB1 may differ from the reference only by the
'±1σ' legend entry's text (the hidden-bar wordings); any other legend, body or colour-bar change
stays a difference. Synthetic fingerprints; no rendering."""
import copy
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))
import compare_tips as ct  # noqa: E402

_REF = {"body": [{"scales": ["linear", "linear"], "lim": ["0", "300", "1", "2"],
                  "labels": ["Temperature (K)", "R_H (m³/C)", ""], "lines": [], "texts": [],
                  "collections": [["LineCollection", "sigma-bar", "abc", "def"]],
                  "insets": []}],
        "declared": [], "legend": [["R_H", "±1σ"]], "cbar": 0, "suptitle": ""}


def _tip(entry):
    t = copy.deepcopy(_REF)
    t["legend"] = [["R_H", entry]]
    return t


def test_the_hidden_bar_wordings_are_declared():
    for w in ("±1σ (smaller than markers)", "±1σ (< markers)"):
        assert ct.judge_declared(_REF, _tip(w), {"SB1"}) == []


def test_without_the_tag_the_wording_is_a_difference():
    assert ct.judge_declared(_REF, _tip("±1σ (smaller than markers)"), set())


def test_sb1_does_not_excuse_another_legend_change():
    t = _tip("±1σ (smaller than markers)")
    t["legend"] = [["R_H fit", "±1σ (smaller than markers)"]]
    assert ct.judge_declared(_REF, t, {"SB1"})
    t = _tip("±1σ (bars hidden)")                    # not a declared wording
    assert ct.judge_declared(_REF, t, {"SB1"})


def test_sb1_does_not_excuse_a_lost_colour_bar_or_a_data_change():
    t = _tip("±1σ (smaller than markers)")
    r = copy.deepcopy(_REF); r["cbar"] = 1
    assert ct.judge_declared(r, t, {"SB1"})
    t = _tip("±1σ (smaller than markers)")
    t["body"][0]["collections"][0][2] = "moved"
    assert ct.judge_declared(_REF, t, {"SB1"})
