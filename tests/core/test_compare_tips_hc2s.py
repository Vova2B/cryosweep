"""tools/compare_tips.py HC2S (O8P): below the axes on a small canvas the HC low-T fit block
takes a narrow form (each value once; a flagged value with its σ and window spread), or, where
that still squeezes the plot, a short form (values + verdict, σ / spread pointed to the JSON),
or the --no-annotation one-liner. A figure tagged HC2S is declared only when every value the
ref's block quotes is still quoted with the same digits (or pointed to), every σ / spread
the tip quotes matches the envelope, the verdicts stay, and nothing else changed.
Synthetic fingerprints and envelopes; no rendering."""
import copy
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))
import compare_tips as ct  # noqa: E402

_ENV = {"data": {"fit": {"params": {"gamma": -8.3e-3, "beta": 1.2e-2, "theta_D": 54.7},
                         "sigma": {"gamma": 4.8e-3, "theta_D": 0.15},
                         "quality_flags": ["gamma_negative", "gamma_window_sensitive",
                                           "theta_D_window_sensitive"]},
                 "gamma_spread": 1.9e-2, "theta_D_spread_k": 1.19}}
_REF = ("γ = -8.3e-03 J/mol·K² (unphysical)\nβ = 1.2e-02 J/mol·K⁴\nθ_D = 54.7 K\n"
        "WINDOW-SENSITIVE (± is σ, statistical;\nspread is across fit windows):\n"
        "  γ = -8.3e-03 ± 4.8e-03 J/mol·K²\n    (window spread 1.9e-02 J/mol·K²)")
NARROW = ("γ = -8.3e-03 ± 4.8e-03 J/mol·K²\n  (unphysical)\n  (window spread 1.9e-02 J/mol·K²)\n"
          "β = 1.2e-02 J/mol·K⁴\nθ_D = 54.7 ± 0.15 K\n  (window spread 1.19 K)\n"
          "WINDOW-SENSITIVE · ± is σ (statistical),\nspread is across fit windows")
SHORT = ("γ = -8.3e-03 J/mol·K² (unphysical)\nβ = 1.2e-02 J/mol·K⁴\nθ_D = 54.7 K\n"
         "WINDOW-SENSITIVE (σ and window spread: see JSON)")
ONE = "γ unphysical · window-sensitive (see JSON)"


def _fp(text, lim=("0", "100", "-0.1", "1.2")):
    return {"body": [{"scales": ["linear", "linear"], "lim": list(lim),
                      "labels": ["T² (K²)", "Cp/T (J/mol·K²)", ""], "lines": [],
                      "collections": [], "texts": [["annotation", " ".join(text.split())]],
                      "insets": []}],
            "declared": [], "legend": [["Cp/T"]], "cbar": 0, "suptitle": ""}


def test_the_three_forms_are_declared():
    for t in (NARROW, SHORT, ONE):
        assert ct.judge_hc2s(_fp(_REF), _fp(t), _ENV) == [], t


def test_a_wrong_sigma_or_spread_is_a_difference():
    assert ct.judge_hc2s(_fp(_REF), _fp(NARROW.replace("± 0.15", "± 0.25")), _ENV)
    assert ct.judge_hc2s(_fp(_REF), _fp(NARROW.replace("1.19 K", "1.29 K")), _ENV)


def test_a_moved_value_or_a_lost_verdict_is_a_difference():
    assert ct.judge_hc2s(_fp(_REF), _fp(SHORT.replace("54.7", "55.7")), _ENV)
    assert ct.judge_hc2s(_fp(_REF), _fp(SHORT.replace(" (unphysical)", "")), _ENV)
    assert ct.judge_hc2s(_fp(_REF), _fp(SHORT.replace("WINDOW-SENSITIVE ", "")), _ENV)
    assert ct.judge_hc2s(_fp(_REF), _fp(ONE.replace("γ unphysical · ", "")), _ENV)


def test_a_dangling_explanation_is_a_difference():
    dangling = NARROW.replace("WINDOW-SENSITIVE · ± is σ (statistical),\nspread is across fit windows",
                              "WINDOW-SENSITIVE (± is σ, statistical;\nspread is across fit windows):")
    assert dangling != NARROW
    assert ct.judge_hc2s(_fp(_REF), _fp(dangling), _ENV)


def test_sigma_without_its_spread_is_a_difference():
    half = NARROW.replace("\n  (window spread 1.19 K)", "")
    assert ct.judge_hc2s(_fp(_REF), _fp(half), _ENV)


def test_hc2s_does_not_excuse_anything_else():
    t = _fp(NARROW); t["legend"] = [["Cp/T", "fit"]]
    assert ct.judge_hc2s(_fp(_REF), t, _ENV)
    t = _fp(NARROW); t["cbar"] = 1
    assert ct.judge_hc2s(_fp(_REF), t, _ENV)
    t = _fp(NARROW); t["body"][0]["labels"][0] = "T (K)"
    assert ct.judge_hc2s(_fp(_REF), t, _ENV)
    t = _fp(NARROW, lim=("0", "150", "-0.1", "1.2"))           # x range moved
    assert ct.judge_hc2s(_fp(_REF), t, _ENV)


def test_a_flagged_value_without_sigma_spread_or_pointer_is_a_difference():
    # verify gap 1: γ is flagged window-sensitive but quoted bare, and no "see JSON"
    bare = NARROW.replace("γ = -8.3e-03 ± 4.8e-03 J/mol·K²\n  (unphysical)\n"
                          "  (window spread 1.9e-02 J/mol·K²)",
                          "γ = -8.3e-03 J/mol·K² (unphysical)")
    assert bare != NARROW
    assert ct.judge_hc2s(_fp(_REF), _fp(bare), _ENV)
    # the same with θ_D moved before γ
    swapped = ("θ_D = 54.7 ± 0.15 K\n  (window spread 1.19 K)\nγ = -8.3e-03 J/mol·K² (unphysical)\n"
               "β = 1.2e-02 J/mol·K⁴\nWINDOW-SENSITIVE · ± is σ (statistical),\n"
               "spread is across fit windows")
    assert ct.judge_hc2s(_fp(_REF), _fp(swapped), _ENV)


def test_a_window_claim_without_a_window_flag_is_a_difference():
    # verify gap 2: the ref has no window flag, the tip's one-liner claims one
    env = copy.deepcopy(_ENV)
    env["data"]["fit"]["quality_flags"] = ["gamma_negative"]
    ref = "γ = -8.3e-03 J/mol·K² (unphysical)\nβ = 1.2e-02 J/mol·K⁴\nθ_D = 54.7 K"
    assert ct.judge_hc2s(_fp(ref), _fp(ONE), env)
    assert ct.judge_hc2s(_fp(ref), _fp(SHORT), env)
