"""tools/compare_tips.py HC2 (O8H): a file that gains an HC low-T ladder flag may differ from
the reference only by that flag, its warning, rewordings of the other ladder warnings and its
annotation line -- and every number the new text quotes must match the analyze envelope.
Synthetic envelopes and fingerprints; no rendering."""
import copy
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "tools"))
import compare_tips as ct  # noqa: E402

# Ladder: theta_D 50.0 / 50.6 / 51.0 K, sigma 0.1 / 0.15 / 0.2 K -> spread 1.0, sigma_max 0.2,
# multiple 5.0; gamma 1.0e-3 / 1.1e-3 / 1.2e-3, sigma 5e-5 each -> spread 2e-4 = 4.0 sigma_max
_LADDER = [{"theta_D_k": 50.0, "sigma_theta_D_k": 0.1, "gamma": 1.0e-3, "sigma_gamma": 5e-5},
           {"theta_D_k": 50.6, "sigma_theta_D_k": 0.15, "gamma": 1.1e-3, "sigma_gamma": 5e-5},
           {"theta_D_k": 51.0, "sigma_theta_D_k": 0.2, "gamma": 1.2e-3, "sigma_gamma": 5e-5}]


def _wt(spread="1", mult="5.0", sm="0.2"):
    return ("low-T θ_D is window-sensitive across the fit-window ladder (T_max 5–10 K): spread "
            f"{spread} K = {mult} σ_max (σ_max = {sm} K, largest resolved-rung σ; the flag needs "
            "> 3 σ_max) (flag theta_D_window_sensitive). The spread is not an error bar; "
            "see lowt_ladder")


def _wg(spread="0.0002", mult="4.0", sm="5e-05"):
    return ("low-T gamma is window-sensitive across the fit-window ladder (T_max 5–10 K): spread "
            f"{spread} J/mol·K² = {mult} σ_max (σ_max = {sm} J/mol·K², largest resolved-rung σ; "
            "the flag needs > 3 σ_max) (flag gamma_window_sensitive). The spread is not an error "
            "bar; see lowt_ladder")


_W = _wt()
_OLD_G = ("low-T gamma is window-sensitive: it moves 0.0002 J/mol·K² across the fit-window "
          "ladder, against σ_stat = 5e-05 J/mol·K² (flag gamma_window_sensitive). The spread is "
          "not an error bar; see lowt_ladder")


def _env(flags, warnings, theta=50.0):
    return {"status": "ok", "warnings": list(warnings),
            "data": {"fit": {"quality_flags": list(flags), "params": {"theta_D": theta,
                                                                      "gamma": 1.0e-3},
                             "sigma": {"theta_D": 0.1, "gamma": 5e-5}},
                     "lowt_ladder": copy.deepcopy(_LADDER),
                     "theta_D_spread_k": 1.0, "gamma_spread": 2e-4}}


def _fp(text):
    return {"body": [{"lim": [0, 1, 0, 1], "texts": [["annotation", text], ["xlabel", "T"]]}],
            "legend": ["Cp/T"], "cbar": 0, "suptitle": None, "declared": []}


_REF_TXT = "γ = 1.0e-03 J/mol·K² β = 1e-02 J/mol·K⁴ θ_D = 50 K"
_LINE = " θ_D = 50 ± 0.1 K (window spread 1 K)"
_G = {"theta_D_window_sensitive"}


def test_gained_flag_and_its_warning_are_hc2():
    r, t = _env(["gamma_negative"], ["w1"]), _env(["gamma_negative", "theta_D_window_sensitive"],
                                                    ["w1", _W])
    g = ct._hc2_gained(r, t)
    assert g == _G and ct._hc2_json(r, t, g) == []


def test_any_other_envelope_change_is_not_hc2():
    r = _env([], ["w1"])
    t = _env(["theta_D_window_sensitive"], ["w1", _W], theta=51.0)        # a value moved
    assert ct._hc2_json(r, t, ct._hc2_gained(r, t))
    t2 = _env(["theta_D_window_sensitive"], [_W])                        # a warning removed
    assert ct._hc2_json(r, t2, ct._hc2_gained(r, t2))
    t3 = _env(["theta_D_window_sensitive"], ["w1", _W, "something else"])
    assert ct._hc2_json(r, t3, ct._hc2_gained(r, t3))
    assert ct._hc2_gained(_env(["gamma_negative"], []), _env([], [])) is None   # flag removed
    assert ct._hc2_gained(_env([], []), _env(["other_flag"], [])) is None


def test_annotation_gaining_the_flagged_line_is_hc2():
    fr = _fp(_REF_TXT)
    ft = _fp(_REF_TXT.replace("K² β", "K², β") + _LINE)
    assert ct.judge_hc2(fr, ft, _G, _env(list(_G), [_W])) == []


def test_annotation_line_for_an_ungained_flag_or_other_change_is_not_hc2():
    fr, env = _fp(_REF_TXT), _env(list(_G), [_W])
    ft = _fp(_REF_TXT + " γ = 1.0e-03 ± 5.0e-05 J/mol·K² (window spread 2.0e-04 J/mol·K²)")
    assert ct.judge_hc2(fr, ft, _G, env)                                 # γ was not gained
    ft2 = _fp(_REF_TXT.replace("50 K", "51 K") + _LINE)
    assert ct.judge_hc2(fr, ft2, _G, env)                                # the value changed
    ft3 = copy.deepcopy(_fp(_REF_TXT + _LINE))
    ft3["body"][0]["texts"][1][1] = "T (K)"                                # another text moved
    assert ct.judge_hc2(fr, ft3, _G, env)
    ft4 = _fp(_REF_TXT + _LINE)
    ft4["legend"] = ["Cp/T", "fit"]
    assert ct.judge_hc2(fr, ft4, _G, env)


def test_reworded_ladder_warning_is_hc2_only_when_a_flag_was_gained():
    r = _env(["gamma_window_sensitive"], ["w1", _OLD_G])
    t = _env(["gamma_window_sensitive", "theta_D_window_sensitive"], ["w1", _wg(), _W])
    g = ct._hc2_gained(r, t)
    assert ct._hc2_json(r, t, g) == []
    probs, decl = ct._hc2_warnings(["w1", _OLD_G], ["w1", _wg(), _W], g, t)
    assert probs == [] and len(decl) == 2
    assert ct._hc2_warnings([_OLD_G], [_W], set(), t)[0]      # another flag's warning
    # verify C2: unchanged flags + changed text is a DIFF, not a declared change
    r2, t2 = _env(["gamma_window_sensitive"], [_OLD_G]), _env(["gamma_window_sensitive"], [_wg()])
    assert ct._hc2_gained(r2, t2) is None and ct._hc2_json(r2, t2, set())
    assert ct.judge_hc2(_fp(_REF_TXT), _fp(_REF_TXT + _LINE), set(), t2)


def test_numbers_in_the_new_text_must_match_the_envelope():
    r = _env(["gamma_window_sensitive"], [_OLD_G])
    for bad in (_wt(spread="1.3"), _wt(mult="6.0"), _wt(sm="0.15"), _wt(mult="3")):
        t = _env(["gamma_window_sensitive", "theta_D_window_sensitive"], [_wg(), bad])
        assert ct._hc2_json(r, t, ct._hc2_gained(r, t)), bad
    t = _env(["gamma_window_sensitive", "theta_D_window_sensitive"], [_wg(spread="0.0003"), _W])
    assert ct._hc2_json(r, t, ct._hc2_gained(r, t))                     # reworded, wrong number
    env = _env(list(_G), [_W])
    for line in (" θ_D = 50 ± 0.1 K (window spread 1.4 K)", " θ_D = 50 ± 0.3 K (window spread 1 K)"):
        assert ct.judge_hc2(_fp(_REF_TXT), _fp(_REF_TXT + line), _G, env), line


def test_degenerate_phrase_numbers_are_checked():
    lad = [dict(x, sigma_theta_D_k=0.0) for x in _LADDER]
    def env(w):
        e = _env(list(_G), [w]); e["data"]["lowt_ladder"] = lad; return e
    ok = ("low-T θ_D is window-sensitive across the fit-window ladder (T_max 5–10 K): spread 1 K "
          "= 2 % of the value (σ_max = 0 K is degenerate, so the 5 % floor applies) "
          "(flag theta_D_window_sensitive). The spread is not an error bar; see lowt_ladder")
    assert ct._hc2_warnings([], [ok], _G, env(ok)) == ([], [f"added (theta_D_window_sensitive): {ok}"])
    bad = ok.replace("= 2 %", "= 7 %")
    assert ct._hc2_warnings([], [bad], _G, env(bad))[0]
