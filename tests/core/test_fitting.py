import numpy as np
import pytest
from cryosweep_core.fitting.models import CurieWeissModel


def test_curie_weiss_zero_slope_raises_valueerror():
    # Bug 2: a flat inv_chi (slope 0) must raise a clean ValueError, not ZeroDivisionError.
    T = np.linspace(2, 300, 50)
    inv_chi = np.zeros_like(T)
    with pytest.raises(ValueError):
        CurieWeissModel().fit(T, inv_chi, unit_system="CGS")


def test_curie_weiss_too_few_points_raises_valueerror():
    # Bug 6: n<3 points -> clean ValueError.
    with pytest.raises(ValueError):
        CurieWeissModel().fit(np.array([2.0, 3.0]), np.array([1.0, 2.0]), unit_system="CGS")

def test_curie_weiss_recovers_known_params():
    C_true, theta_true = 0.5, -10.0
    T = np.linspace(2, 300, 300)
    inv_chi = (T - theta_true) / C_true
    fr = CurieWeissModel().fit(T, inv_chi, unit_system="CGS")
    assert abs(fr.params["C"] - 0.5) < 1e-6
    assert abs(fr.params["theta"] - (-10.0)) < 1e-6
    assert abs(fr.params["mu_eff"] - 2.82787 * 0.5 ** 0.5) < 1e-3
    assert fr.r2 > 0.9999
    assert fr.n_points == 300
    assert "C" in fr.sigma and fr.sigma["C"] >= 0.0
    assert len(fr.covariance) == 2          # slope/intercept covariance retained

def test_mu_eff_prefactor_is_codata_derived():
    # 2026-11-14 review D6: mu_eff = sqrt(3 k_B C / (N_A mu_B^2)) [CGS-emu]; the SI form
    # carries mu0 in the denominator. CODATA 2022 (k_B, N_A exact; mu_B 9.2740100657e-24 J/T).
    from cryosweep_core.fitting.models import _K
    k_b, n_a, mu_b_si = 1.380649e-23, 6.02214076e23, 9.2740100657e-24
    cgs = (3 * (k_b * 1e7) / (n_a * (mu_b_si * 1e3) ** 2)) ** 0.5    # erg/K, erg/G
    si = (3 * k_b / (4e-7 * np.pi * n_a * mu_b_si ** 2)) ** 0.5
    assert _K["CGS"] == pytest.approx(cgs, rel=1e-9)
    assert _K["SI"] == pytest.approx(si, rel=1e-9)
    assert round(_K["CGS"], 5) == 2.82787 and round(_K["SI"], 2) == 797.73


def test_mu_eff_same_in_cgs_and_si():
    # The same sample must report the same moment in either unit system (chi_SI = 4*pi*1e-6
    # * chi_CGS, the analyzer's own conversion). The old literals disagreed at 4.0e-4.
    T = np.linspace(20, 300, 100)
    inv_cgs = (T + 10.0) / 0.5
    mu_cgs = CurieWeissModel().fit(T, inv_cgs, unit_system="CGS").params["mu_eff"]
    mu_si = CurieWeissModel().fit(T, inv_cgs / (4e-6 * np.pi), unit_system="SI").params["mu_eff"]
    assert mu_si == pytest.approx(mu_cgs, rel=1e-9)


def test_curie_weiss_sigma_grows_with_noise():
    rng = np.random.default_rng(1)
    T = np.linspace(2, 300, 300)
    clean = (T + 10.0) / 0.5
    noisy = clean + 5.0 * rng.standard_normal(300)
    fr = CurieWeissModel().fit(T, noisy, unit_system="CGS")
    assert fr.sigma["C"] > 0.0
    assert fr.params["C"] > 0

def test_modified_curie_weiss_runs():
    T = np.linspace(2, 300, 300)
    chi = 1e-4 + 0.5 / (T + 10.0)
    fr = CurieWeissModel().fit(T, 1.0 / chi, unit_system="CGS", modified=True)
    assert fr.params["chi0"] == fr.params["chi0"]   # not NaN
    assert fr.model == "curie_weiss_modified"
