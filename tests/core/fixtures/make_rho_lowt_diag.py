"""Synthetic bare tab-separated rho(T) (uOhm-cm, zero field, cooling) whose low-T part rises
along the inset's diagonal: a power-law rise from a residual resistivity up to a kink, then
a slowly falling plateau. Densely sampled below 30 K with a little noise, so the low-T inset
is filled from its lower-left to its upper-right corner -- the case where an inset tick label
can land on the data. Seeded; regenerate with `python make_rho_lowt_diag.py`."""
import numpy as np

RHO0, A, N_EXP, T_KINK = 46.0, 0.116, 1.41, 120.0
_HEADER = "T (K)\tResistivity He4+He3 (mikroOhm-cm)_H=0T_COOL\n"


def rho_of_t(T):
    T = np.asarray(T, float)
    top = RHO0 + A * T_KINK ** N_EXP
    return np.where(T <= T_KINK, RHO0 + A * T ** N_EXP, top - 0.02 * (T - T_KINK))


def write_rho_lowt_diag(path, seed=7):
    rng = np.random.default_rng(seed)
    T = np.concatenate([np.arange(2.0, 30.0, 0.5), np.arange(30.0, 380.0, 2.0)])[::-1]
    rho = rho_of_t(T) + 0.3 * rng.standard_normal(T.size)
    with open(path, "w", newline="\n") as f:
        f.write(_HEADER)
        for t, r in zip(T, rho):
            f.write(f"{t:.6f}\t{r:.6f}\n")
    return {"rho0": RHO0, "n": N_EXP, "points": int(T.size)}


if __name__ == "__main__":
    import pathlib
    print(write_rho_lowt_diag(pathlib.Path(__file__).parent / "rho_lowt_diag_synth.dat"))
