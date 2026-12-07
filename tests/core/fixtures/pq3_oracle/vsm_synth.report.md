# CryoSweep Analysis Report

- **Probe:** vsm
- **Status:** ok
- **Confidence:** 1.000

## Fit — Curie Weiss (`curie_weiss`)

| param | value | ± σ_stat | unit |
|---|---|---|---|
| C | 0.5 | 6.5e-06 | emu*K/(mol*Oe) |
| theta | -9.997 | 0.0024 | K |
| mu_eff | 2 | 1.3e-05 | mu_B |

R² = 1.00000, n = 300, fit window 2–300
- theta: window spread 0.0202 (max−min across the fit-window ladder; not an error bar, quoted next to σ_stat)
- mu_eff: window spread 7.71e-05 (max−min across the fit-window ladder; not an error bar, quoted next to σ_stat)

| T_min (K) | θ (K) | ± σ_stat | μ_eff | n |
|---|---|---|---|---|
| 25 | -9.996 | 0.0029 | 2 | 276 |
| 50 | -9.996 | 0.0037 | 2 | 251 |
| 100 | -9.995 | 0.0062 | 2 | 201 |
| 150 | -9.993 | 0.012 | 2 | 151 |
| 200 | -9.977 | 0.026 | 2 | 101 |

## Modified Curie-Weiss fit (`curie_weiss_modified`)

| param | value | ± σ_stat | unit |
|---|---|---|---|
| C | 0.5 | 9e-06 | emu*K/(mol*Oe) |
| theta | -10 | 0.00028 | K |
| chi0 | declined |  | emu/(mol*Oe) |
| mu_eff | 2 | 1.8e-05 | mu_B |

R² = 1.00000, n = 300, fit window 2–300
Flags: chi0_unresolved

## Capabilities

| analysis | applicable | reason |
|---|---|---|
| molar_normalization | True | molar mass and sample mass supplied |
| curie_weiss_fit | True | Curie-Weiss fit of 1/chi(T) |
| modified_curie_weiss_fit | True | chi = chi0 + C/(T - theta) on the same rows |
| mh_loops | False | no field-sweep block in this file |
| mt_blocks | True | 1 temperature-ramp block(s) |

## Warnings

- CW fit window extends below |theta| (T_min = 2.0 K < 10.0 K) — low-T rows likely outside the paramagnetic regime; see cw_ladder