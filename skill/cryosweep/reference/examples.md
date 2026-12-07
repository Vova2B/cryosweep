# The shipped examples

Linked from [SKILL.md](../SKILL.md).

`examples/` ships one runnable file per scenario (details in `examples/README.md`) — in
the REPOSITORY only, not in the wheel. After a plain `pip install`, fetch one first:
`curl -O https://raw.githubusercontent.com/Vova2B/cryosweep/main/examples/heat_capacity.dat`
(same form for every file named below).
`magnetization_vsm.dat` (CW θ = −10 K), `magnetization_mpms.dat` (bare-CSV MPMS — gated
until `--molar-mass 200 --mass-mg 10` — the values this synthetic file was built with,
NOT numbers to reuse on real data), `magnetization_vsm_multifield.dat` (real, exits 11
by design), `heat_capacity.dat` + `heat_capacity_multifield.dat`, `ac_susceptibility.dat`,
`resistivity_superconductor.dat` (Tc detector + decline demo), `resistivity_semiconductor.dat` (Arrhenius E_a = 60 meV; the gap column is named
`e_g_assuming_intrinsic_mev` because E_g = 2·E_a only if intrinsic), `thermal_transport.dat`,
and `hall_field_sweeps.dat` / `hall_temperature_dependence.dat` — run those two as
`cryosweep hall|hall-tdep <file> --hall-channel 1 --thickness 0.5 --long-channel 2` (`--thickness`
is in mm by default — `--thickness-unit` defaults to `mm` if omitted — and **0.5 is this
synthetic file's own thickness, NOT a number to reuse on real data**: a 0.07 mm real sample run
with 0.5 mm is a silent ×7.14 error in R_H and every quantity derived from it).
