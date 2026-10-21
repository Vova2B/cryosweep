# tests/core/fixtures/make_hall_tdep_magnetic.py
"""Synthetic fixed-field temperature sweeps for the hall-tdep odd-part integrity gates
(KNOWN-ISSUES 43). Nothing here is committed as a .dat: the tests call the writers below into
a tmp_path, so every scenario is regenerated from its formula on each run.

Every file carries the columns the production path reads:
  Time Stamp (sec)               -- 60 s per row, continuous across ramps
  Temperature (K), Magnetic Field (Oe)
  Bridge 1 Resistance (Ohms)     -- transverse (Hall) channel
  Bridge 1 Resistivity (Ohm-m)   -- = R / RATIO (constant firmware geometry factor)
  Bridge 1 Std. Dev. (Ohm-m)     -- constant, so sigma_R = STD_OHM_M * RATIO per row
  Bridge 1 Excitation (uA)       -- per ramp (lets a scenario change the drive)

Each ramp is one contiguous block at a held field, written ascending in T for "warm" and
descending for "cool", so the real `segment_sweeps` resolves one temperature-swept segment
per ramp with that direction (it erodes ~16 rows at each field transition; the ramps are
long enough for that).

Scenarios (all thickness THICKNESS_M = 5e-5 m, geometry sign +1):

* metal: R_xy = SLOPE_METAL*B + even(T, B). The odd part is exactly linear in B, so
  R_H = R_H_METAL at every temperature.
* ferromagnet: R_xy = SLOPE_R0*B + A_AHE*M(T, B) + even(T, B), with
  M = m(T)*tanh(B/B_SAT) + chi(T)*B, m(T) = sqrt(1 - T/TC) below TC and 0 above,
  chi(T) = CHI0/(|T - TC| + 5). Below TC the odd part saturates (non-linear in B); above TC
  it is linear in B, but its slope is SLOPE_R0 + A_AHE*chi(T), NOT the ordinary Hall slope.
"""
import math
import pathlib

THICKNESS_M = 5e-5
RATIO = 1000.0
STD_OHM_M = 1e-11            # sigma_R = 1e-8 Ohm per row: resolves every slope used here

R_H_METAL = -5.0e-10                         # m^3/C, electrons
SLOPE_METAL = R_H_METAL / THICKNESS_M        # -1e-5 Ohm/T

R0_FM = 2.0e-9                               # m^3/C, holes (the ordinary part)
SLOPE_R0 = R0_FM / THICKNESS_M               # 4e-5 Ohm/T
A_AHE = 0.02                                 # Ohm per unit M
B_SAT = 0.2                                  # T
TC = 80.0                                    # K
CHI0 = 0.3                                   # 1/T

HEADER = """[Header]
BYAPP, Resistivity
INFO, hall_tdep_magnetic_synth, SAMPLE
[Data]
"""
COLUMNS = ("Time Stamp (sec),Temperature (K),Magnetic Field (Oe),Bridge 1 Resistance (Ohms),"
           "Bridge 1 Resistivity (Ohm-m),Bridge 1 Std. Dev. (Ohm-m),Bridge 1 Excitation (uA)")


def even(T, B):
    return 1e-3 + 1e-5 * T + 5e-5 * B * B


def rxy_metal(T, B):
    return SLOPE_METAL * B + even(T, B)


def magnetization(T, B):
    m = math.sqrt(1.0 - T / TC) if T < TC else 0.0
    chi = CHI0 / (abs(T - TC) + 5.0)
    return m * math.tanh(B / B_SAT) + chi * B


def rxy_ferro(T, B):
    return SLOPE_R0 * B + A_AHE * magnetization(T, B) + even(T, B)


def ramp(field_oe, direction="warm", t_lo=2, t_hi=120, excitation_ua=1000.0):
    """One fixed-field temperature ramp: (field_oe, [T...], excitation)."""
    temps = list(range(t_lo, t_hi + 1))
    if direction == "cool":
        temps = temps[::-1]
    return (float(field_oe), temps, float(excitation_ua))


def write(path, ramps, rxy):
    rows = [COLUMNS]
    t = 0.0
    for field_oe, temps, exc in ramps:
        for T in temps:
            r = rxy(float(T), field_oe / 10000.0)
            rows.append(f"{t:.1f},{T:.4f},{field_oe:.1f},{r:.12e},{r / RATIO:.12e},"
                        f"{STD_OHM_M:.6e},{exc:.4f}")
            t += 60.0
    out = pathlib.Path(path)
    out.write_text(HEADER + "\n".join(rows) + "\n")
    return out


# ---- named scenarios -------------------------------------------------------------------

def metal_multi(path):
    """(a) Non-magnetic metal, +-1.5 T and +-5 T, all warming, one drive: n is published."""
    return write(path, [ramp(15000), ramp(-15000), ramp(50000), ramp(-50000)], rxy_metal)


def metal_single_pair(path):
    """(a') Non-magnetic metal, one +-1 T pair, both warming: n is published (linearity
    untested, and nothing in the file says the odd part is non-linear)."""
    return write(path, [ramp(10000), ramp(-10000)], rxy_metal)


def ferro_multi(path):
    """(b) Ferromagnet, +-0.2/+-1.5/+-5 T, all warming, one drive. The reconstructed grid
    spans both sides of TC: non-linear odd part below, linear-but-anomalous above."""
    return write(path, [ramp(2000), ramp(-2000), ramp(15000), ramp(-15000),
                        ramp(50000), ramp(-50000)], rxy_ferro)


def ferro_single_pair(path):
    """(b') Ferromagnet measured at +-1 T only: linearity cannot be tested anywhere."""
    return write(path, [ramp(10000), ramp(-10000)], rxy_ferro)


def metal_mixed_direction(path):
    """(c) Linear metal, but +1 T cooled and -1 T warmed: the pair mixes directions."""
    return write(path, [ramp(10000, "cool"), ramp(-10000, "warm")], rxy_metal)


def metal_mixed_excitation(path):
    """(c') Linear metal, both warming, but the drive changed 1000 -> 100 uA between them."""
    return write(path, [ramp(10000, excitation_ua=1000.0),
                        ramp(-10000, excitation_ua=100.0)], rxy_metal)


def metal_merged_runs(path):
    """(c'') Linear metal, +1 T measured in two warming runs (merged into one curve), -1 T
    once, all at one drive."""
    return write(path, [ramp(10000), ramp(-10000), ramp(10000)], rxy_metal)
