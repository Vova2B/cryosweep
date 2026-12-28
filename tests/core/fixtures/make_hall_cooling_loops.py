"""Synthetic Hall field loops measured on COOLING, one loop per held temperature.

Synthetic loop sequence for segmentation:

* each loop is virgin 0 -> +5 T, down +5 -> -5 T, return -5 -> 0 T;
* the next loop starts straight away at the next (lower) temperature -- there are NO
  temperature-ramp rows between loops, so the return of one loop (up, ending at 0 T) and the
  virgin of the next (up, starting at 0 T) are row-adjacent, same direction, and only 4 K apart
  (2.6 % at 155 K);
* at the high temperatures the virgin/return sweeps are coarse (5 readings each) while
  the down sweep is fine; below 159 K virgin/return use 0.625 T steps (9 readings).

Bridge 1 = R_xy: ordinary Hall (R0 * B) plus, below T_C, an anomalous step that follows a square
hysteresis loop (coercive field 0.2 T); Bridge 2 = constant longitudinal R_xx.
"""
import numpy as np

T_C = 157.0
TEMPS = (277.0, 233.0, 163.0, 159.0, 155.0, 151.0, 147.0, 139.0)
SLOPE_OHM_PER_T = -5.0e-4      # ordinary Hall slope (R_H / d)
R_AHE = 2.0e-3                  # Ohm, below T_C
H_C_T = 0.2
R_XX = 1.0e-3

_HEADER = """[Header]
TITLE,hall_cooling_loops_synth
BYAPP, Resistivity, 2.0, 1.0
INFO, , Sample1 Name
INFO, 1, Sample1 Cross Section
INFO, 1, Sample1 Length
[Data]
"""

_COLS = ("Comment,Time Stamp (sec),Status (code),Temperature (K),Magnetic Field (Oe),"
         "Sample Position (degrees),Bridge 1 Resistivity (Ohm-m),Bridge 2 Resistivity (Ohm-m),"
         "Number of Readings,Bridge 1 Resistance (Ohms),Bridge 2 Resistance (Ohms)\n")


def coarse(T):
    """True where the virgin/return sweeps are coarse (5 readings)."""
    return T >= 159.0


def loop_fields(T):
    """(virgin, down, return) field arrays in tesla for the loop at held T."""
    vr_step = 1.25 if coarse(T) else 0.625
    n_vr = int(round(5.0 / vr_step)) + 1
    virgin = np.linspace(0.0, 5.0, n_vr)
    down = np.linspace(5.0, -5.0, 41)            # 0.25 T steps
    ret = np.linspace(-5.0, 0.0, n_vr)
    return virgin, down, ret


def write_hall_cooling_loops(path, temps=TEMPS, seed=0, t_sweep=None):
    """`t_sweep=(T_start, T_end, n_readings, B_tesla)` prepends a temperature sweep at a held
    field; the first loop then follows with no settle rows, after an abrupt temperature jump."""
    rng = np.random.default_rng(seed)
    lines = [_HEADER, _COLS]
    t_sec = 0.0
    if t_sweep is not None:
        t0, t1, n, B = t_sweep
        m = 1.0 if B >= H_C_T else 0.0
        for T in np.linspace(t0, t1, n):
            r_xy = SLOPE_OHM_PER_T * B + (R_AHE * m if T < T_C else 0.0)
            r_xy += 1.0e-6 * rng.standard_normal()
            t_sec += 10.0
            lines.append(f",{t_sec:.1f},,{T:.4f},{B * 1e4:.4f},90.0,"
                         f"{r_xy:.8e},{R_XX:.8e},25,{r_xy:.8e},{R_XX:.8e}\n")
    for T in temps:
        virgin, down, ret = loop_fields(T)
        m = 0.0                                   # demagnetized before the virgin sweep
        for B in np.concatenate([virgin, down, ret]):
            if T < T_C:
                if B >= H_C_T:
                    m = 1.0
                elif B <= -H_C_T:
                    m = -1.0
            r_xy = SLOPE_OHM_PER_T * B + (R_AHE * m if T < T_C else 0.0)
            r_xy += 1.0e-6 * rng.standard_normal()
            t_hold = T + 0.01 * rng.standard_normal()
            t_sec += 10.0
            lines.append(f",{t_sec:.1f},,{t_hold:.4f},{B * 1e4:.4f},90.0,"
                         f"{r_xy:.8e},{R_XX:.8e},25,{r_xy:.8e},{R_XX:.8e}\n")
    with open(path, "w") as f:
        f.writelines(lines)
    return {"temps": tuple(temps), "slope_ohm_per_T": SLOPE_OHM_PER_T}


if __name__ == "__main__":
    import pathlib
    here = pathlib.Path(__file__).parent
    print(write_hall_cooling_loops(here / "hall_cooling_loops_synth.dat"))
