from __future__ import annotations
import re
import unicodedata
from cryosweep_core.model import ColumnMap

UNIT_OHM_M = "Ohm-m"
UNIT_OHM_CM = "Ohm-cm"
UNIT_MILLIOHM_CM = "mOhm-cm"
UNIT_MICROOHM_CM = "uOhm-cm"        # micro-ohm-cm (Origin "dc rho" exports); ->Ohm-cm is x1e-6

# Resistivity unit -> multiply by this to get Ohm*cm. Anything not in this table has NO
# factor: a consumer declines rather than assuming Ohm-m (KNOWN-ISSUES 52).
_TO_OHM_CM = {UNIT_OHM_M: 100.0, UNIT_OHM_CM: 1.0,
              UNIT_MILLIOHM_CM: 1e-3, UNIT_MICROOHM_CM: 1e-6,
              "mOhm-m": 1e-1, "uOhm-m": 1e-4}


def rho_factor(unit, to: str = UNIT_OHM_CM):
    """Factor converting a resistivity in `unit` to `to` (any unit of the table, usually
    UNIT_OHM_CM or UNIT_OHM_M), or None when either is not a recognised resistivity unit."""
    f = _TO_OHM_CM.get(unit)
    if f is None or to not in _TO_OHM_CM:
        return None
    return f / _TO_OHM_CM[to]


def resistivity_unit(name) -> str:
    """The resistivity unit a column NAME declares in its last parenthesised group.

    Read from the RAW name, never from `_norm`'s key: `_norm` drops non-ASCII, so 'µOhm-cm'
    would become 'ohm-cm' (a silent 1e6 error) and 'Ohm·cm' 'ohmcm'. MultiVu writes the
    sample's configured unit (`INFO, Ohm-cm, SampleN Units`), so Ohm-cm is as legitimate
    as Ohm-m. Returns a key of the factor table, or the label as written when it is not a
    recognised resistivity unit ('' when the name carries no unit) -- rho_factor() of
    either is None, so the consumer declines instead of guessing.
    """
    groups = re.findall(r"\(([^()]*)\)", str(name))
    if not groups:
        return ""
    label = groups[-1].strip()
    s = label.replace("Ω", "Ohm").replace("Ω", "Ohm")     # Ohm sign, capital omega
    s = re.sub(r"(?i)ohms?", "Ohm", s)
    s = re.sub(r"[\s\-·⋅∙*.]", "", s)                 # - · ⋅ ∙ * . and spaces
    m = re.fullmatch(r"(mikro|micro|u|µ|μ|m)?Ohm(cm|m)", s, re.I)
    if not m or m.group(1) == "M":                               # 'M' would be mega, not milli
        return label
    pre = (m.group(1) or "").lower()
    pre = "m" if pre == "m" else ("u" if pre else "")
    return f"{pre}Ohm-{m.group(2).lower()}"

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s).strip().lower()

# (normalized real-name fragment) -> (logical, unit)
_TEMP = {"sample temp (kelvin)": "K", "temperature (k)": "K", "t (k)": "K",
         "sample temp. (k)": "K"}
_FIELD = {"field (oersted)": "Oe", "magnetic field (oe)": "Oe", "field (oe)": "Oe"}
_ANGLE = {"sample position (degrees)": "deg"}
# Acquisition time in seconds: PPMS/MPMS3 "Time Stamp (sec)", MPMS classic "Time". Read only
# to find row-free pauses (detect/gaps.py) and to say WHEN a loop was measured; the value is
# never used as a physical axis. The first matching column wins.
_TIME = {"time stamp (sec)": "s", "time": "s"}

def canonicalize_columns(df, header):
    norm = {_norm(c): c for c in df.columns}
    logical: dict = {}
    unit: dict = {}
    for key, real in norm.items():
        if key in _TEMP and "temperature" not in logical:
            logical["temperature"], unit["temperature"] = real, _TEMP[key]
        elif key in _FIELD and "field" not in logical:
            logical["field"], unit["field"] = real, _FIELD[key]
        elif key in _ANGLE and "angle" not in logical:
            logical["angle"], unit["angle"] = real, _ANGLE[key]
        elif key in _TIME and "time" not in logical:
            logical["time"], unit["time"] = real, _TIME[key]
        m = re.match(r"bridge (\d+) resistivity", key)
        if m:
            # The unit is whatever the header says (Ohm-m OR Ohm-cm, KNOWN-ISSUES 52);
            # an unrecognised one is recorded as written and has no rho_factor().
            ch = m.group(1)
            logical[f"resistivity_ch{ch}"] = real
            unit[f"resistivity_ch{ch}"] = resistivity_unit(real)
        ma = re.match(r"res\. ch(\d+) \(ohm-cm\)", key)
        if ma:
            ch = ma.group(1)
            logical[f"resistivity_ch{ch}"] = real
            unit[f"resistivity_ch{ch}"] = UNIT_OHM_CM
        # Generic bare-file resistivity column, e.g. Origin "dc rho" exports:
        #   "Resistivity He4+He3 (mikroOhm-cm)_H=0T_COOL" -> resistivity_ch1 (uOhm-cm)
        # No channel number in the name -> assign the next free channel (handles 1-2 columns;
        # wide-format multi-field exports are deferred). 'bridge N'/'res. chN' start with other
        # words, so the ^resistivity anchor keeps this from clobbering the QD/ACT paths above.
        # The unit is parsed from the RAW name (resistivity_unit), so 'µOhm-cm' / 'Ω·cm'
        # spellings that _norm reduces to ASCII debris are still read correctly.
        mg = re.match(r"resistivity\b.*\(", key) and "std" not in key
        u = resistivity_unit(real) if mg else None
        if mg and rho_factor(u) is not None:
            ch = 1
            while f"resistivity_ch{ch}" in logical:
                ch += 1
            logical[f"resistivity_ch{ch}"] = real
            unit[f"resistivity_ch{ch}"] = u
        mr = re.match(r"bridge (\d+) resistance", key)
        if mr:
            ch = mr.group(1)
            logical[f"resistance_ch{ch}"] = real
            unit[f"resistance_ch{ch}"] = "Ohm"
        # Bridge excitation current (uA) — the instrument-REPORTED drive, which need not
        # equal the requested drive. Feeds the per-point excitation report and, with
        # sample width x thickness, the current-density capability (KNOWN-ISSUES 21).
        me = re.match(r"bridge (\d+) excitation", key)
        if me:
            ch = me.group(1)
            logical[f"excitation_ch{ch}"] = real
            unit[f"excitation_ch{ch}"] = "uA"
        # Instrument per-row std-dev columns (2026-08-10 spec §4): unit recorded so the
        # analyzer applies the SAME rho_factor() conversion as rho itself. MultiVu writes
        # them in the sample's unit, Ohm-cm as readily as Ohm-m (KNOWN-ISSUES 52).
        ms = re.match(r"bridge (\d+) std\.? ?dev\.?\s*\(", key)
        if ms:
            ch = ms.group(1)
            logical[f"rho_std_bridge{ch}"] = real
            unit[f"rho_std_bridge{ch}"] = resistivity_unit(real)
        msa = re.match(r"res\. std\.dev\. ch(\d+)", key)
        if msa:
            ch = msa.group(1)
            logical[f"rho_std_ch{ch}"] = real
            unit[f"rho_std_ch{ch}"] = UNIT_OHM_CM
        if key == "samp hc (mj/mole-k)":
            logical["hc_sample"], unit["hc_sample"] = real, "mJ/mol-K"
        if key == "moment (emu)" or key == "long moment (emu)":
            logical["moment"], unit["moment"] = real, "emu"
        if key.startswith("m. std. err"):
            logical["moment_err"], unit["moment_err"] = real, "emu"
        if key == "m' (emu)":
            logical["m_prime"], unit["m_prime"] = real, "emu"
        if key == "m'' (emu)":
            logical["m_dprime"], unit["m_dprime"] = real, "emu"
        if key == "m-dc (emu)":
            logical["m_dc"], unit["m_dc"] = real, "emu"
        if key == "m-std.dev. (emu)":
            logical["m_stddev"], unit["m_stddev"] = real, "emu"
        if key == "frequency (hz)":
            logical["frequency"], unit["frequency"] = real, "Hz"
        if key == "amplitude (oe)":
            logical["amplitude"], unit["amplitude"] = real, "Oe"
        # ---- Thermal Transport Option (TTO). `Resistivity (Ohm-m)` deliberately ALSO keeps
        # its existing resistivity_ch1 mapping above; rho_tto is a second, additive logical
        # name for the same real column.
        if key == "conductivity (w/k-m)":
            logical["kappa"], unit["kappa"] = real, "W/K-m"
        if key == "cond. std.dev.":
            logical["kappa_std"], unit["kappa_std"] = real, "W/K-m"
        if key == "seebeck coef. (v/k)":        # _norm strips the micro sign
            logical["seebeck"], unit["seebeck"] = real, "uV/K"
        if key == "seebeck std.dev.":
            logical["seebeck_std"], unit["seebeck_std"] = real, "uV/K"
        # TTO writes `Resistivity (<unit>)` in its configured unit too (KNOWN-ISSUES 52): the
        # unit is read from the raw label; an unrecognised one leaves rho_tto unmapped (the
        # analyzer then reports rho as absent rather than in an assumed unit).
        if re.fullmatch(r"resistivity \([^()]*\)", key):
            u_tto = resistivity_unit(real)
            if rho_factor(u_tto) is not None:
                logical["rho_tto"], unit["rho_tto"] = real, u_tto
        if key == "resist std.dev.":
            # unit-less label: it is the std of the column beside it (set after the loop)
            logical["rho_tto_std"] = real
        if key == "figure of merit zt":
            logical["zt"], unit["zt"] = real, "1"
        if key == "merit std.dev.":
            logical["zt_std"], unit["zt_std"] = real, "1"
    if "rho_tto_std" in logical:
        if "rho_tto" in logical:
            unit["rho_tto_std"] = unit["rho_tto"]
        else:
            del logical["rho_tto_std"]       # a std of a column whose unit is unknown
    return df, ColumnMap(logical=logical, unit=unit)
