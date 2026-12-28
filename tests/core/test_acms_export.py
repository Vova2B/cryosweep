import csv, pathlib
from cryosweep_core.io.loader import load_dat
from cryosweep_core.config import RunConfig
from cryosweep_core.analyzers.acms import ACMSAnalyzer
from cryosweep_core.io.export import export_result

import csv as _csvmod

# 0.8.0 export contract: value-bearing CSVs of a run with warnings open with a '#' block
# (python's csv module has no comment support), and that block is UTF-8.
def _nc(f):
    if hasattr(f, "name") and isinstance(getattr(f, "name"), str):
        f = open(f.name, newline="", encoding="utf-8")
    return (ln for ln in f if not ln.startswith("#"))


def _DR(f, *a, **k):
    return _csvmod.DictReader(_nc(f), *a, **k)


def _R(f, *a, **k):
    return _csvmod.reader(_nc(f), *a, **k)


# 0.8.0 export contract: units in the headers (pre-0.8 names via --legacy-names)
FEATURE_HEADER = ["feature_type", "frequency (Hz)", "amplitude (Oe)", "field (Oe)", "direction",
                  "tc_onset (K)", "tc_mid (K)", "drop (emu/Oe)", "chi_dprime_peak_T (K)",
                  "T_f (K)", "prominence (emu/Oe)", "low_confidence", "reasons"]


def test_chi_and_features_csv_written(tmp_path, acms_real_path):
    r = ACMSAnalyzer().analyze(load_dat(acms_real_path), RunConfig())
    out = export_result(r, tmp_path / "acms")
    chi = pathlib.Path(out["chi"]); feat = pathlib.Path(out["features"])
    assert chi.exists() and feat.exists()
    with chi.open() as f:
        head = next(_R(f))
        assert head[:7] == ["frequency (Hz)", "amplitude (Oe)", "field (Oe)", "direction",
                            "temperature (K)", "chi_prime (emu/Oe)", "chi_dprime (emu/Oe)"]
    with feat.open() as f:
        assert next(_R(f)) == FEATURE_HEADER      # empty-but-headered on the null file
