from cryosweep_core.detect.probe import (HeatCapacityDetector, ResistivityDetector, VSMDetector,
                                    ACMSDetector, TTODetector)
from cryosweep_core.analyzers.mag import VSMAnalyzer
from cryosweep_core.analyzers.hc import HCAnalyzer
from cryosweep_core.analyzers.resistivity import ResistivityAnalyzer
from cryosweep_core.analyzers.hall import HallAnalyzer
from cryosweep_core.analyzers.hall_tempdep import HallTempDepAnalyzer
from cryosweep_core.analyzers.acms import ACMSAnalyzer
from cryosweep_core.analyzers.tto import TTOAnalyzer
from cryosweep_core.fitting.models import CurieWeissModel
from cryosweep_core.fitting.heat_capacity import DebyeLowTModel
from cryosweep_core.fitting.transport import LinearFitModel, PowerLawRhoModel
from cryosweep_core.plotting.catalog import BUILTIN_PLOTKINDS
from cryosweep_core.registry import Observable

BUILTIN_DETECTORS = [HeatCapacityDetector, ResistivityDetector, VSMDetector, ACMSDetector,
                     TTODetector]
BUILTIN_ANALYZERS = [("vsm", VSMAnalyzer()), ("heatcapacity", HCAnalyzer()),
                     ("resistivity", ResistivityAnalyzer()), ("hall", HallAnalyzer()),
                     ("hall_tdep", HallTempDepAnalyzer()), ("acms", ACMSAnalyzer()),
                     ("tto", TTOAnalyzer())]
BUILTIN_FITMODELS = [CurieWeissModel(), DebyeLowTModel(), LinearFitModel(), PowerLawRhoModel()]

# 0.8.0 (D14): the measured columns each analyzer reads, with the unit io/columns.py assigns.
# `_N` = the channel number (resistivity_ch1, ...). units None = read from the column name.
_ALL = ("vsm", "heatcapacity", "resistivity", "hall", "hall_tdep", "acms", "tto")
BUILTIN_OBSERVABLES = [
    Observable("temperature", "K", _ALL, "sample temperature"),
    Observable("field", "Oe", _ALL, "magnetic field"),
    Observable("moment", "emu", ("vsm",), "DC magnetic moment"),
    Observable("m_dc", "emu", ("vsm", "acms"), "M-DC moment (VSM fallback when moment is empty)"),
    Observable("hc_sample", "mJ/mol-K", ("heatcapacity",), "sample heat capacity"),
    Observable("resistivity_ch_N", None, ("resistivity", "hall"),
               "resistivity per channel; unit from the column name (Ohm-m, Ohm-cm or uOhm-cm)"),
    Observable("resistance_ch_N", "Ohm", ("resistivity", "hall", "hall_tdep"),
               "bridge resistance per channel"),
    Observable("m_prime", "emu", ("acms",), "AC moment, in-phase (m')"),
    Observable("m_dprime", "emu", ("acms",), "AC moment, out-of-phase (m'')"),
    Observable("frequency", "Hz", ("acms",), "AC drive frequency"),
    Observable("amplitude", "Oe", ("acms",), "AC drive amplitude"),
    Observable("kappa", "W/K-m", ("tto",), "thermal conductivity"),
    Observable("kappa_std", "W/K-m", ("tto",), "thermal conductivity std. dev."),
    Observable("seebeck", "uV/K", ("tto",), "Seebeck coefficient"),
    Observable("seebeck_std", "uV/K", ("tto",), "Seebeck coefficient std. dev."),
    Observable("rho_tto", "Ohm-m", ("tto",), "TTO resistivity"),
    Observable("rho_tto_std", "Ohm-m", ("tto",), "TTO resistivity std. dev."),
]
