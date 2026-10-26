import json
import pathlib
import pytest

# Prime pyplot's backend once, at session start (conftest imports before any test module).
# Tests that render via FigureCanvasAgg never populate pyplot's cached `_get_backend_mod`, so
# whichever test creates the *first* pyplot figure triggers a lazy switch_backend — which under
# Python 3.14 + this matplotlib can fail to resolve `matplotlib.backend_bases`. Creating and
# closing one real pyplot figure here caches the backend successfully up front, making the suite
# order-independent (previously the failure surfaced only when an early plot test deferred the
# first pyplot figure to a downstream test).
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as _plt  # noqa: E402
_plt.close(_plt.figure())


#: Local-only development markers; see tools/real_data.py for the same list and rationale.
DEV_MARKERS = ("real_data_map.json", "docs/superpowers/pq-reference-gallery")


def repo_root(start=__file__):
    """The dev-tree root: the nearest ancestor holding a local-only development marker.

    Not parents[N] — this file moves in the two-app split, and not a `.git` walk either:
    cryosweep is its own repository nested inside the private dev tree, so the nearest
    `.git` is cryosweep's own while the markers sit above it. A `.git` walk therefore
    returns the app directory, and real_data()/manifest_path() below resolve to None for
    every key — 200+ tests skipping while the suite still exits 0. A public checkout has
    no marker at any level and resolves None by design: that is the skip-not-fail path.
    """
    p = pathlib.Path(start).resolve()
    for d in (p, *p.parents):
        if any((d / m).exists() for m in DEV_MARKERS):
            return d
    return p.parents[2]


def real_data(key):
    """Resolve a local-only measurement file by logical key. None when unavailable.

    The map (real_data_map.json at the repo root) is gitignored, so a public checkout resolves
    every key to None and every real-data test skips. This is the ONLY indirection: no
    measurement filename appears in any tracked file (spec §2c/§2e/§2f).
    """
    root = repo_root()
    m = root / "real_data_map.json"
    if not m.exists():
        return None
    try:
        rel = json.loads(m.read_text()).get(key)
    except (ValueError, OSError):
        return None
    if not rel:
        return None
    p = root / rel
    return p if p.exists() else None


def manifest_path():
    """The PQ reference-gallery manifest, or None when it is not present.

    It lives at the REPO root, OUTSIDE the app directory, and it can never ship: it spells
    seven real measurement filenames and points at copyrighted journal figures. So the
    published repo (the app directory alone) simply does not have it, and every test that
    reads it must skip rather than fail -- the same rule as an absent local-only data file.
    """
    p = repo_root() / "docs/superpowers/pq-reference-gallery/manifest.json"
    return p if p.exists() else None


def require_manifest():
    """Return the manifest path, or skip. Never assert -- an absent gallery manifest is a
    skip, not a failure, for the same reason as require_real (spec §2a)."""
    p = manifest_path()
    if p is None:
        pytest.skip("gallery manifest is not available (it is not part of the published tree)")
    return p


def require_real(key):
    """Return the file for `key`, or skip the test. Never assert — an absent local-only file
    is a skip, not a failure (spec §2a)."""
    p = real_data(key)
    if p is None:
        pytest.skip(f"local-only measurement file for key {key!r} is not available")
    return p


def require_real_keyed(request, key):
    """`require_real` for a keyed test (`tests/core/test_realdata_fm_*.py`); call it first.

    It records the key as the junit property `real_data_key` BEFORE it can skip, so
    `tools/suite_report.py` knows which keyed tests ran: `--require-real-data-keys "fm_*"`
    proves this phase's real-data tests ran without the legacy corpus, and a keyed skip for
    an absent local-only file never counts toward `--max-skipped` (CI has no data, ever)."""
    request.node.user_properties.append(("real_data_key", key))
    return require_real(key)


#: the oracle layout this suite reads (`real_data_oracle.json`, local only, key `fm_oracle`)
ORACLE_VERSION = 2
KEYED_PREFIX = "test_realdata_"


def real_oracle():
    """The parsed local oracle, or None when it is not available.

    The oracle (map key `fm_oracle`) holds what the keyed tests compare against: the sha256 of
    every local real-data source, row windows, baseline signatures, per-topic entries and the
    distance-from-real guard's section. It is built locally and never committed."""
    p = real_data("fm_oracle")
    if p is None:
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def require_oracle_entry(request, key, entry):
    """`require_real_keyed(request, key)` first (records the key; skips when the file is
    absent), then the oracle entry `entries.<topic>.<entry>`, where the topic is the module
    name after `test_realdata_fm_`. A missing or wrong-version oracle, or a missing entry, FAILS:
    once the data file is present, the reference to compare it with must be too.

    Returns the entry (a copy) with the resolved file under `path`."""
    __tracebackhide__ = True
    path = require_real_keyed(request, key)
    oracle = real_oracle()
    if oracle is None or oracle.get("version") != ORACLE_VERSION:
        pytest.fail("the local oracle is missing or has the wrong version", pytrace=False)
    topic = request.module.__name__.rsplit(".", 1)[-1].removeprefix(KEYED_PREFIX + "fm_")
    found = oracle.get("entries", {}).get(topic, {}).get(entry)
    if found is None:
        pytest.fail(f"the local oracle has no entry {topic}.{entry}", pytrace=False)
    out = dict(found)
    out["path"] = path
    return out


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Output sanitiser for keyed tests (`test_realdata_*` modules).

    A failure report of a keyed test carries only the AssertionError's own message (keyed
    modules disable assertion rewriting and assert with labels or `assert_within_sigma`, so
    the message is a label or a sigma-delta) or `"<ExceptionType> (details suppressed)"`. So
    `-l/--showlocals`, `--tb=long` and exception texts never print oracle content or raw values
    into the terminal or the junit file; captured output is dropped for the same reason."""
    outcome = yield
    rep = outcome.get_result()
    module = getattr(item, "module", None)
    name = getattr(module, "__name__", "").rsplit(".", 1)[-1]
    if not name.startswith(KEYED_PREFIX) or not rep.failed:
        return
    exc = call.excinfo.value if call.excinfo is not None else None
    if isinstance(exc, pytest.fail.Exception):
        msg = str(exc.msg)
    elif type(exc) is AssertionError:
        msg = str(exc.args[0]) if exc.args else "assertion failed"
    else:
        msg = f"{type(exc).__name__} (details suppressed)"
    rep.longrepr = f"{item.nodeid}: {msg}"
    rep.sections = []


def assert_within_sigma(actual, expected, sigma, k=1.0, label=""):
    """Assert |actual - expected| <= k*sigma, reporting only the sigma-delta.

    Keyed tests compare against numbers from real measurements, which must not reach test
    output, CI logs or a pasted PR: the message carries the label and Δ/σ, never a value.
    A missing or non-finite `actual`, or a sigma that is not positive, is not comparable."""
    __tracebackhide__ = True
    import math
    try:
        comparable = (actual is not None and math.isfinite(actual)
                      and math.isfinite(expected) and math.isfinite(sigma) and sigma > 0)
    except TypeError:
        comparable = False
    if not comparable:
        raise AssertionError(f"{label}: not comparable")
    if abs(actual - expected) > k * sigma:
        raise AssertionError(f"{label}: Δ = {(actual - expected) / sigma:+.2f} σ (limit {k})")


# --- the foreign-import guard ----------------------------------------------------------------
# With several worktrees sharing one virtual environment, `cryosweep_core` can resolve to a
# sibling tree (its editable install, a stray PYTHONPATH). The suite would then be green for
# code that is not the code under review while the verification block names this checkout's
# commit. Duplicated in tests/gui/conftest.py on purpose (the two suites share no helpers).

#: The checkout these tests belong to (tests/core/conftest.py -> parents[2]).
APP_ROOT = pathlib.Path(__file__).resolve().parents[2]
ALLOW_FOREIGN_IMPORT = "CRYOSWEEP_ALLOW_FOREIGN_IMPORT"


def foreign_import_problem(core_file, app_root, env):
    """Why the imported `cryosweep_core` (its `__file__`) is not under `app_root`, or None.
    `env[CRYOSWEEP_ALLOW_FOREIGN_IMPORT] == "1"` admits any location."""
    if env.get(ALLOW_FOREIGN_IMPORT) == "1":
        return None
    root = pathlib.Path(app_root).resolve()
    if core_file is None:
        return (f"cryosweep_core has no __file__ (a namespace package?); this checkout is "
                f"{root}. Set {ALLOW_FOREIGN_IMPORT}=1 to run anyway.")
    core = pathlib.Path(core_file).resolve()
    if core.is_relative_to(root):
        return None
    return (f"the imported cryosweep_core is {core}, outside this checkout {root}: the suite "
            f"would test another tree. Run pytest from the checkout root with its own "
            f"install, or set {ALLOW_FOREIGN_IMPORT}=1 to run anyway.")


def pytest_report_header(config):
    import cryosweep_core
    return f"cryosweep_core: {cryosweep_core.__file__}"


def pytest_collection_modifyitems(session, config, items):
    # Here and not at import time: pytest.exit from a conftest import is reported as a
    # usage error (exit 2); from this hook it ends the session with the code given.
    import os
    import cryosweep_core
    msg = foreign_import_problem(getattr(cryosweep_core, "__file__", None), APP_ROOT,
                                 os.environ)
    if msg:
        pytest.exit(msg, returncode=4)


FIX = pathlib.Path(__file__).resolve().parent / "fixtures"
HALL_SYNTH = FIX / "hall_synth.dat"
HALL_COOLING_LOOPS_SYNTH = FIX / "hall_cooling_loops_synth.dat"
HC_SYNTH = FIX / "hc_synth.dat"
HALL_LONG_SYNTH = FIX / "hall_long_synth.dat"
ACT_SYNTH = FIX / "act_synth.dat"
MPMS_SYNTH = FIX / "mpms_synth.dat"
HALL_TDEP_SYNTH = FIX / "hall_tdep_synth.dat"
# Same geometry as hall_tdep_synth.dat plus the bridge-1 Std. Dev. column. Since the
# residual-sigma floor (hall.SIGMA_REL_FLOOR) the noiseless fixture publishes NO carrier
# density -- its float-noise residual sigma is not an uncertainty estimate -- so tests
# that need a published n / mobility series use this one instead.
HALL_TDEP_STD_SYNTH = FIX / "hall_tdep_std_synth.dat"


# --- real-data fixtures: every one skips when the file is unavailable ---

@pytest.fixture
def hc_path():
    return require_real("hc")

@pytest.fixture
def res_path():
    return require_real("res")

@pytest.fixture
def hall_real_path():
    return require_real("hall")

@pytest.fixture
def act_real_path():
    return require_real("act")

@pytest.fixture
def mpms_real_path():
    return require_real("mpms")

@pytest.fixture
def tto_real_path():
    return require_real("tto")

@pytest.fixture
def acms_real_path():
    return require_real("acms")

@pytest.fixture
def vsm_real_path():
    return require_real("vsm")

@pytest.fixture
def dc_rho_path():
    return require_real("dc_rho")

@pytest.fixture
def hc_fields_path():
    return require_real("hc_fields")

@pytest.fixture
def hc_lowmass_path():
    return require_real("hc_lowmass")

@pytest.fixture
def hc_lowt_path():
    return require_real("hc_lowt")


# --- committed synthetic fixtures: assert, they must always be there ---

@pytest.fixture
def hall_synth_path():
    assert HALL_SYNTH.exists(), HALL_SYNTH
    return HALL_SYNTH

@pytest.fixture
def hall_cooling_loops_synth_path():
    assert HALL_COOLING_LOOPS_SYNTH.exists(), HALL_COOLING_LOOPS_SYNTH
    return HALL_COOLING_LOOPS_SYNTH

@pytest.fixture
def hall_long_synth_path():
    assert HALL_LONG_SYNTH.exists(), HALL_LONG_SYNTH
    return HALL_LONG_SYNTH

@pytest.fixture
def hc_synth_path():
    assert HC_SYNTH.exists(), HC_SYNTH
    return HC_SYNTH

@pytest.fixture
def act_synth_path():
    assert ACT_SYNTH.exists(), ACT_SYNTH
    return ACT_SYNTH

@pytest.fixture
def mpms_synth_path():
    assert MPMS_SYNTH.exists(), MPMS_SYNTH
    return MPMS_SYNTH

@pytest.fixture
def hall_tdep_synth_path():
    assert HALL_TDEP_SYNTH.exists(), HALL_TDEP_SYNTH
    return HALL_TDEP_SYNTH

@pytest.fixture
def hall_tdep_std_synth_path():
    assert HALL_TDEP_STD_SYNTH.exists(), HALL_TDEP_STD_SYNTH
    return HALL_TDEP_STD_SYNTH
