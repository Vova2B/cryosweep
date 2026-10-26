"""Keyed baseline: what cryosweep makes of each local real-data source is unchanged.

PYTEST_DONT_REWRITE -- keyed modules assert with labels only (the conftest sanitiser keeps
the AssertionError message and nothing else).

One test per data key. Each resolves the local file through the map (and skips where there is
none, as in CI), checks its content digest against the local oracle, then recomputes the analysis
signature of every row window recorded for it and compares it with the oracle's baseline. A
mismatch names the first differing signature path, never a value. A later PR that changes an
analysis by design rebuilds the baseline and states the change as a count of paths.
"""
from tests.core import _analysis_signature as sig
from tests.core.conftest import require_oracle_entry


def _check(entry):
    assert sig.source_sha256(entry["path"]) == entry["source_digest"], "the source file changed"
    if entry["kind"] == "tree":
        diff = sig.first_difference(entry["signatures"]["tree"],
                                    sig.tree_signature(entry["path"]))
        assert diff is None, "the table directory changed"
        return
    configs = sig.configs_from(entry["configs"])
    for window, rows in sorted(entry["windows"].items()):
        actual = sig.file_signature(entry["path"], rows=rows, configs=configs)
        diff = sig.first_difference(entry["signatures"][window], actual)
        assert diff is None, f"window {window}: signature differs at {diff}"


def test_alpha_a(request):
    entry = require_oracle_entry(request, "fm_alpha_a", "fm_alpha_a")
    _check(entry)


def test_alpha_ab(request):
    entry = require_oracle_entry(request, "fm_alpha_ab", "fm_alpha_ab")
    _check(entry)


def test_alpha_c(request):
    entry = require_oracle_entry(request, "fm_alpha_c", "fm_alpha_c")
    _check(entry)


def test_beta_d(request):
    entry = require_oracle_entry(request, "fm_beta_d", "fm_beta_d")
    _check(entry)


def test_vsm_e(request):
    entry = require_oracle_entry(request, "fm_vsm_e", "fm_vsm_e")
    _check(entry)


def test_vsm_f(request):
    entry = require_oracle_entry(request, "fm_vsm_f", "fm_vsm_f")
    _check(entry)


def test_project_tables(request):
    entry = require_oracle_entry(request, "fm_project_tables", "fm_project_tables")
    _check(entry)
