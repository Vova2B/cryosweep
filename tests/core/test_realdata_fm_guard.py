"""Keyed guard: committed content keeps its distance from the local real data.

PYTEST_DONT_REWRITE -- keyed modules assert with labels only (the conftest sanitiser keeps
the AssertionError message and nothing else).

The second line of the distance-from-real guard (the first is the pinned pre-push hook): it
scans what is committed -- the tree of HEAD and every blob and message between the oracle's
base (`origin/main`) and HEAD, never the working tree -- with the rules of
`tests/core/_fm_guard.py` and the thresholds of the local oracle. The verdict is computed in a
helper; this frame holds only (rule, class, index) triples and the new-warning budget, and
the failure message is counts per (rule, class). Hits on lines the scrubbed base already
carries come back as class `base` and neither block nor count as new warnings.
"""
from collections import Counter

from tests.core import _fm_guard
from tests.core.conftest import APP_ROOT, require_oracle_entry


def _counts(hits):
    counts = Counter((rule, cls) for rule, cls, _ in hits)
    return ", ".join(f"{r}/{c}={n}" for (r, c), n in sorted(counts.items()))


def test_committed_content_is_distant_from_real_data(request):
    entry = require_oracle_entry(request, "fm_oracle", "scan")
    hits, budget = _fm_guard.verdict(APP_ROOT, base=entry["base"], head="HEAD")
    blocks = [h for h in hits if h[1] == "block"]
    assert not blocks, f"guard blocks: {_counts(blocks)}"
    warns = [h for h in hits if h[1] == "warn"]
    assert len(warns) <= budget, f"new guard warnings over budget: {_counts(warns)}"
