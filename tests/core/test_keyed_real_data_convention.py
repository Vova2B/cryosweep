"""Keyed real-data tests follow one convention, checked statically so CI enforces it.

Keyed tests (`tests/core/test_realdata_fm_*.py`) run only in the data-bearing tree; in CI
they skip. So the only thing CI can check about them is their source. Every such module

* calls `require_real_keyed(` -- the call that records the key as a junit property, which the
  keyed gate (`tools/suite_report.py --require-real-data-keys`) reads; a module that used
  `require_real` instead would skip as an ordinary legacy test and never be counted;
* asserts through `assert_within_sigma`, never `approx(` -- a failing `approx` prints both
  numbers, and keyed output must be pass/fail and sigma-deltas only;
* names no measurement or project file: no string literal ending in `.csv` or `.dat`.

This module is deliberately not named `test_realdata_*`: the keyed gate treats every test in a
`test_realdata_*` module as keyed and fails one that carries no key, and these checks run in
CI with no key at all.
"""
import ast
import pathlib

import pytest

from tests.core.conftest import assert_within_sigma, require_real_keyed

HERE = pathlib.Path(__file__).resolve().parent
KEYED = sorted(HERE.glob("test_realdata_fm_*.py"))


def _problems(src):
    out = []
    if "require_real_keyed(" not in src:
        out.append("does not call require_real_keyed(")
    if "approx(" in src:
        out.append("uses approx( (prints values); use assert_within_sigma")
    for node in ast.walk(ast.parse(src)):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and node.value.lower().endswith((".csv", ".dat"))):
            out.append(f"names a file ({node.value[-4:]} literal on line {node.lineno})")
    return out


def test_every_keyed_module_follows_the_convention():
    # One test over all modules, not a parametrisation: an empty parameter set is a SKIP,
    # and the CI skip count must not move while no keyed module exists yet.
    bad = {p.name: _problems(p.read_text(encoding="utf-8")) for p in KEYED}
    assert not {k: v for k, v in bad.items() if v}


def test_the_checker_flags_each_violation():
    """The checker itself must be able to fail (none of the keyed modules exists yet)."""
    good = ("def test_a(request):\n"
            "    p = require_real_keyed(request, 'fm_x')\n"
            "    assert_within_sigma(1.0, 1.0, 0.1, label='a')\n")
    assert _problems(good) == []
    assert _problems(good.replace("require_real_keyed(", "require_real(")) == [
        "does not call require_real_keyed("]
    assert _problems(good + "x = pytest.approx(1)\n")
    assert _problems(good + "f = 'table.csv'\n")
    assert _problems(good + "f = 'raw.DAT'\n")


def test_require_real_keyed_records_the_key_before_it_skips(request):
    """The property must be on the node even when the call skips (the absent-file case)."""
    try:
        require_real_keyed(request, "fm_key_that_no_map_has")
    except pytest.skip.Exception as e:
        assert "local-only measurement file" in str(e) and "'fm_key_that_no_map_has'" in str(e)
    assert ("real_data_key", "fm_key_that_no_map_has") in request.node.user_properties
    request.node.user_properties.remove(("real_data_key", "fm_key_that_no_map_has"))


def test_assert_within_sigma_prints_sigma_deltas_never_values():
    assert_within_sigma(10.05, 10.0, 0.1, k=1.0, label="a")
    with pytest.raises(AssertionError) as e:
        assert_within_sigma(12.345678, 10.0, 0.5, k=1.0, label="theta")
    msg = str(e.value)
    assert msg == "theta: Δ = +4.69 σ (limit 1.0)"
    assert "12.3" not in msg and "10.0" not in msg.replace("(limit 1.0)", "")


@pytest.mark.parametrize("actual, sigma", [(None, 1.0), (float("nan"), 1.0),
                                           (float("inf"), 1.0), (1.0, 0.0), (1.0, -1.0)])
def test_assert_within_sigma_refuses_what_is_not_comparable(actual, sigma):
    with pytest.raises(AssertionError) as e:
        assert_within_sigma(actual, 1.0, sigma, label="x")
    assert str(e.value) == "x: not comparable"
