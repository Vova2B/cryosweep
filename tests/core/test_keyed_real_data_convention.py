"""Keyed real-data tests follow one convention, checked statically so CI enforces it.

Keyed tests (`tests/core/test_realdata_fm_*.py`) run only in the data-bearing tree; in CI
they skip. So the only thing CI can check about them is their source. Every such module

* starts every test function with `require_real_keyed(` or `require_oracle_entry(` -- the
  calls that record the key as a junit property, which the keyed gate
  (`tools/suite_report.py --require-real-data-keys`) reads; a test that used `require_real`
  instead would skip as an ordinary legacy test and never be counted;
* asserts through `assert_within_sigma` or with a label, never `approx(` -- a failing `approx`
  prints both numbers, and keyed output must be pass/fail and sigma-deltas only;
* disables pytest's assertion rewriting (`PYTEST_DONT_REWRITE` in the module docstring), so a
  failing plain `assert` carries its label and no operand values;
* names no measurement or project file: no string literal ending in `.csv` or `.dat`;
* holds no number: numeric literals are 0, 1, 2 or 3, or the value of a module-level `K_*`
  name (a sigma multiplier), and string literals carry no digit (docstrings excepted) -- the
  numbers it compares against live in the local oracle.

The conftest sanitiser (`pytest_runtest_makereport`) then reduces a keyed failure report to
that message, so `-l` or `--tb=long` cannot print locals either.

This module is deliberately not named `test_realdata_*`: the keyed gate treats every test in a
`test_realdata_*` module as keyed and fails one that carries no key, and these checks run in
CI with no key at all.
"""
import ast
import pathlib
import subprocess
import sys

import pytest

from tests.core.conftest import assert_within_sigma, require_real_keyed

HERE = pathlib.Path(__file__).resolve().parent
KEYED = sorted(HERE.glob("test_realdata_fm_*.py"))
FIRST_CALLS = ("require_real_keyed", "require_oracle_entry")
ALLOWED_NUMBERS = (0, 1, 2, 3)


def _docstring_nodes(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                out.add(id(body[0].value))
    return out


def _first_call_ok(fn):
    body = [s for s in fn.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    if not body:
        return False
    stmt = body[0]
    value = stmt.value if isinstance(stmt, (ast.Expr, ast.Assign, ast.AnnAssign)) else None
    return (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
            and value.func.id in FIRST_CALLS)


def _problems(src):
    out = []
    tree = ast.parse(src)
    if "PYTEST_DONT_REWRITE" not in (ast.get_docstring(tree) or ""):
        out.append("module docstring lacks PYTEST_DONT_REWRITE")
    if "approx(" in src:
        out.append("uses approx( (prints values); use assert_within_sigma")
    tests = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name.startswith("test")]
    for fn in tests:
        if not _first_call_ok(fn):
            out.append(f"{fn.name} does not start with require_real_keyed( or require_oracle_entry(")
    k_values = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id.startswith("K_")
                                                for t in node.targets):
            k_values.update(id(n) for n in ast.walk(node.value))
    docs = _docstring_nodes(tree)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant):
            continue
        v = node.value
        if isinstance(v, str):
            if v.lower().endswith((".csv", ".dat")):
                out.append(f"names a file ({v[-4:]} literal on line {node.lineno})")
            elif id(node) not in docs and any(ch.isdigit() for ch in v):
                out.append(f"digit in a string literal on line {node.lineno}")
        elif isinstance(v, (int, float, complex)) and not isinstance(v, bool):
            if v not in ALLOWED_NUMBERS and id(node) not in k_values:
                out.append(f"numeric literal on line {node.lineno}")
    return out


def test_every_keyed_module_follows_the_convention():
    # One test over all modules, not a parametrisation: an empty parameter set is a SKIP,
    # and the CI skip count must not move when keyed modules are added or removed.
    bad = {p.name: _problems(p.read_text(encoding="utf-8")) for p in KEYED}
    assert not {k: v for k, v in bad.items() if v}


def test_the_checker_flags_each_violation():
    """The checker itself must be able to fail."""
    good = ('"""Doc with 4.75 allowed. PYTEST_DONT_REWRITE"""\n'
            "K_SIGMA = 4.5\n"
            "def test_a(request):\n"
            "    p = require_real_keyed(request, 'fm_x')\n"
            "    assert_within_sigma(p, 1, 2, k=K_SIGMA, label='a')\n"
            "def test_b(request):\n"
            "    e = require_oracle_entry(request, 'fm_y', 'entry')\n")
    assert _problems(good) == []
    assert _problems(good.replace("require_real_keyed(", "require_real(")) == [
        "test_a does not start with require_real_keyed( or require_oracle_entry("]
    assert _problems(good.replace("PYTEST_DONT_REWRITE", "")) == [
        "module docstring lacks PYTEST_DONT_REWRITE"]
    assert _problems(good + "x = pytest.approx(1)\n")
    assert _problems(good + "f = 'table.csv'\n")
    assert _problems(good + "f = 'raw.DAT'\n")
    assert _problems(good + "x = 4.75\n") == ["numeric literal on line 8"]
    assert _problems(good + "s = 'theta 41'\n") == ["digit in a string literal on line 8"]
    assert _problems(good + "def test_c(request):\n    x = 1\n    require_real_keyed(request, 'k')\n")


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


SANITISER_PROBE = '''"""Probe for the keyed-output sanitiser. PYTEST_DONT_REWRITE"""
def _helper(value):
    raise ValueError("leaked " + repr(value))

def test_raises(request):
    request.node.user_properties.append(("real_data_key", "fm_probe"))
    secret = 98765.4321
    print("stdout " + repr(secret))
    _helper(secret)

def test_asserts(request):
    request.node.user_properties.append(("real_data_key", "fm_probe"))
    secret = 98765.4321
    assert secret < 0, "label only"
'''


def test_keyed_failure_output_is_sanitised_even_with_showlocals(tmp_path):
    """`-l --tb=long`, a raising helper and captured stdout: the secret appears nowhere."""
    repo = HERE.parents[1]
    (tmp_path / "conftest.py").write_text(
        f"import sys\nsys.path.insert(0, {str(repo)!r})\n"
        "from tests.core.conftest import pytest_runtest_makereport  # noqa: F401\n",
        encoding="utf-8")
    (tmp_path / "test_realdata_fm_probe.py").write_text(SANITISER_PROBE, encoding="utf-8")
    junit = tmp_path / "junit.xml"
    r = subprocess.run([sys.executable, "-m", "pytest", "-l", "--tb=long", "-p", "no:cacheprovider",
                        f"--junitxml={junit}", str(tmp_path / "test_realdata_fm_probe.py")],
                       cwd=tmp_path, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    out = r.stdout + r.stderr + junit.read_text(encoding="utf-8")
    assert r.returncode == 1 and "2 failed" in r.stdout
    assert "98765" not in out and "leaked" not in out
    assert "ValueError (details suppressed)" in out and "label only" in out
