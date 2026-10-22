"""The suite refuses to test a `cryosweep_core` that is not this checkout's.

With several worktrees and one virtual environment, `cryosweep_core` can resolve to another
tree (an editable install of a sibling worktree, a stray PYTHONPATH). The suite then reports
green for code that is not the code under review, and the verification block names this
checkout's commit. The guard in `tests/core/conftest.py` (and, deliberately duplicated, in
`tests/gui/conftest.py`) stops collection with exit code 4 instead, naming both paths.
`CRYOSWEEP_ALLOW_FOREIGN_IMPORT=1` is the explicit override.
"""
import os
import pathlib
import subprocess
import sys

from tests.core.conftest import APP_ROOT, foreign_import_problem

HERE = pathlib.Path(__file__).resolve()


def test_app_root_is_this_checkout():
    assert APP_ROOT == HERE.parents[2]
    assert (APP_ROOT / "cryosweep_core" / "__init__.py").exists()


def test_a_core_inside_the_checkout_is_accepted():
    core = APP_ROOT / "cryosweep_core" / "__init__.py"
    assert foreign_import_problem(str(core), APP_ROOT, {}) is None
    assert foreign_import_problem(str(core), APP_ROOT,
                                  {"CRYOSWEEP_ALLOW_FOREIGN_IMPORT": "1"}) is None


def test_a_core_outside_the_checkout_is_refused_naming_both_paths(tmp_path):
    core = tmp_path / "elsewhere" / "cryosweep_core" / "__init__.py"
    msg = foreign_import_problem(str(core), APP_ROOT, {})
    assert msg is not None
    assert str(core.resolve()) in msg and str(APP_ROOT) in msg
    assert "CRYOSWEEP_ALLOW_FOREIGN_IMPORT=1" in msg


def test_a_sibling_directory_sharing_the_prefix_is_still_foreign(tmp_path):
    """`cryosweep-t0` must not count as inside `cryosweep` (a string-prefix test would)."""
    root = tmp_path / "cryosweep"
    core = tmp_path / "cryosweep-other" / "cryosweep_core" / "__init__.py"
    assert foreign_import_problem(str(core), root, {}) is not None


def test_the_override_admits_a_foreign_core(tmp_path):
    core = tmp_path / "elsewhere" / "cryosweep_core" / "__init__.py"
    assert foreign_import_problem(str(core), APP_ROOT,
                                  {"CRYOSWEEP_ALLOW_FOREIGN_IMPORT": "1"}) is None
    assert foreign_import_problem(str(core), APP_ROOT,
                                  {"CRYOSWEEP_ALLOW_FOREIGN_IMPORT": "0"}) is not None


def test_a_core_without_a_file_is_refused():
    assert foreign_import_problem(None, APP_ROOT, {}) is not None


def _run_with_stub(tmp_path, extra_env=None):
    stub = tmp_path / "stub" / "cryosweep_core"
    stub.mkdir(parents=True)
    (stub / "__init__.py").write_text("# a foreign cryosweep_core\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "CRYOSWEEP_ALLOW_FOREIGN_IMPORT")}
    env["PYTHONPATH"] = str(stub.parent)
    env.update(extra_env or {})
    target = APP_ROOT / "tests" / "core" / "test_keyed_real_data_convention.py"
    # The foreign package is imported first -- as a stray PYTHONPATH or a sitecustomize would
    # -- and pytest then runs this checkout's tests against it.
    code = ("import sys, cryosweep_core, pytest; "
            f"sys.exit(pytest.main(['-p', 'no:cacheprovider', '-q', '--rootdir', {str(APP_ROOT)!r}, "
            f"'-c', {str(APP_ROOT / 'pytest.ini')!r}, {str(target)!r}]))")
    return subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace"), stub


def test_a_foreign_core_on_PYTHONPATH_stops_the_run_with_exit_4(tmp_path):
    r, stub = _run_with_stub(tmp_path)
    out = r.stdout + r.stderr
    assert r.returncode == 4, out
    assert str((stub / "__init__.py").resolve()) in out and str(APP_ROOT) in out


def test_the_override_lets_that_run_proceed(tmp_path):
    r, _ = _run_with_stub(tmp_path, {"CRYOSWEEP_ALLOW_FOREIGN_IMPORT": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
