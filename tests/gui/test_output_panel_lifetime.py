"""An OutputPanel must be collectable, and a GUI test run must EXIT cleanly, not just pass.

After 284a220 every test in test_tto_panel.py passed and then the pytest process died with
0xC0000409 ("Fatal Python error: Aborted") on Windows, 5 runs out of 5. The panels were never
freed: `clicked.connect(lambda: self._step_focus(-1))` stores a closure over the panel in a
child button's connection -- a reference cycle through C++ that Python's gc cannot see -- so
every OutputPanel ever built survived until interpreter finalization and was torn down there.
Whether that teardown aborts depends on which Python callbacks Qt reaches on the way out; main
got lucky, 284a220 did not. Exit codes are invisible to a test that only asserts, so this
checks both the leak itself (deterministic) and the exit code of a real run.
"""
import gc
import os
import pathlib
import subprocess
import sys
import weakref

REPO = pathlib.Path(__file__).resolve().parents[2]


def test_an_output_panel_is_freed_once_nothing_references_it(qapp):
    from cryosweep_gui.output_panel import OutputPanel
    panel = OutputPanel()
    panel.resize(800, 600)
    panel.show()
    qapp.processEvents()
    ref = weakref.ref(panel)
    panel.close()
    del panel
    gc.collect()
    assert ref() is None, "OutputPanel leaked: something holds a reference cycle through Qt"


def test_the_tto_panel_tests_exit_with_status_0():
    """The run that aborted 5/5 on 865dbcd: test_tto_panel.py, which builds and drops shown\n    panels (the NARROW parametrisation alone aborts only intermittently)."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONUTF8", "PYTHONIOENCODING")}
    env["QT_QPA_PLATFORM"] = "offscreen"
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
                        "-p", "no:warnings", "tests/gui/test_tto_panel.py"],
                       cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=600)
    assert " passed" in r.stdout and " failed" not in r.stdout, r.stdout[-2000:]
    assert r.returncode == 0, (hex(r.returncode & 0xFFFFFFFF), r.stdout[-1500:], r.stderr[-1500:])
