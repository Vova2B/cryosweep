"""The CI completeness gate must itself be able to fail.

`tools/suite_report.py` exists because CI ran 209 silent skips for its whole history behind a
green tick. A gate that cannot fail would recreate exactly that, one level up — so these pin
both directions: it fires on the shapes that mean coverage vanished, and it stays quiet on the
shape CI legitimately has.
"""
import subprocess
import sys
import pathlib

TOOL = pathlib.Path(__file__).resolve().parents[2] / "tools" / "suite_report.py"


def _xml(tmp_path, passed, skipped, reason="requires real measurement data"):
    body = "".join(f'<testcase name="p{i}"/>' for i in range(passed))
    body += "".join(f'<testcase name="s{i}"><skipped message="{reason}"/></testcase>'
                    for i in range(skipped))
    p = tmp_path / "r.xml"
    p.write_text(f"<testsuites><testsuite>{body}</testsuite></testsuites>", encoding="utf-8")
    return p


def _run(xml, max_skipped=215, min_total=2000):
    return subprocess.run([sys.executable, str(TOOL), str(xml),
                           "--max-skipped", str(max_skipped), "--min-total", str(min_total)],
                          capture_output=True, text=True, encoding="utf-8")


def test_the_shape_ci_actually_has_passes(tmp_path):
    """1908/209 measured on the 0.4.0 release commit. A gate that failed this would be
    replaced within a day, and we would be back to no gate."""
    r = _run(_xml(tmp_path, 1908, 209))
    assert r.returncode == 0, r.stderr
    assert "2117 collected" in r.stdout and "209 skipped" in r.stdout


def test_skip_growth_fails(tmp_path):
    """The load-bearing case: every way coverage silently vanishes shows up as more skips."""
    r = _run(_xml(tmp_path, 1800, 300))
    assert r.returncode == 1
    assert "300 tests skipped" in r.stderr


def test_collection_collapse_fails(tmp_path):
    """A directory ceasing to be collected leaves few tests and zero failures — otherwise
    indistinguishable from success."""
    r = _run(_xml(tmp_path, 50, 0))
    assert r.returncode == 1
    assert "50 tests collected" in r.stderr


def test_the_count_is_always_printed(tmp_path):
    """The original defect was invisibility, not failure: `pytest -q` twice suppressed the
    summary line, so the job never said how many tests ran."""
    r = _run(_xml(tmp_path, 1908, 209))
    assert "1908 passed" in r.stdout
    assert "skip reasons:" in r.stdout and "requires real measurement data" in r.stdout


# ---- the pasteable verification block (--verify-block) --------------------------------

def _run_block(xml, *extra, max_skipped=215, min_total=2000):
    return subprocess.run([sys.executable, str(TOOL), str(xml),
                           "--max-skipped", str(max_skipped), "--min-total", str(min_total),
                           "--verify-block", *extra],
                          capture_output=True, text=True, encoding="utf-8",
                          cwd=TOOL.parent.parent)


def test_verify_block_is_emitted_and_traceable(tmp_path):
    """The block a contributor pastes into a PR: commit, counts, real-data line, and the
    junit file's digest — every line re-derivable by re-running the same command, which is
    what makes a pasted block falsifiable rather than testimony."""
    import hashlib
    xml = _xml(tmp_path, 1908, 209, reason="local-only measurement file for key 'hc'")
    r = _run_block(xml)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "### Verification" in out
    assert "1908 passed" in out and "209 skipped" in out
    assert "commit:" in out
    digest = hashlib.sha256(xml.read_bytes()).hexdigest()
    assert digest[:12] in out, "the block must carry the junit digest it was derived from"
    assert "gates: PASS" in out


def test_verify_block_is_utf8_under_a_cp1252_locale(tmp_path):
    """A Windows contributor runs `... --verify-block > block.md` and pastes block.md into
    GitHub. Redirected stdout used the ANSI code page, so the heading's em dash was byte 0x97,
    the pasted heading no longer matched, and the gate said there was no block. A skip reason
    outside cp1252 crashed the report outright. Forced here so it reproduces on any OS."""
    import os
    xml = _xml(tmp_path, 1908, 209, reason="needs ρ(T) from the local-only file")
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"}
    r = subprocess.run([sys.executable, str(TOOL), str(xml), "--max-skipped", "215",
                        "--min-total", "2000", "--verify-block"],
                       capture_output=True, env=env, cwd=TOOL.parent.parent)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
    assert "### Verification — cryosweep test suite".encode("utf-8") in r.stdout
    assert "ρ(T)".encode("utf-8") in r.stdout


def test_verify_block_says_real_data_did_not_run(tmp_path):
    xml = _xml(tmp_path, 1908, 209, reason="local-only measurement file for key 'hc'")
    out = _run_block(xml).stdout
    assert "real-data tests: NOT RUN" in out and "209 local-only skips" in out


def test_verify_block_says_real_data_ran(tmp_path):
    xml = _xml(tmp_path, 2160, 1, reason="flaky benchmark")
    out = _run_block(xml).stdout
    assert "real-data tests: RAN" in out and "0 local-only skips" in out


def test_require_real_data_is_a_gate_not_a_note(tmp_path):
    """--require-real-data turns the real-data line into a failure: the pre-push run in
    the data-bearing tree must not green-tick over ~200 silently skipped real-data tests
    (the documented worktree blind spot)."""
    xml = _xml(tmp_path, 1908, 209, reason="local-only measurement file for key 'hc'")
    r = _run_block(xml, "--require-real-data")
    assert r.returncode == 1
    assert "real-data" in r.stderr
    sub = tmp_path / "c"
    sub.mkdir()
    clean = _xml(sub, 2160, 1, reason="flaky benchmark")
    assert _run_block(clean, "--require-real-data").returncode == 0


def test_real_data_skip_markers_match_what_the_conftests_actually_emit():
    """The tool classifies skips by matching the conftests' skip-message spellings. That is
    one fact in three files — so pin the agreement, or the block would silently misreport
    real-data coverage after a conftest reword (the one-fact-many-spellings defect class)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("suite_report", TOOL)
    sr = importlib.util.module_from_spec(spec); spec.loader.exec_module(sr)
    root = TOOL.parent.parent
    core = (root / "tests/core/conftest.py").read_text()
    gui = (root / "tests/gui/conftest.py").read_text()
    for marker in sr.REAL_DATA_SKIP_MARKERS:
        assert marker in core or marker in gui, (
            f"marker {marker!r} matches nothing in either conftest")
    # every local-only skip the conftests can emit is classified by some marker
    assert any(m in "local-only measurement file for key 'x' is not available"
               for m in sr.REAL_DATA_SKIP_MARKERS)
    assert any(m in "gallery manifest is not available (it is not part of the published tree)"
               for m in sr.REAL_DATA_SKIP_MARKERS)


# ---- keyed real-data tests (--require-real-data-keys; Q-D) ------------------------------
#
# A keyed test calls `require_real_keyed(request, key)`, which records the key as a junit
# property before it can skip. The tool reads that property, so a release can prove that THIS
# phase's real-data tests ran without the legacy corpus, and a keyed test skipping because its
# local-only file is absent never moves the skip ceiling (CI has no data, ever).

LOCAL = "local-only measurement file for key {k!r} is not available"


def _case(name, key=None, skip=None, classname="tests.core.test_x"):
    props = (f'<properties><property name="real_data_key" value="{key}"/></properties>'
             if key else "")
    sk = f'<skipped message="{skip}"/>' if skip is not None else ""
    return f'<testcase classname="{classname}" name="{name}">{props}{sk}</testcase>'


def _keyed_xml(tmp_path, cases, passed=2000, fname="k.xml"):
    body = "".join(f'<testcase classname="tests.core.test_p" name="p{i}"/>'
                   for i in range(passed)) + "".join(cases)
    p = tmp_path / fname
    p.write_text(f"<testsuites><testsuite>{body}</testsuite></testsuites>", encoding="utf-8")
    return p


def _keyed(tmp_path, cases, *extra, max_skipped=215, block=True, fname="k.xml"):
    xml = _keyed_xml(tmp_path, cases, fname=fname)
    args = [sys.executable, str(TOOL), str(xml), "--max-skipped", str(max_skipped),
            "--min-total", "2000", *(["--verify-block"] if block else []), *extra]
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                          cwd=TOOL.parent.parent)


KEYED_MOD = "tests.core.test_realdata_fm_demo"


def _load_tool():
    import importlib.util
    spec = importlib.util.spec_from_file_location("suite_report", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ran(n, key="fm_alpha_a"):
    return [_case(f"k{i}", key=key, classname=KEYED_MOD) for i in range(n)]


def _keyed_local_skips(n, key="fm_alpha_a"):
    return [_case(f"ks{i}", key=key, skip=LOCAL.format(k=key), classname=KEYED_MOD)
            for i in range(n)]


def _legacy_skips(n):
    return [_case(f"l{i}", skip=LOCAL.format(k="hc")) for i in range(n)]


def test_keyed_tests_that_all_ran_say_RAN_keyed(tmp_path):
    r = _keyed(tmp_path, _ran(4) + _legacy_skips(3), "--require-real-data-keys", "fm_*")
    assert r.returncode == 0, r.stderr
    assert ("- real-data tests: RAN (keyed fm_*) — 4 keyed ran, 0 keyed skipped; "
            "3 other local-only skips") in r.stdout
    assert "gates: PASS" in r.stdout


def test_one_keyed_local_only_skip_fails_the_keyed_gate(tmp_path):
    r = _keyed(tmp_path, _ran(4) + _keyed_local_skips(1), "--require-real-data-keys", "fm_*")
    assert r.returncode == 1
    assert "real-data tests: NOT RUN (keyed fm_*) — " in r.stdout
    assert "fm_*" in r.stderr


def test_zero_keyed_tests_before_any_keyed_module_exists_are_a_note(tmp_path):
    """Before the first keyed module lands (a checkout with no tests/**/test_realdata_*.py --
    built here, since this checkout has keyed modules since F0) zero keyed tests is the
    expected state: NOT RUN (keyed ...) as a note, gates PASS, so a PR can paste the
    data-tree block. Releases stay strict (check_pr_verification)."""
    tool = _checkout(tmp_path / "pre_f0", keyed_module=False)
    assert not list(tool.parent.parent.glob("tests/**/test_realdata_*.py"))
    xml = _keyed_xml(tmp_path, _legacy_skips(3))
    r = subprocess.run([sys.executable, str(tool), str(xml), "--max-skipped", "215",
                        "--min-total", "2000", "--verify-block",
                        "--require-real-data-keys", "fm_*"],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    assert "- real-data tests: NOT RUN (keyed fm_*) — no keyed tests collected" in r.stdout
    assert "- gates: PASS" in r.stdout


def _checkout(root, keyed_module):
    """A copy of the tool in a checkout with or without a keyed module."""
    import shutil
    (root / "tools").mkdir(parents=True)
    (root / "tests" / "core").mkdir(parents=True)
    for f in ("suite_report.py", "real_data_required_keys.txt"):
        shutil.copy(TOOL.parent / f, root / "tools" / f)
    if keyed_module:
        (root / "tests" / "core" / "test_realdata_fm_demo.py").write_text(
            "def test_k(request):\n    pass\n", encoding="utf-8")
    return root / "tools" / "suite_report.py"


def _checkout_with_a_keyed_module(tmp_path):
    """A copy of the tool in a checkout that HAS a keyed module (the state after F0)."""
    return _checkout(tmp_path / "checkout", keyed_module=True)


def test_this_checkout_has_keyed_modules():
    """Since F0 the keyed modules exist here, so zero collected keyed tests is a failure."""
    assert list(TOOL.parent.parent.glob("tests/core/test_realdata_fm_*.py"))


def test_zero_keyed_tests_once_a_keyed_module_exists_make_the_gate_vacuous_and_fail(tmp_path):
    """After F0: keyed modules exist, so collecting none of their tests means the data tree's
    map or the collection is wrong — the gate would be vacuous, and it fails."""
    tool = _checkout_with_a_keyed_module(tmp_path)
    xml = _keyed_xml(tmp_path, _legacy_skips(3))
    r = subprocess.run([sys.executable, str(tool), str(xml), "--max-skipped", "215",
                        "--min-total", "2000", "--verify-block",
                        "--require-real-data-keys", "fm_*"],
                       capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 1
    assert "- real-data tests: NOT RUN (keyed fm_*) — no keyed tests collected" in r.stdout
    assert "gates: FAIL" in r.stdout and "vacuous" in r.stderr
    ok = subprocess.run([sys.executable, str(tool),
                         str(_keyed_xml(tmp_path, _ran(2), fname="ok.xml")),
                         "--max-skipped", "215", "--min-total", "2000", "--verify-block",
                         "--require-real-data-keys", "fm_*"],
                        capture_output=True, text=True, encoding="utf-8")
    assert ok.returncode == 0, ok.stderr


def test_a_keyed_module_test_without_a_key_fails_even_without_the_flag(tmp_path):
    """A test in a test_realdata_* module that never called require_real_keyed would skip as
    an ordinary legacy test and slip past the keyed gate unseen."""
    case = _case("nokey", skip=LOCAL.format(k="fm_alpha_a"), classname=KEYED_MOD)
    for extra in ((), ("--require-real-data-keys", "fm_*")):
        r = _keyed(tmp_path, _ran(2) + [case], *extra)
        assert r.returncode == 1, extra
        assert "keyed module test without a key" in r.stderr


def test_legacy_skips_alone_do_not_fail_keyed_mode(tmp_path):
    r = _keyed(tmp_path, _ran(3) + _legacy_skips(50), "--require-real-data-keys", "fm_*")
    assert r.returncode == 0, r.stderr
    assert "RAN (keyed fm_*) — 3 keyed ran, 0 keyed skipped; 50 other local-only skips" \
        in r.stdout


def test_keyed_local_only_skips_never_count_toward_the_ceiling(tmp_path):
    """Q-D: ceiling 5, 3 legacy + 10 keyed local-only skips passes — in CI (no flag, no data)
    and in the data tree alike; the suite line still reports all 13."""
    cases = _ran(1) + _legacy_skips(3) + _keyed_local_skips(10)
    plain = _keyed(tmp_path, cases, max_skipped=5)
    assert plain.returncode == 0, plain.stderr
    assert "13 skipped" in plain.stdout
    summary = _keyed(tmp_path, cases, max_skipped=5, block=False)
    assert summary.returncode == 0, summary.stderr
    assert ("keyed: 10 skipped (local-only; not counted toward --max-skipped), 1 ran"
            in summary.stdout)
    flagged = _keyed(tmp_path, cases, "--require-real-data-keys", "fm_*", max_skipped=5)
    # the ceiling holds; the keyed gate itself fails on the 10 keyed skips
    assert "limit is 5" not in flagged.stderr
    assert "tests skipped, limit" not in flagged.stderr
    # one more legacy skip than the ceiling allows still trips it
    over = _keyed(tmp_path, _legacy_skips(6) + _keyed_local_skips(10), max_skipped=5)
    assert over.returncode == 1 and "6 tests skipped" in over.stderr


def test_the_ceiling_case_passes_with_the_flag_when_the_keyed_tests_ran(tmp_path):
    cases = _ran(10) + _legacy_skips(3)
    r = _keyed(tmp_path, cases, "--require-real-data-keys", "fm_*", max_skipped=5)
    assert r.returncode == 0, r.stderr


def test_a_keyed_skip_for_another_reason_fails_without_the_flag_too(tmp_path):
    bad = _case("kx", key="fm_alpha_a", skip="flaky on this machine", classname=KEYED_MOD)
    for extra in ((), ("--require-real-data-keys", "fm_*")):
        r = _keyed(tmp_path, _ran(2) + [bad], *extra)
        assert r.returncode == 1, extra
        assert "keyed test skipped for a non-local-only reason" in r.stderr


def test_a_skip_naming_another_key_counts_toward_the_ceiling(tmp_path):
    """Only a skip for the test's OWN key's absent file is excused; a keyed test that skipped
    on some other key's missing file did not run for a reason Q-D does not exempt."""
    other = _case("ko", key="fm_alpha_a", skip=LOCAL.format(k="hc"), classname=KEYED_MOD)
    r = _keyed(tmp_path, _ran(1) + [other], max_skipped=0, block=False)
    assert r.returncode == 1
    assert "1 tests skipped, limit is 0" in r.stderr
    assert "keyed: 0 skipped" in r.stdout


def test_without_the_flag_the_block_is_byte_identical_for_a_keyless_junit(tmp_path):
    """CHECK 7: the format CI and every open PR paste must not move under them."""
    xml = _xml(tmp_path, 1908, 209, reason="local-only measurement file for key 'hc'")
    out = _run_block(xml).stdout
    lines = out.splitlines()
    i = lines.index("### Verification — cryosweep test suite")
    import hashlib
    digest = hashlib.sha256(xml.read_bytes()).hexdigest()[:12]
    assert lines[i + 2:i + 6] == [
        "- suite: 1908 passed, 209 skipped, 0 failed, 0 errored (2117 collected)",
        "- real-data tests: NOT RUN — 209 local-only skips (expected in a public checkout; "
        "run the suite in the data-bearing tree before release)",
        f"- junit sha256: {digest}",
        "- gates: PASS",
    ]
    assert lines[i + 1].startswith("- commit: ")
    assert len(lines) >= i + 6 and (len(lines) == i + 6 or lines[i + 6] == "skip reasons:")


def test_patterns_match_with_fnmatch(tmp_path):
    """`fm_alpha_*` selects fm_alpha_a, not fm_beta_d."""
    cases = _ran(2, key="fm_alpha_a") + _keyed_local_skips(1, key="fm_beta_d")
    hall = _keyed(tmp_path, cases, "--require-real-data-keys", "fm_alpha_*")
    assert hall.returncode == 0, hall.stderr
    assert "RAN (keyed fm_alpha_*) — 2 keyed ran, 0 keyed skipped" in hall.stdout
    mr = _keyed(tmp_path, cases, "--require-real-data-keys", "fm_beta_*")
    assert mr.returncode == 1
    assert "NOT RUN (keyed fm_beta_*)" in mr.stdout


def test_old_junit_files_without_properties_still_parse(tmp_path):
    report = _load_tool()
    s = report.parse_junit(_xml(tmp_path, 3, 2, reason=LOCAL.format(k="hc")))
    assert (s["total"], s["skipped"], s["real_data_skips"]) == (5, 2, 2)
    assert all(c["keys"] == ["hc"] for c in s["cases"] if c["skipped"])  # message fallback


def test_the_required_keys_file_is_read_from_the_checkout():
    report = _load_tool()
    assert report.REQUIRED_KEYS == ("fm_*",)


def test_real_data_skip_markers_are_pinned():
    """The legacy classification is unchanged by keyed mode."""
    assert _load_tool().REAL_DATA_SKIP_MARKERS == (
        "local-only measurement file",
        "gallery manifest is not available",
    )


def test_pytest_writes_the_key_as_a_junit_property(tmp_path):
    """CHECK 25: the mechanism the keyed gate rests on. pytest's default junit_family must
    keep writing <properties> for a skipped test whose key was recorded before the skip."""
    t = tmp_path / "test_realdata_fm_probe.py"
    t.write_text(
        "import pytest\n"
        "def test_k(request):\n"
        "    request.node.user_properties.append(('real_data_key', 'fm_probe'))\n"
        "    pytest.skip(\"local-only measurement file for key 'fm_probe' is not available\")\n",
        encoding="utf-8")
    ini = tmp_path / "pytest.ini"
    ini.write_text("[pytest]\n", encoding="utf-8")
    xml = tmp_path / "out.xml"
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "--rootdir", str(tmp_path), "-c", str(ini),
                        str(t), f"--junitxml={xml}"],
                       capture_output=True, text=True, cwd=tmp_path)
    assert xml.exists(), r.stdout + r.stderr
    report = _load_tool()
    s = report.parse_junit(xml)
    (case,) = s["cases"]
    assert case["keys"] == ["fm_probe"] and case["key_from_property"]
