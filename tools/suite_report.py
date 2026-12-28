"""Print what the test run actually covered, and fail when it silently shrinks.

Why this exists: CI ran `pytest -q` while `pytest.ini` already set `addopts = -q`, and
doubled `-q` suppresses pytest's summary line. So the job printed progress dots and a green
tick and never said how many tests ran. Measured on the 0.4.0 release commit, CI was running
1908 passed / 209 skipped while the same commit ran 2115 passed / 1 skipped locally — 208
tests, 9.9% of the suite, absent with no indication. Every "CI is green" in this project's
history meant green over roughly 90% of the tests.

Those 209 skips are legitimate: a public checkout has no real measurement data and no
reference gallery, so the tests needing either skip by design. The defect was never that they
skip. It was that the number was invisible and unpinned, so drift in either direction — a
fixture quietly degrading to a skip, a marker misapplied, a whole directory ceasing to be
collected — would look exactly like success.

`--max-skipped` is therefore the load-bearing gate: every way this fails shows up as MORE
skips. `--min-total` is the coarse backstop for collection collapse; it is a floor, so a
growing suite never needs it bumped.

`--verify-block` additionally emits a markdown block to paste into a PR: commit, counts,
whether the real-data tests actually ran, and the junit file's digest. Every line is
re-derivable by re-running the same command against the same commit, which is what makes a
pasted block falsifiable rather than testimony. `--require-real-data` turns the real-data
line into a gate for the pre-push run in the data-bearing tree (the documented blind spot:
a green worktree run silently skips ~200 real-data tests).

Keyed real-data tests (`tests/core/test_realdata_fm_*.py`) call `require_real_keyed`, which
records the key as the junit property `real_data_key`. Their local-only skips (the test's own
file absent) never count toward `--max-skipped`, with or without any flag, so adding keyed
tests never moves the ceiling; a keyed skip for any other reason, or a test in a
`test_realdata_*` module without a key, is a failure. `--require-real-data-keys "fm_*"` is
the release-grade gate for this phase: every pattern must have keyed tests, none skipped,
and the block's real-data line reads `RAN (keyed fm_*) — …` (the legacy corpus may skip).
Zero keyed tests for a pattern fails only once the checkout has a keyed module
(`tests/**/test_realdata_*.py`); before that the line reads `NOT RUN (keyed fm_*) — no keyed
tests collected` as a note and the gates pass. A release still needs a RAN either way.
The patterns the ceiling exemption covers are `tools/real_data_required_keys.txt`.
"""
import argparse
import collections
import fnmatch
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

#: Skip-message spellings the test-suite conftests emit for tests that need local-only
#: development data (real measurement files, the reference gallery). This tuple is the
#: single place the classification lives; tests/core/test_suite_report.py pins that these
#: markers still match what tests/core/conftest.py and tests/gui/conftest.py actually emit.
REAL_DATA_SKIP_MARKERS = (
    "local-only measurement file",
    "gallery manifest is not available",
)


#: The junit property `require_real_keyed` (tests/core/conftest.py) records before the test can
#: skip. A keyed test is one carrying it; see keyed_summary().
KEY_PROPERTY = "real_data_key"
#: Fallback for a junit file without properties: the key a `require_real` skip message names.
_SKIP_KEY = re.compile(r"key '(?P<k>[^']+)'")
#: The one skip reason Q-D excuses for a keyed test: its own local-only file is absent.
LOCAL_ONLY = "local-only measurement file"
#: Modules whose every test must be keyed (`test_realdata_fm_*.py` and any later family).
KEYED_MODULE_PREFIX = "test_realdata_"


def parse_junit(path):
    """One parse for both the report and the verify block (one fact, one parser).

    `cases` carries, per testcase, what keyed mode needs: its real_data_key properties
    (fallback for junit files without properties: the key its skip message names)."""
    root = ET.parse(path).getroot()
    total = skipped = failed = errored = 0
    skip_reasons = collections.Counter()
    real_data_skips = 0
    cases = []
    for c in root.iter("testcase"):
        total += 1
        msg = None
        if c.find("skipped") is not None:
            skipped += 1
            msg = (c.find("skipped").get("message") or "").strip()
            skip_reasons[msg.split("\n")[0][:70] or "(no reason given)"] += 1
            if any(m in msg for m in REAL_DATA_SKIP_MARKERS):
                real_data_skips += 1
        elif c.find("failure") is not None:
            failed += 1
        elif c.find("error") is not None:
            errored += 1
        keys = [p.get("value") for p in c.iter("property") if p.get("name") == KEY_PROPERTY]
        from_property = bool(keys)
        if not keys and msg:
            m = _SKIP_KEY.search(msg)
            keys = [m.group("k")] if m else []
        cases.append({"classname": c.get("classname") or "", "name": c.get("name") or "",
                      "skipped": msg is not None, "skip_message": msg, "keys": keys,
                      "key_from_property": from_property})
    return {"total": total, "passed": total - skipped - failed - errored,
            "skipped": skipped, "failed": failed, "errored": errored,
            "skip_reasons": skip_reasons, "real_data_skips": real_data_skips,
            "cases": cases}


#: The checkout this tool belongs to: the commit line describes it, whatever the cwd.
REPO = pathlib.Path(__file__).resolve().parents[1]


def _read_required_keys(path):
    """The key patterns whose keyed tests this checkout requires (one per line; # comments)."""
    try:
        lines = pathlib.Path(path).read_text(encoding="utf-8").splitlines()
    except OSError:
        return ()
    return tuple(s for s in (ln.split("#", 1)[0].strip() for ln in lines) if s)


#: This phase's keyed key patterns. Q-D: their local-only skips never count toward
#: --max-skipped, with or without --require-real-data-keys.
REQUIRED_KEYS = _read_required_keys(REPO / "tools" / "real_data_required_keys.txt")


def _matches(keys, patterns):
    return any(fnmatch.fnmatchcase(k, p) for k in keys for p in patterns)


def _local_only_own_key(case):
    """Skipped because the test's OWN local-only file is absent (the skip names its key)."""
    msg = case["skip_message"] or ""
    m = _SKIP_KEY.search(msg)
    return LOCAL_ONLY in msg and m is not None and m.group("k") in case["keys"]


def keyed_summary(stats, patterns):
    """Keyed tests per pattern: {pattern: {collected, ran, skipped_local_only, skipped_other}}.
    A testcase is keyed for a pattern when one of its keys matches it (fnmatch)."""
    out = {}
    for p in patterns:
        row = {"collected": 0, "ran": 0, "skipped_local_only": 0, "skipped_other": 0}
        for c in stats["cases"]:
            if not _matches(c["keys"], (p,)):
                continue
            row["collected"] += 1
            if not c["skipped"]:
                row["ran"] += 1
            elif _local_only_own_key(c):
                row["skipped_local_only"] += 1
            else:
                row["skipped_other"] += 1
        out[p] = row
    return out


def keyed_modules_present(repo=None):
    """Whether this checkout has any keyed module (tests/**/test_realdata_*.py).

    The switch between the two states of the keyed gate, read from the tree itself so no flag
    or marker has to be flipped by hand: before the first keyed module lands, zero keyed
    tests is the expected state and only a note; from then on it means the map or the
    collection is wrong, and the gate would be vacuous."""
    root = pathlib.Path(repo) if repo is not None else REPO
    return any((root / "tests").glob("**/test_realdata_*.py"))


def keyed_gate_problems(keyed):
    """Problems under --require-real-data-keys: any keyed skip, and zero keyed tests for a
    pattern once the checkout has keyed modules (before that, a NOT RUN note only)."""
    problems = []
    vacuous_is_failure = keyed_modules_present()
    for p, row in keyed.items():
        if row["collected"] == 0 and vacuous_is_failure:
            problems.append(
                f"no keyed tests collected for {p!r}: the gate would be vacuous. Run in "
                f"the tree whose map has those keys, with the keyed modules present.")
        n_skip = row["skipped_local_only"] + row["skipped_other"]
        if n_skip:
            problems.append(
                f"{n_skip} keyed tests for {p!r} skipped but --require-real-data-keys was "
                f"given: those real-data tests did not run.")
    return problems


def keyed_ceiling(stats, required=None):
    """(keyed local-only skips excused from --max-skipped, keyed ran, problems), always on.

    Q-D: a keyed test (a key matching a required pattern) that skipped because its own
    local-only file is absent never counts toward the ceiling; a keyed test skipped for any
    other reason, and a test in a keyed module that carries no key, are problems."""
    required = REQUIRED_KEYS if required is None else required
    excused = ran = 0
    problems = []
    other, keyless = [], []
    for c in stats["cases"]:
        mod = c["classname"].split(".")
        if (any(part.startswith(KEYED_MODULE_PREFIX) for part in mod)
                and not c["key_from_property"]):
            keyless.append(f"{c['classname']}::{c['name']}")
        if not _matches(c["keys"], required):
            continue
        if not c["skipped"]:
            ran += 1
        elif _local_only_own_key(c):
            excused += 1
        else:
            other.append(f"{c['classname']}::{c['name']}")
    if other:
        problems.append(f"{len(other)} keyed test skipped for a non-local-only reason "
                        f"(Q-D allows only the test's own absent local-only file): "
                        f"{', '.join(other[:5])}")
    if keyless:
        problems.append(f"{len(keyless)} keyed module test without a key (call "
                        f"require_real_keyed(request, key) first): {', '.join(keyless[:5])}")
    return excused, ran, problems


def _git_exe():
    """git, also where it is installed but not on PATH (Git for Windows installed with "Use
    Git from Git Bash only": a PowerShell/cmd session then has no `git`).
    $GIT overrides. None when there is no git at all."""
    cands = [os.environ.get("GIT"), shutil.which("git")]
    if sys.platform == "win32":
        for base in (os.environ.get("ProgramFiles"), os.environ.get("ProgramW6432"),
                     os.environ.get("LOCALAPPDATA") and
                     os.path.join(os.environ["LOCALAPPDATA"], "Programs")):
            if base:
                cands.append(os.path.join(base, "Git", "cmd", "git.exe"))
    return next((c for c in cands if c and os.path.isfile(c)), None)


def _git_line():
    git = _git_exe()
    if git is None:
        # Not "(not a git checkout)": that sent people looking for a broken clone when the
        # clone was fine and only the executable was missing from PATH.
        return "(git not found: put git on PATH or set GIT)"
    try:
        sha = subprocess.run([git, "rev-parse", "--short", "HEAD"], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run([git, "status", "--porcelain"], cwd=REPO,
                               capture_output=True, text=True, check=True).stdout.strip()
        return f"{sha} ({'dirty working tree' if dirty else 'clean working tree'})"
    except (subprocess.CalledProcessError, OSError):
        return "(not a git checkout)"


def keyed_line(stats, keyed):
    """The real-data line under --require-real-data-keys: RAN only when every pattern has
    keyed tests and none of them skipped."""
    pats = ",".join(keyed)
    ran = sum(1 for c in stats["cases"] if _matches(c["keys"], keyed) and not c["skipped"])
    kskip = sum(1 for c in stats["cases"] if _matches(c["keys"], keyed) and c["skipped"])
    empty = [p for p, row in keyed.items() if row["collected"] == 0]
    if not empty and kskip == 0:
        local_keyed = sum(1 for c in stats["cases"] if _matches(c["keys"], keyed)
                          and c["skipped"] and _local_only_own_key(c))
        other = stats["real_data_skips"] - local_keyed
        return (f"RAN (keyed {pats}) — {ran} keyed ran, 0 keyed skipped; "
                f"{other} other local-only skips")
    reasons = []
    if empty:
        reasons.append("no keyed tests collected" if len(empty) == len(keyed) else
                       f"no keyed tests collected for {','.join(empty)}")
    if kskip:
        reasons.append(f"{kskip} keyed skipped, {ran} keyed ran")
    return f"NOT RUN (keyed {pats}) — {'; '.join(reasons)}"


def emit_verify_block(stats, xml_path, gates_ok, keyed=None):
    digest = hashlib.sha256(open(xml_path, "rb").read()).hexdigest()
    s = stats
    rd = s["real_data_skips"]
    real = (f"RAN — {rd} local-only skips" if rd == 0 else
            f"NOT RUN — {rd} local-only skips (expected in a public checkout; "
            f"run the suite in the data-bearing tree before release)")
    if keyed is not None:
        real = keyed_line(s, keyed)
    print("### Verification — cryosweep test suite")
    print(f"- commit: {_git_line()}")
    print(f"- suite: {s['passed']} passed, {s['skipped']} skipped, {s['failed']} failed, "
          f"{s['errored']} errored ({s['total']} collected)")
    print(f"- real-data tests: {real}")
    print(f"- junit sha256: {digest[:12]}")
    print(f"- gates: {'PASS' if gates_ok else 'FAIL (details on stderr)'}")


def utf8_stdio():
    """Write UTF-8 whatever the locale. The block's heading carries an em dash and is matched
    byte-for-byte by check_pr_verification; on Windows a redirected stdout defaults to the ANSI
    code page, so the block saved to a file and pasted into GitHub (UTF-8) lost its heading
    and the gate saw "no verification block". A skip reason outside cp1252 crashed the report.
    The same reconfiguration the CLI does (cryosweep_cli._utf8_stdio); a no-op on Linux/macOS."""
    for s in (sys.stdout, sys.stderr):
        enc = (getattr(s, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        if enc != "utf8" and hasattr(s, "reconfigure"):
            try:
                s.reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass


def main():
    utf8_stdio()
    ap = argparse.ArgumentParser()
    ap.add_argument("junit_xml")
    ap.add_argument("--max-skipped", type=int, required=True,
                    help="fail if more tests skipped than this (the real gate)")
    ap.add_argument("--min-total", type=int, required=True,
                    help="fail if fewer tests collected than this (collection-collapse floor)")
    ap.add_argument("--verify-block", action="store_true",
                    help="emit the markdown verification block to paste into a PR")
    ap.add_argument("--require-real-data", action="store_true",
                    help="fail if any local-only real-data test skipped (pre-push, dev tree)")
    ap.add_argument("--require-real-data-keys", metavar="PATTERNS",
                    help="comma-separated key patterns (fnmatch, e.g. 'fm_*'): fail unless "
                         "keyed tests for each pattern were collected and none skipped; the "
                         "block's real-data line then reads RAN (keyed ...) or NOT RUN (keyed ...)")
    a = ap.parse_args()

    s = parse_junit(a.junit_xml)

    # Q-D, always (CI included): keyed tests skipped for their own absent local-only file do
    # not count toward the ceiling, so adding keyed tests never moves it. The suite line
    # still reports every skip.
    excused, keyed_ran, problems = keyed_ceiling(s)
    skipped_for_ceiling = s["skipped"] - excused
    if skipped_for_ceiling > a.max_skipped:
        problems.insert(0,
            f"{skipped_for_ceiling} tests skipped, limit is {a.max_skipped}. Something stopped "
            f"running that used to run — this is the failure mode that looks identical to "
            f"success." + (f" ({excused} keyed local-only skips not counted.)" if excused else ""))
    keyed = None
    if a.require_real_data_keys is not None:
        pats = [p.strip() for p in a.require_real_data_keys.split(",") if p.strip()]
        keyed = keyed_summary(s, pats)
        problems += keyed_gate_problems(keyed)
    if s["total"] < a.min_total:
        problems.append(
            f"only {s['total']} tests collected, floor is {a.min_total}. Collection shrank; "
            f"a module or directory is probably not being collected at all.")
    if a.require_real_data and s["real_data_skips"] > 0:
        problems.append(
            f"{s['real_data_skips']} real-data tests skipped but --require-real-data was "
            f"given: this run proves nothing about the real-file behaviour. Run the suite "
            f"in the tree that has the local data map.")

    if a.verify_block:
        emit_verify_block(s, a.junit_xml, gates_ok=not problems, keyed=keyed)
    else:
        print(f"suite: {s['total']} collected — {s['passed']} passed, {s['skipped']} skipped, "
              f"{s['failed']} failed, {s['errored']} errored")
        print(f"keyed: {excused} skipped (local-only; not counted toward --max-skipped), "
              f"{keyed_ran} ran")
    if s["skip_reasons"]:
        print("skip reasons:")
        for reason, n in s["skip_reasons"].most_common(10):
            print(f"  {n:5d}  {reason}")

    for p in problems:
        print(f"FAIL: {p}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
