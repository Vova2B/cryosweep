# Contributing to cryosweep

Bug reports, measurement files that break the loader, and pull requests are all welcome.

## Before a pull request: the CLA

cryosweep is dual-licensed — free for noncommercial use, separately licensed for commercial
use — and that requires one party to be able to grant both licences over the whole codebase.
So contributions need a [Contributor License Agreement](CLA.md). You keep your copyright; you
grant a licence broad enough to sublicense.

Signing takes a minute and happens once, on your first pull request: a bot comments with a
sentence to reply with. See [How to sign](CLA.md#how-to-sign).

Typo, link, and whitespace fixes are not copyrightable and are not blocked by the check.

## Reporting a bug

The most useful bug report for this project is **a file that misbehaves**. If you can share
the `.dat` file, that is worth more than any description of the symptom.

If you cannot share it — most measurement data cannot be shared — the next best thing is:

1. the header block (everything above `[Data]`), with the sample name and any comment fields
   removed;
2. the column-name line;
3. a handful of representative data rows;
4. what you expected, and what the app reported instead.

`cryosweep analyze <file>` output (JSON on stdout) is also useful: it carries the probe detection,
capabilities and warnings without carrying your data.

## Development setup

```bash
git clone <your fork>
cd cryosweep
pip install -e .
pip install pytest
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

Run the tests from the repository root — some build fixture paths relative to the working
directory and launch the CLI as a subprocess.

A fresh clone is green with no data at all. Tests that need real measurement files, or the
maintainer's reference gallery, **skip** when those are absent. That is deliberate: an absent
local-only file is a skip, never a failure. Keep it that way in new tests.

## What a good pull request looks like

**Tests come with the change, and they must fail before it.** The convention here is to show
that: write the test, watch it fail for the stated reason, then fix. A test that passes both
before and after is not pinning anything.

**Physics claims carry their evidence.** If a change alters a fitted number, a threshold, or a
detection rule, say what you measured — the file, the before and after values, and why the new
one is right. Several of the rules in this codebase exist because a number that looked fine
turned out to be a search bound or an artifact of a window; comments record those measurements
so the next person does not re-derive them.

**Prefer declining to guessing.** Where a fit is not determined, the analyzers report that it
declined and why, rather than publishing a number. New analysis should follow that: a result
that cannot be trusted is more useful reported as untrustworthy than as a value.

**Say what your test run proved — paste the verification block.** Run

```bash
pytest --junitxml=pytest-results.xml
python tools/suite_report.py pytest-results.xml --max-skipped 241 --min-total 2000 --verify-block
```

and paste the emitted block into the PR description. It carries the commit, the exact
suite counts, whether the real-data tests actually ran, and the junit digest — every line
is re-derivable by re-running the same command, so the block is checkable, not testimony.
In a public checkout the real-data line will say `NOT RUN — ~230 local-only skips`; that
is the expected shape (those tests need measurement files that are not distributed).
Maintainers running in the data-bearing tree add `--require-real-data`, which turns that
line into a failure instead of a note.

**Keyed real-data tests.** The tests of the current phase that need real files are *keyed*:
they live in `tests/core/test_realdata_fm_*.py` and the patterns they use are listed in
`tools/real_data_required_keys.txt`. In a public checkout and in CI they skip, and those skips
**do not count toward `--max-skipped`** (the summary prints them separately as `keyed: N
skipped (local-only; …)`), so adding keyed tests never moves the ceiling. A keyed test that
skips for any other reason fails the gate, everywhere. The maintainer produces **one** block,
in the data-bearing tree:

```bash
python tools/suite_report.py pytest-results.xml --max-skipped 241 --min-total 2000 --require-real-data-keys "fm_*" --verify-block
```

Its real-data line reads `RAN (keyed fm_*) — N keyed ran, 0 keyed skipped; M other
local-only skips`, or `NOT RUN (keyed fm_*) — <reason>` (no keyed test collected, or one
skipped). A keyed skip always fails the gate. Zero keyed tests fails it only once the
checkout has a keyed module (`tests/**/test_realdata_*.py`); before the first one lands,
`NOT RUN (keyed fm_*) — no keyed tests collected` is a note, the gates pass, and the block can
be pasted into an ordinary pull request. A `release*` branch always needs a RAN. Rules for
keyed tests:

- the first statement is `require_real_keyed(request, "<key>")` (it records the key in the
  junit file before it can skip); assertions go through `assert_within_sigma`, never `approx`;
- their output is pass/fail and σ-deltas only — never a value from a real file;
- parametrize ids are neutral oracle keys; no measurement, project or table file name appears
  in the code (`tests/core/test_keyed_real_data_convention.py` checks this in CI).

The suite also refuses to test another tree: if `cryosweep_core` is imported from outside the
checkout (a sibling worktree's install, a stray `PYTHONPATH`), pytest stops with exit code 4
and names both paths. `CRYOSWEEP_ALLOW_FOREIGN_IMPORT=1` overrides it.

**CI checks the block** (`tools/check_pr_verification.py`). It must name the newest commit
on the pull request — so commit first, then run, then paste, and paste again after any
later push — from a clean working tree, with nothing failed and no line removed, and its
collected count must equal CI's own for the same change. CI counts the tests on your branch
merged into `main`, so once `main` has moved, merge it into your branch before you run.
To re-run the check, edit the description; GitHub's "Re-run jobs" button replays the
description as it was, so it keeps failing. A `release*` branch additionally needs the
real-data line to say `RAN — …`, or `RAN (keyed …) — N keyed ran, 0 keyed skipped` with N > 0
and patterns covering `tools/real_data_required_keys.txt`, because CI has no measurement files
and that block is the only record those tests ran.

**Don't commit measurement data.** `*.dat` is gitignored except for the committed fixtures and
examples. If you add an example derived from a real measurement, it must go through the
anonymization path in `tests/core/fixtures/_anonymize.py` — note that scrubbing the header is
not enough, because the `Time Stamp` column can decode to the acquisition date and the
`Comment` column can carry lab paths and calibration serials.

## Naming the project

`cryosweep` lowercase for the package, the command, the module and the repository;
**CryoSweep** in prose and in user-facing titles (the report header, the window title). Same
convention NumPy and SciPy use. Keep new code and docs on that split.

## Style

Match the surrounding code: it is plain Python with no formatter enforced, comments that
explain *why* rather than *what*, and module docstrings that carry the measured facts a reader
would otherwise have to rediscover.

Conventional commit prefixes: `feat:`, `fix:`, `refactor:`, `docs:`, `test:`.

## Questions

Open an issue, or email **info@cryosweep.org**.
