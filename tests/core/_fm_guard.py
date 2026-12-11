"""Distance-from-real guard: committed content must not reproduce the local real data.

The committed fixtures are synthetic (`tests/core/fixtures/make_syn_fixtures.py`); the real
measurements stay local. This module checks that nothing committed or about to be pushed comes
close to them. It holds no real value, threshold, name or ref list: everything it compares
against is in the `guard` section of the local oracle (`real_data_oracle.json`, resolved
through the local map), built by a local builder outside every repository.

Two callers:

* the **pre-push hook** runs a pinned local copy of this file (never the branch's copy) with
  `--hook`, reading git's `<local ref> <local sha> <remote ref> <remote sha>` lines on stdin.
  It refuses refs the oracle's ref policy names, scans every pushed commit once (however many
  refs carry it), fails closed and prints `rule path:line` with no excerpt;
* the keyed test `test_realdata_fm_guard.py` scans committed content (`git ls-tree -r HEAD`
  plus every blob and message in `origin/main..HEAD`, never the working tree).

`--range BASE..HEAD` and `--file PATH` (a PR body) run the same rules by hand.

Rules (the oracle holds the values, thresholds and exemptions):

* (a)  role-paired proximity: every `ROLES` entry of a generator at the tip, and every
       `PARAMS` entry of a generator in any pushed commit (read statically, never executed),
       vs the real values of the same role -> block (owner) or warn (other literature);
* (a') role completeness: an unknown role, or a "none" not on the oracle's list -> block;
* (b)  distinctive numbers in non-data text: real values as literals -- also glued to letters,
       with a decimal comma (prose), in e-notation or `x 10^n`, and shifted by the decades of
       the common alternate units. >= 4 significant digits block; 3 significant digits block
       with a unit or role context and warn without; owner integers block (role-critical) or
       warn with a unit or role context; `NN.0` counts as an integer;
* (b') copy detection in every text blob: >= 3 consecutive cells equal to a raw row, exactly
       or rounded to 4 significant digits -> block;
* (bin) binary, oversize or undecodable blobs -> block unless the oracle lists the blob;
* (c)  sets: setpoint / field-step / excitation sets (Jaccard, common run, exact non-round);
* (d)  protocol and event fingerprints (per-branch triples, event-count tuples);
* (e)  identity denylist (block: names, the substitution series, dates) and phrases (warn);
* (ref) the oracle's ref policy (hook only).

A hit on a line that the scrubbed base already carries -- the same (path, line) -- is `base`:
counted, never blocking. Warnings are reported only when new (not in the base), each printed
as `rule path:line`, and must stay within the oracle's small new-warning budget.
"""
from __future__ import annotations

import argparse
import ast
import bisect
import fnmatch
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from array import array
from collections import Counter
from decimal import Decimal, InvalidOperation
from typing import NamedTuple

ORACLE_VERSION = 2
ZERO_SHA = "0" * 40
NO_NET_SUFFIXES = (".dat", ".golden", ".csv", ".tsv")
PROSE_SUFFIXES = (".md", ".txt", ".rst")
MAX_TEXT_BYTES = 4_000_000
GENERATOR_GLOB = "tests/core/fixtures/make_*.py"
_WIN_GIT = pathlib.Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/cmd/git.exe"
GIT = (os.environ.get("CRYOSWEEP_GIT") or shutil.which("git")
       or (str(_WIN_GIT) if _WIN_GIT.exists() else "git"))


class Hit(NamedTuple):
    rule: str        # a, a', b, b', bin, c, d, e, ref
    cls: str         # block | warn | base
    where: str       # path:line, msg:<sha>:line, ref:<name>, ROLES:<generator>:<name>
    index: int       # role / entry index, or -1
    key: str = ""    # line hash (path + line) or role key (rule a) for the base allowlist, or ""


class GuardError(RuntimeError):
    pass


# ---- oracle -------------------------------------------------------------------------------------
def dev_root(start=None):
    p = pathlib.Path(start or __file__).resolve()
    for d in (p, *p.parents):
        if (d / "real_data_map.json").exists():
            return d
    return None


def oracle_path(start=None):
    root = dev_root(start)
    if root is None:
        return None
    try:
        rel = json.loads((root / "real_data_map.json").read_text(encoding="utf-8")).get("fm_oracle")
    except (OSError, ValueError):
        return None
    return (root / rel) if rel else None


def guard_digest(g):
    """sha256 of the guard section as the oracle stores it (pinned next to the hook)."""
    clean = {k: v for k, v in g.items() if not k.startswith("_")}
    return hashlib.sha256(json.dumps(clean, sort_keys=True).encode("utf-8")).hexdigest()


def load_guard(path):
    """The oracle's guard section; GuardError when missing or of the wrong version."""
    if path is None or not pathlib.Path(path).exists():
        raise GuardError("oracle not found")
    oracle = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if oracle.get("version") != ORACLE_VERSION or "guard" not in oracle:
        raise GuardError("oracle has the wrong version or no guard section")
    g = oracle["guard"]
    g["_oracle_path"] = str(path)
    g["_sources"] = oracle.get("sources", {})
    return g


# ---- git ----------------------------------------------------------------------------------------
def git(repo, *args, data=None) -> bytes:
    r = subprocess.run([GIT, "-C", str(repo), *args], input=data, capture_output=True)
    if r.returncode != 0:
        raise GuardError(f"git {args[0]} failed")
    return r.stdout


def git_ok(repo, *args) -> bool:
    return subprocess.run([GIT, "-C", str(repo), *args], capture_output=True).returncode == 0


def _cat_blobs(repo, shas):
    """sha -> bytes for blob shas (one `cat-file --batch` call)."""
    shas = sorted(set(shas))
    if not shas:
        return {}
    out = git(repo, "cat-file", "--batch", data=("\n".join(shas) + "\n").encode("ascii"))
    res, pos = {}, 0
    for sha in shas:
        nl = out.index(b"\n", pos)
        head = out[pos:nl].split()
        if len(head) < 3 or head[1] != b"blob":
            raise GuardError("unexpected object in cat-file output")
        size = int(head[2])
        res[sha] = out[nl + 1:nl + 1 + size]
        pos = nl + 1 + size + 1
    return res


def tree_entries(repo, rev):
    """[(path, blob sha)] of `rev`'s tree."""
    raw = git(repo, "ls-tree", "-r", "-z", rev)
    entries = []
    for rec in raw.split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        mode, typ, sha = meta.split()
        if typ == b"blob" and mode != b"160000":
            entries.append((path.decode("utf-8", "replace"), sha.decode("ascii")))
    return entries


def tree_files(repo, rev):
    """[(path, bytes, sha)] of every blob in `rev`'s tree."""
    entries = tree_entries(repo, rev)
    blobs = _cat_blobs(repo, [s for _, s in entries])
    return [(p, blobs[s], s) for p, s in entries]


def commit_changes(repo, commit):
    """[(path, blob sha)] added or modified by `commit` (no renames; deletions skipped)."""
    raw = git(repo, "diff-tree", "-r", "--root", "--no-renames", "--no-commit-id", "-z", commit)
    parts = raw.split(b"\0")
    out, i = [], 0
    while i < len(parts) - 1:
        meta = parts[i].decode("ascii")
        if not meta.startswith(":"):
            i += 1
            continue
        _, new_mode, _, new_sha, status = meta[1:].split()
        path = parts[i + 1].decode("utf-8", "replace")
        if status[0] in "AMT" and new_mode != "160000" and new_sha != ZERO_SHA:
            out.append((path, new_sha))
        i += 2
    return out


def commit_message(repo, commit):
    return git(repo, "log", "-1", "--format=%B", commit).decode("utf-8", "replace")


def commits_items(repo, commits):
    """Each commit once: changed blobs (path, bytes, sha) deduplicated, and messages."""
    files, msgs, shas, seen = [], [], [], set()
    for c in commits:
        msgs.append((c, commit_message(repo, c)))
        for path, sha in commit_changes(repo, c):
            if (path, sha) not in seen:
                seen.add((path, sha))
                shas.append((path, sha))
    blobs = _cat_blobs(repo, [s for _, s in shas])
    for path, sha in shas:
        files.append((path, blobs[sha], sha))
    return files, msgs


def range_commits(repo, include, exclude):
    args = ["rev-list", "--reverse", *include, "--not", *exclude]
    return git(repo, *args).decode("ascii").split()


# ---- decoding -----------------------------------------------------------------------------------
def decode(b):
    """Text of a blob, or None for a binary / oversize / undecodable one (never skipped:
    the caller blocks a None unless the oracle lists the blob)."""
    if len(b) > MAX_TEXT_BYTES:
        return None
    if b.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return b.decode("utf-16")
        except UnicodeDecodeError:
            return None
    head = b[:8192]
    if b"\0" in head:
        # BOM-less UTF-16: every other byte NUL
        for enc, zeros in (("utf-16-le", head[1::2]), ("utf-16-be", head[0::2])):
            if zeros and zeros.count(0) >= 0.9 * len(zeros):
                try:
                    return b.decode(enc)
                except UnicodeDecodeError:
                    return None
        return None
    if b.startswith(b"\xef\xbb\xbf"):
        b = b[3:]
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return b.decode("latin-1")


# ---- text rules (b), (e) --------------------------------------------------------------------------
NUM_RE = re.compile(r"(?<![\d.])(\d+\.\d*|\.\d+|\d+)(?:[eE]([-+]?\d+))?")
COMMA_RE = re.compile(r"(?<![\d.,])(\d+),(\d+)(?![\d,])")
TIMES_RE = re.compile(r"\s*(?:\\times|\\cdot|×|·|x|\*)\s*10\s*\^?\s*\{?\s*([-+−]?\d+)\s*\}?")


def canon(literal):
    """'2.3940e-5' -> ('2394', -5, False): significant digits, adjusted exponent, and whether
    the literal is an integer (no fraction, or a fraction of zeros: `NN.0`)."""
    if len(literal) > 40:
        return None
    try:
        d = Decimal(literal)
        if not d.is_finite() or d == 0 or abs(d.adjusted()) > 300:
            return None
        n = d.normalize()
        t = n.as_tuple()
        digits = "".join(str(x) for x in t.digits).lstrip("0")
        return digits, n.adjusted(), n == n.to_integral_value()
    except (InvalidOperation, ArithmeticError):
        return None


def _line_hash(path, line):
    return hashlib.sha256((path + "\0" + line.strip()).encode("utf-8", "replace")).hexdigest()[:16]


class TextRules:
    def __init__(self, g):
        self.tok4 = set(g["tokens_block"])
        self.tok3 = set(g["tokens_ctx3"])
        self.tokw = set(g["tokens_warn"])
        self.offsets = [int(x) for x in g["exp_offsets"]]
        self.int_block = set(g["int_block"])
        self.int_warn = set(g["int_warn"])
        self.after = re.compile(g["ctx_after_regex"])
        self.before = re.compile(g["ctx_before_regex"])
        self.skip = re.compile(g["skip_before_regex"]) if g.get("skip_before_regex") else None
        self.year_lo, self.year_hi = g["year_range"]
        self.ident = [re.compile(r) for r in g["identity_block"]]
        self.phrases = [re.compile(r) for r in g["warn_phrases"]]

    def _number(self, line, start, end, lit, exp):
        """(class or None) for one numeric literal at line[start:end]."""
        if self.skip is not None and self.skip.search(line[:start]):
            return None          # a neutral context the oracle names (software versions)
        m = TIMES_RE.match(line, end)
        if m and not exp:
            exp = m.group(1).replace("−", "-")
            end = m.end()
        c = canon(lit + ("e" + exp if exp else ""))
        if c is None:
            return None
        digits, adj, is_int = c
        ctx = (self.after.match(line, end) is not None
               or self.before.search(line[:start]) is not None)
        if is_int and not exp:
            v = int(Decimal(lit))
            if self.year_lo <= v <= self.year_hi or not ctx:
                return None
            if v in self.int_block:
                return "block"
            return "warn" if v in self.int_warn else None
        if len(digits) < 3:
            return None
        keys = [f"{digits}e{adj + o}" for o in self.offsets]
        if len(digits) >= 4 and any(k in self.tok4 for k in keys):
            return "block"
        if any(k in self.tok3 for k in keys):
            return "block" if ctx else "warn"
        if any(k in self.tokw for k in keys):
            return "warn"
        return None

    def scan(self, path, text, kind):
        """kind: code | prose | data | msg | ref. `path` keys the base allowlist."""
        out = []
        for ln, line in enumerate(text.splitlines(), 1):
            hits = []
            for rx in self.ident:
                if rx.search(line):
                    hits.append(("e", "block"))
                    break
            for rx in self.phrases:
                if rx.search(line):
                    hits.append(("e", "warn"))
                    break
            if kind != "data":
                for m in NUM_RE.finditer(line):
                    cls = self._number(line, m.start(), m.end(), m.group(1), m.group(2) or "")
                    if cls:
                        hits.append(("b", cls))
                if kind in ("prose", "msg", "ref"):
                    for m in COMMA_RE.finditer(line):
                        cls = self._number(line, m.start(), m.end(), f"{m.group(1)}.{m.group(2)}", "")
                        if cls:
                            hits.append(("b", cls))
            key = _line_hash(path, line)
            for rule, cls in hits:
                out.append(Hit(rule, cls, f"{path}:{ln}", -1, key))
        return out


def file_kind(path):
    low = path.lower()
    if low.endswith(NO_NET_SUFFIXES):
        return "data"
    if low.endswith(PROSE_SUFFIXES):
        return "prose"
    return "code"


# ---- copy detection (b') --------------------------------------------------------------------------
CELL_SPLIT = re.compile(r"[,;\t ]+")


def _cell(c):
    c = c.strip()
    try:
        f = float(c)
    except ValueError:
        return c, False, c, False
    if not math.isfinite(f):
        return c, False, c, False
    r = repr(f)
    d = canon(r)
    exact_nt = bool(d and len(d[0]) >= 4)
    r4 = f"{f:.4g}" if f else "0"
    d4 = canon(r4)
    return r, exact_nt, r4, bool(d4 and len(d4[0]) >= 4)


def _h(parts):
    return int.from_bytes(hashlib.blake2b("\x1f".join(parts).encode(), digest_size=8).digest(), "big")


def _windows(cells):
    """Hashes of the 3-cell windows of a row: exact (>= 2 non-trivial cells among 3 adjacent
    ones), and rounded to 4 significant digits over consecutive non-trivial cells (trivial
    cells such as status codes or a round excitation in between are skipped), so a copy that
    was rounded or had columns dropped is still found."""
    cc = [_cell(c) for c in cells if c.strip() != ""]
    for i in range(len(cc) - 2):
        w = cc[i:i + 3]
        if (1 if w[0][1] else 0) + (1 if w[1][1] else 0) + (1 if w[2][1] else 0) >= 2:
            yield _h(["x"] + [x[0] for x in w])
    nt = [x[2] for x in cc if x[3]]
    for i in range(len(nt) - 2):
        yield _h(["r"] + nt[i:i + 3])


def _rows(text, is_dat):
    lines = text.splitlines()
    start = 0
    if is_dat and "[Data]" in lines:
        start = lines.index("[Data]") + 2
    for ln in range(start, len(lines)):
        yield ln + 1, (lines[ln].split(",") if is_dat else CELL_SPLIT.split(lines[ln].strip()))


class CopyIndex:
    """Sorted 64-bit window hashes of the mapped raw files and of every raw text file in the
    oracle's `copy_dirs`, cached next to the oracle (outside every repository) and keyed by the
    raw files' and folders' sha256."""

    def __init__(self, g):
        root = dev_root(g["_oracle_path"])
        mp = json.loads((root / "real_data_map.json").read_text(encoding="utf-8"))
        keys = g["copy_keys"]
        dirs = g.get("copy_dirs", {})          # {raw folder: sha256} recorded by the oracle builder
        stamp = hashlib.sha256(json.dumps(["v4"] + [g["_sources"].get(k) for k in keys]
                                          + sorted(dirs.items())).encode()).hexdigest()
        cache = pathlib.Path(g["_oracle_path"] + ".copyidx")
        if cache.exists() and cache.read_bytes()[:64].decode("ascii", "replace") == stamp:
            self.arr = array("Q")
            self.arr.frombytes(cache.read_bytes()[64:])
            return
        acc = set()
        for k in keys:
            p = root / mp[k]
            if not p.exists():
                raise GuardError("a raw file for copy detection is missing")
            for _, cells in _rows(p.read_text(encoding="latin-1"), True):
                acc.update(_windows(cells))
        for rel in sorted(dirs):                # every raw text file of each folder, not only mapped ones
            d = root / rel
            if not d.is_dir():
                raise GuardError("a raw folder for copy detection is missing")
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.suffix.lower() in (".dat", ".txt", ".csv"):
                    for _, cells in _rows(p.read_text(encoding="latin-1"), p.suffix.lower() == ".dat"):
                        acc.update(_windows(cells))
        self.arr = array("Q", sorted(acc))
        cache.write_bytes(stamp.encode("ascii") + self.arr.tobytes())

    def __contains__(self, h):
        i = bisect.bisect_left(self.arr, h)
        return i < len(self.arr) and self.arr[i] == h

    def scan(self, path, text):
        out = []
        for ln, cells in _rows(text, path.lower().endswith(".dat")):
            if len(cells) >= 3 and any(h in self for h in _windows(cells)):
                line = text.splitlines()[ln - 1]
                out.append(Hit("b'", "block", f"{path}:{ln}", -1, _line_hash(path, line)))
        return out


# ---- roles, sets, protocol (a), (a'), (c), (d) -------------------------------------------------------
def generator_roles(repo, rev):
    """{generator path: ROLES} for every generator at `rev` that exports ROLES (each run with
    `python -I` from a temporary copy of the fixtures' code)."""
    files = [(p, b) for p, b, _ in tree_files(repo, rev)
             if p.startswith("tests/core/fixtures/") and p.endswith(".py")]
    out = {}
    with tempfile.TemporaryDirectory() as td:
        for p, b in files:
            (pathlib.Path(td) / pathlib.PurePosixPath(p).name).write_bytes(b)
        for p, b in files:
            name = pathlib.PurePosixPath(p).name
            if not fnmatch.fnmatch(p, GENERATOR_GLOB) or b"\nROLES" not in b:
                continue
            code = ("import json, sys; sys.path.insert(0, '.'); import "
                    f"{name[:-3]} as m; sys.stdout.write(json.dumps(m.ROLES))")
            r = subprocess.run([sys.executable, "-I", "-c", code], cwd=td, capture_output=True)
            if r.returncode != 0:
                raise GuardError(f"ROLES of {p} could not be read")
            out[p] = json.loads(r.stdout.decode("utf-8"))
    return out


def static_params(source):
    """ROLES-like entries from a generator's `PARAMS = {...}` literal, read with `ast` only
    (pushed code is never executed for this)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        raise GuardError("a generator does not parse")
    out = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "PARAMS"
                                                for t in node.targets):
            if not isinstance(node.value, ast.Dict):
                raise GuardError("PARAMS is not a literal dict")
            for k, v in zip(node.value.keys, node.value.values):
                try:
                    name = ast.literal_eval(k)
                    role, value, unit = ast.literal_eval(v)
                except (ValueError, TypeError):
                    raise GuardError("a PARAMS entry is not a literal")
                if role == "none":
                    out.append({"name": name, "role": "none", "kind": "none"})
                elif isinstance(value, tuple):
                    out.append({"name": name, "role": role, "kind": "set", "values": list(value)})
                    out += [{"name": f"{name}[{i}]", "role": role, "value": x}
                            for i, x in enumerate(value)]
                else:
                    out.append({"name": name, "role": role, "value": value})
    return out


def _close(s, r, thr, use_abs=False):
    if use_abs:
        s, r = abs(s), abs(r)
    if s == 0 or r == 0 or (s > 0) != (r > 0):
        return False
    return abs(math.log(abs(s) / abs(r))) < thr


def _exempt(g, group, v):
    for lo, hi in g["exempt"].get(group, []):
        if lo <= v <= hi:
            return True
    return False


def role_key(gen, e):
    """Base key of one ROLES / PARAMS entry: generator path (without the `@sha` of a static read),
    name, role, kind, unit and exact value(s). A public entry is base (classify); a new or changed
    value has another key and is judged by the rule: a value already public is no new disclosure."""
    path = gen.rsplit("@", 1)[0] if "@" in gen else gen
    ident = [path, e.get("name"), e.get("role"), e.get("kind"), e.get("unit"),
             e.get("value"), e.get("values")]
    return "role:" + hashlib.sha256(json.dumps(ident, sort_keys=True).encode("utf-8")).hexdigest()


def scan_roles(g, gen_roles):
    out = []
    rmap, none_ok = g["role_map"], set(g["no_real_counterpart"])
    permitted = set(g["permitted_none"])
    for gen, roles in sorted(gen_roles.items()):
        for i, e in enumerate(roles):
            where = f"ROLES:{gen}:{e.get('name', i)}"
            role = e["role"]
            if e.get("kind") == "none" or role == "none":
                if e.get("name") not in permitted:
                    out.append(Hit("a'", "block", where, i))
                continue
            if role in none_ok:
                continue
            if role not in rmap:
                out.append(Hit("a'", "block", where, i))
                continue
            if e.get("kind") == "set":
                continue
            for spec in rmap[role]:
                group, factor = spec[0], spec[1]
                use_abs = len(spec) > 2 and spec[2] == "abs"
                grp = g["groups"].get(group)
                if grp is None:
                    out.append(Hit("a'", "block", where, i))
                    continue
                s = e["value"] * factor
                if _exempt(g, group, s):
                    continue
                thr = g["thresholds"].get(group, g["thresholds"]["default"])
                if any(_close(s, r, thr, use_abs) for r in grp["block"]):
                    out.append(Hit("a", "block", where, i, role_key(gen, e)))
                elif any(_close(s, r, thr, use_abs) for r in grp["warn"]):
                    out.append(Hit("a", "warn", where, i, role_key(gen, e)))
    return out


def _q(v, res, log=False):
    """Set key of a value: linear bins of `res`, or (log) bins of `res` decades."""
    if log:
        return int(math.floor(math.log10(abs(v)) / res + 0.5)) if v else None
    return int(math.floor(v / res + 0.5))


def _on_lattice(v, step):
    x = v / step
    return abs(x - math.floor(x + 0.5)) < 1e-6


def _longest_common_run(a, b):
    best = 0
    for i in range(len(a)):
        for j in range(len(b)):
            k = 0
            while i + k < len(a) and j + k < len(b) and a[i + k] == b[j + k]:
                k += 1
            best = max(best, k)
    return best


def scan_sets(g, gen_roles):
    out = []
    cfg = g["sets"]
    for gen, roles in sorted(gen_roles.items()):
        for i, e in enumerate(roles):
            if e.get("kind") != "set" or e["role"] not in cfg:
                continue
            c = cfg[e["role"]]
            res, factor, lg = c["resolution"], c["factor"], bool(c.get("log"))
            syn = sorted({_q(v * factor, res, lg) for v in e["values"]
                          if v and not _exempt(g, c["group"], v * factor)})
            where = f"ROLES:{gen}:{e.get('name', i)}"
            if not syn:
                continue
            hit = None
            synset = set(syn)
            for real in c["real_sets"]:
                rq = sorted({_q(v, res, lg) for v in real if v and not _exempt(g, c["group"], v)})
                if not rq:
                    continue
                jac = len(synset & set(rq)) / len(synset | set(rq))
                if jac >= c["jaccard"] or _longest_common_run(syn, rq) >= c["common_run"]:
                    hit = "block"
                    break
                if any(_q(v, res, lg) in synset and not _on_lattice(v, c["round_step"])
                       for v in real if v and not _exempt(g, c["group"], v)):
                    hit = "block"
                    break
            if hit is None and c.get("lattice") and not lg and all(
                    _on_lattice(q * res, c["lattice"]) for q in syn):
                hit = "warn"
            if hit:
                out.append(Hit("c", hit, where, i))
    return out


def truth_protocol(truth):
    """Per-branch triples (points, step, limit) and the event-count tuple of one truth."""
    triples = []
    for lp in truth.get("loops", []):
        for n in (lp.get("branch_points") or {}).values():
            triples.append([n, lp.get("step_T"), lp.get("B_max_T")])
    counts = [len(truth.get("loops", [])), len(truth.get("ramps", [])),
              len(truth.get("events", []))]
    return triples, counts


def scan_protocol(g, truths):
    out = []
    p = g["protocol"]
    rel = p["rel_tol"]
    for idx, (path, truth) in enumerate(sorted(truths.items())):
        triples, counts = truth_protocol(truth)
        where = f"{path}:protocol"
        for t in triples:
            if any(t[0] == r[0] and t[1] and r[1] and abs(t[1] / r[1] - 1) < rel
                   and t[2] and r[2] and abs(t[2] / r[2] - 1) < rel for r in p["real_triples"]):
                out.append(Hit("d", "block", where, idx))
                break
        for r in p["real_counts"]:
            eq = [a == b for a, b in zip(counts, r)]
            big = [a == b and a >= p["small_count"] for a, b in zip(counts, r)]
            if all(eq) or sum(big) >= 2:
                out.append(Hit("d", "block", where, idx))
                break
            if any(big):
                out.append(Hit("d", "warn", where, idx))
                break
    return out


# ---- classification ---------------------------------------------------------------------------------
def classify(g, hits):
    """Base hits (the scrubbed base already carries the same line, or the oracle acknowledges
    it) become `base`; duplicates are dropped."""
    base = set(g["base_lines"]) | set(g.get("warn_ack", []))
    out, seen = [], set()
    for h in hits:
        cls = "base" if (h.key and h.key in base) or (h.where in base) else h.cls
        k = (h.rule, cls, h.where)
        if k not in seen:
            seen.add(k)
            out.append(h._replace(cls=cls))
    return out


# ---- drivers ---------------------------------------------------------------------------------------
def scan_blobs(g, files, msgs, refs=()):
    """Text, copy and binary rules over blobs (path, bytes, sha), messages and ref names."""
    tr = TextRules(g)
    allowed_bin = set(g["base_binary"])
    hits = []
    cidx = None
    for path, b, sha in files:
        text = decode(b)
        if text is None:
            if sha not in allowed_bin:
                hits.append(Hit("bin", "block", f"{path}:0", -1, ""))
            continue
        hits.extend(tr.scan(path, text, file_kind(path)))
        cidx = cidx or CopyIndex(g)
        hits.extend(cidx.scan(path, text))
    for sha, text in msgs:
        hits.extend(tr.scan(f"msg:{sha[:12]}", text, "msg"))
    for name in refs:
        hits.extend(tr.scan(f"ref:{name}", name, "ref"))
    return hits


def _truths(files):
    out = {}
    for p, b, _ in files:
        if p.startswith("tests/core/fixtures/") and p.endswith(".truth.json"):
            out[p] = json.loads(b.decode("utf-8"))
    return out


def _static_roles(files):
    return {f"{p}@{sha[:12]}": static_params(b.decode("utf-8")) for p, b, sha in files
            if fnmatch.fnmatch(p, GENERATOR_GLOB)}


def scan_commits(g, repo, commits, tips, refs=()):
    """Every commit once (blobs, messages, static PARAMS of changed generators), plus the
    executed ROLES and the truth files of every distinct tip."""
    files, msgs = commits_items(repo, commits)
    hits = scan_blobs(g, files, msgs, refs)
    gen = _static_roles(files)
    hits.extend(scan_roles(g, gen))
    hits.extend(scan_sets(g, gen))
    for tip in sorted(set(tips)):
        roles = generator_roles(repo, tip)
        hits.extend(scan_roles(g, roles))
        hits.extend(scan_sets(g, roles))
        hits.extend(scan_protocol(g, _truths(tree_files(repo, tip))))
    return classify(g, hits)


def scan_committed(g, repo, base="origin/main", head="HEAD"):
    """The keyed test's scan: HEAD's tree plus every blob and message in base..head."""
    tree = tree_files(repo, head)
    commits = range_commits(repo, [head], [base])
    files, msgs = commits_items(repo, commits)
    seen = {(p, s) for p, _, s in files}
    files += [(p, b, s) for p, b, s in tree if (p, s) not in seen]
    hits = scan_blobs(g, files, msgs)
    gen = _static_roles([f for f in files if (f[0], f[2]) in seen])
    hits.extend(scan_roles(g, gen))
    hits.extend(scan_sets(g, gen))
    roles = generator_roles(repo, head)
    hits.extend(scan_roles(g, roles))
    hits.extend(scan_sets(g, roles))
    hits.extend(scan_protocol(g, _truths(tree)))
    return classify(g, hits)


def check_refs(g, repo, lines):
    """Ref policy: refuse named refs; any other ref must descend from an allowed family."""
    pol = g["ref_policy"]
    out = []
    family = [r for r in git(repo, "for-each-ref", "--format=%(refname)",
                             *pol["ancestor_refs"]).decode().split() if r]
    for lref, lsha, rref, _ in lines:
        for name in (lref, rref):
            if any(fnmatch.fnmatch(name, pat) for pat in pol["refuse"]):
                out.append(Hit("ref", "block", f"ref:{name}", -1))
        if any(fnmatch.fnmatch(lref, pat) for pat in pol["allow"]):
            continue
        if not any(git_ok(repo, "merge-base", "--is-ancestor", f, lsha) for f in family):
            out.append(Hit("ref", "block", f"ref:{lref}", -1))
    return out


def scan_push(g, repo, raw_lines):
    """The hook's scan for git's stdin lines: ref policy, then each pushed commit once."""
    lines = []
    for line in raw_lines:
        parts = line.split()
        if len(parts) == 4 and parts[1] != ZERO_SHA:
            lines.append(parts)
    if not lines:
        return []
    hits = check_refs(g, repo, lines)
    exclude = ["origin/main"] + [r for _, _, _, r in lines if r != ZERO_SHA]
    commits = range_commits(repo, [l for _, l, _, _ in lines], exclude)
    refs = [n for lr, _, rr, _ in lines for n in (lr, rr)]
    msgs_tags = []
    for lref, lsha, _, _ in lines:
        if lref.startswith("refs/tags/") and git(repo, "cat-file", "-t", lsha).strip() == b"tag":
            msgs_tags.append((lsha, git(repo, "cat-file", "-p", lsha).decode("utf-8", "replace")))
    hits.extend(scan_commits(g, repo, commits, [l for _, l, _, _ in lines], refs))
    tr = TextRules(g)
    for sha, text in msgs_tags:
        hits.extend(classify(g, tr.scan(f"tag:{sha[:12]}", text, "msg")))
    return hits


def summary(hits):
    """Sanitised verdict: {(rule, class): count}."""
    return dict(sorted(Counter((h.rule, h.cls) for h in hits).items()))


def blocking(hits):
    return [h for h in hits if h.cls == "block"]


def new_warnings(hits):
    return [h for h in hits if h.cls == "warn"]


def verdict(repo, base="origin/main", head="HEAD"):
    """The keyed test's helper: (sorted [(rule, class, index)], new-warning budget). Everything
    read from the oracle stays in this frame; the caller sees only the sanitised list."""
    g = load_guard(oracle_path(repo))
    hits = scan_committed(g, repo, base, head)
    return sorted((h.rule, h.cls, h.index) for h in hits), int(g["new_warn_budget"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--oracle")
    ap.add_argument("--repo", default=".")
    ap.add_argument("--expect-guard-sha", help="fail unless the oracle's guard section matches")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--hook", action="store_true")
    mode.add_argument("--range")
    mode.add_argument("--file")
    a = ap.parse_args(argv)
    try:
        g = load_guard(a.oracle or oracle_path(a.repo))
        if a.expect_guard_sha and guard_digest(g) != a.expect_guard_sha:
            print("guard: the oracle's guard section changed; push blocked")
            return 1
        if a.hook:
            hits = scan_push(g, a.repo, sys.stdin.read().splitlines())
        elif a.range:
            base, head = a.range.split("..", 1)
            hits = scan_committed(g, a.repo, base, head)
        else:
            text = pathlib.Path(a.file).read_text(encoding="utf-8")
            hits = classify(g, TextRules(g).scan(f"file:{pathlib.Path(a.file).name}", text, "prose"))
        for h in blocking(hits):
            print(f"guard: block {h.rule} {h.where}")
        warns = new_warnings(hits)
        for h in warns:
            print(f"guard: new warning {h.rule} {h.where}")
        s = summary(hits)
        print("guard:", ", ".join(f"{r}/{c}={n}" for (r, c), n in s.items()) or "no hits")
        if len(warns) > g["new_warn_budget"]:
            print("guard: new warnings over budget")
            return 1
        return 1 if blocking(hits) else 0
    except Exception as exc:          # fail closed
        print(f"guard: internal error ({type(exc).__name__}); push blocked")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
