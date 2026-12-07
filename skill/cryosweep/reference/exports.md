# Exported CSVs

Linked from [SKILL.md](../SKILL.md).

## VSM M(H)-only export

A VSM file with field loops but no M(T) ramp analyzes `ok` with `data.fit = null`. Its
`<stem>.points.csv` holds the loops — columns `loop_index`, `temperature (K)` (the loop
setpoint), `field (Oe)`, `moment_per_fu (mu_B/f.u.)`, rows in measurement order — and
`fit_params.csv` / `derived.csv` are header-only (no fit ran; do not read them as empty fits).

## Exported CSVs can carry a leading `#` comment block — read with `comment='#'`

Whenever an export has run-level warnings (any probe since 0.8.0; Hall only before), every value-bearing CSV (not `capabilities.csv`) opens
with those warnings as `#`-prefixed lines before the header row (a sibling `<stem>.warnings.txt`
carries the same text without the `#`). The one-line fix, always safe to apply:

```python
pandas.read_csv(path, comment="#")
```

Skip it and a naive `pandas.read_csv(path)` does NOT silently return a plausible-looking
DataFrame with an extra row — it either raises `ParserError` (measured on a real export:
`"Expected 3 fields in line 3, saw 26"`) or, on files where pandas' implicit-index heuristic
takes the other branch, returns a single column whose NAME is the remedy sentence itself
(`csv.DictReader` does the same: its first key is that sentence). **This is a deliberate fix** —
before the comment block opened with a short comma-free marker line, a naive read was measured
returning a 10×3 DataFrame of nonsense and raising nothing at all, because the warning prose
contains commas and pandas split the header line into three plausible-looking columns. Either
way — before or after — `numpy.loadtxt`, Origin and gnuplot already honour `#` and need no
change; only a naive comma-splitting reader is at risk, and it is now loud rather than silently
wrong. This matters most here because an agent parsing a Hall CSV unattended has no human
looking at the DataFrame to notice a bad shape — check for a `#`-prefixed first line before
trusting one.
