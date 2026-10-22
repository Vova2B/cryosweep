# Change fragments

Each pull request that changes behaviour, output or tooling adds one file here,
`docs/changes/<slug>.md`, named after its branch (`feat/tools-keyed-real-data-gate` →
`tools-keyed-real-data-gate.md`). At release the fragments are folded into `CHANGELOG.md` and
deleted. One fragment per pull request means parallel pull requests never conflict over the
changelog's text.

A fragment uses the headings that apply, in this order, and omits the rest:

```markdown
# <one-line title>

## Added
## Changed
## Fixed
## Known issues
```

- **Added**: new options, fields, columns, files, flags or tools.
- **Changed**: anything that moves an existing number, default, format or rule. Say what
  moves and by how much in relative or σ terms; never quote a value from a measurement file
  that is not distributed.
- **Fixed**: defects, with the KNOWN-ISSUES number where there is one.
- **Known issues**: what this change knowingly leaves open.
