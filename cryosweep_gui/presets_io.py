from __future__ import annotations
import pathlib


def default_store_path() -> pathlib.Path:
    """Home-dir config file for the plot presets, style schema 4 (consolidation S1).

    A NEW file, not the schema-3 one: older builds on the same machine (installed exe, other
    checkouts) keep reading and autosaving ~/.cryosweep_plot_presets.json, and an old reader
    would silently drop or misdraw the schema-4 values (mr_layout, raw_style, paired, even+raw).
    This version seeds itself ONCE from the schema-3 file (alias-migrated on load) and never
    writes that file again."""
    return pathlib.Path.home() / ".cryosweep_plot_presets.v4.json"


def previous_store_path() -> pathlib.Path:
    """The schema <= 3 store (0.7.x .. 0.8.0 pre-consolidation). READ-ONLY, one-way, like
    legacy_store_path: read only while the v4 file is absent, never written or deleted.
    Resolve it as a module attribute so tests can monkeypatch it and stay hermetic."""
    return pathlib.Path.home() / ".cryosweep_plot_presets.json"


def legacy_store_path() -> pathlib.Path:
    """The pre-rename store. READ-ONLY, one-way: existing users keep their presets across the
    rename, but nothing ever writes or deletes this file — the first save goes to the new path.
    Resolve it as a module attribute (`presets_io.legacy_store_path()`), never by importing the
    function into a local name, so tests can monkeypatch it and stay hermetic."""
    return pathlib.Path.home() / ".ppms_v2_plot_presets.json"


def seed_source(new: pathlib.Path) -> pathlib.Path:
    """Where the store is read from when the GUI starts: the v4 file if it exists, else the
    schema-3 file, else the pre-rename file, else `new` (absent: an empty store). The caller
    keeps WRITING to `new` only. Each older path is consulted only while every newer one is
    absent (a hermetic GUI suite must never reach the developer's real files)."""
    if new.exists():
        return new
    prev = previous_store_path()
    if prev.exists():
        return prev
    legacy = legacy_store_path()
    if legacy.exists():
        return legacy
    return new
