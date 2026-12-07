"""Per-user GUI settings (window geometry, last export folder).

One accessor so tests can redirect every read and write to a throwaway INI file
(tests/gui/conftest.py patches `app_settings`). Callers must go through the module
attribute -- `settings.app_settings()` -- never a `from ... import app_settings` copy.
"""
from __future__ import annotations

from PySide6.QtCore import QSettings


def app_settings() -> QSettings:
    return QSettings("cryosweep", "cryosweep")
