from __future__ import annotations
import math
from PySide6.QtWidgets import QWidget, QVBoxLayout, QToolButton


def parse_number(text):
    """Parse a typed number. Blank -> None. A single decimal comma is accepted ("0,5" ==
    0.5: the default way to type a decimal on a comma-locale machine). Anything else that
    is not a finite number raises ValueError -- it is never quietly treated as blank, which
    made a visibly filled box behave as empty (GUI review D5)."""
    t = (text or "").strip()
    if not t:
        return None
    if "," in t:
        if t.count(",") > 1 or "." in t:
            raise ValueError(f"not a number: {text!r}")
        t = t.replace(",", ".")
    v = float(t)                                   # raises ValueError on garbage
    if not math.isfinite(v):
        raise ValueError(f"not a finite number: {text!r}")
    return v


def parse_hc_map(text):
    """Parse a per-temperature field list 'T:HC; T:HC' -> {T: HC} (both floats, HC >= 0).
    Blank -> None. Pairs split on ';' when one is present (so a decimal comma can be typed,
    '150:0,2; 200:0,25'), else on ',' -- the CLI's --ahe-hc form '150:0.1,100:0.95'.
    Anything else raises ValueError, never a silent partial map."""
    t = (text or "").strip()
    if not t:
        return None
    out = {}
    for kv in t.split(";" if ";" in t else ","):
        kv = kv.strip()
        if kv.count(":") != 1:
            raise ValueError(f"expected T:HC, got {kv!r}")
        a, b = kv.split(":")
        T, hc = parse_number(a), parse_number(b)
        if T is None or hc is None or T <= 0 or hc < 0:
            raise ValueError(f"expected T > 0 and HC >= 0, got {kv!r}")
        out[T] = hc
    return out


_INVALID_CSS = "QLineEdit { border: 1px solid #b71c1c; background: #ffebee; }"


def mark_invalid(edit, message: str | None) -> None:
    """Mark a QLineEdit invalid (red frame, the reason as its tooltip) or, with None, clear
    the mark and give back the tooltip it had before."""
    if edit.property("_orig_tip") is None:
        edit.setProperty("_orig_tip", edit.toolTip() or "")
    if message:
        edit.setProperty("invalid", True)
        edit.setStyleSheet(_INVALID_CSS)
        edit.setToolTip(message)
    elif edit.property("invalid"):
        edit.setProperty("invalid", False)
        edit.setStyleSheet("")
        edit.setToolTip(edit.property("_orig_tip") or "")


class CollapsibleGroup(QWidget):
    """A titled, borderless-header collapsible section. Callers add rows to `.body_layout`.
    Pure view widget (no analysis coupling); mirrors the AxisStrip pattern in plot_controls.py."""

    def __init__(self, title: str, *, collapsed: bool = True):
        super().__init__()
        self._title = title
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self._toggle = QToolButton()
        self._toggle.setCheckable(True)
        self._toggle.setStyleSheet("QToolButton { border: none; font-weight: bold; }")
        self._toggle.setChecked(not collapsed)
        self._toggle.toggled.connect(self._on_toggle)
        outer.addWidget(self._toggle)
        self._body = QWidget()
        self.body_layout = QVBoxLayout(self._body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._body)
        self._body.setVisible(not collapsed)
        self._sync_text()

    def _on_toggle(self, on: bool):
        self._body.setVisible(on)
        self._sync_text()

    def _sync_text(self):
        arrow = "▾" if self._toggle.isChecked() else "▸"
        self._toggle.setText(f"{arrow} {self._title}")

    def is_collapsed(self) -> bool:
        return not self._toggle.isChecked()

    def set_collapsed(self, collapsed: bool) -> None:
        self._toggle.setChecked(not collapsed)
