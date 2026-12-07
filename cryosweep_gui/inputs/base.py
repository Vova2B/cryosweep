from __future__ import annotations
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QLabel, QLineEdit, QComboBox, QCheckBox,
                               QAbstractSpinBox)
from cryosweep_gui.widgets import parse_number, parse_hc_map, mark_invalid   # noqa: F401  (re-exported)

# probe key -> InputPanel subclass; populated by inputs.vsm etc. via register_panel()
INPUT_PANELS: dict[str, type] = {}

def opt_float(text: str):
    """Parse a QLineEdit string to float, or None if blank/non-numeric (never raises).
    Lenient on purpose: build_* read through it, and InputPanel.validate() -- which the tab
    runs before any analysis -- is what refuses an unparseable box."""
    try:
        return parse_number(text)
    except ValueError:
        return None

# validation rules: (QLineEdit, GUI label, kind)
#   "pos"     a number > 0           (mass, molar mass, geometry, N atoms)
#   "nonneg"  a number >= 0          (temperature window ends)
#   "channel" a whole number >= 1    (bridge channel)
#   "skip"    "auto" or a whole number >= 0
#   "hcmap"   "T:HC; T:HC" (temperature -> field, both >= 0)
_KIND_TEXT = {"pos": "must be > 0", "nonneg": "must be ≥ 0",
              "channel": "must be a whole number ≥ 1",
              "skip": "must be 'auto' or a whole number ≥ 0",
              "hcmap": "must be T:H_c pairs, e.g. 150:0.2; 200:0.25 (tesla)"}


def _check(text: str, kind: str):
    """(value, None) when *text* satisfies *kind*, else (None, reason). Blank is valid."""
    t = (text or "").strip()
    if kind == "hcmap":
        try:
            return parse_hc_map(t), None
        except ValueError:
            return None, _KIND_TEXT[kind]
    if kind == "skip" and t.lower() == "auto":
        return "auto", None
    try:
        v = parse_number(t)
    except ValueError:
        return None, "is not a number" if kind not in ("channel", "skip") else _KIND_TEXT[kind]
    if v is None:
        return None, None
    ok = {"pos": v > 0, "nonneg": v >= 0,
          "channel": v >= 1 and v == int(v),
          "skip": v >= 0 and v == int(v)}[kind]
    return (v, None) if ok else (None, _KIND_TEXT[kind])

def register_panel(probe_key: str, cls: type) -> None:
    INPUT_PANELS[probe_key] = cls

def _widget_value(w):
    """The value a user commits in *w* (compared to decide whether a commit changed it)."""
    if isinstance(w, QCheckBox):
        return w.isChecked()
    if isinstance(w, QComboBox):
        return w.currentText()
    if isinstance(w, QAbstractSpinBox):
        return w.text()
    return w.text()


class InputPanel(QWidget):
    """Base: contributes nothing. Subclasses add widgets and override build_*().

    GUI review U3e (owner decision Q7a): every input refits when the user LEAVES it. One
    mechanism for every panel: `wire_auto_refit` connects each input's user-only commit
    signal (QLineEdit/spin box editingFinished, QComboBox activated, QCheckBox clicked --
    never the programmatic textChanged/toggled/currentIndexChanged, which set_state and
    absorb_result fire) to a value check against `snapshot_inputs`, and emits
    `inputs_committed` only when the left field's value really changed. The tab coalesces
    those into one refit. `refit_requested` stays the EXPLICIT refit (buttons)."""
    inputs_committed = Signal()

    def __init__(self, probe_key: str):
        super().__init__()
        self.probe_key = probe_key
        self._layout = QVBoxLayout(self)
        self._input_snapshot: dict = {}
        self._auto_wired = False

    # ---- U3e: leave-field refit ----
    def cache_key_overrides(self, overrides: dict) -> dict:
        """The overrides that decide whether a tab switch needs a NEW analysis. A panel
        drops inputs that only an explicit button may act on (see HCInputPanel)."""
        return overrides

    def auto_refit_exclude(self) -> list:
        """Inputs that must NOT refit when left (a panel's own explicit-button inputs)."""
        return []

    def auto_refit_widgets(self) -> list:
        """Every user input of this panel that refits on leave."""
        skip = {id(w) for w in self.auto_refit_exclude()}
        out = []
        for w in self.findChildren(QWidget):
            if not isinstance(w, (QLineEdit, QComboBox, QCheckBox, QAbstractSpinBox)):
                continue
            # a spin box's / editable combo's inner line edit is part of that widget
            if isinstance(w, QLineEdit) and isinstance(w.parent(), (QAbstractSpinBox, QComboBox)):
                continue
            if id(w) not in skip:
                out.append(w)
        return out

    def wire_auto_refit(self) -> None:
        """Connect every auto_refit_widgets() input once (idempotent)."""
        if self._auto_wired:
            return
        self._auto_wired = True
        for w in self.auto_refit_widgets():
            fire = (lambda *_a, _w=w: self._on_input_left(_w))
            if isinstance(w, QCheckBox):
                w.clicked.connect(fire)
            elif isinstance(w, QComboBox):
                w.activated.connect(fire)
            else:
                w.editingFinished.connect(fire)
        self.snapshot_inputs()

    def snapshot_inputs(self) -> None:
        """Take the current input values as the 'analysed' baseline."""
        self._input_snapshot = {id(w): _widget_value(w) for w in self.auto_refit_widgets()}

    def _on_input_left(self, w) -> None:
        v = _widget_value(w)
        if self._input_snapshot.get(id(w), object()) == v:
            return                               # left unchanged: no refit storm
        self._input_snapshot[id(w)] = v
        self.inputs_committed.emit()

    def build_overrides(self) -> dict:
        """RunConfig.load(**overrides) fragments. Nested sub-configs as nested dicts
        (e.g. {"geometry": {...}}, {"hall": {...}})."""
        return {}

    def build_header_patch(self) -> dict:
        """RawTable.header field overrides (e.g. {"molar_mass":..., "mass_mg":...})."""
        return {}

    def get_state(self) -> dict:
        """Return a JSON-serialisable dict of the panel's current widget values."""
        return {}

    def set_state(self, state: dict) -> None:
        """Restore widget values from a dict previously returned by get_state()."""
        pass

    def validation_rules(self) -> list:
        """[(QLineEdit, label, kind), ...] -- see _KIND_TEXT for the kinds."""
        return []

    def field_labels(self) -> set[str]:
        """Casefolded labels of the inputs this panel really has (form row labels plus the
        validated boxes), so messages never point at a box that is not here."""
        out = {lbl.casefold() for _w, lbl, _k in self.validation_rules()}
        out |= {l.text().strip().casefold() for l in self.findChildren(QLabel) if l.text().strip()}
        return out

    def cross_checks(self, values: dict) -> list:
        """Rules spanning several boxes, given {label: parsed value}. [(edit, message)]."""
        return []

    def validate(self, mark: bool = True) -> list:
        """[(QLineEdit, message), ...] for every box whose text is not a valid value, empty
        when all are valid. With *mark*, invalid boxes get a red frame and the reason as a
        tooltip, and valid ones lose a stale mark. Unphysical values (a negative thickness
        or mass, zero atoms) and unparseable text are errors, never silently blank: the
        first flipped the carrier type with status ok, the second made a visibly filled box
        behave as empty (GUI review D5)."""
        errs, values = [], {}
        for edit, label, kind in self.validation_rules():
            v, why = _check(edit.text(), kind)
            if why:
                errs.append((edit, f"{label} {why} (got {edit.text().strip()!r})"))
            values[label] = v
        bad = {id(e) for e, _ in errs}
        errs += [(e, m) for e, m in self.cross_checks(values) if id(e) not in bad]
        if mark:
            msgs = {id(e): m for e, m in errs}
            for edit, _label, _kind in self.validation_rules():
                mark_invalid(edit, msgs.get(id(edit)))
        return errs

    def clear_sample_inputs(self) -> None:
        """Blank every input that describes ONE sample or ONE file (mass, molar mass,
        geometry, channels, fit windows). Called when a new primary file is loaded: a value
        typed for the previous sample must never be applied to the next file's analysis,
        where it would silently override that file's header (GUI review D1). Analysis
        choices (which fits to run, unit preferences) are not sample inputs and stay."""
        pass

class GenericNeedsPanel(InputPanel):
    """Fallback for probes without a bespoke panel (P1): lists the probe's needs[] as a
    read-only hint and contributes no inputs. Bespoke panels arrive in P2/P3."""
    def __init__(self, probe_key: str, needs: list[dict] | None = None):
        super().__init__(probe_key)
        self._needs = needs or []
        self._label = QLabel(self.needs_text())
        self._label.setWordWrap(True)
        self._layout.addWidget(self._label)

    def needs_text(self) -> str:
        keys = ", ".join(n.get("key", "?") for n in self._needs) or "(none)"
        return f"inputs for '{self.probe_key}' arrive in a later phase. needs: {keys}"

def build_panel(probe_key: str, needs: list[dict] | None = None) -> InputPanel:
    cls = INPUT_PANELS.get(probe_key)
    if cls is not None:
        return cls()
    return GenericNeedsPanel(probe_key, needs=needs)
