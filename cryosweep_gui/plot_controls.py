from __future__ import annotations
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
                             QLineEdit, QPushButton, QLabel, QComboBox, QFormLayout,
                             QCheckBox, QGroupBox, QScrollArea, QDoubleSpinBox, QSpinBox, QToolButton)
from cryosweep_core.plotting.spec import GlobalStyle, PlotLayout, PlotEntry
from cryosweep_core.plotting.sizing import PRESET_NAMES, PRESETS
from cryosweep_core.plotting.stylepreset import STYLE_PRESET_NAMES

_KEY_ROLE = Qt.ItemDataRole.UserRole + 2


class CurveChecklist(QWidget):
    """Scroll-safe, grouped, filterable curve on/off list. Fixed-height -> scrolls (P1)."""
    changed = Signal(list)                           # emits checked keys

    def __init__(self, series):
        super().__init__()
        lay = QVBoxLayout(self)
        bar = QHBoxLayout()
        self._filter = QLineEdit(); self._filter.setPlaceholderText("filter…")
        bar.addWidget(self._filter)
        for txt, fn in (("all", self.select_all), ("none", self.select_none), ("inv", self.invert)):
            b = QPushButton(txt); b.setMaximumWidth(48); b.clicked.connect(fn); bar.addWidget(b)
        lay.addLayout(bar)
        self._list = QListWidget()
        self._list.setMaximumHeight(160)                 # bounded -> scrolls, never collapses
        lay.addWidget(self._list)
        self._filter.textChanged.connect(self.set_filter)
        self._list.itemChanged.connect(lambda *_: self._emit())
        self._populate(series)

    def _populate(self, series):
        self._list.blockSignals(True)
        last_group = object()
        for s in series:
            if s.group and s.group != last_group:
                hdr = QListWidgetItem(f"— {s.group} —")
                hdr.setFlags(Qt.ItemFlag.NoItemFlags)
                self._list.addItem(hdr); last_group = s.group
            it = QListWidgetItem(s.label)
            it.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            it.setCheckState(Qt.CheckState.Checked if s.default_on else Qt.CheckState.Unchecked)
            it.setData(_KEY_ROLE, s.key)
            self._list.addItem(it)
        self._list.blockSignals(False)

    def _items(self):
        out = []
        for i in range(self._list.count()):
            it = self._list.item(i)
            if it.data(_KEY_ROLE) is not None and not it.isHidden():
                out.append(it)
        return out

    def set_filter(self, text):
        text = (text or "").lower()
        header = None
        header_has_visible = False
        for i in range(self._list.count()):
            it = self._list.item(i)
            if it.data(_KEY_ROLE) is None:                 # group header row
                if header is not None:
                    header.setHidden(not header_has_visible)
                header = it
                header_has_visible = False
            else:
                vis = text in it.text().lower()
                it.setHidden(not vis)
                header_has_visible = header_has_visible or vis
        if header is not None:                             # finalize the last group
            header.setHidden(not header_has_visible)

    def checked_keys(self):
        out = []
        for i in range(self._list.count()):
            it = self._list.item(i)
            if it.data(_KEY_ROLE) is not None and it.checkState() == Qt.CheckState.Checked:
                out.append(it.data(_KEY_ROLE))
        return out

    def _all_data_items(self):
        """All checkable items regardless of filter visibility."""
        out = []
        for i in range(self._list.count()):
            it = self._list.item(i)
            if it.data(_KEY_ROLE) is not None:
                out.append(it)
        return out

    def select_all(self):
        """Check all visible (filtered) items."""
        self._list.blockSignals(True)
        for it in self._items():                          # filtered scope only
            it.setCheckState(Qt.CheckState.Checked)
        self._list.blockSignals(False)
        self._emit()

    def select_none(self):
        """Uncheck ALL items (ignores filter) so subsequent select_all is unambiguous."""
        self._list.blockSignals(True)
        for it in self._all_data_items():                 # global scope
            it.setCheckState(Qt.CheckState.Unchecked)
        self._list.blockSignals(False)
        self._emit()

    def invert(self):
        self._list.blockSignals(True)
        for it in self._items():
            it.setCheckState(Qt.CheckState.Unchecked if it.checkState() == Qt.CheckState.Checked
                             else Qt.CheckState.Checked)
        self._list.blockSignals(False)
        self._emit()

    def _emit(self):
        self.changed.emit(self.checked_keys())


class AxisStrip(QWidget):
    """Per-plot axis min/max (apply-on-commit) + x/y scale combos + a curve checklist.
    The form + checklist live in a collapsible body, hidden by default so the canvas
    is visible immediately.
    """
    spec_changed = Signal()
    #: the user opened/closed the "controls" body (GUI review U4c: the owning panel
    #: remembers it so a card rebuild does not re-collapse what the user opened)
    expanded_changed = Signal(bool)

    def __init__(self, series, spec, kind):
        super().__init__()
        self._spec = spec
        self._kind = kind
        outer = QVBoxLayout(self); outer.setContentsMargins(0, 0, 0, 0)
        self._toggle = QToolButton(); self._toggle.setText("▸ controls")
        self._toggle.setCheckable(True); self._toggle.setChecked(False)
        self._toggle.setStyleSheet("QToolButton { border: none; }")
        self._toggle.toggled.connect(self._on_toggle)
        outer.addWidget(self._toggle)
        self._body = QWidget(); lay = QVBoxLayout(self._body)
        form = QFormLayout()
        self._xmin = QLineEdit(); self._xmax = QLineEdit()
        self._ymin = QLineEdit(); self._ymax = QLineEdit()
        # Show the limits the spec already carries (restored from last-used / a preset, or
        # kept across a card rebuild). Empty boxes over a clamped plot hid the limit, and
        # editing any one box then re-read all four and silently dropped it (review D6).
        for e, v in ((self._xmin, spec.xmin), (self._xmax, spec.xmax),
                     (self._ymin, spec.ymin), (self._ymax, spec.ymax)):
            if v is not None:
                e.setText(repr(float(v)))         # repr round-trips exactly on re-read
        for e in (self._xmin, self._xmax, self._ymin, self._ymax):
            e.editingFinished.connect(self._commit_axes)
        xb = QHBoxLayout(); xb.addWidget(self._xmin); xb.addWidget(self._xmax)
        yb = QHBoxLayout(); yb.addWidget(self._ymin); yb.addWidget(self._ymax)
        xw = QWidget(); xw.setLayout(xb); yw = QWidget(); yw.setLayout(yb)
        form.addRow("x min/max", xw); form.addRow("y min/max", yw)
        self._xscale = QComboBox(); self._xscale.addItems(["linear", "log"])
        self._yscale = QComboBox(); self._yscale.addItems(["linear", "log"])
        self._xscale.setCurrentText(spec.xscale or kind.default_xscale)
        self._yscale.setCurrentText(spec.yscale or kind.default_yscale)
        self._xscale.currentTextChanged.connect(self._commit_scale)
        self._yscale.currentTextChanged.connect(self._commit_scale)
        form.addRow("x scale", self._xscale); form.addRow("y scale", self._yscale)
        self._robust_cb = QCheckBox("Robust view")
        rv = spec.robust_view
        # None = the shipped default (off since 2026-11-14), never a hard-coded True
        from cryosweep_core.plotting.spec import GlobalStyle as _GS
        self._robust_cb.setChecked(_GS.model_fields["robust_view"].default
                                   if rv is None else bool(rv))
        self._robust_cb.toggled.connect(self._commit_robust)
        form.addRow("", self._robust_cb)
        # per-plot EXPORT size override (0 = "auto" -> GlobalStyle width/height)
        self._w_mm = QDoubleSpinBox(); self._h_mm = QDoubleSpinBox()
        for sb, val in ((self._w_mm, spec.width_mm), (self._h_mm, spec.height_mm)):
            sb.setRange(0.0, 1000.0); sb.setDecimals(1)
            sb.setSpecialValueText("auto")
            sb.setValue(val if val is not None else 0.0)
            sb.editingFinished.connect(self._commit_mm)
        mm_row = QHBoxLayout(); mm_row.addWidget(self._w_mm); mm_row.addWidget(self._h_mm)
        mmw = QWidget(); mmw.setLayout(mm_row)
        form.addRow("export W/H mm", mmw)
        lay.addLayout(form)
        self.checklist = CurveChecklist(series)
        self.checklist.changed.connect(self._commit_curves)
        lay.addWidget(self.checklist)
        if kind.key == "resistivity_rho_t2":
            fit_row = QHBoxLayout()
            self._fit_linear_cb = QCheckBox("βT² fit")
            self._fit_power_cb = QCheckBox("power-law fit")
            fl = spec.fit_lines
            self._fit_linear_cb.setChecked(fl is None or "linear" in fl)
            self._fit_power_cb.setChecked(fl is None or "power_law" in fl)
            self._fit_linear_cb.toggled.connect(self._commit_fit_lines)
            self._fit_power_cb.toggled.connect(self._commit_fit_lines)
            fit_row.addWidget(self._fit_linear_cb); fit_row.addWidget(self._fit_power_cb)
            fw = QWidget(); fw.setLayout(fit_row); lay.addWidget(fw)
        if kind.key == "cp_over_t":
            from cryosweep_core.fitting.heat_capacity import (LOWT_MODEL_KEYS,
                                                              LOWT_MODEL_LABELS)
            lowt_row = QHBoxLayout(); self._lowt_cbs = {}
            fl = spec.fit_lines
            for key in LOWT_MODEL_KEYS:
                cb = QCheckBox(LOWT_MODEL_LABELS[key]); cb.setChecked(fl is None or key in fl)
                cb.toggled.connect(self._commit_lowt_fit_lines)
                self._lowt_cbs[key] = cb; lowt_row.addWidget(cb)
            lw = QWidget(); lw.setLayout(lowt_row); lay.addWidget(lw)
        if kind.key == "cp_vs_t":
            model_row = QHBoxLayout()
            self._model_cb = QCheckBox("Debye-Einstein model")
            self._model_cb.setChecked(spec.fit_line)
            self._model_cb.toggled.connect(self.set_model_visible)
            model_row.addWidget(self._model_cb)
            mw = QWidget(); mw.setLayout(model_row); lay.addWidget(mw)
        if kind.key == "hc_lowt_multifield":
            # Model keys/labels and the model@field key spelling are single-sourced —
            # this strip once retyped all three and a rounding drift dropped every fit line.
            from cryosweep_core.fitting.heat_capacity import (LOWT_MODEL_KEYS,
                                                              LOWT_MODEL_LABELS)
            from cryosweep_core.plotting.catalog import (lowt_fit_key,
                                                         lowt_token_from_series_key)
            models = LOWT_MODEL_KEYS
            _mk_labels = LOWT_MODEL_LABELS
            # Key the checkboxes off the Series KEY's raw field ("mf:<field_oe:g>"), the
            # SAME value the renderer puts after '@' in its model@field fit keys. The old
            # `group.split()[0]` read the DISPLAY tag, which matched only while the tag
            # printed the raw median — the #14/#7 display rounding ("50 kOe") broke every
            # derived key and unchecking one box silently dropped ALL fit lines. The
            # display tag survives as the caption only.
            fields = sorted({(lowt_token_from_series_key(s.key), s.group) for s in series})
            fl = spec.fit_lines
            self._mf_fit_cbs = {}
            mf_row = QHBoxLayout()
            for fnum, ftag in fields:
                for mk in models:
                    lkey = lowt_fit_key(mk, fnum)
                    cb = QCheckBox(f"{_mk_labels[mk]} @ {ftag}"); cb.setChecked(fl is None or lkey in fl)
                    cb.toggled.connect(self._commit_mf_fit_lines)
                    self._mf_fit_cbs[lkey] = cb; mf_row.addWidget(cb)
            mw = QWidget(); mw.setLayout(mf_row); lay.addWidget(mw)
        from cryosweep_core.plotting.render import _TTO_BAND_KINDS, _SHADE_KINDS
        if kind.key in _TTO_BAND_KINDS:
            # I6: PlotSpec.error_band is default-OFF, so without a control it is a feature no
            # user can reach. Same per-plot boolean idiom as cp_vs_t's model checkbox.
            band_row = QHBoxLayout()
            self._error_band_cb = QCheckBox("Error band")
            self._error_band_cb.setChecked(bool(spec.error_band))
            self._error_band_cb.toggled.connect(self.set_error_band)
            band_row.addWidget(self._error_band_cb)
            bw = QWidget(); bw.setLayout(band_row); lay.addWidget(bw)
        if kind.key in _SHADE_KINDS:
            # fit_window_shade is default-OFF too (owner 2026-09-05) — same reachability
            # rule as error_band: a default-OFF spec field needs a control.
            shade_row = QHBoxLayout()
            self._fit_shade_cb = QCheckBox("Fit-window shade")
            self._fit_shade_cb.setChecked(bool(spec.fit_window_shade))
            self._fit_shade_cb.toggled.connect(self.set_fit_window_shade)
            shade_row.addWidget(self._fit_shade_cb)
            sw = QWidget(); sw.setLayout(shade_row); lay.addWidget(sw)
        self.figure_options = self._build_figure_options(spec, kind)
        if self.figure_options is not None:
            lay.addWidget(self.figure_options)
        self._body.setVisible(False)            # collapsed by default -> canvas shows first
        outer.addWidget(self._body)

    # ---- D6 (consolidation stage C): the per-plot "Figure options" group ----------------
    def _build_figure_options(self, spec, kind):
        """The figure options a user sets per plot, one row each, shown only on the kinds
        that read them (OPTIONS kinds -- the same gate as the rows above). Expert analysis
        switches (config.*) stay out. Writes PlotSpec fields and re-renders, like the rows
        above; an option a figure ignores is named on the card (D4)."""
        from cryosweep_core.plotting import options as _O

        def has(name):
            return _O.applies(_O.BY_NAME[name], kind.key, kind.probe)
        box = QGroupBox("Figure options")
        box.setObjectName("figure_options")
        form = QFormLayout(box)
        self._fo = {}

        def combo(name, items, value, label):
            cb = QComboBox(); cb.addItems(items)
            cb.setCurrentText(value if value in items else items[0])
            cb.currentTextChanged.connect(lambda t, n=name: self._fo_set(n, t))
            form.addRow(label, cb); self._fo[name] = cb
        if has("spec.mr_parts"):
            # Kohler draws the even part only (every other part is declined)
            parts = (["auto", "even"] if kind.key == "resistivity_kohler"
                     else ["auto", "even", "raw", "odd", "even+raw"])
            combo("mr_parts", parts, spec.mr_parts or "auto", "MR parts")
        if has("spec.raw_style"):
            combo("raw_style", ["auto", "lines", "markers"], spec.raw_style or "auto",
                  "Raw loop style")
        if has("spec.mr_display"):
            combo("mr_display", ["auto", "mirrored", "measured", "paired", "half",
                                 "both_pairs"], spec.mr_display or "auto", "MR display")
        if has("spec.mr_layout"):
            combo("mr_layout", ["single", "stacked"], spec.mr_layout or "single", "MR layout")
        if has("spec.split_t_K"):
            sp = QDoubleSpinBox(); sp.setRange(0.0, 1000.0); sp.setDecimals(1)
            sp.setSpecialValueText("off"); sp.setSuffix(" K")
            sp.setValue(spec.split_t_K or 0.0)
            sp.editingFinished.connect(lambda: self._fo_set("split_t_K", self._fo["split_t_K"].value()))
            form.addRow("Split at T", sp); self._fo["split_t_K"] = sp
        if has("spec.mr_loops_T"):
            e = QLineEdit(); e.setPlaceholderText("LO:HI  (K, empty = every loop)")
            if spec.mr_loops_T is not None:
                e.setText(f"{spec.mr_loops_T[0]:g}:{spec.mr_loops_T[1]:g}")
            e.editingFinished.connect(lambda: self._fo_text("mr_loops_T"))
            form.addRow("Loops held at T", e); self._fo["mr_loops_T"] = e
            x = QLineEdit(); x.setPlaceholderText("I,J,...  (0-based)")
            if spec.mr_exclude_loops:
                x.setText(",".join(str(i) for i in spec.mr_exclude_loops))
            x.editingFinished.connect(lambda: self._fo_text("mr_exclude_loops"))
            form.addRow("Exclude loops", x); self._fo["mr_exclude_loops"] = x
        if has("spec.field_grid"):
            g = QLineEdit(); g.setPlaceholderText("BMAX:STEP,...  (T, empty = every reading)")
            if spec.field_grid:
                g.setText(",".join(f"{a:g}:{b:g}" for a, b in spec.field_grid))
            g.editingFinished.connect(lambda: self._fo_text("field_grid"))
            form.addRow("Field grid", g); self._fo["field_grid"] = g
        th = QSpinBox(); th.setRange(0, 1000); th.setSpecialValueText("every marker")
        th.setValue(spec.thin or 0)
        th.valueChanged.connect(lambda v: self._fo_set("thin", v if v >= 2 else None))
        form.addRow("Thin markers (every N)", th); self._fo["thin"] = th
        combo("axes_from_zero", ["off", "y", "x", "xy"], spec.axes_from_zero or "off",
              "Axes from zero")
        row = QHBoxLayout()
        flags = [("fit_line", "Fit lines", bool(spec.fit_line))]
        if has("spec.loop_lines_only"):
            flags.append(("loop_lines_only", "Lines only", bool(spec.loop_lines_only)))
        if has("spec.annotation"):
            flags.append(("annotation", "Value block", bool(spec.annotation)))
        for name, label, on in flags:
            c = QCheckBox(label); c.setChecked(on)
            c.toggled.connect(lambda v, n=name: self._fo_set(n, bool(v)))
            row.addWidget(c); self._fo[name] = c
        rw = QWidget(); rw.setLayout(row)
        form.addRow("", rw)
        combo("legend_on", ["style", "on", "off"],
              {None: "style", True: "on", False: "off"}[spec.legend_on], "Legend")
        t = QLineEdit(); t.setPlaceholderText("(none)")
        if spec.title:
            t.setText(spec.title)
        t.editingFinished.connect(lambda: self._fo_text("title"))
        form.addRow("Title", t); self._fo["title"] = t
        return box

    def _fo_set(self, name, value):
        if name in ("mr_parts", "raw_style", "mr_display") and value == "auto":
            value = None
        elif name == "axes_from_zero" and value == "off":
            value = None
        elif name == "legend_on":
            value = {"style": None, "on": True, "off": False}[value]
        elif name == "split_t_K":
            value = float(value) if value and value > 0 else None
        setattr(self._spec, name, value)
        self.spec_changed.emit()

    def _fo_text(self, name):
        """A text field: parsed, or marked and left unchanged (never a silent clear)."""
        from cryosweep_gui.widgets import mark_invalid
        e = self._fo[name]
        txt = e.text().strip()
        try:
            if name == "title":
                value = txt or None
            elif not txt:
                value = None
            elif name == "mr_loops_T":
                lo, _sep, hi = txt.partition(":")
                value = (float(lo), float(hi))
            elif name == "mr_exclude_loops":
                value = [int(v) for v in txt.split(",") if v.strip()]
            else:                                          # field_grid
                from cryosweep_core.plotting.fieldgrid import parse_field_grid
                value = parse_field_grid(txt)
        except ValueError as err:
            mark_invalid(e, f"{name}: {err}")
            return
        mark_invalid(e, None)
        setattr(self._spec, name, value)
        self.spec_changed.emit()

    def _on_toggle(self, on):
        self._body.setVisible(on)
        self._toggle.setText("▾ controls" if on else "▸ controls")
        self.expanded_changed.emit(on)

    def is_expanded(self) -> bool:
        return self._toggle.isChecked()

    def set_expanded(self, on: bool) -> None:
        """Programmatic open/close (restoring a remembered state); emits no expanded_changed."""
        self._toggle.blockSignals(True)
        self._toggle.setChecked(on)
        self._toggle.blockSignals(False)
        self._body.setVisible(on)
        self._toggle.setText("▾ controls" if on else "▸ controls")

    def _commit_axes(self):
        """A box with unparseable text is marked and leaves its limit unchanged; it is not
        treated as blank (which used to clear the limit while the text stayed visible)."""
        from cryosweep_gui.widgets import parse_number, mark_invalid
        for edit, attr in ((self._xmin, "xmin"), (self._xmax, "xmax"),
                           (self._ymin, "ymin"), (self._ymax, "ymax")):
            try:
                v = parse_number(edit.text())
            except ValueError:
                mark_invalid(edit, f"{attr}: not a number — limit not applied")
                continue
            mark_invalid(edit, None)
            setattr(self._spec, attr, v)
        self.spec_changed.emit()

    def _commit_scale(self, *_):
        self._spec.xscale = self._xscale.currentText()
        self._spec.yscale = self._yscale.currentText()
        self.spec_changed.emit()

    def _commit_robust(self, on):
        self._spec.robust_view = bool(on)
        self.spec_changed.emit()

    def _commit_mm(self):
        w = self._w_mm.value(); h = self._h_mm.value()
        self._spec.width_mm = w if w > 0 else None
        self._spec.height_mm = h if h > 0 else None
        self.spec_changed.emit()

    def _commit_curves(self, keys):
        self._spec.curves = list(keys)
        self.spec_changed.emit()

    def _commit_fit_lines(self):
        wanted = []
        if self._fit_linear_cb.isChecked():
            wanted.append("linear")
        if self._fit_power_cb.isChecked():
            wanted.append("power_law")
        self._spec.fit_lines = tuple(wanted)
        self.spec_changed.emit()

    def _commit_lowt_fit_lines(self):
        wanted = tuple(k for k, cb in self._lowt_cbs.items() if cb.isChecked())
        self._spec.fit_lines = wanted
        self.spec_changed.emit()

    def _commit_mf_fit_lines(self):
        wanted = tuple(k for k, cb in self._mf_fit_cbs.items() if cb.isChecked())
        self._spec.fit_lines = wanted
        self.spec_changed.emit()

    def set_model_visible(self, on):
        self._spec.fit_line = bool(on)
        self.spec_changed.emit()

    def set_error_band(self, on):
        self._spec.error_band = bool(on)
        self.spec_changed.emit()

    def set_fit_window_shade(self, on):
        self._spec.fit_window_shade = bool(on)
        self.spec_changed.emit()

    def set_axis(self, xmin=None, xmax=None, ymin=None, ymax=None):
        for e, v in ((self._xmin, xmin), (self._xmax, xmax), (self._ymin, ymin), (self._ymax, ymax)):
            if v is not None:
                e.setText(repr(v))
        self._commit_axes()

    def yscale_value(self): return self._yscale.currentText()


def _parse_channel_labels(text: str) -> dict:
    """"1=name; 2=other" -> {1: "name", 2: "other"}. Malformed items are skipped."""
    out = {}
    for item in (text or "").split(";"):
        n, sep, name = item.partition("=")
        if sep and n.strip().isdigit() and name.strip():
            out[int(n.strip())] = name.strip()
    return out


def _fmt_channel_labels(labels) -> str:
    return "; ".join(f"{k}={v}" for k, v in sorted((labels or {}).items()))


class PlotControlsPanel(QWidget):
    """Left-column panel: plot kind on/off checkboxes + global styling controls.

    Wrapped in a QScrollArea so it never overflows vertically (P2).
    """
    layout_changed = Signal(PlotLayout)
    style_changed = Signal(GlobalStyle)

    def __init__(self, registry):
        super().__init__()
        self._registry = registry
        self.style = GlobalStyle()
        self._result = None
        self._probe = None
        self._boxes: dict[str, QCheckBox] = {}
        self._busy = False          # guard against toggled→set_kind_enabled recursion

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        host = QWidget()
        self._col = QVBoxLayout(host)
        self._col.setContentsMargins(4, 4, 4, 4)

        self._plots_box = QGroupBox("Plots")
        self._plots_lay = QVBoxLayout(self._plots_box)
        self._col.addWidget(self._plots_box)
        self._col.addWidget(self._build_styling())
        self._col.addWidget(self._build_journal_frame())
        self._col.addWidget(self._build_bins())
        self._col.addStretch(1)

        scroll.setWidget(host)
        outer.addWidget(scroll)

    # ------------------------------------------------------------------ styling

    def _auto_spin(self, hi=72.0):
        sb = QDoubleSpinBox(); sb.setRange(0.0, hi); sb.setSpecialValueText("auto"); sb.setValue(0.0)
        return sb

    def _build_styling(self):
        box = QGroupBox("Styling")
        form = QFormLayout(box)
        self._marker = QComboBox(); self._marker.addItems(["o", "s", "^", "d", "x", "+"])
        self._marker.setCurrentText(self.style.marker); self._marker.currentTextChanged.connect(self.set_marker)
        self._family = QComboBox()
        self._family.addItems(["(default)", "DejaVu Sans", "sans-serif", "serif", "Arial", "Times New Roman"])
        self._family.currentTextChanged.connect(self._set_family)
        self._font = QDoubleSpinBox(); self._font.setRange(4, 24); self._font.setValue(self.style.font_pt)
        self._font.valueChanged.connect(self._set_font)
        # "auto" (0) = the style role sizes the markers (open 5 pt T-dep, 4 pt sparse sweeps);
        # a number is one absolute size for every series (O6i G4, owner B3a)
        self._msize = self._auto_spin(hi=20.0); self._msize.setValue(self.style.marker_size or 0.0)
        self._msize.setToolTip("auto: each plot role picks its marker size; a number applies to every series")
        self._msize.valueChanged.connect(self._set_msize)
        # marker fill (O6i G3): auto = the role/renderer decides; a meaning-carrying hollow
        # (not identifiable, fallback estimator) is never overridden
        self._mfill = QComboBox(); self._mfill.addItems(["auto", "open", "filled"])
        self._mfill.setCurrentText(self.style.marker_fill or "auto")
        self._mfill.setToolTip("auto: each plot role picks open/filled; hollow points that flag something stay hollow")
        self._mfill.currentTextChanged.connect(self._set_mfill)
        # three states (O6i G1): partially checked = auto (the style role decides: lines on
        # loops and sparse sweeps, none on T-dep points); checked/unchecked = forced on/off.
        # The label names the state (verifier UX note): "connect points: auto|on|off"
        self._connect_lines = QCheckBox("connect points: auto"); self._connect_lines.setTristate(True)
        self._connect_lines.setToolTip("auto (partial): each plot role decides; on: always; off: never")
        self._set_tristate(self._connect_lines, self.style.connect_lines)
        self._connect_lines.stateChanged.connect(self._on_connect_state)
        self._lwidth = QDoubleSpinBox(); self._lwidth.setRange(0.2, 8); self._lwidth.setValue(self.style.line_width)
        self._lwidth.valueChanged.connect(self._set_lwidth)
        self._label_sz = self._auto_spin(); self._label_sz.valueChanged.connect(self._set_label_sz)
        self._title_sz = self._auto_spin(); self._title_sz.valueChanged.connect(self._set_title_sz)
        self._tick_sz = self._auto_spin(); self._tick_sz.valueChanged.connect(self._set_tick_sz)
        self._legend_sz = self._auto_spin(); self._legend_sz.valueChanged.connect(self._set_legend_sz)
        self._w_mm = QDoubleSpinBox(); self._w_mm.setRange(20, 400); self._w_mm.setValue(self.style.width_mm)
        self._w_mm.valueChanged.connect(self._set_w)
        self._h_mm = QDoubleSpinBox(); self._h_mm.setRange(20, 400); self._h_mm.setValue(self.style.height_mm)
        self._h_mm.valueChanged.connect(self._set_h)
        # figure request 5: a size preset fixes the font and the panel box; "custom" = Width/Height.
        # "equal panel size" = panel mode: every panel is the same size and the canvas is
        # derived from it (W/H then do not apply and are read-only).
        self._size_preset = QComboBox(); self._size_preset.addItems(list(PRESET_NAMES))
        self._size_preset.setCurrentText(self.style.size_preset)
        self._size_preset.setToolTip("paper-1col / paper-2col / report: 9 pt, 66x50 mm panels; "
                                     "slide: 16 pt, 120x80 mm; custom: Width/Height below")
        self._size_preset.currentTextChanged.connect(self._set_size_preset)
        # D1: a named style preset; "default" = today's look (plotting/stylepreset.py)
        self._style_preset = QComboBox(); self._style_preset.addItems(list(STYLE_PRESET_NAMES))
        self._style_preset.setCurrentText(self.style.style_preset)
        self._style_preset.setToolTip("project: Okabe-Ito + legend for <= 7 curves (viridis + "
                                      "colour bar above), no minor ticks, open markers, 0.8 "
                                      "lines, field in T, field grid, whole-kelvin legend; a "
                                      "setting you changed keeps your value")
        self._style_preset.currentTextChanged.connect(self._set_style_preset)
        self._equal_panel = QCheckBox("equal panel size")
        self._equal_panel.setToolTip("every data panel the same size; the canvas grows for "
                                     "legends and twin axes (a preset always does this)")
        self._equal_panel.toggled.connect(self._set_equal_panel)
        self._sync_size_widgets()
        self._dpi = QSpinBox(); self._dpi.setRange(50, 1200); self._dpi.setValue(self.style.dpi)
        self._dpi.valueChanged.connect(self._set_dpi)
        self._edge_color = QComboBox(); self._edge_color.addItems(["(default)", "black", "white", "gray", "red", "blue"])
        self._edge_color.currentTextChanged.connect(self._set_edge_color)
        self._edge_w = self._auto_spin(hi=8.0); self._edge_w.valueChanged.connect(self._set_edge_w)
        self._color = QComboBox(); self._color.addItems(["(auto)", "black", "red", "blue", "green", "orange", "purple"])
        self._color.currentTextChanged.connect(self._set_color)
        self._cmap = QComboBox()
        self._cmap.addItems(["(none)", "viridis", "plasma", "inferno", "magma", "cividis", "coolwarm"])
        self._cmap.currentTextChanged.connect(self._set_cmap)
        self._cmap_rev = QCheckBox("reverse"); self._cmap_rev.toggled.connect(self._set_cmap_rev)
        self._reset_btn = QPushButton("Reset styling"); self._reset_btn.clicked.connect(self._reset_styling)
        for label, w in (("Marker", self._marker), ("Font family", self._family), ("Font pt", self._font),
                         ("Marker size", self._msize), ("Marker fill", self._mfill), ("", self._connect_lines), ("Line width", self._lwidth),
                         ("Label size", self._label_sz), ("Title size", self._title_sz),
                         ("Tick size", self._tick_sz), ("Legend size", self._legend_sz),
                         ("Style preset", self._style_preset),
                         ("Figure size", self._size_preset), ("", self._equal_panel),
                         ("Width mm", self._w_mm), ("Height mm", self._h_mm), ("DPI", self._dpi),
                         ("Edge colour", self._edge_color), ("Edge width", self._edge_w),
                         ("Colour", self._color), ("Colormap", self._cmap)):
            form.addRow(label, w)
        form.addRow("", self._cmap_rev)
        form.addRow("", self._reset_btn)
        return box

    def _build_journal_frame(self):
        """Collapsible group exposing the 15 PQ-1 GlobalStyle journal knobs (global)."""
        box = QGroupBox("Journal frame")
        box.setCheckable(True)
        box.setChecked(False)                       # collapsed by default
        outer = QVBoxLayout(box)
        self._journal_content = QWidget()
        form = QFormLayout(self._journal_content)
        s = self.style

        def _hdr(text):
            lbl = QLabel(text)
            lbl.setStyleSheet("font-weight:bold; color:#666;")
            form.addRow(lbl)

        # --- Frame & ticks ---
        _hdr("Frame & ticks")
        self._spine_w = self._auto_spin(hi=8.0)
        self._spine_w.setValue(s.spine_width if s.spine_width is not None else 0.0)
        self._spine_w.valueChanged.connect(self._set_spine_width)
        self._tick_dir = QComboBox(); self._tick_dir.addItems(["in", "out", "inout"])
        self._tick_dir.setCurrentText(s.tick_direction)
        self._tick_dir.currentTextChanged.connect(self._set_tick_direction)
        self._minor_ticks = QCheckBox("minor ticks"); self._minor_ticks.setChecked(s.minor_ticks)
        self._minor_ticks.toggled.connect(self._set_minor_ticks)
        self._ticks_top = QCheckBox("ticks top"); self._ticks_top.setChecked(s.ticks_top)
        self._ticks_top.toggled.connect(self._set_ticks_top)
        self._ticks_right = QCheckBox("ticks right"); self._ticks_right.setChecked(s.ticks_right)
        self._ticks_right.toggled.connect(self._set_ticks_right)
        form.addRow("Spine width", self._spine_w)
        form.addRow("Tick dir", self._tick_dir)
        form.addRow("", self._minor_ticks)
        form.addRow("", self._ticks_top)
        form.addRow("", self._ticks_right)

        # --- Grid ---
        _hdr("Grid")
        self._grid = QCheckBox("show grid"); self._grid.setChecked(s.grid)
        self._grid.toggled.connect(self._set_grid)
        self._grid_style = QComboBox(); self._grid_style.addItems(["-", "--", "-.", ":"])
        self._grid_style.setCurrentText(s.grid_style)
        self._grid_style.currentTextChanged.connect(self._set_grid_style)
        self._grid_alpha = QDoubleSpinBox(); self._grid_alpha.setRange(0.0, 1.0)
        self._grid_alpha.setSingleStep(0.1); self._grid_alpha.setValue(s.grid_alpha)
        self._grid_alpha.valueChanged.connect(self._set_grid_alpha)
        form.addRow("", self._grid)
        form.addRow("Grid style", self._grid_style)
        form.addRow("Grid alpha", self._grid_alpha)

        # --- Legend ---
        _hdr("Legend")
        self._legend_on = QCheckBox("show legend"); self._legend_on.setChecked(s.legend_on)
        self._legend_on.toggled.connect(self._set_legend_on)
        # three modes + the nine explicit matplotlib positions (spec.LegendLoc; KNOWN-ISSUES 4:
        # a user who can see the right spot must be able to say "upper left", not just "inside")
        self._legend_loc = QComboBox()
        self._legend_loc.addItems(["best", "inside", "outside",
                                   "upper right", "upper left", "lower right", "lower left",
                                   "upper center", "lower center",
                                   "center left", "center right", "center"])
        self._legend_loc.setCurrentText(s.legend_loc)
        self._legend_loc.currentTextChanged.connect(self._set_legend_loc)
        self._legend_frame = QCheckBox("legend frame"); self._legend_frame.setChecked(s.legend_frame)
        self._legend_frame.toggled.connect(self._set_legend_frame)
        form.addRow("", self._legend_on)
        form.addRow("Legend loc", self._legend_loc)
        form.addRow("", self._legend_frame)
        # figure request 2a: display names for bridge channels ("1=sample A; 2=sample B"); legends and the
        # rho(T) inset only, never an export
        self._channel_labels = QLineEdit(_fmt_channel_labels(s.channel_labels))
        self._channel_labels.setPlaceholderText("1=name; 2=name")
        self._channel_labels.setToolTip("Display names for bridge channels in the resistivity "
                                        "and Hall legends and the ρ(T) inset. Not exported.")
        self._channel_labels.editingFinished.connect(self._set_channel_labels)
        form.addRow("Channel labels", self._channel_labels)

        # --- Lines & fit ---
        _hdr("Lines & fit")
        self._fit_color = QComboBox()
        self._fit_color.addItems(["(auto)", "black", "red", "blue", "green", "orange", "purple"])
        self._fit_color.setCurrentText(s.fit_color or "(auto)")
        self._fit_color.currentTextChanged.connect(self._set_fit_color)
        self._fit_linestyle = QComboBox(); self._fit_linestyle.addItems(["-", "--", "-.", ":"])
        self._fit_linestyle.setCurrentText(s.fit_linestyle)
        self._fit_linestyle.currentTextChanged.connect(self._set_fit_linestyle)
        form.addRow("Fit colour", self._fit_color)
        form.addRow("Fit style", self._fit_linestyle)

        # --- Numbers ---
        _hdr("Numbers")
        self._thousands = QCheckBox("thousands separator"); self._thousands.setChecked(s.thousands_sep)
        self._thousands.toggled.connect(self._set_thousands)
        form.addRow("", self._thousands)

        outer.addWidget(self._journal_content)
        self._journal_content.setVisible(False)
        box.toggled.connect(self._journal_content.setVisible)
        self._journal_box = box
        return box

    def set_marker(self, m: str):
        self.style.marker = m
        # sync combo without re-triggering signal
        if self._marker.currentText() != m:
            self._marker.blockSignals(True)
            self._marker.setCurrentText(m)
            self._marker.blockSignals(False)
        self.style_changed.emit(self.style)

    def _emit_style(self): self.style_changed.emit(self.style)
    def _set_font(self, v): self.style.font_pt = float(v); self._emit_style()
    def _set_msize(self, v): self.style.marker_size = float(v) if v > 0 else None; self._emit_style()
    def _set_mfill(self, t): self.style.marker_fill = None if t == "auto" else t; self._emit_style()
    def _set_lwidth(self, v): self.style.line_width = float(v); self._emit_style()
    def _set_family(self, t): self.style.font_family = None if t == "(default)" else t; self._emit_style()
    def _set_label_sz(self, v): self.style.label_size = v if v > 0 else None; self._emit_style()
    def _set_title_sz(self, v): self.style.title_size = v if v > 0 else None; self._emit_style()
    def _set_tick_sz(self, v): self.style.tick_size = v if v > 0 else None; self._emit_style()
    def _set_legend_sz(self, v): self.style.legend_size = v if v > 0 else None; self._emit_style()
    def _set_w(self, v): self.style.width_mm = float(v); self._emit_style()
    def _set_h(self, v): self.style.height_mm = float(v); self._emit_style()
    def _set_size_preset(self, t):
        self.style.size_preset = t
        p = PRESETS.get(t)
        if p is not None:                    # the preset's font is part of what it means
            self.style.font_pt = p.font_pt
        self._sync_size_widgets()
        self._emit_style()

    def _set_style_preset(self, t):
        self.style.style_preset = t
        self._emit_style()

    def _set_equal_panel(self, on):
        self.style.size_mode = "panel" if on else "canvas"
        self._sync_size_widgets()
        self._emit_style()

    def _sync_size_widgets(self):
        s = self.style
        preset = s.size_preset != "custom"
        panel = preset or s.size_mode == "panel"
        for w, val in ((self._size_preset, s.size_preset),
                       (getattr(self, "_style_preset", None), s.style_preset)):
            if w is None:
                continue
            w.blockSignals(True); w.setCurrentText(val); w.blockSignals(False)
        self._equal_panel.blockSignals(True)
        self._equal_panel.setChecked(panel); self._equal_panel.setEnabled(not preset)
        self._equal_panel.blockSignals(False)
        self._font.blockSignals(True); self._font.setValue(s.font_pt); self._font.blockSignals(False)
        self._font.setEnabled(not preset)
        for sb in (self._w_mm, self._h_mm):
            sb.setReadOnly(panel)
            sb.setToolTip("derived per figure from the panel size" if panel else "")

    def _set_dpi(self, v): self.style.dpi = int(v); self._emit_style()
    def _set_edge_color(self, t): self.style.edge_color = None if t == "(default)" else t; self._emit_style()
    def _set_edge_w(self, v): self.style.edge_width = v if v > 0 else None; self._emit_style()
    def _set_color(self, t): self.style.color = None if t == "(auto)" else t; self._emit_style()
    def _set_cmap(self, t): self.style.colormap = None if t == "(none)" else t; self._emit_style()
    def _set_cmap_rev(self, on): self.style.colormap_reverse = bool(on); self._emit_style()
    def _set_spine_width(self, v): self.style.spine_width = v if v > 0 else None; self._emit_style()
    def _set_tick_direction(self, t): self.style.tick_direction = t; self._emit_style()
    def _set_minor_ticks(self, on): self.style.minor_ticks = bool(on); self._emit_style()
    def _set_ticks_top(self, on): self.style.ticks_top = bool(on); self._emit_style()
    def _set_ticks_right(self, on): self.style.ticks_right = bool(on); self._emit_style()
    def _set_grid(self, on): self.style.grid = bool(on); self._emit_style()
    def _set_grid_style(self, t): self.style.grid_style = t; self._emit_style()
    def _set_grid_alpha(self, v): self.style.grid_alpha = float(v); self._emit_style()
    def _set_legend_on(self, on): self.style.legend_on = bool(on); self._emit_style()
    def _set_legend_loc(self, t): self.style.legend_loc = t; self._emit_style()
    def _set_legend_frame(self, on): self.style.legend_frame = bool(on); self._emit_style()
    @staticmethod
    def _set_tristate(cb, val):
        cb.setCheckState(Qt.PartiallyChecked if val is None else
                         (Qt.Checked if val else Qt.Unchecked))
        cb.setText("connect points: " + ("auto" if val is None else ("on" if val else "off")))

    def _on_connect_state(self, _state):
        st = self._connect_lines.checkState()
        self._connect_lines.setText("connect points: " + {Qt.PartiallyChecked: "auto",
                                    Qt.Checked: "on"}.get(st, "off"))
        self._set_connect_lines(None if st == Qt.PartiallyChecked else st == Qt.Checked)

    def _set_connect_lines(self, on):
        self.style.connect_lines = None if on is None else bool(on); self._emit_style()
    def _set_channel_labels(self):
        new = _parse_channel_labels(self._channel_labels.text())
        if new != self.style.channel_labels:
            self.style.channel_labels = new; self._emit_style()
    def _set_fit_color(self, t): self.style.fit_color = None if t == "(auto)" else t; self._emit_style()
    def _set_fit_linestyle(self, t): self.style.fit_linestyle = t; self._emit_style()
    def _set_thousands(self, on): self.style.thousands_sep = bool(on); self._emit_style()

    def _reset_styling(self):
        self.style = GlobalStyle()
        self._sync_styling_widgets()
        self._emit_style()

    def _sync_styling_widgets(self):
        s = self.style
        for w, val in ((self._marker, s.marker), (self._family, s.font_family or "(default)"),
                       (self._edge_color, s.edge_color or "(default)"), (self._color, s.color or "(auto)"),
                       (self._cmap, s.colormap or "(none)"), (self._mfill, s.marker_fill or "auto")):
            w.blockSignals(True); w.setCurrentText(val); w.blockSignals(False)
        for w, val in ((self._font, s.font_pt), (self._msize, s.marker_size or 0.0), (self._lwidth, s.line_width),
                       (self._label_sz, s.label_size or 0.0), (self._title_sz, s.title_size or 0.0),
                       (self._tick_sz, s.tick_size or 0.0), (self._legend_sz, s.legend_size or 0.0),
                       (self._w_mm, s.width_mm), (self._h_mm, s.height_mm), (self._edge_w, s.edge_width or 0.0)):
            w.blockSignals(True); w.setValue(val); w.blockSignals(False)
        self._dpi.blockSignals(True); self._dpi.setValue(s.dpi); self._dpi.blockSignals(False)
        self._cmap_rev.blockSignals(True); self._cmap_rev.setChecked(s.colormap_reverse); self._cmap_rev.blockSignals(False)
        # journal-frame combos
        for w, val in ((self._tick_dir, s.tick_direction), (self._grid_style, s.grid_style),
                       (self._legend_loc, s.legend_loc), (self._fit_color, s.fit_color or "(auto)"),
                       (self._fit_linestyle, s.fit_linestyle)):
            w.blockSignals(True); w.setCurrentText(val); w.blockSignals(False)
        # journal-frame spins
        for w, val in ((self._spine_w, s.spine_width or 0.0), (self._grid_alpha, s.grid_alpha)):
            w.blockSignals(True); w.setValue(val); w.blockSignals(False)
        # journal-frame checkboxes
        for w, val in ((self._minor_ticks, s.minor_ticks), (self._ticks_top, s.ticks_top),
                       (self._ticks_right, s.ticks_right), (self._grid, s.grid),
                       (self._legend_on, s.legend_on), (self._legend_frame, s.legend_frame),
                       (self._thousands, s.thousands_sep)):
            w.blockSignals(True); w.setChecked(val); w.blockSignals(False)
        self._channel_labels.blockSignals(True)
        self._channel_labels.setText(_fmt_channel_labels(s.channel_labels))
        self._channel_labels.blockSignals(False)
        self._connect_lines.blockSignals(True)
        self._set_tristate(self._connect_lines, s.connect_lines)
        self._connect_lines.blockSignals(False)
        self._sync_size_widgets()

    # ------------------------------------------------------------------ plots section

    def set_result(self, result, probe: str):
        """Rebuild the Plots checkboxes for the backed kinds of this result/probe."""
        self._result = result
        self._probe = probe

        # clear existing checkboxes: hide + orphan NOW (bare deleteLater leaves them parented
        # until the event loop runs, painting stacked over the new rows — owner-visible garble)
        while self._plots_lay.count():
            w = self._plots_lay.takeAt(0).widget()
            if w:
                w.hide(); w.setParent(None); w.deleteLater()
        self._boxes = {}

        for k in self._registry.plot_kinds_for(probe):
            if not k.series(result):
                continue                          # capability-gating: skip unbacked kinds
            cb = QCheckBox(k.label)
            cb.setChecked(True)
            cb.toggled.connect(lambda on, key=k.key: self._on_checkbox_toggled(key, on))
            self._plots_lay.addWidget(cb)
            self._boxes[k.key] = cb

        self._emit_layout()

    def _on_checkbox_toggled(self, key: str, on: bool):
        if self._busy:
            return
        self._emit_layout()

    def enabled_kinds(self) -> list[str]:
        return [key for key, cb in self._boxes.items() if cb.isChecked()]

    def set_kind_enabled(self, key: str, on: bool):
        """Programmatically toggle a plot kind on/off."""
        if self._busy:
            return
        self._busy = True
        try:
            if key in self._boxes:
                self._boxes[key].setChecked(on)
        finally:
            self._busy = False
        self._emit_layout()

    def set_enabled_set(self, keys) -> None:
        """Check exactly `keys` (intersected with existing boxes); emits no signal (signal-safe load)."""
        want = set(keys)
        self._busy = True
        try:
            for k, cb in self._boxes.items():
                cb.setChecked(k in want)
        finally:
            self._busy = False

    def set_style(self, style) -> None:
        """Adopt an external GlobalStyle and sync the styling widgets (no emit)."""
        self.style = style
        self._sync_styling_widgets()
        self._sync_bins()

    # ---- D6 (stage C): temperature bins, the figure option that is global (tdep role) ----
    def _build_bins(self):
        box = QGroupBox("Figure options: temperature bins (all plots)")
        box.setObjectName("figure_options_bins")
        form = QFormLayout(box)
        self._bin_k = QDoubleSpinBox(); self._bin_k.setRange(0.0, 100.0); self._bin_k.setDecimals(2)
        self._bin_k.setSpecialValueText("off"); self._bin_k.setSuffix(" K")
        self._bin_k.valueChanged.connect(self._set_bin_k)
        self._bin_segments = QLineEdit()
        self._bin_segments.setPlaceholderText("T_LO:T_HI:WIDTH,...  (replaces the bin width)")
        self._bin_segments.editingFinished.connect(self._set_bin_segments)
        form.addRow("Bin width", self._bin_k)
        form.addRow("Adaptive bins", self._bin_segments)
        note = QLabel("display only: fits and exports keep every reading; a binned figure "
                      "says so in its caption")
        note.setWordWrap(True); note.setStyleSheet("color:#777; font-size:11px;")
        form.addRow(note)
        self._sync_bins()
        return box

    def _sync_bins(self):
        if not hasattr(self, "_bin_k"):
            return
        td = self.style.tdep
        self._bin_k.blockSignals(True); self._bin_k.setValue(td.bin_k or 0.0)
        self._bin_k.blockSignals(False)
        self._bin_segments.setText(",".join(f"{a:g}:{b:g}:{c:g}"
                                            for a, b, c in (td.bin_segments or ())))

    def _set_bin_k(self, v):
        self.style.tdep = self.style.tdep.model_copy(update={"bin_k": float(v) if v > 0 else None})
        self._emit_style()

    def _set_bin_segments(self):
        from cryosweep_core.plotting.roles import parse_bin_segments
        from cryosweep_gui.widgets import mark_invalid
        txt = self._bin_segments.text().strip()
        try:
            segs = parse_bin_segments(txt) if txt else None
        except ValueError as e:
            mark_invalid(self._bin_segments, str(e))
            return
        mark_invalid(self._bin_segments, None)
        self.style.tdep = self.style.tdep.model_copy(update={"bin_segments": segs})
        self._emit_style()

    def current_layout(self) -> PlotLayout:
        return PlotLayout(plots=[PlotEntry(kind=k) for k in self._boxes if self._boxes[k].isChecked()])

    def _emit_layout(self):
        self.layout_changed.emit(self.current_layout())
