from __future__ import annotations
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QFormLayout, QLineEdit, QComboBox, QPushButton, QLabel,
                               QFileDialog, QCheckBox)
from cryosweep_gui.inputs.base import InputPanel, register_panel, opt_float
from cryosweep_gui.widgets import CollapsibleGroup, parse_hc_map, mark_invalid

_UNIT_MM = {"mm": 1.0, "um": 1e-3, "nm": 1e-6}

class HallInputPanel(InputPanel):
    refit_requested = Signal()   # probe_tab connects this to analyze_and_render
    #: The branch-resolved AHE group (HallCfg.ahe_*). Temp-Dep Hall ignores those
    #: settings, so its panel (HallTDepInputPanel) does not show them.
    _AHE = True

    def __init__(self):
        super().__init__("hall")
        self._long_file = None
        form = QFormLayout()
        self.hall_channel_edit = QLineEdit(); self.hall_channel_edit.setPlaceholderText("bridge # (required)")
        self.thickness_edit = QLineEdit(); self.thickness_edit.setPlaceholderText("thickness (for R_H)")
        self.thickness_unit = QComboBox(); self.thickness_unit.addItems(["mm", "um", "nm"])
        self.geometry_sign = QComboBox(); self.geometry_sign.addItems(["+1", "-1"])
        self.long_channel_edit = QLineEdit(); self.long_channel_edit.setPlaceholderText("bridge # (optional, mobility)")
        self.width_edit = QLineEdit(); self.width_edit.setPlaceholderText("mm (optional, for J)")
        self.long_file_btn = QPushButton("Choose longitudinal file…")
        self.long_file_label = QLabel("(same file)")
        # Leading rows to drop before analysis. "auto" drops only rows that are provably
        # corrupt; a number drops exactly that many and turns detection off. Defaults to
        # "auto" so the panel matches HallCfg.skip_rows.
        self.skip_rows_edit = QLineEdit("auto")
        self.skip_rows_edit.setPlaceholderText("auto, or a row count")
        form.addRow("Hall channel", self.hall_channel_edit)
        form.addRow("Thickness", self.thickness_edit)
        form.addRow("Thickness unit", self.thickness_unit)
        form.addRow("Geometry sign", self.geometry_sign)
        form.addRow("Width", self.width_edit)
        form.addRow("Longitudinal channel", self.long_channel_edit)
        form.addRow("Longitudinal file", self.long_file_btn)
        form.addRow("", self.long_file_label)
        form.addRow("Skip leading rows", self.skip_rows_edit)
        self._layout.addLayout(form)
        self.long_file_btn.clicked.connect(self._choose_long_file)
        # Inputs refit when the user leaves them through the shared InputPanel mechanism
        # (U3e: wire_auto_refit, user-only commit signals, value-changed guard), so
        # set_state/prefill never re-trigger an analysis.
        self.ahe_group = self._build_ahe_group() if self._AHE else None

    def _build_ahe_group(self):
        """Opt-in branch-resolved anomalous Hall, the GUI side of --ahe-branch. While the
        box is off nothing here reaches the analysis, so typed values cannot become
        no-op settings; blank boxes mean the HallCfg defaults."""
        g = CollapsibleGroup("Anomalous Hall (branch-resolved)", collapsed=True)
        form = QFormLayout()
        self.ahe_enable = QCheckBox("Pair branches (hysteretic / ferromagnetic sample)")
        self.ahe_enable.setToolTip(
            "ρ_down(B) = [R_down(B) − R_up(−B)]/2 instead of averaging the branches; reports\n"
            "the anomalous term from a high-field fit and from the step across −H_c.")
        self.ahe_bmin_edit = QLineEdit(); self.ahe_bmin_edit.setPlaceholderText("1.0 (default)")
        self.ahe_bmin_edit.setToolTip("|B| (T) above which M is saturated: fit and drift window")
        self.ahe_hc_edit = QLineEdit(); self.ahe_hc_edit.setPlaceholderText("T:H_c; … e.g. 150:0.2; 200:0.25")
        self.ahe_hc_edit.setToolTip(
            "|H_c| in tesla per temperature (K), e.g. from M(H) of the same sample.\n"
            "Blank: detected from the switch of the raw down sweep.")
        self.ahe_margin_edit = QLineEdit(); self.ahe_margin_edit.setPlaceholderText("0.5 (default)")
        self.ahe_margin_edit.setToolTip("fit window starts at |B| ≥ max(B_min, H_c + margin) (T)")
        self.ahe_drift = QCheckBox("Remove linear time drift"); self.ahe_drift.setChecked(True)
        self.ahe_keep_first = QCheckBox("Keep first reading after a temperature change")
        form.addRow(self.ahe_enable)
        form.addRow("Saturation B_min (T)", self.ahe_bmin_edit)
        form.addRow("H_c per T", self.ahe_hc_edit)
        form.addRow("H_c margin (T)", self.ahe_margin_edit)
        form.addRow(self.ahe_drift)
        form.addRow(self.ahe_keep_first)
        g.body_layout.addLayout(form)
        self._layout.addWidget(g)
        self.ahe_enable.toggled.connect(self._on_ahe_toggled)
        return g

    def _on_ahe_toggled(self, on):
        for e in (self.ahe_bmin_edit, self.ahe_hc_edit, self.ahe_margin_edit):
            e.setEnabled(on)
            if not on:
                mark_invalid(e, None)          # an ignored box carries no stale error
        self.ahe_drift.setEnabled(on); self.ahe_keep_first.setEnabled(on)

    def _ahe_overrides(self) -> dict:
        if self.ahe_group is None or not self.ahe_enable.isChecked():
            return {}
        out = {"ahe_branch": True}
        for edit, key in ((self.ahe_bmin_edit, "ahe_b_min_T"),
                          (self.ahe_margin_edit, "ahe_hc_margin_T")):
            v = opt_float(edit.text())
            if v is not None and v >= 0:
                out[key] = v
        try:
            hc = parse_hc_map(self.ahe_hc_edit.text())
        except ValueError:
            hc = None                          # validate() refuses it before any analysis
        if hc:
            out["ahe_coercive_field_T"] = hc
        if not self.ahe_drift.isChecked():
            out["ahe_drift"] = False
        if self.ahe_keep_first.isChecked():
            out["ahe_drop_first"] = False
        return out

    def _choose_long_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Longitudinal file", "", "PPMS data (*.dat);;All files (*)")
        if path and path != self._long_file:
            self.set_longitudinal_file(path)
            self.inputs_committed.emit()                 # a picked file is a committed input (U3e)

    def set_longitudinal_file(self, path) -> None:
        self._long_file = path or None
        self.long_file_label.setText(path if path else "(same file)")

    def set_hall_channel(self, channel) -> None:
        """Pre-fill the Hall channel field (a suggestion the user can overwrite)."""
        self.hall_channel_edit.setText(str(int(channel)))

    def build_overrides(self) -> dict:
        hall = {}
        ch = opt_float(self.hall_channel_edit.text())
        if ch is not None:
            hall["hall_channel"] = int(ch)
        thk = opt_float(self.thickness_edit.text())
        if thk is not None:
            hall["thickness_mm"] = thk * _UNIT_MM[self.thickness_unit.currentText()]
        hall["geometry_sign"] = int(self.geometry_sign.currentText())   # int("+1")==1, int("-1")==-1
        lch = opt_float(self.long_channel_edit.text())
        if lch is not None:
            hall["longitudinal_channel"] = int(lch)
        if self._long_file:
            hall["longitudinal_file"] = self._long_file
        skip_txt = self.skip_rows_edit.text().strip()
        if skip_txt.lower() == "auto":
            hall["skip_rows"] = "auto"
        else:
            skip = opt_float(skip_txt)
            # a negative or unparseable entry leaves the field alone rather than raising
            # in a panel the user is still typing into -- HallCfg's own default applies.
            if skip is not None and skip >= 0:
                hall["skip_rows"] = int(skip)
        hall.update(self._ahe_overrides())
        ov = {"hall": hall}
        w = opt_float(self.width_edit.text())
        if w is not None:
            # J = I/(w*t) capability: width rides the existing SampleGeometry route
            # (the same override key the resistivity panel uses), never a new flag.
            ov["geometry"] = {"width_mm": w}
        return ov

    def get_state(self) -> dict:
        return {"hall_channel": self.hall_channel_edit.text(),
                "thickness": self.thickness_edit.text(),
                "width": self.width_edit.text(),
                "thickness_unit": self.thickness_unit.currentText(),
                "geometry_sign": self.geometry_sign.currentText(),
                "long_channel": self.long_channel_edit.text(),
                "long_file": self._long_file,
                "skip_rows": self.skip_rows_edit.text(),
                **({"ahe_enable": self.ahe_enable.isChecked(),
                    "ahe_bmin": self.ahe_bmin_edit.text(),
                    "ahe_hc": self.ahe_hc_edit.text(),
                    "ahe_margin": self.ahe_margin_edit.text(),
                    "ahe_drift": self.ahe_drift.isChecked(),
                    "ahe_keep_first": self.ahe_keep_first.isChecked()}
                   if self.ahe_group is not None else {})}

    def set_state(self, state: dict) -> None:
        self.hall_channel_edit.setText(state.get("hall_channel", ""))
        self.thickness_edit.setText(state.get("thickness", ""))
        self.width_edit.setText(state.get("width", ""))
        for combo, key, default in ((self.thickness_unit, "thickness_unit", "mm"),
                                    (self.geometry_sign, "geometry_sign", "+1")):
            combo.blockSignals(True)                 # restore must not emit refit_requested
            combo.setCurrentText(state.get(key, default))
            combo.blockSignals(False)
        self.long_channel_edit.setText(state.get("long_channel", ""))
        self.set_longitudinal_file(state.get("long_file"))
        self.skip_rows_edit.setText(state.get("skip_rows", "auto"))
        if self.ahe_group is not None:
            # a state saved before AHE existed restores the defaults: off, drift on
            self.ahe_bmin_edit.setText(state.get("ahe_bmin", ""))
            self.ahe_hc_edit.setText(state.get("ahe_hc", ""))
            self.ahe_margin_edit.setText(state.get("ahe_margin", ""))
            for cb, key, default in ((self.ahe_enable, "ahe_enable", False),
                                     (self.ahe_drift, "ahe_drift", True),
                                     (self.ahe_keep_first, "ahe_keep_first", False)):
                cb.blockSignals(True)          # restore must not emit refit_requested
                cb.setChecked(bool(state.get(key, default)))
                cb.blockSignals(False)
            on = self.ahe_enable.isChecked()
            for w in (self.ahe_bmin_edit, self.ahe_hc_edit, self.ahe_margin_edit,
                      self.ahe_drift, self.ahe_keep_first):
                w.setEnabled(on)

    def validation_rules(self) -> list:
        # a sign flip goes through "Geometry sign", never a negative thickness (owner,
        # 2026-11-14): a typed minus flipped the carrier type with status ok
        return [(self.hall_channel_edit, "Hall channel", "channel"),
                (self.thickness_edit, "Thickness", "pos"),
                (self.width_edit, "Width", "pos"),
                (self.long_channel_edit, "Longitudinal channel", "channel"),
                (self.skip_rows_edit, "Skip leading rows", "skip")] + (
               [(self.ahe_bmin_edit, "Saturation B_min", "pos"),
                (self.ahe_hc_edit, "H_c per T", "hcmap"),
                (self.ahe_margin_edit, "H_c margin", "nonneg")]
               if self.ahe_group is not None and self.ahe_enable.isChecked() else [])

    def clear_sample_inputs(self) -> None:
        """Channels, geometry, sign, longitudinal file and skipped rows all describe one
        sample's wiring or one file; the thickness UNIT is a display preference and stays.
        Quiet: the load that calls this analyses afterwards, so no refit is requested."""
        keep = {"thickness_unit": self.thickness_unit.currentText()}
        if self.ahe_group is not None:
            # H_c and B_min describe one sample; the opt-in, margin and toggles are
            # analysis choices and stay
            st = self.get_state()
            keep.update({k: st[k] for k in ("ahe_enable", "ahe_margin", "ahe_drift",
                                             "ahe_keep_first")})
        self.set_state(keep)

class HallTDepInputPanel(HallInputPanel):
    """Temp-Dep Hall: the Hall inputs without the AHE group, which it ignores."""
    _AHE = False

register_panel("hall", HallInputPanel)
register_panel("hall_tdep", HallTDepInputPanel)   # D7: reuses the Hall inputs (reads cfg.hall)
