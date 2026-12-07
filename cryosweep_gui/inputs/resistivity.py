from __future__ import annotations
from PySide6.QtWidgets import QFormLayout, QHBoxLayout, QLineEdit, QCheckBox
from cryosweep_gui.inputs.base import InputPanel, register_panel, opt_float

class ResistivityInputPanel(InputPanel):
    def __init__(self):
        super().__init__("resistivity")
        form = QFormLayout()
        self.width_edit = QLineEdit(); self.width_edit.setPlaceholderText("mm (optional)")
        self.thickness_edit = QLineEdit(); self.thickness_edit.setPlaceholderText("mm (optional)")
        self.length_edit = QLineEdit(); self.length_edit.setPlaceholderText("mm (optional)")
        form.addRow("Width", self.width_edit)
        form.addRow("Thickness", self.thickness_edit)
        form.addRow("Length", self.length_edit)
        self.exclude_cb = QCheckBox("Exclude outliers (robust)")
        form.addRow("", self.exclude_cb)
        # rho(T) power-law fit window (empty = the automatic window, T <= 30 K); same form as
        # the Curie-Weiss window on the VSM panel
        self.pl_min, self.pl_max = QLineEdit(), QLineEdit()
        self.pl_min.setPlaceholderText("min T (K)"); self.pl_max.setPlaceholderText("max T (K)")
        for e in (self.pl_min, self.pl_max):
            e.setToolTip("Temperatures the ρ = ρ₀ + A·Tⁿ fit (and its window ladder) use. "
                         "Empty: the automatic window, T ≤ 30 K above a detected transition.")
        row = QHBoxLayout(); row.addWidget(self.pl_min); row.addWidget(self.pl_max)
        form.addRow("Power-law window", row)
        self._layout.addLayout(form)

    def build_overrides(self) -> dict:
        geom = {}
        for key, edit in (("width_mm", self.width_edit),
                          ("thickness_mm", self.thickness_edit),
                          ("length_mm", self.length_edit)):
            v = opt_float(edit.text())
            if v is not None:
                geom[key] = v
        ov = {"geometry": geom} if geom else {}
        if self.exclude_cb.isChecked():
            ov["quality"] = {"exclude_outliers": True}
        res = {k: v for k, v in (("power_law_fit_min_k", opt_float(self.pl_min.text())),
                                 ("power_law_fit_max_k", opt_float(self.pl_max.text())))
               if v is not None}
        if res:
            ov["resistivity"] = res
        return ov

    def get_state(self) -> dict:
        return {"width": self.width_edit.text(), "thickness": self.thickness_edit.text(),
                "length": self.length_edit.text(), "exclude": self.exclude_cb.isChecked(),
                "pl_min": self.pl_min.text(), "pl_max": self.pl_max.text()}

    def set_state(self, state: dict) -> None:
        self.width_edit.setText(state.get("width", ""))
        self.thickness_edit.setText(state.get("thickness", ""))
        self.length_edit.setText(state.get("length", ""))
        self.exclude_cb.setChecked(state.get("exclude", False))
        self.pl_min.setText(state.get("pl_min", ""))
        self.pl_max.setText(state.get("pl_max", ""))

    def validation_rules(self) -> list:
        return [(self.width_edit, "Width", "pos"),
                (self.thickness_edit, "Thickness", "pos"),
                (self.length_edit, "Length", "pos"),
                (self.pl_min, "Power-law window min", "pos"),
                (self.pl_max, "Power-law window max", "pos")]

    def clear_sample_inputs(self) -> None:
        # geometry only; "Exclude outliers" is an analysis choice, not a sample property
        for e in (self.width_edit, self.thickness_edit, self.length_edit):
            e.clear()

register_panel("resistivity", ResistivityInputPanel)
