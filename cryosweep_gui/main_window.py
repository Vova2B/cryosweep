from __future__ import annotations
from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QIcon, QPixmap, QPainter, QColor, QKeySequence
from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget,
                             QPushButton, QLabel, QComboBox, QFileDialog, QMessageBox)
from cryosweep_core.io.loader import load_dat
from cryosweep_core.io.columns import canonicalize_columns
from cryosweep_core.detect.probe import detect_probe
from cryosweep_core.analyzers.dispatch import analyze_file
from cryosweep_core.config import RunConfig
from cryosweep_core.registry import build_default_registry
from cryosweep_core.discovery import discover
from cryosweep_core.plotting.presets import load_store, save_store
from cryosweep_gui.state import AnalysisState
from cryosweep_gui.status_banner import StatusBanner
from cryosweep_gui.probe_tab import ProbeTab
from cryosweep_gui.inputs.base import build_panel
import cryosweep_gui.inputs   # noqa: F401  (registers all input panels via inputs/__init__)
import cryosweep_gui.presets_io as presets_io
from cryosweep_gui import settings as gui_settings

_GEOMETRY_KEY = "window/geometry"
#: Open Recent (GUI review U4b): newest first, path strings, at most _RECENT_MAX.
_RECENT_KEY = "recent/files"
_RECENT_MAX = 8
_SCREEN_FRACTION = 0.85
#: Floor for the window; clamped to the screen so a small display never gets an
#: off-screen window.
_MIN_W, _MIN_H = 720, 480

_LABELS = {"vsm": "Magnetization", "resistivity": "Resistivity",
           "heatcapacity": "Heat Capacity", "hall": "Hall",
           "hall_tdep": "Temp-Dep Hall", "acms": "AC Susceptibility",
           "tto": "Thermal Transport"}

#: Fixed tab order (GUI review U4a / owner decision Q7a). The registry's own order is
#: alphabetical by key, which put AC Susceptibility first and opened the window there.
#: Probes the registry knows but this list does not are appended in registry order.
_TAB_ORDER = ("vsm", "acms", "resistivity", "hall", "hall_tdep", "heatcapacity", "tto")


def _ordered_probe_keys(keys):
    keys = list(keys)
    return [k for k in _TAB_ORDER if k in keys] + [k for k in keys if k not in _TAB_ORDER]


def _dot_icon(color="#2e7d32", size=10):
    """Small filled-circle QIcon for the 'this tab holds data for the loaded file' marker
    (an icon renders cleanly offscreen and on macOS, unlike per-tab rich-text labels)."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor(color))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(0, 0, size, size)
    p.end()
    return QIcon(pm)

class MainWindow(QMainWindow):
    def __init__(self, preset_path=None):
        super().__init__()
        self.setWindowTitle("CryoSweep")
        # The old fixed 1100x650 minimum was also the size the window opened at (GUI review
        # U1a), which squeezed every plot. Open at ~85 % of the available screen instead and
        # remember the user's own size/position (QSettings) from then on.
        self._apply_initial_geometry()
        self.state = AnalysisState()
        self.registry = build_default_registry()
        self._loaded_path = None
        self._applicable: set[str] = set()
        self._rerouting = False        # guard: the target tab re-enters _reanalyze_active
        self._needs = {p["key"]: p.get("needs", []) for p in discover(self.registry)["probes"]}
        # Migration read (Task 6): gate on `preset_path is None`, NOT on "the new file is
        # absent". One `self.preset_path` serves both load_store and save_store (:247/:259),
        # so returning the legacy path here would also WRITE BACK to it. Load from legacy,
        # but keep self.preset_path on the NEW path so the first save lands there.
        if preset_path is None:
            self.preset_path = presets_io.default_store_path()
            # S1: v4 file, else the schema-3 file, else the pre-rename file (read-only seeds)
            source = presets_io.seed_source(self.preset_path)
        else:
            self.preset_path = preset_path
            source = self.preset_path
        self._store_warnings: list[str] = []
        self.preset_store = load_store(source, warnings=self._store_warnings)
        self._save_timer = QTimer(self); self._save_timer.setSingleShot(True)
        self._save_timer.timeout.connect(self._on_save_timer)

        central = QWidget(); root = QVBoxLayout(central)

        # ---- file bar ----
        bar = QHBoxLayout()
        self.load_btn = QPushButton("Load .dat")
        self.load_btn.setObjectName("primaryLoad")
        self.load_btn.setStyleSheet("QPushButton#primaryLoad { font-weight: bold; padding: 4px 12px; }")
        self.load_btn.setToolTip("Load a .dat file as the primary measurement (auto-detects probe).")
        self.path_label = QLabel("(no file)")
        self.chip = QLabel("")
        bar.addWidget(self.load_btn); bar.addWidget(self.path_label, 1); bar.addWidget(self.chip)
        bar.addWidget(QLabel("Unit:"))
        self.unit_combo = QComboBox(); self.unit_combo.addItems(["CGS", "SI"])
        bar.addWidget(self.unit_combo)
        bar.addWidget(QLabel("Field:"))
        self.field_unit_combo = QComboBox(); self.field_unit_combo.addItems(["Oe", "T"])
        self.field_unit_combo.setCurrentText(self.preset_store.global_style.field_unit)
        self.field_unit_combo.setToolTip("Display unit for field legends/axes (storage stays Oe)")
        bar.addWidget(self.field_unit_combo)
        root.addLayout(bar)

        # ---- tabs (one per registry probe; VSM bespoke, others generic) ----
        self.tabs = QTabWidget()
        self._tab_dot = _dot_icon()
        for key in _ordered_probe_keys(self.registry.analyzer_keys()):
            panel = build_panel(key, needs=self._needs.get(key, []))
            tab = ProbeTab(probe=key, panel=panel, registry=self.registry,
                           get_raw=self.state.get_raw, get_unit=lambda: self.unit_combo.currentText())
            tab.bind_window(self)                                   # inject store + _mw
            tab.controls.style_changed.connect(self._on_style_changed)
            self.tabs.addTab(tab, _LABELS.get(key, key))
        root.addWidget(self.tabs, 1)
        self._link_hall_panels()                                 # same sample: type thickness once

        # ---- shared status banner ----
        self.banner = StatusBanner()
        root.addWidget(self.banner)
        root.addWidget(self.banner.notice)
        for i in range(self.tabs.count()):
            self.tabs.widget(i).banner = self.banner
        if self._store_warnings:      # S1: a store entry migrated or kept unreadable -- say so
            self.banner.show_notice("Plot presets: " + " | ".join(self._store_warnings))

        self.setCentralWidget(central)
        self.load_btn.clicked.connect(self._on_load)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.unit_combo.currentTextChanged.connect(self._reanalyze_active)
        self.field_unit_combo.currentTextChanged.connect(self._on_field_unit_changed)
        self._build_menus()
        self.setAcceptDrops(True)                                  # drop a .dat to load it (U4b)

    # ---- menu bar, recent files, drag-and-drop (GUI review U4b) ----
    # Every action delegates to an existing handler (the Load button's dialog, the active
    # tab's export/report/analyze slots, the output panel's Grid/Focus buttons): the menu
    # is a second way in, never a second implementation.

    def _build_menus(self):
        mb = self.menuBar()
        fm = self.file_menu = mb.addMenu("&File")
        self.open_action = fm.addAction("&Open…", self._on_load)
        self.open_action.setShortcut(QKeySequence("Ctrl+O"))
        self.recent_menu = fm.addMenu("Open &Recent")
        self.recent_menu.aboutToShow.connect(self._rebuild_recent_menu)
        fm.addSeparator()
        self.export_csv_action = fm.addAction(
            "Export &CSV…", lambda: self._tab_call("export_btn", "_on_export"))
        self.report_action = fm.addAction(
            "Save &report…", lambda: self._tab_call("report_btn", "_on_report"))
        self.export_plots_action = fm.addAction(
            "Export &plots…", lambda: self._tab_call("exportplots_btn", "_on_export_plots"))
        fm.addSeparator()
        quit_act = fm.addAction("&Quit", self.close)
        quit_act.setShortcut(QKeySequence("Ctrl+Q"))
        fm.aboutToShow.connect(self._update_file_actions)

        am = self.analysis_menu = mb.addMenu("&Analysis")
        self.analyze_action = am.addAction(
            "&Analyze", lambda: self._tab_call("analyze_btn", "_on_analyze"))
        self.analyze_action.setShortcut(QKeySequence("Ctrl+R"))
        self.view_toggle_action = am.addAction("Toggle &Grid / Focus", self._toggle_view_mode)
        self.view_toggle_action.setShortcut(QKeySequence("Ctrl+G"))

        hm = self.help_menu = mb.addMenu("&Help")
        hm.addAction("&About CryoSweep", self._on_about)
        self._update_file_actions()

    def _tab_call(self, button: str, slot: str) -> None:
        """Run the active tab's own handler -- only when its button would be clickable, so a
        shortcut can never do what the disabled button refuses (busy, gated, no result)."""
        tab = self.tabs.currentWidget()
        if tab is None or not getattr(tab, button).isEnabled():
            return
        getattr(tab, slot)()

    def _update_file_actions(self) -> None:
        tab = self.tabs.currentWidget()
        for act, button in ((self.export_csv_action, "export_btn"),
                            (self.report_action, "report_btn"),
                            (self.export_plots_action, "exportplots_btn")):
            act.setEnabled(tab is not None and tab._last_result is not None
                           and getattr(tab, button).isEnabled())

    def _toggle_view_mode(self) -> None:
        tab = self.tabs.currentWidget()
        if tab is None:
            return
        out = tab.output
        (out._focus_btn if out._mode == "grid" else out._grid_btn).click()

    def recent_files(self) -> list[str]:
        val = gui_settings.app_settings().value(_RECENT_KEY)
        if val is None:
            return []
        if isinstance(val, str):                  # an INI store hands a 1-item list back as str
            val = [val]
        return [str(v) for v in val if v]

    def _set_recent_files(self, paths) -> None:
        s = gui_settings.app_settings()
        s.setValue(_RECENT_KEY, list(paths)[:_RECENT_MAX])
        s.sync()

    def _remember_recent(self, path) -> None:
        p = str(path)
        self._set_recent_files([p] + [q for q in self.recent_files() if q != p])

    def _rebuild_recent_menu(self) -> None:
        """Missing files stay listed but greyed, so the user sees what moved instead of the
        entry silently vanishing; "Clear list" removes them."""
        import pathlib
        m = self.recent_menu
        m.clear()
        paths = self.recent_files()
        for i, p in enumerate(paths, 1):
            path = pathlib.Path(p)
            exists = path.is_file()
            act = m.addAction(f"&{i}  {path.name}" + ("" if exists else "  (missing)"))
            act.setData(p)
            act.setToolTip(p)
            act.setStatusTip(p)
            act.setEnabled(exists)
            act.triggered.connect(lambda _=False, q=p: self.load_path(q))
        if not paths:
            m.addAction("(no recent files)").setEnabled(False)
        m.addSeparator()
        clear = m.addAction("Clear list", lambda: self._set_recent_files([]))
        clear.setEnabled(bool(paths))

    def _about_text(self) -> str:
        import pathlib
        from cryosweep_core import __version__
        readme = pathlib.Path(__file__).resolve().parents[1] / "README.md"
        where = (f'<a href="{readme.as_uri()}">{readme}</a>' if readme.is_file()
                 else "README.md in the cryosweep project folder")
        return (f"<b>CryoSweep</b> {__version__}<br>"
                "Analysis of PPMS/MPMS measurement files.<br><br>"
                f"Documentation: README — {where}")

    def _on_about(self) -> None:
        QMessageBox.about(self, "About CryoSweep", self._about_text())

    @staticmethod
    def _local_paths(mime) -> list:
        import pathlib
        if not mime.hasUrls():
            return []
        return [pathlib.Path(u.toLocalFile()) for u in mime.urls() if u.isLocalFile()]

    def dragEnterEvent(self, event):
        # Accept any local file: a wrong type is refused on drop WITH a message, not by a
        # silent "no entry" cursor.
        if self._local_paths(event.mimeData()):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        paths = self._local_paths(event.mimeData())
        if not paths:
            event.ignore()
            return
        event.acceptProposedAction()
        dats = [p for p in paths if p.suffix.lower() == ".dat"]
        if not dats:
            names = ", ".join(p.name for p in paths[:3]) + (" …" if len(paths) > 3 else "")
            self.banner.show_notice(f"Not loaded: {names} — only PPMS .dat files can be "
                                    "dropped here.")
            return
        self.load_path(str(dats[0]))

    def _apply_initial_geometry(self):
        avail = self.screen().availableGeometry()
        self.setMinimumSize(min(_MIN_W, avail.width()), min(_MIN_H, avail.height()))
        saved = gui_settings.app_settings().value(_GEOMETRY_KEY)
        if saved is not None and self.restoreGeometry(saved):
            return
        w = max(self.minimumWidth(), int(avail.width() * _SCREEN_FRACTION))
        h = max(self.minimumHeight(), int(avail.height() * _SCREEN_FRACTION))
        self.resize(w, h)
        self.move(avail.x() + (avail.width() - w) // 2, avail.y() + (avail.height() - h) // 2)

    def _save_geometry(self):
        s = gui_settings.app_settings()
        s.setValue(_GEOMETRY_KEY, self.saveGeometry())
        s.sync()

    def _link_hall_panels(self):
        """Mirror sample inputs between the hall and hall_tdep panels (same sample, same file):
        thickness/channels via textEdited (user-only, setText doesn't re-emit -> no loops),
        combos via currentTextChanged with the sibling updated under blockSignals so the
        mirror never triggers the sibling's refit — it re-analyzes when its tab is shown.
        Deliberately NOT mirrored: the longitudinal FILE (a per-tab mobility source choice;
        channels/thickness/sign describe the sample and are shared)."""
        panels = [self.tabs.widget(i).panel for i in range(self.tabs.count())
                  if self.tabs.widget(i).probe in ("hall", "hall_tdep")]
        panels = [p for p in panels if hasattr(p, "thickness_edit")]

        def _set_combo(combo, text):
            combo.blockSignals(True)
            combo.setCurrentText(text)
            combo.blockSignals(False)

        for a in panels:
            for b in panels:
                if a is b:
                    continue
                a.hall_channel_edit.textEdited.connect(b.hall_channel_edit.setText)
                a.thickness_edit.textEdited.connect(b.thickness_edit.setText)
                a.long_channel_edit.textEdited.connect(b.long_channel_edit.setText)
                a.thickness_unit.currentTextChanged.connect(
                    lambda t, c=b.thickness_unit: _set_combo(c, t))
                a.geometry_sign.currentTextChanged.connect(
                    lambda t, c=b.geometry_sign: _set_combo(c, t))

    def detect_probe_for(self, path):
        """Detect (score, key, applicable_set) for a file without loading it into any tab.
        applicable_set reuses _hall_autopopulate so a resistivity file counts as usable on
        hall/hall_tdep."""
        rt = load_dat(str(path))
        df, cmap = canonicalize_columns(rt.df, rt.header)
        score, key = detect_probe(rt.header, set(df.columns), self.registry)
        applicable, _det, _note, _long = self._hall_autopopulate(df, cmap, score, key)
        return score, key, applicable

    # ---- programmatic API (used by tests + the Load button) ----
    def load_path(self, path) -> bool:
        """Load *path* as the primary file. Returns False -- with the reason on the banner,
        and the previous file left loaded and on screen -- when it cannot be read (GUI
        review D3: the loader's message used to reach stderr only)."""
        try:
            self.state.load(path)
        except Exception as exc:        # UI boundary: OSError, the loader's ValueError, ...
            self._report_load_failure(path, exc)
            return False
        self._loaded_path = path
        self._remember_recent(path)
        self.path_label.setText(str(path))
        rt = self.state.get_raw()
        df, cmap = canonicalize_columns(rt.df, rt.header)   # imported at top (main_window.py:6)
        score, key = detect_probe(rt.header, set(df.columns), self.registry)
        applicable, det, note, long_ch = self._hall_autopopulate(df, cmap, score, key)
        self._applicable = applicable            # _maybe_reroute may widen it
        # seed applicable tabs' file lists, clear the rest (D3 seed / D4 stale-clear).
        # Every panel's sample inputs are blanked first: values typed for the previous
        # sample would otherwise override this file's header without a word (review D1).
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            tab.panel.clear_sample_inputs()
            tab.output.clear_manual_curves()
            tab.set_files([str(path)] if tab.probe in applicable else [])
        self._set_tab_indicators(applicable)
        # pre-fill the Hall channel into the now-seeded hall / hall_tdep tabs (D2)
        if det is not None:
            for p in ("hall", "hall_tdep"):
                if p in applicable:
                    self._prefill_hall_channel(p, det[0], long_ch)
        # chip + landing tab
        if score >= 0.5 and key:
            self.chip.setText(f"detected: {key} ({score:.2f}){note}")
            self.select_probe(key)
        else:
            self.chip.setText(f"undetected (best {key} {score:.2f}) — pick a tab")
            self._reanalyze_active()
        return True

    def _report_load_failure(self, path, exc) -> None:
        import pathlib
        name = pathlib.Path(str(path)).name
        reason = "file not found" if isinstance(exc, FileNotFoundError) else str(exc)
        still = (f"Still showing {pathlib.Path(str(self._loaded_path)).name}."
                 if self._loaded_path is not None else "No file is loaded.")
        self.banner.show_error(f"Could not load {name}: {reason}   |   {still}")

    def _hall_autopopulate(self, df, cmap, score, key):
        """Return (applicable_probes:set, detected:(ch,frac)|None, chip_note:str, long_ch:int|None).
        Only resistivity-format files (the shared Hall/resistivity format) populate the Hall tabs."""
        applicable = {key} if (score >= 0.5 and key) else set()
        det = None
        long_ch = None
        note = ""
        if key == "resistivity" and score >= 0.5:
            from cryosweep_core.config import RunConfig
            from cryosweep_core.detect.sweeps import segment_sweeps
            from cryosweep_core.detect.hall_channel import (
                detect_hall_channel, detect_longitudinal_channel,
                hall_field_sweep_applicable, hall_tdep_applicable)
            segs = segment_sweeps(df, cmap, RunConfig())            # D5: segment once, reuse below
            if hall_field_sweep_applicable(cmap, segs):
                applicable.add("hall")
            if hall_tdep_applicable(segs):
                applicable.add("hall_tdep")
            det = detect_hall_channel(df, cmap, segs)
            if det is not None:
                long_ch = detect_longitudinal_channel(df, cmap, segs, det[0])
            labels = [_LABELS.get(p, p) for p in ("hall", "hall_tdep") if p in applicable]
            if labels:
                sfx = f" (Ch{det[0]})" if det else ""
                note = " — also usable in: " + ", ".join(l + sfx for l in labels)
                if det is None:
                    note += " (set Hall channel)"
        return applicable, det, note, long_ch

    def _set_tab_indicators(self, applicable):
        """Green dot on every tab that can analyze the currently loaded file (detection-based,
        not analyzer-run). Cleared and recomputed on every load."""
        for i in range(self.tabs.count()):
            on = self.tabs.widget(i).probe in applicable
            self.tabs.setTabIcon(i, self._tab_dot if on else QIcon())

    def _prefill_hall_channel(self, probe, channel, long_channel=None):
        """setText the auto-detected Hall (and longitudinal, when found) channel into a Hall
        tab's panel and mirror it into the focused file-entry's state (overlay-safety)."""
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            if tab.probe == probe and hasattr(tab.panel, "set_hall_channel"):
                tab.panel.set_hall_channel(channel)
                if long_channel is not None:
                    tab.panel.long_channel_edit.setText(str(int(long_channel)))
                tab.commit_focused_params()
                return

    def select_probe(self, probe: str) -> None:
        for i in range(self.tabs.count()):
            if self.tabs.widget(i).probe == probe:
                if self.tabs.currentIndex() != i:
                    self.tabs.setCurrentIndex(i)   # fires currentChanged -> _reanalyze_active
                    return                         # don't analyze+render a second time
                break
        self._reanalyze_active()

    #: GUI review U3a: the tab-switch / unit-change / style-change analysis runs on the
    #: tab's worker and is cached per tab on the full input set (ProbeTab.request_reanalyze).
    #: False keeps the synchronous seam -- the GUI test suite pins it (tests/gui/conftest.py)
    #: so its many load-then-inspect tests stay deterministic; test_o6e_refit_cache.py
    #: exercises the shipped async path.
    async_reanalyze = True

    def _reanalyze_active(self, *_):
        tab = self.tabs.currentWidget()
        if tab is None:
            return
        tab.controls.set_style(self.preset_store.global_style)     # global style applied on show
        if getattr(tab, "_is_overlay", None) is not None and tab._is_overlay():
            if self.async_reanalyze:
                tab.request_overlay_refresh()                       # unchanged overlay: no re-analysis
            else:
                tab.analyze_and_render()                            # ≥2 included files -> overlay from file list
            return
        if self.state.get_raw() is None:
            return
        if self.async_reanalyze:
            tab.request_reanalyze(self._deliver_reanalysis)
            return
        res = tab.analyze()
        if res is not None:
            if self._maybe_reroute(tab, res):
                return                           # landed on another tab; it renders itself
            tab.show_result(res, restore_layout=self.preset_store.last_used.get(tab.probe))
            tab.absorb_result(res)               # fitted values -> boxes + focused entry state

    def _deliver_reanalysis(self, tab, res) -> None:
        """Render a tab-switch Result (from the worker or the tab's cache)."""
        if res is None:
            return
        if tab is not self.tabs.currentWidget():
            return                               # user moved on: cached; switching back shows it
        if self._maybe_reroute(tab, res):
            return                               # landed on another tab; it renders itself
        if res is tab._last_result:
            # already absorbed: writing its fit into the boxes again would erase hand-set
            # model values (VERIFY-O6E B). Re-render only for a changed style, and redraw
            # the hand-set model curve the re-render drops.
            if tab.output.style != tab.controls.style:
                manual = tab.output.has_manual_curves()
                tab.show_result(res, restore_layout=self.preset_store.last_used.get(tab.probe))
                if manual:
                    tab._on_param_edited()
            return                               # switching back is instant
        tab.show_result(res, restore_layout=self.preset_store.last_used.get(tab.probe))
        tab.absorb_result(res)                   # fitted values -> boxes + focused entry state

    def _maybe_reroute(self, tab, res) -> bool:
        """A gated result can mean the file belongs on a DIFFERENT probe. Ask the core.

        The rule lives in `cryosweep_core.analyzers.dispatch`: when an analyzer gates on
        something no user input can fix (every gate's remedy empty -- e.g. acms `ac_data` on
        a DC-mode file), the core re-runs the runner-up probe and reports `rerouted_from`.
        The window must NOT restate that rule; a second detection rule in the GUI is how the
        two drift apart. It asks, and renders the answer.

        Every tab forces `probe_override`, which returns from dispatch before the reroute
        path is ever reached, so the question has to be asked with a clean config. That costs
        one dispatch and only on a GATED result -- an `ok` file pays nothing, and an analyzer
        that gates does so before its expensive work.

        Returns True when the file was moved to another tab (the caller must not render).
        """
        if getattr(res, "status", None) != "gated" or self._rerouting:
            return False
        rt = self.state.get_raw()
        if rt is None:
            return False
        self._rerouting = True                   # the target tab re-enters here; ask only once
        try:
            # Default config on purpose: routing depends on which analyzer can use the file
            # at all, never on the display unit system or any panel input.
            alt = analyze_file(rt, RunConfig.load(), self.registry)
        except Exception:
            return False                         # routing is a convenience, never a failure
        finally:
            self._rerouting = False
        data = alt.data or {}
        origin, target = data.get("rerouted_from"), data.get("probe")
        if not origin or not target or target == tab.probe:
            return False
        if not any(self.tabs.widget(i).probe == target for i in range(self.tabs.count())):
            return False                         # no tab for that probe in this window
        path = self._loaded_path
        for i in range(self.tabs.count()):
            t = self.tabs.widget(i)
            if t.probe == target and path is not None:
                t.set_files([str(path)])
        self._applicable = set(self._applicable) | {target}
        self._set_tab_indicators(self._applicable)
        # Never silent: a runner-up sits below confidence_min by construction, so the window
        # is overruling its own detector and has to say so.
        # Short by design: the chip shares one row with the file path. The full gate reason
        # ("all rows sentinel or every group dropped") is on the banner, which wraps.
        self.chip.setText(f"detected: {origin} → {target} (no usable {origin} data)")
        self.select_probe(target)
        return True

    def _on_field_unit_changed(self, text):
        self.preset_store.global_style = self.preset_store.global_style.model_copy(
            update={"field_unit": text})
        self._reanalyze_active()                    # pushes global_style to the active tab + re-renders
        self._save_presets_soon()

    def _on_load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load .dat", "", "PPMS data (*.dat);;All files (*)")
        if path:
            self.load_path(path)

    def _save_presets_soon(self):
        self._save_timer.start(300)

    def _on_save_timer(self):
        save_store(self.preset_store, self.preset_path)

    def _on_style_changed(self, style):
        self.preset_store.global_style = style
        self._save_presets_soon()

    def closeEvent(self, event):
        self._save_timer.stop()                                    # cancel pending debounce (no double write)
        self._save_geometry()
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            if getattr(tab, "_layout_state", None) is not None:
                self.preset_store.last_used[tab.probe] = tab._layout_state
        save_store(self.preset_store, self.preset_path)
        for i in range(self.tabs.count()):
            self.tabs.widget(i).stop_worker()
        super().closeEvent(event)

    def _on_tab_changed(self, *_):
        self._reanalyze_active()
        self._update_file_actions()
