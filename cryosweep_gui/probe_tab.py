from __future__ import annotations
import dataclasses
import json
import os
import pathlib
from collections import OrderedDict
from PySide6.QtCore import Qt, QTimer, QEvent, QThread
from PySide6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QPushButton, QFileDialog, QSplitter,
                             QScrollArea, QGroupBox, QLabel)
from cryosweep_core.config import RunConfig
from cryosweep_gui.worker import AnalyzeWorker, BatchAnalyzeWorker, run_analysis
from cryosweep_core.io.export import export_result
from cryosweep_core.plotting.export import save_figure, export_plots
from cryosweep_core.reports import build_report
from cryosweep_gui.export_dialog import ExportPlotsDialog
from cryosweep_gui.output_panel import OutputPanel
from cryosweep_gui.plot_controls import PlotControlsPanel
from cryosweep_gui.status_banner import StatusBanner   # type clarity; the banner is the window's
from cryosweep_core.plotting.presets import (drawable_layout, reconcile_layout,
                                             reconcile_overlay_layout)
from cryosweep_core.plotting.spec import PlotLayout, PlotEntry
from cryosweep_gui.preset_bar import PresetBar
from cryosweep_core.io.loader import load_dat
from cryosweep_core.plotting.catalog import OverlayFile
from cryosweep_gui.file_manager import FileManager
from cryosweep_gui import settings as gui_settings

_EXPORT_DIR_KEY = "export/last_dir"


def _overwrite_box(parent, paths):
    """The question asked before Export plots replaces files (GUI review U3d). Built
    separately from _confirm_overwrite so it can be inspected without a modal loop."""
    from PySide6.QtWidgets import QMessageBox
    names = [p.name for p in paths]
    shown = "\n".join(names[:8]) + (f"\n… and {len(names) - 8} more" if len(names) > 8 else "")
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Replace existing files?")
    box.setText(f"{len(names)} file(s) already exist in {paths[0].parent} and will be replaced:")
    box.setInformativeText(shown)
    box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
    box.button(QMessageBox.StandardButton.Yes).setText("Replace")
    box.setDefaultButton(QMessageBox.StandardButton.Cancel)
    return box


def _confirm_overwrite(parent, paths) -> bool:
    from PySide6.QtWidgets import QMessageBox
    return _overwrite_box(parent, paths).exec() == QMessageBox.StandardButton.Yes

_EXPORTABLE = ("ok", "gated", "low_confidence")
_RENDERABLE = ("ok", "low_confidence")          # statuses that carry plottable data (gated/error do not)


def _merge_user_edits(new: dict, snap: dict, live: dict) -> dict:
    """*new* (the entry's post-refit state, fitted values folded in) with every key the user
    changed between *snap* (panel at refit start) and *live* (panel at completion) taken
    from *live*. Dict values (the Debye-Einstein 'val'/'fix' maps) merge per sub-key, so a
    box the user typed keeps their value while the untouched ones still show the fit."""
    out = dict(new)
    for k, v in live.items():
        if k not in snap or snap[k] == v:
            continue
        if isinstance(v, dict) and isinstance(snap[k], dict) and isinstance(new.get(k), dict):
            out[k] = {**new[k], **{sk: sv for sk, sv in v.items() if snap[k].get(sk) != sv}}
        else:
            out[k] = v
    return out


class _FileEntry:
    __slots__ = ("file_id", "path", "label", "include", "colour", "result", "state")
    def __init__(self, file_id, path, label):
        self.file_id = file_id; self.path = path; self.label = label
        self.include = True; self.colour = None; self.result = None; self.state = {}

def export_notice(n_written, skipped, out_dir) -> str:
    """Status text after a figure export. Kinds with no data in this file are expected and
    stay unnamed; a kind whose render failed is named with its reason."""
    msg = f"Exported {n_written} file(s) → {out_dir}"
    failed = [f"{k} ({why})" for k, why in skipped if str(why).startswith("render failed")]
    return msg + (" — not drawn: " + "; ".join(failed) if failed else "")


class ProbeTab(QWidget):
    def __init__(self, probe, panel, registry, get_raw, get_unit):
        super().__init__()
        self.probe = probe
        self.panel = panel
        self._registry = registry
        self._get_raw = get_raw
        self._get_unit = get_unit
        self._last_result = None
        self._worker = None
        self._batch_worker = None                # item 4: async analyze_and_render
        self._batch_jobs = None                  # entries aligned with the running batch
        self._batch_snapshot = None              # (focus, panel state) when that batch started
        self._pending_rerun = False              # a request arrived mid-flight (coalesced)
        # U3a: tab-switch analysis runs on self._worker and is cached per tab, keyed on the
        # FULL analysis input (see _input_key), so switching back is instant and a changed
        # input can never be answered with an old result.
        self._result_cache: OrderedDict = OrderedDict()
        self._cache_raw = None                   # the RawTable the cache entries belong to
        self._reanalyze_job = None               # (key, deliver) of the in-flight tab-switch analysis
        self._reanalyze_worker = None            # the worker that job belongs to
        self._pending_reanalyze = None           # a deliver callback waiting for a free worker
        self._analysis_key = None                # key of the in-flight Analyze-button run
        self._overlay_key = None                 # compare mode: inputs the shown overlay was made from
        self._files: list[_FileEntry] = []
        self._next_id = 0
        self._focus = 0                          # index of the focused entry (export/report target)
        self.output = OutputPanel()
        self.output.input_labels = panel.field_labels()
        # VERIFY-O6E A: while an analysis runs, the previous plots and table are OUTDATED.
        # A translucent cover over the whole output pane dims them and says so; it lets
        # mouse events through and lifts when the new result (or an error) lands.
        self._stale_cue = QLabel("recalculating…", self.output)
        self._stale_cue.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._stale_cue.setStyleSheet(
            "QLabel { background: rgba(255, 255, 255, 170); color: #333;"
            " font-size: 16pt; font-weight: bold; }")
        self._stale_cue.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._stale_cue.hide()
        self.output.installEventFilter(self)

        self.controls = PlotControlsPanel(registry)
        self.controls.setMinimumWidth(280)
        self.controls.layout_changed.connect(self._apply_layout)
        self.controls.style_changed.connect(self._apply_style)
        self._layout_state = None
        self._mw = None
        self.output.layout_edited.connect(self._persist_last_used)

        self.preset_bar = PresetBar(self.probe)
        self.file_manager = FileManager(self)
        # item 4: these two paths froze the UI for the full analysis (~150-250 ms per
        # heat-capacity refit); they now go through the same worker pattern as Analyze.
        # analyze_and_render itself stays as the synchronous seam (tests, _reanalyze_active).
        self.file_manager.changed.connect(self.request_analyze_and_render)
        if hasattr(self.panel, "refit_requested"):
            self.panel.refit_requested.connect(self.request_analyze_and_render)
        if hasattr(self.panel, "param_edited"):
            self.panel.param_edited.connect(self._on_param_edited)
        if hasattr(self.panel, "curve_span_edited"):
            self.panel.curve_span_edited.connect(self._on_curve_span_edited)
        # U3e: every input refits when the user leaves it changed. Commits arriving in one
        # event-loop turn coalesce into ONE refit (a 0 ms single-shot timer), and a refit
        # requested while one runs is coalesced again by request_analyze_and_render.
        self._refit_timer = QTimer(self)
        self._refit_timer.setSingleShot(True)
        self._refit_timer.setInterval(0)
        self._refit_timer.timeout.connect(self._auto_refit)
        if hasattr(self.panel, "inputs_committed"):
            self.panel.inputs_committed.connect(self._refit_timer.start)
            self.panel.wire_auto_refit()

        # ── 3-zone splitter: [left-inputs | center-output | right-controls] ──
        left_widget = QWidget()
        left = QVBoxLayout(left_widget)
        left.addWidget(self.file_manager)
        _preset_box = QGroupBox("Plot preset"); _pbl = QVBoxLayout(_preset_box)
        _pbl.setContentsMargins(6, 6, 6, 6); _pbl.addWidget(self.preset_bar)
        left.addWidget(_preset_box)
        left.addWidget(self.panel)
        self.analyze_btn = QPushButton("Analyze")
        self.export_btn = QPushButton("Export CSV")
        self.report_btn = QPushButton("Save report")
        self.saveplot_btn = QPushButton("Save plot")
        self.exportplots_btn = QPushButton("Export plots…")
        left.addStretch(1)                        # pack inputs to top; no controls here anymore
        # The action buttons live in a fixed footer BELOW the scrolling inputs (GUI review
        # U1e): inside the scroll area, the heat-capacity panel pushed Analyze and every
        # export button below the fold, reachable only by scrolling.
        actions = QWidget()
        act = QVBoxLayout(actions)
        act.setContentsMargins(6, 4, 6, 6)
        for b in (self.analyze_btn, self.export_btn, self.report_btn, self.saveplot_btn,
                  self.exportplots_btn):
            act.addWidget(b)
        self._toggle_btn = QPushButton("◀ Controls")
        self._toggle_btn.setFixedHeight(22)
        self._toggle_btn.setToolTip("Show/hide the plot controls panel")
        act.addWidget(self._toggle_btn)

        self._left_scroll = QScrollArea()
        self._left_scroll.setWidgetResizable(True)
        # AsNeeded, not AlwaysOff (KNOWN-ISSUES #17): AlwaysOff turned any content overflow
        # into invisible, unreachable controls — the exact failure this scroll area exists
        # to prevent. With the measured pane width below the bar normally never shows.
        self._left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._left_scroll.setWidget(left_widget)
        self._left_pane = QWidget()
        lp = QVBoxLayout(self._left_pane)
        lp.setContentsMargins(0, 0, 0, 0); lp.setSpacing(0)
        lp.addWidget(self._left_scroll, 1)
        lp.addWidget(actions, 0)

        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.addWidget(self._left_pane)     # pane 0: inputs (scrollable) + actions
        self._splitter.addWidget(self.output)     # pane 1: plots
        self._splitter.addWidget(self.controls)   # pane 2: plot controls (right)
        self._splitter.setStretchFactor(0, 0)     # left: fixed
        self._splitter.setStretchFactor(1, 1)     # center: absorbs extra space
        self._splitter.setStretchFactor(2, 0)     # right: fixed
        # Initial left width by MEASUREMENT (KNOWN-ISSUES #17): a fixed 300 px sat below
        # the panel content's minimum width, so at every default window size the file row's
        # third button ("Colour…") was clipped off with no scrollbar to reach it. Measure
        # the realized minimum + a margin for the frame; the centre pane absorbs the rest.
        left0 = max(300, left_widget.minimumSizeHint().width() + 20)
        self._splitter.setSizes([left0, max(400, 1100 - left0), 300])
        self._cached_splitter_sizes: list[int] | None = None
        self._controls_visible: bool = True       # logical state (default open)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._splitter)

        self.analyze_btn.clicked.connect(self._on_analyze)
        self.export_btn.clicked.connect(self._on_export)
        self.report_btn.clicked.connect(self._on_report)
        self.saveplot_btn.clicked.connect(self._on_saveplot)
        self.exportplots_btn.clicked.connect(self._on_export_plots)
        self._toggle_btn.clicked.connect(self._on_toggle_controls)
        self._gate_buttons(None)

        # the window injects this so the tab can push status to the shared banner
        self.banner: StatusBanner | None = None

    # ---- the seam: pure, synchronous, returns a Result (caller renders) ----
    def _build_cfg(self, rt):
        """Apply panel overrides/patch to *rt* and return (rt_patched, RunConfig). Pure helper."""
        overrides = {"unit_system": self._get_unit(), "probe_override": self.probe}
        overrides.update(self.panel.build_overrides())
        patch = self.panel.build_header_patch()
        if patch:
            from cryosweep_core.io.header import apply_sample_inputs
            rt = apply_sample_inputs(rt, patch)
        return rt, RunConfig.load(**overrides)

    def _prepare(self):
        """GUI-thread: read the panel widgets -> (rt, cfg), or None if no file is loaded."""
        rt = self._get_raw()
        if rt is None:
            return None
        return self._build_cfg(rt)

    def _show_no_result(self, plot_text: str, banner_text: str, error: bool) -> None:
        """Clear the tab to a no-result state: nothing plotted, nothing exportable."""
        self._last_result = None
        self.output.show_message(plot_text)
        if hasattr(self.panel, "show_comparison"):
            self.panel.show_comparison(None)        # the panel's own result line is stale too
        self._gate_buttons(None)
        if self.banner is not None:
            (self.banner.show_error if error else self.banner.show_message)(banner_text)

    def _show_no_files(self) -> None:
        """Every file unticked or removed: clear plots, table and the busy text, and gate
        the export buttons. Rendering nothing used to leave the old plots, a permanent
        "analyzing…" and dead buttons on screen (GUI review D7)."""
        self._show_no_result(
            "No file included — tick a file in the list at left, or add one.",
            "No file included in this tab — tick a file in the list, or load / add one.",
            error=False)

    def _inputs_invalid(self) -> bool:
        """Validate the panel (marking bad boxes). On any error, refuse to analyse: clear
        the stale result, name every bad box on the banner, return True (review D5)."""
        errs = self.panel.validate()
        if not errs:
            return False
        msgs = "; ".join(m for _e, m in errs)
        self._show_no_result("Not analysed: an input is invalid (marked in red at left).",
                             f"Invalid input — not analysed: {msgs}", error=True)
        return True

    def analyze(self):
        """Synchronous analysis (used by tests, the sync fallback, and main_window auto-reanalyze).
        Returns None -- with the reason on screen -- when a panel input is invalid."""
        if self._inputs_invalid():
            return None
        prep = self._prepare()
        if prep is None:
            return None
        return run_analysis(prep[0], prep[1], self._registry)

    def _worker_running(self) -> bool:
        return any(w is not None and w.isRunning() for w in (self._worker, self._batch_worker))

    def _join_delivering_worker(self) -> None:
        """Called first in every worker result handler. A worker emits its result as the
        last statement of run(), so when the queued result is processed here its thread can
        still report isRunning(). Anything the handler then asks of _worker_running() (a
        coalesced re-run, a tab-switch analysis, the re-enabled Analyze button) would see a
        busy worker, park the request again and never run it. The worker has nothing left
        to do but return, and needs nothing from this thread to do so, so the wait is
        short and cannot deadlock."""
        src = self.sender()
        if isinstance(src, QThread) and src is not QThread.currentThread():
            src.wait()

    def request_analysis(self):
        """Async: run analyze_file off the GUI thread; render on the GUI thread when done."""
        if self._worker_running():
            return                               # ignore re-entrant requests while one is running
        if self._inputs_invalid():
            return
        prep = self._prepare()
        if prep is None:
            if self.banner is not None:
                self.banner.show_message("Load a .dat file first.")
            return
        self._analysis_key = self._input_key()
        self._snapshot_inputs()
        self._set_busy(True)
        self._worker = AnalyzeWorker(prep[0], prep[1], self._registry)
        self._worker.done.connect(self._on_analyzed)
        self._worker.start()

    def _on_analyzed(self, result):              # GUI thread (queued delivery)
        self._join_delivering_worker()
        self._set_busy(False)
        key, self._analysis_key = self._analysis_key, None
        self._cache_put(key, result)
        if key is not None and key[0] != self._file_token():
            # computed for a file that has since been replaced: never shown
            self._drain_pending()
            return
        restore = self._mw.preset_store.last_used.get(self.probe) if self._mw else None
        self.show_result(result, restore_layout=restore)
        self.absorb_result(result)               # fitted values -> boxes + focused entry state
        self._cache_put(self._input_key(), result)   # the absorbed (post-fit) inputs too
        # _pending_rerun is armed when EITHER worker is in flight, so it must be consumed by
        # whichever one finishes: a file-list change arriving during an Analyze would
        # otherwise never be run (stale display) and would leak one spurious rerun later.
        self._drain_pending()

    def _drain_pending(self) -> None:
        """Run whatever was coalesced while a worker was busy: a refit/file-list rerun
        and/or a tab-switch analysis. Each request re-coalesces if the other started."""
        if self._pending_rerun:
            self._pending_rerun = False
            self.request_analyze_and_render()
        if self._pending_reanalyze is not None:
            deliver, self._pending_reanalyze = self._pending_reanalyze, None
            self.request_reanalyze(deliver)

    # ---- U3a: the tab-switch analysis (off the GUI thread, cached) ----
    def _input_key(self):
        """The FULL analysis input for the loaded file: which table (identity -- a reload
        is a new object), the header patch and every RunConfig override (unit system and
        probe included). analyze_file is a function of exactly these plus the fixed
        registry, so equal keys mean an equal analysis. None when no file is loaded."""
        raw = self._get_raw()
        if raw is None:
            return None
        overrides = {"unit_system": self._get_unit(), "probe_override": self.probe}
        overrides.update(self.panel.build_overrides())
        if hasattr(self.panel, "cache_key_overrides"):
            overrides = self.panel.cache_key_overrides(overrides)
        blob = json.dumps({"o": overrides, "p": self.panel.build_header_patch()},
                          sort_keys=True, default=repr)
        return (self._file_token(), blob)

    def _file_token(self):
        """Which load the table belongs to: (load generation, path, identity). Every async
        request carries it (inside _input_key) and a result whose token is no longer current
        is dropped -- it never reaches the plots or the shared banner."""
        raw = self._get_raw()
        if raw is None:
            return None
        gen = getattr(getattr(self._mw, "state", None), "generation", None)
        return (gen, str(getattr(raw, "path", "") or ""), id(raw))

    def _is_active_tab(self) -> bool:
        """True when this tab is the one on screen (or there is no window to ask)."""
        tabs = getattr(self._mw, "tabs", None)
        return tabs is None or tabs.currentWidget() is self

    _CACHE_MAX = 16

    def _cache_put(self, key, result) -> None:
        if key is None or result is None:
            return
        raw = self._get_raw()
        if raw is None or key[0] != self._file_token():
            return                               # computed for a table no longer loaded
        if self._cache_raw is not raw:           # a new table: every old entry is void
            self._result_cache.clear()
            self._cache_raw = raw
        self._result_cache[key] = result
        self._result_cache.move_to_end(key)
        while len(self._result_cache) > self._CACHE_MAX:
            self._result_cache.popitem(last=False)

    def _cache_get(self, key):
        if key is None or self._cache_raw is not self._get_raw():
            return None
        res = self._result_cache.get(key)
        if res is not None:
            self._result_cache.move_to_end(key)
        return res

    def request_reanalyze(self, deliver) -> None:
        """Analyse the loaded file with the live panel inputs and hand the Result to
        deliver(tab, result) -- at once on a cache hit, else from the worker. A result whose
        inputs were superseded while it computed is cached under ITS key but never
        delivered: the tab re-runs for the current inputs instead."""
        if self._inputs_invalid():
            return
        key = self._input_key()
        if key is None:
            return
        hit = self._cache_get(key)
        if hit is not None:
            self._snapshot_inputs()
            deliver(self, hit)
            return
        if self._worker_running():
            self._pending_reanalyze = deliver    # coalesced: the latest switch wins
            return
        prep = self._prepare()
        if prep is None:
            return
        self._reanalyze_job = (key, deliver)
        self._snapshot_inputs()
        self._set_busy(True)
        self._worker = AnalyzeWorker(prep[0], prep[1], self._registry)
        self._reanalyze_worker = self._worker
        self._worker.done.connect(self._on_reanalyzed)
        self._worker.start()

    def _on_reanalyzed(self, result):            # GUI thread (queued delivery)
        # Final polish item 6: a worker can finish (isRunning() False) while its queued
        # `done` is still undelivered; a request in that gap starts a second worker and
        # overwrites the job, so two signals arrive for one job -- the second found None
        # and crashed ("cannot unpack NoneType"). A signal with no job in flight, or from a
        # worker that is no longer the job's, is late: ignore it (and leave the busy state
        # to the worker that owns it).
        self._join_delivering_worker()
        job = self._reanalyze_job
        src = self.sender()
        if job is None or (src is not None and self._reanalyze_worker is not None
                           and src is not self._reanalyze_worker):
            return
        self._set_busy(False)
        key, deliver = job
        self._reanalyze_job = None
        self._reanalyze_worker = None
        self._cache_put(key, result)
        if self._input_key() != key:
            # inputs changed while it computed: showing it would be a stale display. Re-run
            # for the current inputs only while this tab is on screen -- a hidden tab would
            # analyse the NEW file with its own probe and post that to the shared banner;
            # switching back to it asks again anyway.
            if self._pending_reanalyze is None and self._is_active_tab():
                self._pending_reanalyze = deliver
        else:
            deliver(self, result)
            self._cache_put(self._input_key(), result)   # the absorbed (post-fit) inputs too
        self._drain_pending()

    def request_overlay_refresh(self) -> None:
        """Compare mode on tab switch: re-render from the entries' own results when nothing
        they were computed from has changed; otherwise the async batch refit."""
        self.commit_focused_params()
        if (self._overlay_key is not None and self._overlay_key == self._overlay_key_now()
                and all(e.result is not None for e in self._included())):
            if self.output.style != self.controls.style:
                self._render_files()
            return
        self.request_analyze_and_render()

    def _overlay_key_now(self):
        def mtime(p):
            try:
                return os.path.getmtime(p)
            except OSError:
                return None
        return json.dumps([self._get_unit(),
                           [(e.path, mtime(e.path), e.include, e.state) for e in self._files]],
                          sort_keys=True, default=repr)

    def _recache_after_batch(self) -> None:
        """A refit/file-list analysis just rendered. Every older tab-switch entry may now
        disagree with the screen (start values are outside the key, so a pre-fit result
        would match a post-fit panel): drop them, and keep the shown single-file result
        when it is the loaded file analysed with the panel's current inputs."""
        self._result_cache.clear()
        inc = self._included()
        raw = self._get_raw()
        if len(inc) != 1 or raw is None or not (0 <= self._focus < len(self._files)):
            return
        if inc[0] is not self._files[self._focus]:
            return
        if str(getattr(raw, "path", None) or "") != str(inc[0].path):
            return
        self._cache_put(self._input_key(), inc[0].result)

    def _snapshot_inputs(self) -> None:
        """U3e baseline: the inputs about to be analysed (a field left unchanged from these
        does not refit)."""
        if hasattr(self.panel, "snapshot_inputs"):
            self.panel.snapshot_inputs()

    def _auto_refit(self) -> None:
        """U3e: the coalesced refit after one or more inputs were left changed."""
        if not self._included():
            return                               # nothing to analyse yet: no banner noise
        self.request_analyze_and_render()

    def absorb_result(self, result) -> None:
        """2(a) for the paths that analyze from the LIVE panel widgets (the async Analyze
        button, MainWindow._reanalyze_active): write the fitted values into the boxes and
        commit them to the focused entry's stored state, so the set_state restore on the
        next render shows the fit, not the starting guesses. analyze_and_render covers its
        own entries via fitted_state_patch instead (per-entry, overlay-correct)."""
        if result is None or not hasattr(self.panel, "absorb_result"):
            return
        if self.panel.absorb_result(result):
            self.commit_focused_params()

    def _on_param_edited(self):
        """2(b): a USER edited a model-parameter box. Draw/update the live 'model (manual)'
        curve — a model evaluation, never a refit, and never labelled as one."""
        if self._last_result is None or not hasattr(self.panel, "manual_model_curve"):
            return
        curve = self.panel.manual_model_curve(self._last_result)
        if curve is None:
            self.output.clear_manual_curves()    # unphysical hand-set params: no curve
            return
        x, y, label = curve
        self.output.update_manual_curve(("hc_full_cp_t", "cp_vs_t"), x, y, label)

    def _on_curve_span_edited(self):
        """A new "Curve to" limit re-spans a manual curve already on screen. It draws none
        by itself: until a parameter is edited, the fitted curve is the only one."""
        if self.output.has_manual_curves():
            self._on_param_edited()

    def eventFilter(self, obj, event):
        # getattr: when a tab in a reference cycle is collected, the GC clears the wrapper's
        # __dict__ BEFORE the C++ widget dies, and the dying children still send events here;
        # a plain self.output then raised inside whatever unrelated code triggered that GC
        # pass (an order-dependent failure in the GUI suite).
        out = getattr(self, "output", None)
        if out is not None and obj is out and event.type() == QEvent.Type.Resize:
            self._stale_cue.setGeometry(self.output.rect())
        return super().eventFilter(obj, event)

    def _set_busy(self, busy):
        self.analyze_btn.setEnabled(not busy)
        if busy:
            self._stale_cue.setGeometry(self.output.rect())
            self._stale_cue.raise_()
            self._stale_cue.show()
        else:
            self._stale_cue.hide()
        # busy must be visible at the pointer, not only as grey text (GUI review U3b), and a
        # refit button clicked mid-flight would only be coalesced and silently deferred
        self.setCursor(Qt.CursorShape.WaitCursor) if busy else self.unsetCursor()
        # Restore each refit button's PRIOR state afterwards: re-enabling unconditionally
        # would undo a panel's own "no data -> greyed" decision (verifier note on U3b).
        prev = getattr(self, "_refit_prev_enabled", None)
        for b in getattr(self.panel, "refit_buttons", lambda: [])():
            if busy:
                if prev is None:
                    self._refit_prev_enabled = prev = {}
                prev.setdefault(id(b), b.isEnabled())
                b.setEnabled(False)
            else:
                b.setEnabled(True if prev is None else prev.get(id(b), True))
        if not busy:
            self._refit_prev_enabled = None
        if busy:
            # Pending-analysis guard: every result consumer acts on the PREVIOUS result
            # while an analysis is in flight (e.g. Export CSV straight after an overlay
            # add would silently export the pre-add state). Disable them; the completion
            # render's _gate_buttons re-enables them from the fresh result.
            for b in (self.export_btn, self.report_btn, self.saveplot_btn,
                      self.exportplots_btn):
                b.setEnabled(False)
            if self.banner is not None:
                self.banner.show_message("analyzing…")

    def stop_worker(self):
        """Join running workers (called on window close so no QThread is destroyed mid-run)."""
        for w in (self._worker, self._batch_worker):
            if w is not None and w.isRunning():
                w.wait()

    def _backed_kinds(self, results) -> list[str]:
        """Kinds with data behind them for these results (stamped into PlotLayout.known so a
        restore can tell newly-backed kinds from user-unchecked ones)."""
        probe = (results[0].data or {}).get("probe")
        return [k.key for k in self._registry.plot_kinds_for(probe)
                if any(k.series(r) for r in results)]

    def show_result(self, result, restore_layout=None, restore_exact=False) -> None:
        """restore_exact=True applies restore_layout as-is (named presets: the subset is
        deliberate); False (last_used) also brings in kinds that became backed since save."""
        self._last_result = result
        self.controls.blockSignals(True)
        try:
            self.controls.set_result(result, self.probe)          # checkboxes for backed kinds (all on)
            self._restore_notes = []
            if restore_layout is not None:
                if not restore_exact:
                    # automatic "last used" restore: keys saved on another file are expected
                    # (R9 round 7 follow-up) -- keep the matching ones quietly, fall back to the
                    # kind's defaults when none match; never an empty card. A layout the user
                    # loads (restore_exact) stays strict below.
                    restore_layout, self._restore_notes = self._auto_restore_curves(
                        restore_layout, result)
                lay_warn: list = []
                restored = reconcile_layout(restore_layout, result, self._registry,
                                            add_newly_backed=not restore_exact,
                                            warnings=lay_warn)
                if lay_warn:      # R9 round 7: dropped curve keys are said, never silent
                    result = result.model_copy(
                        update={"warnings": [*(result.warnings or []), *lay_warn]})
                    self._last_result = result
                if restore_exact:
                    # a named preset lists what it WANTS; show only what this file can draw
                    # (GUI review D13/U4d: "All plots" gave 13 empty cards on one HC file)
                    restored = drawable_layout(restored, [result], self._registry)
                self.controls.set_enabled_set([e.kind for e in restored.plots])
                self._layout_state = restored
            else:
                self._layout_state = self.controls.current_layout().model_copy(
                    update={"known": self._backed_kinds([result])})
        finally:
            self.controls.blockSignals(False)
        self.output.style = self.controls.style
        self.output.show_result(result, self._layout_state)
        if hasattr(self.panel, "show_comparison"):
            self.panel.show_comparison((result.data or {}).get("comparison"))
        self._gate_buttons(result)
        if self.banner is not None:
            if self._restore_notes:
                self.banner.show_result(result, notes=tuple(self._restore_notes),
                                        input_labels=self.output.input_labels)
            else:
                self.banner.show_result(result, input_labels=self.output.input_labels)

    def _auto_restore_curves(self, layout, result):
        """(layout, notes) for an automatic restore: per plot, curve keys this file has are
        kept; with some unknown -> they are left out quietly; with none known -> the kind's
        default selection (curves=None). Notes are status text, not result warnings."""
        probe = (result.data or {}).get("probe")
        by_key = {k.key: k for k in self._registry.plot_kinds_for(probe)}
        plots, notes = [], []
        for e in layout.plots:
            spec, kind = e.spec, by_key.get(e.kind)
            if kind is not None and spec.curves:
                valid = {s.key for s in kind.series(result)}
                keep = [k for k in spec.curves if k in valid]
                if not keep:
                    spec = spec.model_copy(update={"curves": None})
                    notes.append(f"{kind.label}: saved curve selection does not match this "
                                 "file; showing defaults")
                elif len(keep) < len(spec.curves):
                    spec = spec.model_copy(update={"curves": keep})
                    notes.append(f"{kind.label}: saved curves not in this file left out")
            plots.append(PlotEntry(kind=e.kind, spec=spec))
        return layout.model_copy(update={"plots": plots}), notes

    def _apply_layout(self, layout):
        new_kinds = [e.kind for e in layout.plots]
        old = {e.kind: e for e in (self._layout_state.plots if self._layout_state else [])}
        merged = [old.get(k) or PlotEntry(kind=k) for k in new_kinds]   # preserve edited specs across toggles
        self._layout_state = PlotLayout(
            plots=merged,
            known=self._layout_state.known if self._layout_state else None)  # keep backed-at-save set
        if self._is_overlay():
            self._render_files(); self._persist_last_used(); return
        if self._last_result is not None:
            self.output.style = self.controls.style
            self.output.show_result(self._last_result, self._layout_state)
            self._gate_buttons(self._last_result)
            self._persist_last_used()

    def _apply_style(self, style):
        self.output.style = style
        if self._is_overlay():
            self._render_files(); return
        if self._last_result is not None and self._layout_state is not None:
            self.output.show_result(self._last_result, self._layout_state)

    def _persist_last_used(self):
        if self._mw is not None and self._layout_state is not None:
            self._mw.preset_store.last_used[self.probe] = self._layout_state.model_copy(deep=True)
            self._mw._save_presets_soon()

    def bind_window(self, mw):
        """Injected by MainWindow after the store exists (like `banner`)."""
        self._mw = mw
        self.preset_bar.bind(mw.preset_store, self, mw._save_presets_soon)

    # ---- file list (C1: shared params via self.panel) ----
    def _dedup_label(self, path):
        base = pathlib.Path(path).stem
        taken = {e.label for e in self._files}
        if base not in taken:
            return base
        i = 2
        while f"{base} ({i})" in taken:
            i += 1
        return f"{base} ({i})"

    def add_file(self, path):
        e = _FileEntry(self._next_id, str(path), self._dedup_label(path))
        self._next_id += 1
        self._files.append(e)
        return e

    def set_files(self, paths):
        self._files = []; self._next_id = 0; self._focus = 0
        for p in paths:
            self.add_file(p)
        if getattr(self, "file_manager", None) is not None:
            self.file_manager.refresh()

    def add_overlay_path(self, path):
        self.add_file(path)
        self.file_manager.refresh()
        self.file_manager.changed.emit()

    def remove_file(self, idx):
        self.commit_focused_params()                 # snapshot edits before any index shift
        if 0 <= idx < len(self._files):
            self._files.pop(idx)
            self._focus = min(self._focus, max(0, len(self._files) - 1))

    def set_include(self, idx, on):
        if 0 <= idx < len(self._files):
            self._files[idx].include = bool(on)

    def set_colour(self, idx, colour):
        if 0 <= idx < len(self._files):
            self._files[idx].colour = colour

    def _included(self):
        return [e for e in self._files if e.include]

    def _is_overlay(self):
        return len(self._included()) >= 2

    def commit_focused_params(self):
        """Read the panel widgets into the focused entry's saved state."""
        if 0 <= self._focus < len(self._files):
            self._files[self._focus].state = self.panel.get_state()

    def focus_file(self, idx):
        """Bind the panel to entry idx: commit the old focus, then load idx's saved state into the panel."""
        if not (0 <= idx < len(self._files)):
            return
        self.commit_focused_params()
        self._focus = idx
        self.panel.set_state(self._files[idx].state)
        self._snapshot_inputs()                  # another file's inputs: not an edit
        # a manual model curve was computed from the PREVIOUS file's boxes; never let it
        # linger over another file's plot
        self.output.clear_manual_curves()
        self._follow_focus()

    def _follow_focus(self):
        """Compare mode: the highlighted row IS the export / report target (owner decision
        2026-11-14: exports write the selected file only). Re-point _last_result and make
        the result table and banner show that same file, so what is on screen, what is
        named and what is written can never disagree (GUI review D2). An excluded or
        not-yet-analysed row has nothing to show; the previous target stays."""
        if len(self._files) < 2 or not (0 <= self._focus < len(self._files)):
            return
        e = self._files[self._focus]
        if not e.include or e.result is None or e.result is self._last_result:
            return
        self._last_result = e.result
        self.output.show_table(e.result)
        self._gate_buttons(e.result)
        if self.banner is not None:
            self.banner.show_result(e.result, notes=(f"selected file: {e.label}",),
                                    input_labels=self.output.input_labels)

    def _prepare_entry(self, entry):
        """Build (rt, cfg) for one entry using the entry's own saved params (C2). Returns None on load failure."""
        try:
            rt = load_dat(entry.path)
        except Exception:
            return None
        self.panel.set_state(entry.state)                     # transiently load the entry's params
        if self.panel.validate(mark=False):                   # an invalid saved box: not analysed
            return None                                       # (named as a failure in the note)
        return self._build_cfg(rt)

    def analyze_and_render(self):
        """Sync analyze of all included entries -> render (A/B if 1, overlay if ≥2)."""
        self.commit_focused_params()                          # snapshot live edits before the transient set_state loop
        inc = self._included()
        if not inc:
            self._show_no_files()
            return
        if self._inputs_invalid():
            return
        jobs = [(self._prepare_entry(e), e) for e in inc]
        for prep, e in jobs:
            e.result = run_analysis(prep[0], prep[1], self._registry) if prep else None
            # 2(a): fold each entry's OWN fitted params into that entry's stored state, so
            # the set_state restore below (and any later focus switch) shows the fit rather
            # than the starting guesses. A declined fit patches nothing.
            if e.result is not None and hasattr(self.panel, "fitted_state_patch"):
                patched = self.panel.fitted_state_patch(e.state, e.result)
                if patched is not None:
                    e.state = patched
        self._render_files()
        if self._files:                                       # restore the panel to the focused entry
            self.panel.set_state(self._files[self._focus].state)
            self.commit_focused_params()                      # the state AS SHOWN (spin-box rounding)
        self._snapshot_inputs()
        self._overlay_key = self._overlay_key_now()
        self._recache_after_batch()

    def request_analyze_and_render(self):
        """Item 4: analyze_and_render off the GUI thread. Preparation (widget reads) stays
        here; the per-file analyses run on BatchAnalyzeWorker; rendering happens on queued
        delivery. A request arriving mid-flight is COALESCED into one rerun — dropping a
        refit would silently leave a stale display on screen."""
        if self._worker_running():
            self._pending_rerun = True
            return
        self.commit_focused_params()                          # snapshot live edits before the transient set_state loop
        inc = self._included()
        if not inc:
            self._show_no_files()
            return
        if self._inputs_invalid():
            return
        jobs = [(self._prepare_entry(e), e) for e in inc]
        if self._files:                                     # panel back to the focused entry while we wait
            self.panel.set_state(self._files[self._focus].state)
        # what the panel showed when the refit started: anything that differs from it on
        # completion was typed by the user in the meantime and must survive (review D4)
        self._batch_snapshot = (self._focus, self.panel.get_state())
        self._batch_jobs = jobs
        self._batch_token = self._file_token()
        self._snapshot_inputs()
        self._set_busy(True)
        self._batch_worker = BatchAnalyzeWorker([prep for prep, _ in jobs], self._registry)
        self._batch_worker.done.connect(self._on_batch_analyzed)
        self._batch_worker.start()

    def _on_batch_analyzed(self, results):        # GUI thread (queued delivery)
        self._join_delivering_worker()
        self._set_busy(False)
        token, self._batch_token = getattr(self, "_batch_token", None), None
        if self._pending_rerun or token != self._file_token():
            # Superseded while it computed (another edit / file-list change queued a rerun,
            # or the loaded file was replaced): rendering it would flash a stale result.
            # Nothing is folded into the entries; edits typed meanwhile are still only in
            # the widgets, and the coalesced rerun commits them first.
            self._batch_snapshot = None
            self._batch_jobs = None
            self._overlay_key = None
            self._result_cache.clear()
            self._drain_pending()
            return
        snap_focus, snap = getattr(self, "_batch_snapshot", None) or (None, None)
        self._batch_snapshot = None
        # Edits made while the worker ran live only in the widgets. Read them before the
        # restore below overwrites the panel. A focus switch mid-flight already committed
        # them to the old entry (focus_file commits), so only the same-focus case remains.
        live = (self.panel.get_state()
                if snap is not None and snap_focus == self._focus else None)
        for (prep, e), res in zip(self._batch_jobs, results):
            e.result = res
            # 2(a), same as the sync path: fold each entry's own fitted params into its state
            if e.result is not None and hasattr(self.panel, "fitted_state_patch"):
                patched = self.panel.fitted_state_patch(e.state, e.result)
                if patched is not None:
                    e.state = patched
        self._batch_jobs = None
        if live is not None and 0 <= self._focus < len(self._files):
            foc = self._files[self._focus]
            foc.state = _merge_user_edits(foc.state, snap, live)
        self._render_files()
        if self._files:                                       # restore the panel to the focused entry
            self.panel.set_state(self._files[self._focus].state)
            self.commit_focused_params()                      # the state AS SHOWN (spin-box rounding)
        # the shown overlay matches its entries' inputs only if nobody typed mid-flight
        clean = live is None or live == snap
        self._overlay_key = self._overlay_key_now() if clean else None
        if clean:
            self._recache_after_batch()
        else:
            self._result_cache.clear()
        self._drain_pending()                                 # one coalesced rerun, with fresh widget/file state

    def sync_panel_to_focus(self):
        """Load the focused entry's saved params into the panel (no commit). Used after a remove."""
        if 0 <= self._focus < len(self._files):
            self.panel.set_state(self._files[self._focus].state)

    def _render_files(self):
        inc = self._included()
        usable = [e for e in inc if e.result is not None and e.result.status in _RENDERABLE]
        note = None
        if usable and len(usable) < len(inc):                 # rendered something but hid some files
            dropped = [e.label for e in inc if e not in usable]
            note = f"{len(dropped)} of {len(inc)} file(s) not plotted (gated/error/load failure): {', '.join(dropped)}"
        if not inc:
            self._show_no_files()
            return
        if not usable:
            # nothing plottable -> show the first included result (if any) so its status/gate is visible
            first = next((e.result for e in inc if e.result is not None), None)
            if first is not None:
                self.show_result(first, restore_layout=self._restore_for())
            return
        if len(usable) == 1:
            self.show_result(usable[0].result, restore_layout=self._restore_for())
            if note and self.banner is not None:
                self.banner.show_result(usable[0].result, notes=(note,),
                                    input_labels=self.output.input_labels)
            return
        results = [e.result for e in usable]
        overlay = [OverlayFile(e.file_id, e.label, e.colour) for e in usable]
        foc = self._files[self._focus] if 0 <= self._focus < len(self._files) else None
        focused = foc.result if (foc is not None and foc in usable) else results[0]  # export/report target
        self._show_overlay(results, overlay, restore_layout=self._restore_for(), note=note, focused=focused)

    def _restore_for(self):
        return self._mw.preset_store.last_used.get(self.probe) if self._mw else None

    def _show_overlay(self, results, overlay, restore_layout=None, note=None, focused=None):
        focused = focused if focused is not None else results[0]
        self._last_result = focused                              # export/report act on the focused file (spec §6)
        self.controls.blockSignals(True)
        try:
            self.controls.set_result(results[0], self.probe)         # plot on/off checkboxes (backed kinds)
            if restore_layout is not None:
                restored = reconcile_overlay_layout(restore_layout, results, self._registry, overlay)
                self.controls.set_enabled_set([e.kind for e in restored.plots])
                self._layout_state = restored
            else:
                self._layout_state = self.controls.current_layout().model_copy(
                    update={"known": self._backed_kinds(results)})
        finally:
            self.controls.blockSignals(False)
        self.output.style = self.controls.style
        self.output.show_result(results, self._layout_state, overlay=overlay)
        self.output.show_table(focused)                          # table = the export target
        self._gate_buttons(focused)
        if self.banner is not None:
            # the banner reports the export target too, not whichever file came first
            foc = next((e for e in self._files if e.result is focused), None)
            notes = ((f"selected file: {foc.label}",) if foc is not None else ()) + \
                    ((note,) if note else ())
            self.banner.show_result(focused, notes=notes, input_labels=self.output.input_labels)

    def _gate_buttons(self, result) -> None:
        ok = result is not None and result.status in _EXPORTABLE
        self.export_btn.setEnabled(ok)
        self.report_btn.setEnabled(ok)
        self.saveplot_btn.setEnabled(ok and self.output.last_figure is not None)
        self.exportplots_btn.setEnabled(ok and self.output.last_figure is not None)

    # ---- collapsible right controls pane ----

    @property
    def controls_visible(self) -> bool:
        """True when the right PlotControlsPanel is logically visible (default True).
        Tracks the intended state even when the parent tab hasn't been shown yet."""
        return self._controls_visible

    def set_controls_visible(self, visible: bool) -> None:
        """Show or hide the right controls pane, caching/restoring splitter sizes."""
        if visible == self._controls_visible:
            return
        self._controls_visible = visible
        if not visible:
            # Cache current sizes before hiding so we can restore exactly.
            self._cached_splitter_sizes = self._splitter.sizes()
            self.controls.setVisible(False)
            self._toggle_btn.setText("▶ Controls")
        else:
            self.controls.setVisible(True)
            if self._cached_splitter_sizes is not None:
                self._splitter.setSizes(self._cached_splitter_sizes)
            self._toggle_btn.setText("◀ Controls")

    def _on_toggle_controls(self) -> None:
        self.set_controls_visible(not self._controls_visible)

    def _on_analyze(self):
        self.request_analysis()

    def _notice(self, msg: str) -> None:
        if self.banner is not None:
            self.banner.show_notice(msg)

    def _refuse_if_gated(self, what: str) -> bool:
        """A gated result carries no data rows: exporting it writes empty files (GUI review
        U2d). Say so instead, and write nothing."""
        if self._last_result is not None and self._last_result.status == "gated":
            self._notice(f"Nothing to {what}: this result is gated (no analysis ran). "
                         "Supply the missing inputs, then analyse again.")
            return True
        return False

    def _on_export(self):
        if self._last_result is None:
            return
        if self._refuse_if_gated("export"):
            return
        stem, _ = QFileDialog.getSaveFileName(self, "Export CSV", f"{self.probe}_out")
        if stem:
            written = export_result(self._last_result, stem, fmt="csv")
            n = len(written) if hasattr(written, "__len__") else None
            self._notice(f"Exported CSV{f' ({n} file(s))' if n else ''} → "
                         f"{pathlib.Path(stem).parent}")

    def _on_report(self):
        if self._last_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save report", f"{self.probe}_report.md")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(build_report(self._last_result)["markdown"])
            self._notice(f"Saved report → {path}")

    def _save_plot_to(self, path, fmt=None):
        if self.output.last_figure is not None:
            fig = self.output.last_figure
            # last_figure is the first rendered card's figure; pass that card's spec
            # so a per-plot mm override rides along to save_figure.
            spec = next((c.entry.spec for c in self.output._cards if c.figure is fig), None)
            save_figure(fig, path, self.controls.style, spec=spec, fmt=fmt)
            self._notice(f"Saved plot → {path}")

    def _on_saveplot(self):
        if self.output.last_figure is None:
            return
        path, sel = QFileDialog.getSaveFileName(
            self, "Save plot", f"{self.probe}_plot.png",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if path:
            fmt = {"PNG (*.png)": "png", "PDF (*.pdf)": "pdf", "SVG (*.svg)": "svg"}.get(sel)
            self._save_plot_to(path, fmt=fmt)

    def _export_entries(self) -> list[tuple[str, str]]:
        """(kind, label) for the export dialog: the current layout's kinds that the loaded
        result can actually draw (GUI review D13 -- the dialog listed 17 and wrote 7)."""
        from cryosweep_gui.output_panel import _KIND_MAP
        lay = drawable_layout(self._layout_state, [self._last_result], self._registry)
        return [(e.kind, _KIND_MAP[e.kind].label if e.kind in _KIND_MAP else e.kind)
                for e in lay.plots]

    def _on_export_plots(self):
        if self._last_result is None or self._layout_state is None:
            return
        if self._refuse_if_gated("export"):
            return
        entries = self._export_entries()
        # Name the export after the file whose data it holds -- the result's own provenance,
        # not the highlighted row, which can differ (GUI review D2).
        prov = getattr(self._last_result, "provenance", None)
        src = getattr(prov, "file", None) or (self._files[self._focus].path if self._files else None)
        default_dir = pathlib.Path(src).parent if src else pathlib.Path.cwd()
        # Remember the last export folder (GUI review U3d): exporting next to the raw data
        # every time mixed figures into the measurement folders.
        last = gui_settings.app_settings().value(_EXPORT_DIR_KEY)
        if last and pathlib.Path(str(last)).is_dir():
            default_dir = pathlib.Path(str(last))
        prefix = pathlib.Path(src).stem[:25] if src else "export"
        dlg = ExportPlotsDialog(entries, self.controls.style, default_dir, prefix, parent=self)
        if not dlg.exec():
            return
        args = dlg.assemble()
        if "png" in args["formats"]:
            # write the chosen DPI back through the panel widget so style + presets stay in sync
            self.controls._dpi.setValue(args["dpi"])
        out_dir = pathlib.Path(args["out_dir"])
        kinds = args["kinds"] or [k for k, _ in entries]
        clash = [out_dir / f"{args['prefix']}_{k}.{f}" for k in kinds for f in args["formats"]]
        clash = [p for p in clash if p.exists()]
        if clash and not _confirm_overwrite(self, clash):
            if self.banner is not None:
                self.banner.show_notice("Export cancelled: no files were replaced.")
            return
        s = gui_settings.app_settings()
        s.setValue(_EXPORT_DIR_KEY, str(out_dir))
        s.sync()
        skipped: list = []
        paths = export_plots(self._last_result, self._layout_state, self.controls.style,
                             args["out_dir"], args["prefix"], kinds=args["kinds"],
                             formats=args["formats"], tight=args["tight"], skipped=skipped)
        if self.banner is not None:
            self.banner.show_notice(export_notice(len(paths), skipped, args["out_dir"]))
