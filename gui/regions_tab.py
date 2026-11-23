# gui/regions_tab.py -- Step 3 Interactive Mel Spectrogram & Draggable Region Border Editor
import csv
import json
from typing import Optional
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QScrollBar,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import env_manager
from gui.spectrogram_widget import SpectrogramCanvas
from gui.theme import set_hint, set_prop
from gui.workers import SpectrogramWorker, SubprocessWorker, shutdown_spectrogram_servers
from project_state import CorpusProject, REGION_LABELS, compute_region_window_start


class RegionsTab(QWidget):
    """Step 3 interactive spectrogram viewer and region boundary/label editor."""

    project_modified = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.project: Optional[CorpusProject] = None
        self._spec_worker: Optional[SpectrogramWorker] = None
        self._reseg_worker: Optional[SubprocessWorker] = None
        self._reclass_worker: Optional[SubprocessWorker] = None
        self._selected_region_id: Optional[int] = None
        self._preview_idx = 0

        self._audio_out = QAudioOutput(self)
        self._player = QMediaPlayer(self)
        self._player.setAudioOutput(self._audio_out)
        self._cursor_timer = QTimer(self)
        self._cursor_timer.setInterval(80)
        self._cursor_timer.timeout.connect(self._update_play_cursor)
        self._play_offset_s = 0.0
        self._spec_buf_idx = 0
        self._pending_render = False
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.setInterval(45)
        self._scroll_timer.timeout.connect(self.render_window)

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        # Top navigation / playback bar inside a card (2 compact rows so buttons never clip)
        nav_card = QFrame()
        set_prop(nav_card, "card", "true")
        nav_col = QVBoxLayout(nav_card)
        nav_col.setContentsMargins(10, 8, 10, 8)
        nav_col.setSpacing(4)

        nav = QHBoxLayout()
        lbl_t0 = QLabel("Window Start (s):")
        nav.addWidget(lbl_t0)
        self.spn_t0 = QDoubleSpinBox()
        self.spn_t0.setRange(0.0, 86400.0)
        self.spn_t0.setDecimals(1)
        self.spn_t0.setSingleStep(10.0)
        self.spn_t0.editingFinished.connect(self.render_window)
        set_hint("Start timestamp (seconds) of the visible spectrogram window. Press Enter or click Load Window.", lbl_t0, self.spn_t0)
        nav.addWidget(self.spn_t0)

        lbl_span = QLabel("Span (s):")
        nav.addWidget(lbl_span)
        self.spn_span = QDoubleSpinBox()
        self.spn_span.setRange(5.0, 600.0)
        self.spn_span.setDecimals(0)
        self.spn_span.setValue(60.0)
        self.spn_span.setSingleStep(15.0)
        self.spn_span.editingFinished.connect(self.render_window)
        set_hint("Width of the visible spectrogram window in seconds (smaller = zoomed in).", lbl_span, self.spn_span)
        nav.addWidget(self.spn_span)

        self.btn_render = QPushButton("Load Window")
        self.btn_prev_reg = QPushButton("<< Prev Region")
        self.btn_next_reg = QPushButton("Next Region >>")
        self.btn_prev_reg.setToolTip("Jump to previous region and frame it in the spectrogram (Alt+Left)")
        self.btn_next_reg.setToolTip("Jump to next region and frame it in the spectrogram (Alt+Right)")
        self.btn_pan_left = QPushButton("< Pan")
        self.btn_pan_right = QPushButton("Pan >")
        self.btn_pan_left.setToolTip("Pan spectrogram window earlier by 75%")
        self.btn_pan_right.setToolTip("Pan spectrogram window later by 75%")
        self.btn_zoom_in = QPushButton("Zoom In")
        self.btn_zoom_out = QPushButton("Zoom Out")
        self.btn_play_reg = QPushButton("Play Selected Region")
        set_prop(self.btn_play_reg, "variant", "primary")
        self.btn_stop = QPushButton("Stop")
        set_hint("Re-render the spectrogram for the current Window Start and Span.", self.btn_render)
        set_hint("Halve the visible time span to zoom in closer (or Ctrl+Wheel up on canvas).", self.btn_zoom_in)
        set_hint("Double the visible time span to zoom out wider (or Ctrl+Wheel down on canvas).", self.btn_zoom_out)
        set_hint("Play audio for the currently highlighted region.", self.btn_play_reg)

        self.btn_render.clicked.connect(self.render_window)
        self.btn_prev_reg.clicked.connect(lambda: self._step_region(-1))
        self.btn_next_reg.clicked.connect(lambda: self._step_region(1))
        self.btn_pan_left.clicked.connect(lambda: self._pan(-0.75))
        self.btn_pan_right.clicked.connect(lambda: self._pan(0.75))
        self.btn_zoom_in.clicked.connect(lambda: self._zoom(0.5))
        self.btn_zoom_out.clicked.connect(lambda: self._zoom(2.0))
        self.btn_play_reg.clicked.connect(self._play_selected_region)
        self.btn_stop.clicked.connect(self._stop_playback)

        sc_prev = QShortcut(QKeySequence("Alt+Left"), self)
        sc_prev.setContext(Qt.WidgetWithChildrenShortcut)
        sc_prev.activated.connect(lambda: self._step_region(-1))
        sc_next = QShortcut(QKeySequence("Alt+Right"), self)
        sc_next.setContext(Qt.WidgetWithChildrenShortcut)
        sc_next.activated.connect(lambda: self._step_region(1))

        for b in (
            self.btn_render, self.btn_prev_reg, self.btn_next_reg,
            self.btn_pan_left, self.btn_pan_right,
            self.btn_zoom_in, self.btn_zoom_out, self.btn_play_reg, self.btn_stop,
        ):
            nav.addWidget(b)
        nav.addStretch(1)
        nav_col.addLayout(nav)

        tip = QLabel("Tip: Drag any white border handle on the spectrogram below to adjust region boundaries by hand.")
        set_prop(tip, "muted", "true")
        nav_col.addWidget(tip)
        root.addWidget(nav_card)

        # Vertical splitter: interactive spectrogram canvas + table/controls
        split = QSplitter(Qt.Vertical)
        spec_card = QFrame()
        set_prop(spec_card, "card", "true")
        sc_lay = QVBoxLayout(spec_card)
        sc_lay.setContentsMargins(8, 8, 8, 8)
        self.canvas = SpectrogramCanvas()
        self.canvas.setMinimumHeight(240)
        self.canvas.border_moved.connect(self._on_border_dragged)
        self.canvas.region_selected.connect(self._select_region_by_id)
        self.canvas.time_clicked.connect(lambda t: self.spn_split.setValue(t))
        self.canvas.wheel_pan.connect(self._pan)
        self.canvas.wheel_zoom.connect(self._zoom)
        sc_lay.addWidget(self.canvas)

        tbar_row = QHBoxLayout()
        tbar_row.setSpacing(8)
        self.scroll_timeline = QScrollBar(Qt.Horizontal)
        set_prop(self.scroll_timeline, "timeline", "true")
        self.scroll_timeline.setEnabled(False)
        self.scroll_timeline.valueChanged.connect(self._on_timeline_scrolled)
        self.scroll_timeline.sliderReleased.connect(self._on_timeline_released)
        self.lbl_timeline_pos = QLabel("0.0s - 60.0s / 0.0s")
        set_prop(self.lbl_timeline_pos, "muted", "true")
        tbar_row.addWidget(self.scroll_timeline, 1)
        tbar_row.addWidget(self.lbl_timeline_pos)
        sc_lay.addLayout(tbar_row)
        split.addWidget(spec_card)

        bottom = QWidget()
        blay = QHBoxLayout(bottom)
        blay.setContentsMargins(0, 4, 0, 0)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["ID", "Start (s)", "End (s)", "Dur (s)", "Label", "Conf / Src"])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._on_table_select)
        blay.addWidget(self.table, 3)

        ed_box = QGroupBox("Region Override Controls")
        ed_lay = QVBoxLayout(ed_box)

        row_lbl = QHBoxLayout()
        lbl_rl = QLabel("Label:")
        row_lbl.addWidget(lbl_rl)
        self.cmb_label = QComboBox()
        self.cmb_label.addItems(REGION_LABELS)
        self.btn_apply_lbl = QPushButton("Apply Label")
        set_prop(self.btn_apply_lbl, "variant", "primary")
        self.btn_apply_lbl.clicked.connect(self._apply_label)
        set_hint("Manually override the class of the selected region (speech, music, silence, or mixed).", lbl_rl, self.cmb_label, self.btn_apply_lbl)
        row_lbl.addWidget(self.cmb_label, 1)
        row_lbl.addWidget(self.btn_apply_lbl)
        ed_lay.addLayout(row_lbl)

        row_sp = QHBoxLayout()
        lbl_rsp = QLabel("Split at (s):")
        row_sp.addWidget(lbl_rsp)
        self.spn_split = QDoubleSpinBox()
        self.spn_split.setRange(0.0, 86400.0)
        self.spn_split.setDecimals(2)
        self.btn_split = QPushButton("Split Region")
        self.btn_split.clicked.connect(self._split_region)
        set_hint("Timestamp where the selected region will be split into two (clicking the spectrogram fills this automatically).", lbl_rsp, self.spn_split, self.btn_split)
        row_sp.addWidget(self.spn_split, 1)
        row_sp.addWidget(self.btn_split)
        ed_lay.addLayout(row_sp)

        row_ops = QHBoxLayout()
        self.btn_merge = QPushButton("Merge with Next")
        self.btn_delete = QPushButton("Delete Region")
        set_prop(self.btn_delete, "variant", "danger")
        self.btn_merge.clicked.connect(self._merge_next)
        self.btn_delete.clicked.connect(self._delete_region)
        set_hint("Merge the selected region with the immediately following region.", self.btn_merge)
        set_hint("Delete the selected region (undoable with Ctrl+Z).", self.btn_delete)
        row_ops.addWidget(self.btn_merge)
        row_ops.addWidget(self.btn_delete)
        ed_lay.addLayout(row_ops)

        row_add = QHBoxLayout()
        self.spn_add_s = QDoubleSpinBox()
        self.spn_add_s.setRange(0.0, 86400.0)
        self.spn_add_s.setDecimals(2)
        self.spn_add_e = QDoubleSpinBox()
        self.spn_add_e.setRange(0.0, 86400.0)
        self.spn_add_e.setDecimals(2)
        self.cmb_add_lbl = QComboBox()
        self.cmb_add_lbl.addItems(REGION_LABELS)
        self.btn_add = QPushButton("Add Region")
        self.btn_add.clicked.connect(self._add_region)
        lbl_radd = QLabel("Add:")
        set_hint("Insert a new manual region using [start s, end s] and class label.", lbl_radd, self.spn_add_s, self.spn_add_e, self.cmb_add_lbl, self.btn_add)
        row_add.addWidget(lbl_radd)
        row_add.addWidget(self.spn_add_s)
        row_add.addWidget(self.spn_add_e)
        row_add.addWidget(self.cmb_add_lbl)
        row_add.addWidget(self.btn_add)
        ed_lay.addLayout(row_add)

        self.btn_resegment = QPushButton("Re-segment Selected Region (Step 4, Preserves Untouched IDs)")
        set_prop(self.btn_resegment, "variant", "primary")
        set_hint("Re-cut ONLY this region into 5-15 s segments without changing any other region's IDs or transcripts.", self.btn_resegment)
        self.btn_resegment.clicked.connect(self._resegment_selected)
        ed_lay.addWidget(self.btn_resegment)

        # Threshold Tuning Panel (Instant Re-classify from cached audio_scores.npz)
        thr_box = QGroupBox("Auto-Label Thresholds (Instant Re-classify)")
        thr_lay = QGridLayout(thr_box)
        thr_lay.setSpacing(6)

        def _make_prob_spin(val: float, tip_txt: str) -> QDoubleSpinBox:
            sp = QDoubleSpinBox()
            sp.setRange(0.05, 0.95)
            sp.setSingleStep(0.05)
            sp.setDecimals(2)
            sp.setValue(val)
            sp.setToolTip(tip_txt)
            sp.valueChanged.connect(self._on_threshold_changed)
            return sp

        tip_sp = (
            "Minimum PANNs Speech score (default 0.40) for speech without music.\n"
            "- Lower if quiet talking is missed or called silence.\n"
            "- Raise if breaths or noise trigger false speech."
        )
        tip_mu = (
            "Minimum PANNs Music score (default 0.40) to treat music as active.\n"
            "- Raise if clean speech gets mislabeled as mixed/music.\n"
            "- Lower if quiet background music is missed."
        )
        tip_mix = (
            "Speech threshold when music is playing (default 0.25).\n"
            "- Lower (0.15-0.20) if talking over music gets labeled 'music'.\n"
            "- Raise (0.30-0.40) if instrumental music leaks into 'mixed'."
        )
        tip_sing = (
            "Singing guard cutoff (default 0.30). High PANNs Singing keeps vocals as 'music' so ASR skips songs.\n"
            "- Lower (0.20-0.25) if singing leaks into 'mixed'.\n"
            "- Raise (0.40-0.55) if animated speech over music gets called 'music'."
        )
        tip_mdur = (
            "Minimum region length in seconds (default 1.5 s). Shorter flickers automatically merge into their best neighbor."
        )

        self.spn_t_sp = _make_prob_spin(0.40, tip_sp)
        self.spn_t_mu = _make_prob_spin(0.40, tip_mu)
        self.spn_t_sp_mixed = _make_prob_spin(0.25, tip_mix)
        self.spn_t_sing = _make_prob_spin(0.30, tip_sing)
        self.spn_min_dur = QDoubleSpinBox()
        self.spn_min_dur.setRange(0.2, 10.0)
        self.spn_min_dur.setSingleStep(0.5)
        self.spn_min_dur.setDecimals(1)
        self.spn_min_dur.setValue(1.5)

        lbl_t_sp = QLabel("Speech (t_sp):")
        lbl_t_mu = QLabel("Music (t_mu):")
        lbl_t_mix = QLabel("Talk-in-Music:")
        lbl_t_sing = QLabel("Singing Guard:")
        lbl_mdur = QLabel("Min Dur (s):")
        set_hint(tip_sp, lbl_t_sp, self.spn_t_sp)
        set_hint(tip_mu, lbl_t_mu, self.spn_t_mu)
        set_hint(tip_mix, lbl_t_mix, self.spn_t_sp_mixed)
        set_hint(tip_sing, lbl_t_sing, self.spn_t_sing)
        set_hint(tip_mdur, lbl_mdur, self.spn_min_dur)

        thr_lay.addWidget(lbl_t_sp, 0, 0)
        thr_lay.addWidget(self.spn_t_sp, 0, 1)
        thr_lay.addWidget(lbl_t_mu, 0, 2)
        thr_lay.addWidget(self.spn_t_mu, 0, 3)
        thr_lay.addWidget(lbl_t_mix, 1, 0)
        thr_lay.addWidget(self.spn_t_sp_mixed, 1, 1)
        thr_lay.addWidget(lbl_t_sing, 1, 2)
        thr_lay.addWidget(self.spn_t_sing, 1, 3)
        thr_lay.addWidget(lbl_mdur, 2, 0)
        thr_lay.addWidget(self.spn_min_dur, 2, 1)

        self.btn_reclassify = QPushButton("Re-classify Regions (Instant)")
        set_prop(self.btn_reclassify, "variant", "primary")
        self.btn_reclassify.setToolTip("Re-run Step 3 region boundaries instantly from cached PANNs/VAD scores.")
        self.btn_reclassify.clicked.connect(self._reclassify_regions)
        thr_lay.addWidget(self.btn_reclassify, 2, 2, 1, 2)
        ed_lay.addWidget(thr_box)
        self._on_threshold_changed()

        ed_lay.addStretch(1)

        ed_scroll = QScrollArea()
        ed_scroll.setWidgetResizable(True)
        ed_scroll.setFrameShape(QFrame.NoFrame)
        ed_scroll.setWidget(ed_box)
        blay.addWidget(ed_scroll, 2)
        split.addWidget(bottom)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        root.addWidget(split, 1)

    def set_project(self, project: Optional[CorpusProject]) -> None:
        self._stop_playback()
        self._scroll_timer.stop()
        self._pending_render = False
        self.project = project
        self._selected_region_id = None
        if project is None:
            self.table.setRowCount(0)
            self.canvas.set_data({}, [], None)
            self._sync_timeline_bar()
            return
        max_dur = max(60.0, project.duration_sec)
        self.spn_t0.setMaximum(max_dur)
        self.spn_split.setMaximum(max_dur)
        self.spn_add_s.setMaximum(max_dur)
        self.spn_add_e.setMaximum(max_dur)
        self.spn_t0.setValue(0.0)
        self._populate_table()
        self._sync_timeline_bar()
        self.render_window()

    def refresh_from_project(self) -> None:
        """Refresh regions table and canvas after Undo/Redo or external updates."""
        if not self.project:
            self.set_project(None)
            return
        if self._selected_region_id is not None and not any(
            r["region_id"] == self._selected_region_id for r in self.project.regions
        ):
            self._selected_region_id = None
        self._populate_table()
        self._sync_timeline_bar()

    def _total_duration_sec(self) -> float:
        if not self.project:
            return 0.0
        if self.project.duration_sec > 0:
            return float(self.project.duration_sec)
        return max((r["end"] for r in self.project.regions), default=0.0)

    def _sync_timeline_bar(self) -> None:
        total = self._total_duration_sec()
        span = max(5.0, float(self.spn_span.value()))
        max_t0 = max(0.0, total - span)
        t0 = min(max(0.0, float(self.spn_t0.value())), max_t0) if total > 0 else 0.0
        self.scroll_timeline.blockSignals(True)
        self.scroll_timeline.setEnabled(total > 0 and max_t0 > 0.0)
        self.scroll_timeline.setMinimum(0)
        self.scroll_timeline.setMaximum(max(0, int(round(max_t0 * 10))))
        self.scroll_timeline.setSingleStep(max(10, int(round(span * 1.5))))
        self.scroll_timeline.setPageStep(max(10, int(round(span * 10))))
        self.scroll_timeline.setValue(int(round(t0 * 10)))
        self.scroll_timeline.blockSignals(False)
        t1 = min(total, t0 + span) if total > 0 else (t0 + span)
        self.lbl_timeline_pos.setText(f"{t0:.1f}s - {t1:.1f}s / {total:.1f}s")

    def _on_timeline_scrolled(self, val: int) -> None:
        if not self.project:
            return
        t0 = round(val / 10.0, 1)
        self.spn_t0.blockSignals(True)
        self.spn_t0.setValue(t0)
        self.spn_t0.blockSignals(False)
        self.canvas.set_window_start(t0)
        total = self._total_duration_sec()
        span = max(5.0, float(self.spn_span.value()))
        t1 = min(total, t0 + span) if total > 0 else (t0 + span)
        self.lbl_timeline_pos.setText(f"{t0:.1f}s - {t1:.1f}s / {total:.1f}s")
        self._scroll_timer.start()

    def _on_timeline_released(self) -> None:
        self._scroll_timer.stop()
        self.render_window()

    def _populate_table(self) -> None:
        if not self.project:
            return
        regs = self.project.regions
        self.table.blockSignals(True)
        self.table.setRowCount(len(regs))
        sel_row = -1
        for row_idx, r in enumerate(regs):
            self.table.setRowHeight(row_idx, 30)
            rid = r["region_id"]
            if rid == self._selected_region_id:
                sel_row = row_idx
            self.table.setItem(row_idx, 0, QTableWidgetItem(str(rid)))
            self.table.setItem(row_idx, 1, QTableWidgetItem(f"{r['start']:.2f}"))
            self.table.setItem(row_idx, 2, QTableWidgetItem(f"{r['end']:.2f}"))
            self.table.setItem(row_idx, 3, QTableWidgetItem(f"{r['end'] - r['start']:.2f}"))
            self.table.setItem(row_idx, 4, QTableWidgetItem(r["label"]))
            self.table.setItem(row_idx, 5, QTableWidgetItem(f"{r['confidence']:.2f} ({r['source']})"))
        if sel_row >= 0:
            self.table.selectRow(sel_row)
            sel_item = self.table.item(sel_row, 0)
            if sel_item is not None:
                self.table.scrollToItem(sel_item)
        self.table.blockSignals(False)
        self.canvas.set_regions(regs, self._selected_region_id)

    def render_window(self) -> None:
        if not self.project:
            return
        if self._spec_worker is not None and self._spec_worker.isRunning():
            self._pending_render = True
            return
        self._pending_render = False
        span = max(5.0, float(self.spn_span.value()))
        total = self._total_duration_sec()
        max_t0 = max(0.0, total - span) if total > 0 else self.spn_t0.maximum()
        t0 = max(0.0, min(max_t0, float(self.spn_t0.value())))
        if abs(t0 - float(self.spn_t0.value())) >= 0.05:
            self.spn_t0.blockSignals(True)
            self.spn_t0.setValue(t0)
            self.spn_t0.blockSignals(False)
        self._sync_timeline_bar()
        out_png = self.project.tmp_dir / f"spec_window_{self._spec_buf_idx}.png"
        self._spec_buf_idx = 1 - self._spec_buf_idx
        py = env_manager.venv_python()
        self._spec_worker = SpectrogramWorker(
            self.project.wav_path, t0, span, out_png, venv_py=py if py.is_file() else None, parent=self
        )
        self._spec_worker.ready.connect(self._on_spec_ready)
        self._spec_worker.start()

    def shutdown_renderer(self) -> None:
        shutdown_spectrogram_servers()

    def _on_spec_ready(self, payload: dict) -> None:
        if not self.project:
            return
        self.canvas.set_data(payload, self.project.regions, self._selected_region_id)
        if self._pending_render:
            self._pending_render = False
            self.render_window()

    def _pan(self, factor: float) -> None:
        total = self._total_duration_sec()
        span = self.spn_span.value()
        max_t0 = max(0.0, total - span) if total > 0 else self.spn_t0.maximum()
        step = span * factor
        self.spn_t0.setValue(max(0.0, min(max_t0, self.spn_t0.value() + step)))
        self.render_window()

    def _zoom(self, scale: float) -> None:
        new_span = max(5.0, min(600.0, self.spn_span.value() * scale))
        self.spn_span.setValue(new_span)
        total = self._total_duration_sec()
        if total > 0:
            max_t0 = max(0.0, total - new_span)
            if self.spn_t0.value() > max_t0:
                self.spn_t0.setValue(max_t0)
        self.render_window()

    def _step_region(self, delta: int) -> None:
        if not self.project or not self.project.regions:
            return
        regs = self.project.regions
        cur_idx = next((i for i, r in enumerate(regs) if r["region_id"] == self._selected_region_id), -1)
        if cur_idx < 0:
            next_idx = 0 if delta >= 0 else len(regs) - 1
        else:
            next_idx = max(0, min(len(regs) - 1, cur_idx + delta))
        self._select_region_by_id(regs[next_idx]["region_id"], force_frame=True)

    def _on_table_select(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows or not self.project:
            return
        rid = int(self.table.item(rows[0].row(), 0).text())
        self._select_region_by_id(rid, force_frame=True)

    def _select_region_by_id(self, rid: int, force_frame: bool = False) -> None:
        if not self.project:
            return
        self._selected_region_id = rid
        reg = next((r for r in self.project.regions if r["region_id"] == rid), None)
        if reg:
            self.cmb_label.setCurrentText(reg["label"])
            self.spn_split.setValue(round((reg["start"] + reg["end"]) / 2.0, 2))
            cur_t0 = float(self.spn_t0.value())
            new_t0 = compute_region_window_start(
                reg["start"],
                reg["end"],
                cur_t0,
                self.spn_span.value(),
                self._total_duration_sec(),
                force_frame=force_frame,
            )
            if abs(new_t0 - cur_t0) >= 0.05:
                self.spn_t0.blockSignals(True)
                self.spn_t0.setValue(new_t0)
                self.spn_t0.blockSignals(False)
                self.render_window()
        self._populate_table()

    def _on_border_dragged(self, left_id: int, right_id: int, new_t: float) -> None:
        if not self.project:
            return
        try:
            self.project.adjust_region_border(left_id, right_id, new_t)
            self._populate_table()
            self.project_modified.emit()
        except Exception as exc:
            QMessageBox.warning(self, "Border Edit", str(exc))

    def _apply_label(self) -> None:
        if not self.project or self._selected_region_id is None:
            return
        try:
            self.project.set_region_label(self._selected_region_id, self.cmb_label.currentText())
            self._populate_table()
            self.project_modified.emit()
        except Exception as exc:
            QMessageBox.warning(self, "Label Edit", str(exc))

    def _split_region(self) -> None:
        if not self.project or self._selected_region_id is None:
            return
        try:
            self.project.split_region(self._selected_region_id, self.spn_split.value())
            self._populate_table()
            self.project_modified.emit()
        except Exception as exc:
            QMessageBox.warning(self, "Split Region", str(exc))

    def _merge_next(self) -> None:
        if not self.project or self._selected_region_id is None:
            return
        regs = self.project.regions
        idx = next((i for i, r in enumerate(regs) if r["region_id"] == self._selected_region_id), -1)
        if idx < 0 or idx + 1 >= len(regs):
            QMessageBox.information(self, "Merge Region", "Select a region that has a following neighbor.")
            return
        try:
            self.project.merge_regions(regs[idx]["region_id"], regs[idx + 1]["region_id"])
            self._populate_table()
            self.project_modified.emit()
        except Exception as exc:
            QMessageBox.warning(self, "Merge Region", str(exc))

    def _delete_region(self) -> None:
        if not self.project or self._selected_region_id is None:
            return
        self.project.delete_region(self._selected_region_id)
        self._selected_region_id = None
        self._populate_table()
        self.project_modified.emit()

    def _add_region(self) -> None:
        if not self.project:
            return
        try:
            new_id = self.project.add_region(
                self.spn_add_s.value(), self.spn_add_e.value(), self.cmb_add_lbl.currentText()
            )
            self._selected_region_id = new_id
            self._populate_table()
            self.project_modified.emit()
        except Exception as exc:
            QMessageBox.warning(self, "Add Region", str(exc))

    def _resegment_selected(self) -> None:
        if not self.project or self._selected_region_id is None:
            return
        py = env_manager.venv_python()
        if not py.is_file():
            QMessageBox.warning(self, "Setup Required", "Install .venv dependencies in Setup tab before re-segmenting.")
            return
        if self._reseg_worker is not None and self._reseg_worker.isRunning():
            return

        self.project.save()
        rid = self._selected_region_id
        sroot = env_manager.get_script_root()
        code = (
            f"import sys; sys.path.insert(0, {json.dumps(str(sroot))}); "
            "import segment; "
            f"df = segment.resegment_region({json.dumps(str(self.project.wav_path))}, {rid}); "
            "print('Updated segments count:', len(df))"
        )
        self.btn_resegment.setEnabled(False)
        env = env_manager.build_pipeline_env()
        self._reseg_worker = SubprocessWorker([[str(py), "-c", code]], cwd=str(sroot), env=env, parent=self)
        self._reseg_worker.finished_ok.connect(self._on_resegment_done)
        self._reseg_worker.start()

    def _on_resegment_done(self, ok: bool, msg: str) -> None:
        self.btn_resegment.setEnabled(True)
        if not ok or not self.project:
            QMessageBox.warning(self, "Re-segment Error", msg)
            return
        self.project.reload_automatic_segments(keep_human_edits=True)
        self.project.save()
        self.project_modified.emit()
        QMessageBox.information(self, "Re-segmented", "Region re-segmented cleanly without altering untouched segment IDs.")

    def _on_threshold_changed(self) -> None:
        self.canvas.set_thresholds(
            self.spn_t_sp.value(),
            self.spn_t_mu.value(),
            self.spn_t_sp_mixed.value(),
            self.spn_t_sing.value(),
        )

    def _reclassify_regions(self) -> None:
        if not self.project:
            return
        scores_npz = self.project.wav_path.with_name(self.project.wav_path.stem + "_scores.npz")
        if not scores_npz.is_file():
            QMessageBox.information(
                self,
                "Step 3 Cache Missing",
                "Run Step 3 (Regions) in the Pipeline tab once first so cached frame scores exist.",
            )
            return
        py = env_manager.venv_python()
        if not py.is_file():
            QMessageBox.warning(self, "Setup Required", "Install .venv dependencies in Setup tab first.")
            return
        if self._reclass_worker is not None and self._reclass_worker.isRunning():
            return

        if any(r.get("source") == "human" for r in self.project.regions):
            ans = QMessageBox.question(
                self,
                "Overwrite Manual Region Edits?",
                "Some regions were edited by hand. Re-classifying from thresholds will replace the region list "
                "(you can still Undo with Ctrl+Z). Continue?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return

        params = {
            "t_sp": round(self.spn_t_sp.value(), 3),
            "t_mu": round(self.spn_t_mu.value(), 3),
            "t_sp_mixed": round(self.spn_t_sp_mixed.value(), 3),
            "t_sing": round(self.spn_t_sing.value(), 3),
            "min_dur": round(self.spn_min_dur.value(), 2),
        }
        sroot = env_manager.get_script_root()
        code = (
            f"import json, sys; sys.path.insert(0, {json.dumps(str(sroot))}); "
            "import regions; "
            f"params = json.loads({json.dumps(json.dumps(params))}); "
            f"regions.run({json.dumps(str(self.project.wav_path))}, force=False, params=params)"
        )
        self.btn_reclassify.setEnabled(False)
        env = env_manager.build_pipeline_env()
        self._reclass_worker = SubprocessWorker([[str(py), "-c", code]], cwd=str(sroot), env=env, parent=self)
        self._reclass_worker.finished_ok.connect(self._on_reclassify_done)
        self._reclass_worker.start()

    def _on_reclassify_done(self, ok: bool, msg: str) -> None:
        self.btn_reclassify.setEnabled(True)
        if not ok or not self.project:
            QMessageBox.warning(self, "Re-classify Error", msg)
            return
        if not self.project.regions_csv.is_file():
            QMessageBox.warning(self, "Re-classify Error", "Updated regions CSV was not found.")
            return
        with open(self.project.regions_csv, newline="", encoding="utf-8") as f:
            new_rows = list(csv.DictReader(f))
        self.project.replace_regions(new_rows, action_label="Re-classify regions")
        self.project.save()
        if self.project.regions:
            t_cur = self.spn_t0.value()
            near = next((r for r in self.project.regions if r["end"] >= t_cur), self.project.regions[0])
            self._selected_region_id = near["region_id"]
        else:
            self._selected_region_id = None
        self._populate_table()
        self._sync_timeline_bar()
        self.project_modified.emit()
        QMessageBox.information(
            self,
            "Regions Re-classified",
            f"Updated {len(self.project.regions)} region(s) from cached scores.\n"
            "If you want segments updated to match, run Step 4 (Segment) in the Pipeline tab.",
        )

    def _play_selected_region(self) -> None:
        if not self.project or self._selected_region_id is None:
            return
        reg = next((r for r in self.project.regions if r["region_id"] == self._selected_region_id), None)
        if not reg:
            return
        self._stop_playback()
        self._preview_idx = (self._preview_idx + 1) % 2
        clip = self.project.extract_preview_clip(reg["start"], reg["end"], tag=f"reg_preview_{self._preview_idx}")
        self._play_offset_s = reg["start"]
        self._player.setSource(QUrl.fromLocalFile(str(clip)))
        self._player.play()
        self._cursor_timer.start()

    def _stop_playback(self) -> None:
        self._cursor_timer.stop()
        self._player.stop()
        self._player.setSource(QUrl())
        self.canvas.set_cursor(None)

    def _update_play_cursor(self) -> None:
        if self._player.playbackState() != QMediaPlayer.PlayingState:
            self._cursor_timer.stop()
            self.canvas.set_cursor(None)
            return
        self.canvas.set_cursor(self._play_offset_s + self._player.position() / 1000.0)
