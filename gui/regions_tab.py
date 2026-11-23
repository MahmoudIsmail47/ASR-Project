# gui/regions_tab.py -- Step 3 Interactive Mel Spectrogram & Draggable Region Border Editor
import json
from typing import Optional
from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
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
from gui.theme import set_prop
from gui.workers import SpectrogramWorker, SubprocessWorker, shutdown_spectrogram_servers
from project_state import CorpusProject, REGION_LABELS


class RegionsTab(QWidget):
    """Step 3 interactive spectrogram viewer and region boundary/label editor."""

    project_modified = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.project: Optional[CorpusProject] = None
        self._spec_worker: Optional[SpectrogramWorker] = None
        self._reseg_worker: Optional[SubprocessWorker] = None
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
        nav.addWidget(QLabel("Window Start (s):"))
        self.spn_t0 = QDoubleSpinBox()
        self.spn_t0.setRange(0.0, 86400.0)
        self.spn_t0.setDecimals(1)
        self.spn_t0.setSingleStep(10.0)
        nav.addWidget(self.spn_t0)

        nav.addWidget(QLabel("Span (s):"))
        self.spn_span = QDoubleSpinBox()
        self.spn_span.setRange(5.0, 600.0)
        self.spn_span.setDecimals(0)
        self.spn_span.setValue(60.0)
        self.spn_span.setSingleStep(15.0)
        nav.addWidget(self.spn_span)

        self.btn_render = QPushButton("Load Window")
        self.btn_prev = QPushButton("<< Prev")
        self.btn_next = QPushButton("Next >>")
        self.btn_zoom_in = QPushButton("Zoom In")
        self.btn_zoom_out = QPushButton("Zoom Out")
        self.btn_play_reg = QPushButton("Play Selected Region")
        set_prop(self.btn_play_reg, "variant", "primary")
        self.btn_stop = QPushButton("Stop")

        self.btn_render.clicked.connect(self.render_window)
        self.btn_prev.clicked.connect(lambda: self._pan(-0.75))
        self.btn_next.clicked.connect(lambda: self._pan(0.75))
        self.btn_zoom_in.clicked.connect(lambda: self._zoom(0.5))
        self.btn_zoom_out.clicked.connect(lambda: self._zoom(2.0))
        self.btn_play_reg.clicked.connect(self._play_selected_region)
        self.btn_stop.clicked.connect(self._stop_playback)

        for b in (
            self.btn_render, self.btn_prev, self.btn_next,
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
        row_lbl.addWidget(QLabel("Label:"))
        self.cmb_label = QComboBox()
        self.cmb_label.addItems(REGION_LABELS)
        self.btn_apply_lbl = QPushButton("Apply Label")
        set_prop(self.btn_apply_lbl, "variant", "primary")
        self.btn_apply_lbl.clicked.connect(self._apply_label)
        row_lbl.addWidget(self.cmb_label, 1)
        row_lbl.addWidget(self.btn_apply_lbl)
        ed_lay.addLayout(row_lbl)

        row_sp = QHBoxLayout()
        row_sp.addWidget(QLabel("Split at (s):"))
        self.spn_split = QDoubleSpinBox()
        self.spn_split.setRange(0.0, 86400.0)
        self.spn_split.setDecimals(2)
        self.btn_split = QPushButton("Split Region")
        self.btn_split.clicked.connect(self._split_region)
        row_sp.addWidget(self.spn_split, 1)
        row_sp.addWidget(self.btn_split)
        ed_lay.addLayout(row_sp)

        row_ops = QHBoxLayout()
        self.btn_merge = QPushButton("Merge with Next")
        self.btn_delete = QPushButton("Delete Region")
        set_prop(self.btn_delete, "variant", "danger")
        self.btn_merge.clicked.connect(self._merge_next)
        self.btn_delete.clicked.connect(self._delete_region)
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
        row_add.addWidget(QLabel("Add:"))
        row_add.addWidget(self.spn_add_s)
        row_add.addWidget(self.spn_add_e)
        row_add.addWidget(self.cmb_add_lbl)
        row_add.addWidget(self.btn_add)
        ed_lay.addLayout(row_add)

        self.btn_resegment = QPushButton("Re-segment Selected Region (Step 4, Preserves Untouched IDs)")
        set_prop(self.btn_resegment, "variant", "primary")
        self.btn_resegment.clicked.connect(self._resegment_selected)
        ed_lay.addWidget(self.btn_resegment)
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
        self.table.blockSignals(False)
        self.canvas.set_regions(regs, self._selected_region_id)

    def render_window(self) -> None:
        if not self.project:
            return
        if self._spec_worker is not None and self._spec_worker.isRunning():
            self._pending_render = True
            return
        self._pending_render = False
        t0 = self.spn_t0.value()
        span = self.spn_span.value()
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

    def _on_table_select(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows or not self.project:
            return
        rid = int(self.table.item(rows[0].row(), 0).text())
        self._select_region_by_id(rid, jump_window=False)

    def _select_region_by_id(self, rid: int, jump_window: bool = False) -> None:
        if not self.project:
            return
        self._selected_region_id = rid
        reg = next((r for r in self.project.regions if r["region_id"] == rid), None)
        if reg:
            self.cmb_label.setCurrentText(reg["label"])
            self.spn_split.setValue(round((reg["start"] + reg["end"]) / 2.0, 2))
            if jump_window or not (self.spn_t0.value() <= reg["start"] <= self.spn_t0.value() + self.spn_span.value()):
                self.spn_t0.setValue(max(0.0, reg["start"] - 5.0))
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
