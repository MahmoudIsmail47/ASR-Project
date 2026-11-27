# gui/review_tab.py -- Step 8 Human Review, Audio Playback, Overrides & Step 7 Export
import json
from pathlib import Path
from typing import Dict, List, Optional
from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QColor, QKeySequence, QPixmap, QShortcut
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import env_manager
from gui.theme import apply_pointer_cursors, set_hint, set_prop
from gui.workers import SubprocessWorker
from project_state import (
    CorpusProject,
    SEGMENT_LABELS,
    SNR_LABELS,
    assemble_diff_choices,
    compute_all_videos_summary,
    expand_dialect_name,
    export_summary_table_csv,
    find_next_asr_index,
    format_dialect_cell,
    format_dialect_tooltip,
    highlight_word_diffs,
    render_interactive_word_diffs,
)


class SummaryAuditDialog(QDialog):
    """Display Step 7 multi-video summary table, report histograms, and full human audit trail."""

    def __init__(self, project: CorpusProject, parent=None) -> None:
        super().__init__(parent)
        self.project = project
        self._hist_worker: Optional[SubprocessWorker] = None
        self.setWindowTitle(f"Video Summary, Step 7 Table && Audit Log -- {project.video_id}")
        self.resize(980, 680)
        lay = QVBoxLayout(self)

        tabs = QTabWidget()
        lay.addWidget(tabs, 1)

        # Tab 1: Current Video Summary & Audit Trail
        tab1 = QWidget()
        t1_lay = QVBoxLayout(tab1)
        stats = project.compute_summary_stats()
        link_str = stats.get("link") or "-"
        chan_str = stats.get("channel") or "-"
        lic_str = stats.get("license") or "-"
        dom_d = stats.get("dialect_breakdown") or stats.get("dominant_dialect") or "-"
        n_dialects = stats.get("distinct_dialects", 0)
        n_clusters = stats.get("speaker_clusters", 0)
        summary_html = (
            f"<h3>Video Summary: {stats['video_id']}</h3>"
            f"<p><b>Channel:</b> {chan_str} | <b>License:</b> {lic_str} | "
            f"<b>Dialects ({n_dialects}):</b> {dom_d} | <b>Speaker Clusters:</b> {n_clusters} | "
            f"<b>Source:</b> {link_str}</p>"
            f"<p><b>Duration:</b> {stats['duration_min']} min | "
            f"<b>Speech:</b> {stats['speech_min']} min | "
            f"<b>Music:</b> {stats['music_min']} min | "
            f"<b>Mixed:</b> {stats['mixed_min']} min | "
            f"<b>Silence:</b> {stats['silence_min']} min</p>"
            f"<p><b>Segments:</b> {stats['total_segments']} | "
            f"<b>Mean SNR:</b> {stats['mean_snr_db']} dB | "
            f"<b>Accepted (auto):</b> {stats['accepted_auto_count']} ({stats['accepted_auto_pct']}%) | "
            f"<b>Chosen by hand:</b> {stats['chosen_by_hand_count']} ({stats['chosen_by_hand_pct']}%) | "
            f"<b>Difficult:</b> {stats['difficult_count']} ({stats['difficult_pct']}%) | "
            f"<b>Pending review:</b> {stats['needs_review_count']}</p>"
            f"<p><b>Total Human Overrides Logged:</b> {stats['human_changes_count']} | "
            f"<b>Review Time:</b> {stats['review_minutes']} min ({stats['review_min_per_hour']} min / hour of audio)</p>"
        )
        summary_card = QFrame()
        set_prop(summary_card, "subcard", "true")
        sc_lay = QVBoxLayout(summary_card)
        sc_lay.setContentsMargins(10, 8, 10, 8)
        lbl = QLabel(summary_html)
        lbl.setWordWrap(True)
        sc_lay.addWidget(lbl)
        t1_lay.addWidget(summary_card)

        logs = project.read_audit_log()
        tbl = QTableWidget(len(logs), 6)
        tbl.setHorizontalHeaderLabels(["Timestamp", "Annotator", "Target", "Action", "Old", "New"])
        tbl.verticalHeader().setVisible(False)
        tbl.setAlternatingRowColors(True)
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        for ci, w in enumerate((155, 95, 175, 155, 160, 180)):
            tbl.setColumnWidth(ci, w)
        tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        for i, entry in enumerate(reversed(logs)):
            tbl.setRowHeight(i, 28)
            tbl.setItem(i, 0, QTableWidgetItem(str(entry.get("ts", ""))))
            tbl.setItem(i, 1, QTableWidgetItem(str(entry.get("annotator", ""))))
            tbl.setItem(i, 2, QTableWidgetItem(f"{entry.get('target_type')}:{entry.get('target_id')}"))
            tbl.setItem(i, 3, QTableWidgetItem(f"{entry.get('action')} ({entry.get('field')})"))
            tbl.setItem(i, 4, QTableWidgetItem(json.dumps(entry.get("old"), ensure_ascii=False)))
            tbl.setItem(i, 5, QTableWidgetItem(json.dumps(entry.get("new"), ensure_ascii=False)))
        t1_lay.addWidget(tbl, 1)
        tabs.addTab(tab1, "Current Video && Audit Log")

        # Tab 2: Step 7 Multi-Video Summary Table
        tab2 = QWidget()
        t2_lay = QVBoxLayout(tab2)
        all_rows = compute_all_videos_summary(env_manager.get_app_root() / "data")
        sum_tbl = QTableWidget(len(all_rows), 14)
        sum_tbl.setHorizontalHeaderLabels([
            "Video", "Duration", "Speech", "Music", "Mixed", "Segments",
            "Mean SNR", "Accepted", "Chosen by Hand", "Difficult",
            "Edits", "Review min/hr", "Dialect", "License",
        ])
        sum_tbl.verticalHeader().setVisible(False)
        sum_tbl.setAlternatingRowColors(True)
        sum_tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        sum_tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        for i, st in enumerate(all_rows):
            sum_tbl.setRowHeight(i, 28)
            vals = [
                str(st["video_id"]),
                f"{st['duration_min']} min",
                f"{st['speech_min']} min",
                f"{st['music_min']} min",
                f"{st['mixed_min']} min",
                str(st["total_segments"]),
                f"{st['mean_snr_db']} dB",
                f"{st['accepted_auto_pct']}%",
                f"{st['chosen_by_hand_pct']}%",
                f"{st['difficult_pct']}%",
                str(st["human_changes_count"]),
                f"{st['review_min_per_hour']}",
                str(st.get("dominant_dialect") or "-"),
                str(st.get("license") or "-"),
            ]
            for j, val in enumerate(vals):
                sum_tbl.setItem(i, j, QTableWidgetItem(val))
        t2_lay.addWidget(sum_tbl, 1)

        s2_row = QHBoxLayout()
        self.btn_export_summary = QPushButton("Export Step 7 Summary CSV")
        set_prop(self.btn_export_summary, "variant", "primary")
        self.btn_export_summary.clicked.connect(self._export_summary_csv)
        s2_row.addWidget(self.btn_export_summary)
        s2_row.addStretch(1)
        t2_lay.addLayout(s2_row)
        tabs.addTab(tab2, "All Videos Summary (Step 7)")

        # Tab 3: Report Histograms
        tab3 = QWidget()
        t3_lay = QVBoxLayout(tab3)
        h_top = QHBoxLayout()
        self.btn_gen_hists = QPushButton("Generate Segment-Length && SNR Histograms (.png)")
        set_prop(self.btn_gen_hists, "variant", "primary")
        self.btn_gen_hists.clicked.connect(self._generate_histograms)
        self.lbl_hist_status = QLabel("Histograms saved inside the video folder for your IEEE report.")
        set_prop(self.lbl_hist_status, "muted", "true")
        h_top.addWidget(self.btn_gen_hists)
        h_top.addWidget(self.lbl_hist_status, 1)
        t3_lay.addLayout(h_top)

        h_imgs = QHBoxLayout()
        self.lbl_seg_hist = QLabel("No segment-length histogram generated yet.")
        self.lbl_snr_hist = QLabel("No SNR histogram generated yet.")
        for hl in (self.lbl_seg_hist, self.lbl_snr_hist):
            hl.setAlignment(Qt.AlignCenter)
            hl.setMinimumSize(380, 260)
            hl.setFrameShape(QFrame.StyledPanel)
        h_imgs.addWidget(self.lbl_seg_hist, 1)
        h_imgs.addWidget(self.lbl_snr_hist, 1)
        t3_lay.addLayout(h_imgs, 1)
        tabs.addTab(tab3, "Report Histograms")
        self._load_existing_histograms()

        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.accept)
        lay.addWidget(btn_close, alignment=Qt.AlignRight)
        apply_pointer_cursors(self)

    def _export_summary_csv(self) -> None:
        data_root = env_manager.get_app_root() / "data"
        res = export_summary_table_csv(data_root)
        QMessageBox.information(
            self,
            "Step 7 Summary Exported",
            f"Exported {res['video_count']} video(s) to:\n{res['csv_path']}",
        )

    def _load_existing_histograms(self) -> None:
        vdir = self.project.video_dir
        vid = self.project.video_id
        seg_png = vdir / f"{vid}_seg_hist.png"
        if not seg_png.is_file() and (vdir / "audio_seg_hist.png").is_file():
            seg_png = vdir / "audio_seg_hist.png"
        snr_png = vdir / f"{vid}_snr_hist.png"
        if not snr_png.is_file() and (vdir / "audio_snr_hist.png").is_file():
            snr_png = vdir / "audio_snr_hist.png"

        if seg_png.is_file():
            pm = QPixmap(str(seg_png))
            if not pm.isNull():
                self.lbl_seg_hist.setPixmap(pm.scaled(440, 320, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        if snr_png.is_file():
            pm2 = QPixmap(str(snr_png))
            if not pm2.isNull():
                self.lbl_snr_hist.setPixmap(pm2.scaled(440, 320, Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _generate_histograms(self) -> None:
        py = env_manager.venv_python()
        if not py.is_file():
            QMessageBox.warning(self, "Setup Required", "Install .venv dependencies in Setup tab first.")
            return
        if self._hist_worker is not None and self._hist_worker.isRunning():
            return
        self.project.save()
        vdir = self.project.video_dir
        vid = self.project.video_id
        seg_png = vdir / f"{vid}_seg_hist.png"
        snr_png = vdir / f"{vid}_snr_hist.png"
        code = (
            "import json\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib\n"
            "matplotlib.use('Agg')\n"
            "import matplotlib.pyplot as plt\n"
            f"df = pd.read_csv({json.dumps(str(self.project.corpus_csv))})\n"
            "sp = df[df['label'].isin(['speech', 'mixed'])]\n"
            "durs = pd.to_numeric(sp['duration'], errors='coerce').dropna().to_numpy()\n"
            "fig, ax = plt.subplots(figsize=(6, 4))\n"
            "if len(durs) > 0:\n"
            "    ax.hist(durs, bins=np.arange(max(0.0, durs.min() - 0.5), max(15.6, durs.max() + 0.6), 0.5), edgecolor='#0F172A', color='#3B82F6')\n"
            f"ax.set_title({json.dumps(f'{vid}: Segment Length Distribution (n=')}" + " + str(len(durs)) + ')')\n"
            "ax.set_xlabel('Duration (s)'); ax.set_ylabel('Segments'); ax.grid(alpha=0.25)\n"
            "fig.tight_layout()\n"
            f"fig.savefig({json.dumps(str(seg_png))}, dpi=150)\n"
            "plt.close(fig)\n"
            "snrs = pd.to_numeric(sp['snr_combined_db'], errors='coerce').dropna().to_numpy()\n"
            "fig2, ax2 = plt.subplots(figsize=(6, 4))\n"
            "if len(snrs) > 0:\n"
            "    ax2.hist(snrs, bins=20, edgecolor='#0F172A', color='#22C55E')\n"
            "    ax2.axvline(20.0, color='#EF4444', ls='--', lw=1.5, label='20 dB threshold')\n"
            "    ax2.legend()\n"
            f"ax2.set_title({json.dumps(f'{vid}: Combined SNR Distribution (n=')}" + " + str(len(snrs)) + ')')\n"
            "ax2.set_xlabel('SNR (dB)'); ax2.set_ylabel('Segments'); ax2.grid(alpha=0.25)\n"
            "fig2.tight_layout()\n"
            f"fig2.savefig({json.dumps(str(snr_png))}, dpi=150)\n"
            "plt.close(fig2)\n"
            f"print('SAVED_HISTS', {json.dumps(str(seg_png))}, {json.dumps(str(snr_png))})\n"
        )
        self.btn_gen_hists.setEnabled(False)
        self.lbl_hist_status.setText("Generating segment-length and SNR histograms...")
        self._hist_worker = SubprocessWorker(
            commands=[[str(py), "-c", code]],
            cwd=str(env_manager.get_script_root()),
            env=env_manager.build_pipeline_env(),
            parent=self,
        )

        def _done(ok: bool, msg: str) -> None:
            self.btn_gen_hists.setEnabled(True)
            if ok:
                self.lbl_hist_status.setText(f"Saved: {seg_png.name} and {snr_png.name}")
                self._load_existing_histograms()
            else:
                self.lbl_hist_status.setText("Histogram generation failed.")
                QMessageBox.warning(self, "Histogram Error", msg)

        self._hist_worker.finished_ok.connect(_done)
        self._hist_worker.start()


class ReviewTab(QWidget):
    """Step 8 human annotation, playback, boundary editing, SNR/ASR override, and export."""

    project_modified = Signal()

    def __init__(self, get_device_cb=None, parent=None) -> None:
        super().__init__(parent)
        self._get_device = get_device_cb or (lambda: "cuda")
        self.project: Optional[CorpusProject] = None
        self._filtered_items: List[dict] = []
        self._current_id: Optional[str] = None
        self._diff_chunks: List[dict] = []
        self._diff_choices: Dict[int, str] = {}
        self._preview_idx = 0
        self._worker: Optional[SubprocessWorker] = None

        self._audio_out = QAudioOutput(self)
        self._player = QMediaPlayer(self)
        self._player.setAudioOutput(self._audio_out)

        self._build_ui()
        self._bind_shortcuts()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(8)

        # Filter & progress card
        flt_card = QFrame()
        set_prop(flt_card, "card", "true")
        fc_lay = QVBoxLayout(flt_card)
        fc_lay.setContentsMargins(10, 8, 10, 8)
        fc_lay.setSpacing(6)

        flt = QHBoxLayout()
        lbl_st_f = QLabel("Status:")
        flt.addWidget(lbl_st_f)
        self.cmb_status = QComboBox()
        self.cmb_status.addItems(["All", "needs_review", "difficult", "accepted", "pending", "no_asr"])
        set_hint("Filter segments by ASR review state (clear 'needs_review' before final export).", lbl_st_f, self.cmb_status)
        flt.addWidget(self.cmb_status)

        lbl_lb_f = QLabel("Label:")
        flt.addWidget(lbl_lb_f)
        self.cmb_label_flt = QComboBox()
        self.cmb_label_flt.addItems(["All", "speech", "mixed", "music"])
        set_hint("Filter items by acoustic region type (speech, mixed, or music).", lbl_lb_f, self.cmb_label_flt)
        flt.addWidget(self.cmb_label_flt)

        lbl_snr_f = QLabel("SNR:")
        flt.addWidget(lbl_snr_f)
        self.cmb_snr_flt = QComboBox()
        self.cmb_snr_flt.addItems(["All", "noisy", "clean"])
        set_hint("Filter segments by Step 5 SNR quality label (noisy or clean).", lbl_snr_f, self.cmb_snr_flt)
        flt.addWidget(self.cmb_snr_flt)

        self.chk_forced = QCheckBox("Forced Cuts Only")
        self.chk_snr_dis = QCheckBox("SNR Disagreements")
        set_hint("Show only segments where Step 4 had to cut without a clear pause (check start/end audio!).", self.chk_forced)
        set_hint("Show only segments where Energy, WADA, and SQUIM disagreed strongly near the SNR cutoff.", self.chk_snr_dis)
        for chk in (self.chk_forced, self.chk_snr_dis):
            set_prop(chk, "toggle", "true")
            chk.setCursor(Qt.PointingHandCursor)
        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("Search seg_id, dialect, or transcript...")
        set_hint("Filter by segment ID, dialect code (e.g. EGY, LIB), or text inside ASR-A/ASR-B/final transcript.", self.txt_search)
        flt.addWidget(self.chk_forced)
        flt.addWidget(self.chk_snr_dis)
        flt.addWidget(self.txt_search, 1)

        for w in (self.cmb_status, self.cmb_label_flt, self.cmb_snr_flt):
            w.currentTextChanged.connect(self.refresh_table)
        self.chk_forced.toggled.connect(self.refresh_table)
        self.chk_snr_dis.toggled.connect(self.refresh_table)
        self.txt_search.textChanged.connect(self.refresh_table)
        fc_lay.addLayout(flt)

        self.lbl_progress = QLabel("No video loaded.")
        set_prop(self.lbl_progress, "muted", "true")
        fc_lay.addWidget(self.lbl_progress)
        root.addWidget(flt_card)

        # Main horizontal splitter
        split = QSplitter(Qt.Horizontal)

        # Left: Segment list
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(["Seg ID", "Start", "End", "Dur", "Label", "SNR", "Status", "Dialect", "Flags"])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(QHeaderView.Interactive)
        hdr.setStretchLastSection(False)
        hdr.setMinimumSectionSize(40)
        for col_idx, width in enumerate((190, 65, 65, 55, 70, 105, 105, 105, 95)):
            self.table.setColumnWidth(col_idx, width)
        self.table.setHorizontalScrollMode(QTableWidget.ScrollPerPixel)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        split.addWidget(self.table)

        # Right: Audio playback, overrides, and Arabic transcript editor
        right = QWidget()
        rlay = QVBoxLayout(right)
        rlay.setContentsMargins(4, 0, 0, 0)
        rlay.setSpacing(8)

        id_row = QHBoxLayout()
        id_row.addWidget(QLabel("<b>Segment ID:</b>"))
        self.txt_seg_id = QLineEdit()
        self.txt_seg_id.setReadOnly(True)
        self.txt_seg_id.setPlaceholderText("Select a segment...")
        self.btn_copy_id = QPushButton("Copy ID")
        self.btn_copy_id.clicked.connect(
            lambda: QApplication.clipboard().setText(self.txt_seg_id.text()) if self.txt_seg_id.text() else None
        )
        id_row.addWidget(self.txt_seg_id, 1)
        id_row.addWidget(self.btn_copy_id)
        rlay.addLayout(id_row)

        # Playback controls
        play_box = QGroupBox("Audio Listening (Full Segment && Cut-Point Checks)")
        play_lay = QHBoxLayout(play_box)
        self.btn_play = QPushButton("Play Segment (Space)")
        set_prop(self.btn_play, "variant", "primary")
        self.btn_stop = QPushButton("Stop")
        self.btn_cut_start = QPushButton("Start Cut (+/-1.5s)")
        self.btn_cut_end = QPushButton("End Cut (+/-1.5s)")
        self.btn_play.clicked.connect(self._play_segment)
        self.btn_stop.clicked.connect(self._stop_playback)
        self.btn_cut_start.clicked.connect(lambda: self._play_cut("start"))
        self.btn_cut_end.clicked.connect(lambda: self._play_cut("end"))
        set_hint("Play the full selected segment audio (Space).", self.btn_play)
        set_hint("Play +/-1.5 s around the segment start boundary to check for mid-word cuts.", self.btn_cut_start)
        set_hint("Play +/-1.5 s around the segment end boundary to check for mid-word cuts.", self.btn_cut_end)
        for b in (self.btn_play, self.btn_stop, self.btn_cut_start, self.btn_cut_end):
            play_lay.addWidget(b)
        rlay.addWidget(play_box)

        # Segment Geometry & Metadata Overrides
        meta_box = QGroupBox("Boundaries, Label, SNR && Dialect Overrides")
        meta_lay = QGridLayout(meta_box)

        lbl_s_s = QLabel("Start (s):")
        meta_lay.addWidget(lbl_s_s, 0, 0)
        self.spn_start = QDoubleSpinBox()
        self.spn_start.setRange(0.0, 86400.0)
        self.spn_start.setDecimals(3)
        set_hint("Adjusted segment start time (seconds); click Move Bounds to re-slice the WAV.", lbl_s_s, self.spn_start)
        meta_lay.addWidget(self.spn_start, 0, 1)

        lbl_s_e = QLabel("End (s):")
        meta_lay.addWidget(lbl_s_e, 0, 2)
        self.spn_end = QDoubleSpinBox()
        self.spn_end.setRange(0.0, 86400.0)
        self.spn_end.setDecimals(3)
        set_hint("Adjusted segment end time (seconds); click Move Bounds to re-slice the WAV.", lbl_s_e, self.spn_end)
        meta_lay.addWidget(self.spn_end, 0, 3)

        self.btn_move = QPushButton("Move Bounds")
        self.btn_move.clicked.connect(self._move_segment)
        set_hint("Re-slice the WAV file to the new Start/End timestamps (logs edit + undoable).", self.btn_move)
        meta_lay.addWidget(self.btn_move, 0, 4)

        lbl_s_sp = QLabel("Split at (s):")
        meta_lay.addWidget(lbl_s_sp, 1, 0)
        self.spn_split = QDoubleSpinBox()
        self.spn_split.setRange(0.0, 86400.0)
        self.spn_split.setDecimals(3)
        meta_lay.addWidget(self.spn_split, 1, 1)
        self.btn_split = QPushButton("Split")
        self.btn_merge = QPushButton("Merge Next")
        self.btn_del = QPushButton("Delete")
        set_prop(self.btn_del, "variant", "danger")
        self.btn_add = QPushButton("Add New")
        set_hint("Split this segment into two WAVs at the given timestamp.", lbl_s_sp, self.spn_split, self.btn_split)
        set_hint("Combine this segment with the next segment in the timeline.", self.btn_merge)
        set_hint("Delete this segment and remove its WAV slice (undoable with Ctrl+Z).", self.btn_del)
        set_hint("Create a new manual segment using the current Start (s) and End (s) values.", self.btn_add)
        self.btn_split.clicked.connect(self._split_segment)
        self.btn_merge.clicked.connect(self._merge_next)
        self.btn_del.clicked.connect(self._delete_segment)
        self.btn_add.clicked.connect(self._add_segment)
        meta_lay.addWidget(self.btn_split, 1, 2)
        meta_lay.addWidget(self.btn_merge, 1, 3)
        row_da = QHBoxLayout()
        row_da.addWidget(self.btn_del)
        row_da.addWidget(self.btn_add)
        meta_lay.addLayout(row_da, 1, 4)

        lbl_s_lbl = QLabel("Class Label:")
        meta_lay.addWidget(lbl_s_lbl, 2, 0)
        self.cmb_seg_lbl = QComboBox()
        self.cmb_seg_lbl.addItems(SEGMENT_LABELS)
        self.btn_seg_lbl = QPushButton("Set Label")
        self.btn_seg_lbl.clicked.connect(self._set_label)
        set_hint("Manually override whether this segment is speech, mixed (speech+music), or music.", lbl_s_lbl, self.cmb_seg_lbl, self.btn_seg_lbl)
        meta_lay.addWidget(self.cmb_seg_lbl, 2, 1)
        meta_lay.addWidget(self.btn_seg_lbl, 2, 2)

        lbl_s_snr = QLabel("SNR Override:")
        meta_lay.addWidget(lbl_s_snr, 2, 3)
        snr_row = QHBoxLayout()
        self.cmb_snr = QComboBox()
        self.cmb_snr.addItems(SNR_LABELS)
        self.btn_snr = QPushButton("Set SNR")
        self.btn_snr.clicked.connect(self._set_snr)
        set_hint("Override clean/noisy quality tag when the automatic SNR estimate disagrees with what you hear.", lbl_s_snr, self.cmb_snr, self.btn_snr)
        snr_row.addWidget(self.cmb_snr)
        snr_row.addWidget(self.btn_snr)
        meta_lay.addLayout(snr_row, 2, 4)

        self.lbl_snr_detail = QLabel("SNR details: -")
        set_prop(self.lbl_snr_detail, "muted", "true")
        meta_lay.addWidget(self.lbl_snr_detail, 3, 0, 1, 3)

        d_row = QHBoxLayout()
        lbl_s_d = QLabel("Dialect:")
        d_row.addWidget(lbl_s_d)
        self.txt_dialect = QLineEdit()
        self.txt_dialect.setMaximumWidth(80)
        self.btn_dialect = QPushButton("Set")
        self.btn_dialect.setToolTip("Override dialect for the currently selected segment.")
        self.btn_dialect.clicked.connect(self._set_dialect)
        set_hint("Enter a 3-letter dialect code (e.g. EGY, LIB, MSA, SYR) to override this segment or its speaker cluster.", lbl_s_d, self.txt_dialect)
        self.btn_dialect_cluster = QPushButton("Set Cluster")
        self.btn_dialect_cluster.setToolTip(
            "Apply this dialect code to ALL segments in the selected speaker cluster (undoable with Ctrl+Z)."
        )
        self.btn_dialect_cluster.clicked.connect(self._set_cluster_dialect)
        self.btn_re_snr = QPushButton("Re-score SNR")
        self.btn_re_asr = QPushButton("Re-run ASR")
        set_hint("Recompute Energy, WADA, and SQUIM SNR for this segment (useful after moving boundaries).", self.btn_re_snr)
        set_hint("Re-run Model A, Model B, and Dialect ID on this segment (useful after moving or splitting).", self.btn_re_asr)
        self.btn_re_snr.clicked.connect(self._rescore_snr)
        self.btn_re_asr.clicked.connect(self._rerun_asr)
        for w in (self.txt_dialect, self.btn_dialect, self.btn_dialect_cluster, self.btn_re_snr, self.btn_re_asr):
            d_row.addWidget(w)
        meta_lay.addLayout(d_row, 3, 3, 1, 2)
        self.lbl_dialect_detail = QLabel("Dialect details: -")
        set_prop(self.lbl_dialect_detail, "muted", "true")
        self.lbl_dialect_detail.setWordWrap(True)
        meta_lay.addWidget(self.lbl_dialect_detail, 4, 0, 1, 5)

        lbl_s_note = QLabel("Error / Edit Note:")
        meta_lay.addWidget(lbl_s_note, 5, 0)
        note_row = QHBoxLayout()
        self.txt_note = QLineEdit()
        self.txt_note.setPlaceholderText("Optional note / error reason for report...")
        self.btn_save_note = QPushButton("Save Note")
        self.btn_save_note.clicked.connect(self._save_note)
        set_hint("Tag timestamped pipeline errors or override reasons (used to collect the >=5 concrete error examples for the report).", lbl_s_note, self.txt_note, self.btn_save_note)
        note_row.addWidget(self.txt_note, 1)
        note_row.addWidget(self.btn_save_note)
        meta_lay.addLayout(note_row, 5, 1, 1, 4)
        rlay.addWidget(meta_box)

        # Dual ASR Comparison & Arabic Transcript Editor
        asr_box = QGroupBox("Dual ASR Comparison (Word Diffs Highlighted) && Transcript Selection")
        asr_lay = QVBoxLayout(asr_box)

        self.lbl_metrics = QLabel("WER: - | CER: - | Word Diff: - | Status: -")
        set_prop(self.lbl_metrics, "muted", "true")
        asr_lay.addWidget(self.lbl_metrics)

        self.lbl_diff_hint = QLabel(
            "Click any highlighted phrase in ASR-A or ASR-B to pick per-diff "
            "(green = chosen; click again to unselect), or choose full A / B below."
        )
        set_prop(self.lbl_diff_hint, "muted", "true")
        self.lbl_diff_hint.setWordWrap(True)
        asr_lay.addWidget(self.lbl_diff_hint)

        asr_split = QSplitter(Qt.Vertical)
        diff_split = QSplitter(Qt.Horizontal)

        col_a_w = QWidget()
        col_a = QVBoxLayout(col_a_w)
        col_a.setContentsMargins(0, 0, 4, 0)
        col_a.addWidget(QLabel("ASR-A (Cohere INT4):"))
        self.view_a = QTextBrowser()
        self.view_a.setMinimumHeight(185)
        self.view_a.setOpenLinks(False)
        self.view_a.setOpenExternalLinks(False)
        self.view_a.anchorClicked.connect(self._on_diff_anchor_clicked)
        col_a.addWidget(self.view_a, 1)

        col_b_w = QWidget()
        col_b = QVBoxLayout(col_b_w)
        col_b.setContentsMargins(4, 0, 0, 0)
        col_b.addWidget(QLabel("ASR-B (Audar Flash):"))
        self.view_b = QTextBrowser()
        self.view_b.setMinimumHeight(185)
        self.view_b.setOpenLinks(False)
        self.view_b.setOpenExternalLinks(False)
        self.view_b.anchorClicked.connect(self._on_diff_anchor_clicked)
        col_b.addWidget(self.view_b, 1)

        diff_split.addWidget(col_a_w)
        diff_split.addWidget(col_b_w)
        diff_split.setStretchFactor(0, 1)
        diff_split.setStretchFactor(1, 1)
        asr_split.addWidget(diff_split)

        bottom_edit_w = QWidget()
        be_lay = QVBoxLayout(bottom_edit_w)
        be_lay.setContentsMargins(0, 4, 0, 0)
        be_lay.setSpacing(6)

        pick_row = QHBoxLayout()
        self.btn_pick_a = QPushButton("Choose A (Ctrl+1)")
        set_prop(self.btn_pick_a, "variant", "primary")
        self.btn_pick_b = QPushButton("Choose B (Ctrl+2)")
        set_prop(self.btn_pick_b, "variant", "primary")
        self.btn_diff = QPushButton("Mark Difficult (Ctrl+3)")
        set_prop(self.btn_diff, "variant", "warning")
        self.btn_pick_a.clicked.connect(lambda: self._choose("pick_a"))
        self.btn_pick_b.clicked.connect(lambda: self._choose("pick_b"))
        self.btn_diff.clicked.connect(lambda: self._choose("difficult"))
        for b in (self.btn_pick_a, self.btn_pick_b, self.btn_diff):
            pick_row.addWidget(b)
        be_lay.addLayout(pick_row)

        be_lay.addWidget(QLabel("Final Transcript:"))
        self.txt_final = QTextEdit()
        self.txt_final.setLayoutDirection(Qt.RightToLeft)
        self.txt_final.setMinimumHeight(110)
        be_lay.addWidget(self.txt_final, 1)

        save_row = QHBoxLayout()
        self.btn_save_edit = QPushButton("Accept Mixed / Custom Edit (Ctrl+Return)")
        set_prop(self.btn_save_edit, "variant", "success")
        self.btn_save_edit.clicked.connect(lambda: self._choose("edit"))
        self.btn_reset_diffs = QPushButton("Reset Diff Picks")
        self.btn_reset_diffs.setToolTip("Clear per-diff A/B selections and restore default draft.")
        self.btn_reset_diffs.clicked.connect(self._reset_diff_picks)
        self.lbl_diff_status = QLabel("")
        set_prop(self.lbl_diff_status, "muted", "true")
        self.btn_prev_seg = QPushButton("<< Prev Segment")
        self.btn_prev_seg.setToolTip("Go to previous ASR-transcribed segment, skipping non-ASR rows (Alt+Left)")
        self.btn_prev_seg.clicked.connect(lambda: self._step_segment(-1))
        self.btn_next_seg = QPushButton("Next Segment >>")
        set_prop(self.btn_next_seg, "variant", "primary")
        self.btn_next_seg.setToolTip("Move to next ASR-transcribed segment, skipping non-ASR rows (Alt+Right)")
        self.btn_next_seg.clicked.connect(lambda: self._step_segment(1))
        save_row.addWidget(self.btn_save_edit)
        save_row.addWidget(self.btn_reset_diffs)
        save_row.addWidget(self.lbl_diff_status, 1)
        save_row.addWidget(self.btn_prev_seg)
        save_row.addWidget(self.btn_next_seg)
        be_lay.addLayout(save_row)

        asr_split.addWidget(bottom_edit_w)
        asr_split.setStretchFactor(0, 3)
        asr_split.setStretchFactor(1, 2)
        asr_lay.addWidget(asr_split, 1)

        rlay.addWidget(asr_box, 1)

        # Bottom Save / Summary / Export row
        bot = QHBoxLayout()
        self.btn_save_proj = QPushButton("Save Progress (Ctrl+S)")
        self.btn_summary = QPushButton("Summary && Audit Log")
        self.btn_export_transcript = QPushButton("Export Full Transcript (.txt)")
        self.btn_export_transcript.setToolTip(
            "Combine all speech/mixed transcripts in order into a single UTF-8 .txt file "
            "(with optional ASR-A/ASR-B fallback for unreviewed or difficult segments)."
        )
        self.btn_export = QPushButton("Export Final CSV && .txt Files")
        set_prop(self.btn_export, "variant", "primary")
        set_hint(
            "Export <VIDEO_ID>_corpus_final.csv, 16-column <VIDEO_ID>_submission.csv (with inline change_log; "
            "unfilled speech/mixed final_transcript cells fall back to System A), "
            "per-segment .txt files, verified transcript files (_transcript*.txt), "
            "and complete full-video transcript files across all categories (_transcript_full*.txt).",
            self.btn_export,
        )
        self.btn_save_proj.clicked.connect(self._save_project)
        self.btn_summary.clicked.connect(self._show_summary)
        self.btn_export_transcript.clicked.connect(self._export_combined_transcript)
        self.btn_export.clicked.connect(self._export_all)
        for b in (self.btn_save_proj, self.btn_summary, self.btn_export_transcript, self.btn_export):
            bot.addWidget(b)
        rlay.addLayout(bot)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.NoFrame)
        right_scroll.setWidget(right)
        split.addWidget(right_scroll)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 5)
        root.addWidget(split, 1)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+1"), self, activated=lambda: self._choose("pick_a"))
        QShortcut(QKeySequence("Ctrl+2"), self, activated=lambda: self._choose("pick_b"))
        QShortcut(QKeySequence("Ctrl+3"), self, activated=lambda: self._choose("difficult"))
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=lambda: self._choose("edit"))
        QShortcut(QKeySequence("Alt+Left"), self, activated=lambda: self._step_segment(-1))
        QShortcut(QKeySequence("Alt+Right"), self, activated=lambda: self._step_segment(1))
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self._toggle_play)

    def set_project(self, project: Optional[CorpusProject]) -> None:
        self._stop_playback()
        self.project = project
        self._current_id = None
        if project is None:
            self.table.setRowCount(0)
            self._filtered_items = []
            self._clear_inspector()
            self.lbl_progress.setText("No video loaded.")
            return
        max_dur = max(60.0, project.duration_sec)
        self.spn_start.setMaximum(max_dur)
        self.spn_end.setMaximum(max_dur)
        self.spn_split.setMaximum(max_dur)
        self.refresh_table()

    def refresh_from_project(self) -> None:
        """Refresh table and active editor after Undo/Redo or pipeline step completion."""
        if not self.project:
            self.set_project(None)
            return
        if self._current_id and not self.project.find_item(self._current_id):
            self._current_id = None
        self.refresh_table()

    def _clear_inspector(self) -> None:
        """Reset the right-hand inspector when no filtered segment is active."""
        self._stop_playback()
        self._current_id = None
        self._diff_chunks = []
        self._diff_choices = {}
        self.txt_seg_id.clear()
        self.txt_dialect.clear()
        self.txt_note.clear()
        self.lbl_dialect_detail.setText("Dialect details: -")
        self.lbl_snr_detail.setText("SNR: -")
        self.lbl_metrics.setText("No segment selected (current filter is empty).")
        self.lbl_diff_status.clear()
        self.txt_final.clear()
        self.view_a.clear()
        self.view_b.clear()

    def refresh_table(self) -> None:
        if not self.project:
            return
        st_flt = self.cmb_status.currentText()
        lb_flt = self.cmb_label_flt.currentText()
        snr_flt = self.cmb_snr_flt.currentText()
        forced_only = self.chk_forced.isChecked()
        dis_only = self.chk_snr_dis.isChecked()
        q = self.txt_search.text().strip().lower()
        prev_row = next((i for i, it in enumerate(self._filtered_items) if it["item_id"] == self._current_id), -1)

        filtered = []
        for it in self.project.items:
            if st_flt != "All" and it["status"] != st_flt:
                continue
            if lb_flt != "All" and it["label"] != lb_flt:
                continue
            if snr_flt != "All" and str(it.get("snr_label") or "").strip().lower() != snr_flt:
                continue
            if forced_only and not it["needs_check"]:
                continue
            if dis_only and not it["snr_disagree"]:
                continue
            if q:
                d_full = expand_dialect_name(str(it.get("dialect", "")))
                hay = (
                    f"{it['item_id']} {it.get('dialect', '')} {d_full} {it.get('dialect_raw', '')} "
                    f"{it.get('asr_a', '')} {it.get('asr_b', '')} {it.get('final_transcript', '')}"
                ).lower()
                if q not in hay:
                    continue
            filtered.append(it)

        self._filtered_items = filtered
        self.table.blockSignals(True)
        self.table.setRowCount(len(filtered))
        sel_row = -1
        for i, it in enumerate(filtered):
            self.table.setRowHeight(i, 30)
            if it["item_id"] == self._current_id:
                sel_row = i
            flags = []
            flag_tips = []
            if it["needs_check"]:
                flags.append("FORCED")
                flag_tips.append("FORCED: Segment edge was placed without a natural speech pause (check boundary)")
            if it["snr_disagree"]:
                flags.append("SNR!")
                flag_tips.append("SNR!: Energy, WADA, and SQUIM SNR estimates disagreed (>10 dB or clean vs noisy)")
            if it.get("edited_by"):
                flags.append("EDITED")
                flag_tips.append(f"EDITED: Manually edited by {it['edited_by']}")

            snr_txt = f"{it['snr_combined_db']} ({it['snr_label']})" if it.get("snr_combined_db", "") != "" else it.get("snr_label", "-")
            dialect_txt = format_dialect_cell(it)
            vals = [
                it["item_id"],
                f"{it['start']:.2f}",
                f"{it['end']:.2f}",
                f"{it['duration']:.2f}",
                it["label"],
                str(snr_txt),
                it["status"],
                dialect_txt,
                ",".join(flags),
            ]
            for col_i, txt in enumerate(vals):
                cell = QTableWidgetItem(txt)
                if col_i == 0:
                    cell.setToolTip(it["item_id"])
                elif col_i == 7:
                    cell.setToolTip(format_dialect_tooltip(it))
                elif col_i == 8 and flag_tips:
                    cell.setToolTip("\n".join(flag_tips))
                if col_i == 6:
                    if txt == "accepted":
                        cell.setForeground(QColor("#4ADE80"))
                    elif txt == "needs_review":
                        cell.setForeground(QColor("#FBBF24"))
                    elif txt == "difficult":
                        cell.setForeground(QColor("#F87171"))
                self.table.setItem(i, col_i, cell)

        if sel_row >= 0:
            target_row = sel_row
        elif filtered:
            target_row = min(max(0, prev_row), len(filtered) - 1)
        else:
            target_row = -1

        if target_row >= 0:
            self.table.selectRow(target_row)
        self.table.blockSignals(False)

        if target_row >= 0:
            self._load_item(filtered[target_row]["item_id"])
        else:
            self._clear_inspector()
        stats = self.project.compute_summary_stats()
        d_part = (
            f"  |  Dialects ({stats['distinct_dialects']}): {stats['dialect_breakdown']}"
            if stats.get("dialect_breakdown")
            else ""
        )
        self.lbl_progress.setText(
            f"Showing {len(filtered)} / {len(self.project.items)} items  |  "
            f"Auto-Accepted: {stats['accepted_auto_count']} ({stats['accepted_auto_pct']}%)  |  "
            f"Chosen by Hand: {stats['chosen_by_hand_count']} ({stats['chosen_by_hand_pct']}%)  |  "
            f"Needs Review: {stats['needs_review_count']}  |  "
            f"Difficult: {stats['difficult_count']} ({stats['difficult_pct']}%)  |  "
            f"Audit Edits: {stats['human_changes_count']}{d_part}"
        )

    def _on_row_selected(self) -> None:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        if 0 <= idx < len(self._filtered_items):
            self._load_item(self._filtered_items[idx]["item_id"])

    def _load_item(self, item_id: str) -> None:
        if not self.project:
            return
        it = self.project.find_item(item_id)
        if not it:
            return
        self._current_id = item_id
        self.txt_seg_id.setText(it["item_id"])
        self.spn_start.setValue(it["start"])
        self.spn_end.setValue(it["end"])
        self.spn_split.setValue(round((it["start"] + it["end"]) / 2.0, 3))
        if it["label"] in SEGMENT_LABELS:
            self.cmb_seg_lbl.setCurrentText(it["label"])
        if it.get("snr_label") in SNR_LABELS:
            self.cmb_snr.setCurrentText(it["snr_label"])
        self.txt_dialect.setText(str(it.get("dialect", "")))
        d_tip = format_dialect_tooltip(it)
        self.txt_dialect.setToolTip(d_tip)
        d_code = str(it.get("dialect") or "").strip()
        if d_code:
            d_full = expand_dialect_name(d_code)
            d_c = it.get("dialect_conf", "")
            c_part = f" ({float(d_c) * 100:.1f}%)" if str(d_c) not in ("", "nan", "None") else ""
            raw_c = str(it.get("dialect_raw") or "").strip()
            raw_conf = it.get("dialect_raw_conf", "")
            rc_part = f" ({float(raw_conf) * 100:.1f}%)" if str(raw_conf) not in ("", "nan", "None") else ""
            raw_part = f" | Raw: {raw_c}{rc_part}" if raw_c else ""
            spk_part = f" | Cluster: {it['dialect_cluster']}" if it.get("dialect_cluster") else ""
            self.lbl_dialect_detail.setText(
                f"Dialect: {d_code} ({d_full}){c_part}{raw_part}{spk_part}"
            )
        else:
            self.lbl_dialect_detail.setText("Dialect details: -")
        self.lbl_dialect_detail.setToolTip(d_tip)
        self.txt_note.setText(str(it.get("edit_notes", "")))

        self.lbl_snr_detail.setText(
            f"SNR: Energy={it.get('snr_energy_db', '-')}, WADA={it.get('snr_wada_db', '-')}, "
            f"SQUIM={it.get('snr_squim_db', '-')} | Combined={it.get('snr_combined_db', '-')} "
            f"({it.get('snr_source', '-')}) | Edges: {it.get('start_edge', '')}..{it.get('end_edge', '')}"
        )
        self.lbl_metrics.setText(
            f"Item: {it['item_id']} | WER: {it.get('wer', '-')} | CER: {it.get('cer', '-')} | "
            f"Word Diff: {it.get('word_diff', '-')} | Status: {it['status']} ({it.get('transcript_source', '')})"
        )

        self._diff_choices = {}
        self._refresh_diff_views(it)
        seed_text = str(it.get("final_transcript") or it.get("asr_a") or "")
        self.txt_final.setPlainText(seed_text)

    def _refresh_diff_views(self, it: dict) -> None:
        sb_a = self.view_a.verticalScrollBar().value()
        sb_b = self.view_b.verticalScrollBar().value()
        ha, hb, chunks = render_interactive_word_diffs(
            str(it.get("asr_a", "")),
            str(it.get("asr_b", "")),
            self._diff_choices,
        )
        self._diff_chunks = chunks
        self.view_a.setHtml(ha)
        self.view_b.setHtml(hb)
        self.view_a.verticalScrollBar().setValue(sb_a)
        self.view_b.verticalScrollBar().setValue(sb_b)

        n_diffs = sum(1 for c in chunks if c["kind"] == "diff")
        if n_diffs == 0:
            self.lbl_diff_status.setText("No word diffs")
        elif self._diff_choices:
            n_b = sum(1 for v in self._diff_choices.values() if v == "b")
            self.lbl_diff_status.setText(
                f"Picked {len(self._diff_choices)}/{n_diffs} diffs ({n_b} from B) — press Accept to save"
            )
        else:
            self.lbl_diff_status.setText(f"{n_diffs} diffs (defaulting unpicked to A)")

    def _on_diff_anchor_clicked(self, url: QUrl) -> None:
        if not self.project or not self._current_id:
            return
        it = self.project.find_item(self._current_id)
        if not it:
            return
        raw = url.toString()
        if not raw.startswith("pick:"):
            return
        parts = raw.split(":")
        if len(parts) != 3 or parts[2] not in ("a", "b"):
            return
        try:
            did = int(parts[1])
        except ValueError:
            return
        if self._diff_choices.get(did) == parts[2]:
            self._diff_choices.pop(did, None)
        else:
            self._diff_choices[did] = parts[2]
        self._refresh_diff_views(it)
        if self._diff_choices:
            self.txt_final.setPlainText(
                assemble_diff_choices(self._diff_chunks, self._diff_choices, default_side="a")
            )
        else:
            seed_text = str(it.get("final_transcript") or it.get("asr_a") or "")
            self.txt_final.setPlainText(seed_text)

    def _step_segment(self, delta: int) -> None:
        if not self._filtered_items:
            return
        cur_row = self.table.currentRow()
        if cur_row < 0 and self._current_id:
            cur_row = next(
                (i for i, x in enumerate(self._filtered_items) if x["item_id"] == self._current_id),
                0,
            )
        if cur_row < 0:
            cur_row = 0
        target = find_next_asr_index(self._filtered_items, cur_row, delta)
        if target is None or (target == cur_row and self.table.currentRow() == target):
            return
        self._stop_playback()
        self.table.selectRow(target)
        idx_item = self.table.item(target, 0)
        if idx_item is not None:
            self.table.scrollToItem(idx_item)

    def _reset_diff_picks(self) -> None:
        if not self.project or not self._current_id:
            return
        it = self.project.find_item(self._current_id)
        if not it:
            return
        self._diff_choices = {}
        self._refresh_diff_views(it)
        seed_text = str(it.get("final_transcript") or it.get("asr_a") or "")
        self.txt_final.setPlainText(seed_text)

    def _toggle_play(self) -> None:
        if self.txt_final.hasFocus() or self.txt_search.hasFocus():
            return
        if self._player.playbackState() == QMediaPlayer.PlayingState:
            self._stop_playback()
        else:
            self._play_segment()

    def _play_segment(self) -> None:
        if not self.project or not self._current_id:
            return
        it = self.project.find_item(self._current_id)
        if not it:
            return
        self._stop_playback()
        seg_wav = self.project.seg_dir / str(it.get("file", ""))
        if seg_wav.is_file():
            clip = seg_wav
        else:
            self._preview_idx = (self._preview_idx + 1) % 2
            clip = self.project.extract_preview_clip(it["start"], it["end"], tag=f"seg_prev_{self._preview_idx}")
        self._player.setSource(QUrl.fromLocalFile(str(clip)))
        self._player.play()

    def _play_cut(self, side: str) -> None:
        if not self.project or not self._current_id:
            return
        it = self.project.find_item(self._current_id)
        if not it:
            return
        self._stop_playback()
        cut_t = it["start"] if side == "start" else it["end"]
        self._preview_idx = (self._preview_idx + 1) % 2
        clip = self.project.extract_preview_clip(
            max(0.0, cut_t - 1.5), cut_t + 1.5, tag=f"cut_{side}_{self._preview_idx}"
        )
        self._player.setSource(QUrl.fromLocalFile(str(clip)))
        self._player.play()

    def _stop_playback(self) -> None:
        self._player.stop()
        self._player.setSource(QUrl())

    def _move_segment(self) -> None:
        if not self.project or not self._current_id:
            return
        self._stop_playback()
        try:
            new_id = self.project.move_segment(self._current_id, self.spn_start.value(), self.spn_end.value())
            self._current_id = new_id
            self.refresh_table()
            if self.project.find_item(new_id):
                self._load_item(new_id)
            self.project_modified.emit()
        except Exception as exc:
            QMessageBox.warning(self, "Move Segment", str(exc))

    def _split_segment(self) -> None:
        if not self.project or not self._current_id:
            return
        self._stop_playback()
        try:
            left_id, _ = self.project.split_segment(self._current_id, self.spn_split.value())
            self._current_id = left_id
            self.refresh_table()
            if self.project.find_item(left_id):
                self._load_item(left_id)
            self.project_modified.emit()
        except Exception as exc:
            QMessageBox.warning(self, "Split Segment", str(exc))

    def _merge_next(self) -> None:
        if not self.project or not self._current_id:
            return
        items = self.project.items
        idx = next((i for i, x in enumerate(items) if x["item_id"] == self._current_id), -1)
        if idx < 0 or idx + 1 >= len(items):
            QMessageBox.information(self, "Merge Segment", "Select a segment with a following neighbor.")
            return
        self._stop_playback()
        try:
            new_id = self.project.merge_segments(items[idx]["item_id"], items[idx + 1]["item_id"])
            self._current_id = new_id
            self.refresh_table()
            if self.project.find_item(new_id):
                self._load_item(new_id)
            self.project_modified.emit()
        except Exception as exc:
            QMessageBox.warning(self, "Merge Segment", str(exc))

    def _delete_segment(self) -> None:
        if not self.project or not self._current_id:
            return
        self._stop_playback()
        self.project.delete_segment(self._current_id)
        self._current_id = None
        self.refresh_table()
        self.project_modified.emit()

    def _add_segment(self) -> None:
        if not self.project:
            return
        try:
            new_id = self.project.add_segment(
                self.spn_start.value(), self.spn_end.value(), self.cmb_seg_lbl.currentText()
            )
            self._current_id = new_id
            self.refresh_table()
            self.project_modified.emit()
        except Exception as exc:
            QMessageBox.warning(self, "Add Segment", str(exc))

    def _set_label(self) -> None:
        if not self.project or not self._current_id:
            return
        self.project.set_segment_label(self._current_id, self.cmb_seg_lbl.currentText())
        self.refresh_table()
        self.project_modified.emit()

    def _set_snr(self) -> None:
        if not self.project or not self._current_id:
            return
        self.project.set_snr_label(self._current_id, self.cmb_snr.currentText())
        self.refresh_table()
        self.project_modified.emit()

    def _set_dialect(self) -> None:
        if not self.project or not self._current_id:
            return
        self.project.set_dialect(self._current_id, self.txt_dialect.text())
        self.refresh_table()
        self.project_modified.emit()

    def _set_cluster_dialect(self) -> None:
        if not self.project or not self._current_id:
            return
        it = self.project.find_item(self._current_id)
        if not it:
            return
        cid = str(it.get("dialect_cluster") or "").strip()
        if not cid:
            QMessageBox.information(
                self,
                "No Speaker Cluster",
                "This segment does not belong to a speaker cluster yet. Run Step 6b (Dialect) first.",
            )
            return
        try:
            count = self.project.set_cluster_dialect(cid, self.txt_dialect.text())
        except Exception as exc:
            QMessageBox.warning(self, "Set Cluster Dialect", str(exc))
            return
        self.refresh_table()
        self.project_modified.emit()
        QMessageBox.information(
            self,
            "Cluster Updated",
            f"Set dialect to '{self.txt_dialect.text().strip()}' for {count} segment(s) in {cid}.",
        )

    def _save_note(self) -> None:
        if not self.project or not self._current_id:
            return
        self.project.set_edit_note(self._current_id, self.txt_note.text())
        self.refresh_table()
        self.project_modified.emit()

    def _choose(self, mode: str) -> None:
        if not self.project or not self._current_id:
            return
        custom = self.txt_final.toPlainText() if mode == "edit" else ""
        self.project.choose_transcript(self._current_id, mode, custom_text=custom)
        self.refresh_table()
        self.project_modified.emit()

    def _rescore_snr(self) -> None:
        if not self.project or not self._current_id:
            return
        it = self.project.find_item(self._current_id)
        if not it or it["label"] == "music":
            return
        py = env_manager.venv_python()
        if not py.is_file():
            QMessageBox.warning(self, "Setup Required", "Install .venv dependencies in Setup tab first.")
            return
        seg_wav = self.project.seg_dir / str(it.get("file", ""))
        if not seg_wav.is_file():
            seg_wav = self.project.extract_preview_clip(it["start"], it["end"], tag="snr_tmp")
        sroot = env_manager.get_script_root()
        dev = self._get_device()
        code = (
            f"import json, sys, soundfile as sf; sys.path.insert(0, {json.dumps(str(sroot))}); "
            "import snr; from silero_vad import load_silero_vad; "
            f"x, _ = sf.read({json.dumps(str(seg_wav))}, dtype='float32'); "
            f"sq, dev = snr.load_squim({json.dumps(dev)}); "
            f"res = snr.score_segment(x, label={json.dumps(it['label'])}, vad=load_silero_vad(), squim_model=sq, device=dev); "
            "print('__JSON__:' + json.dumps(res))"
        )
        self._run_single_helper(code, self._current_id)

    def _rerun_asr(self) -> None:
        if not self.project or not self._current_id:
            return
        it = self.project.find_item(self._current_id)
        if not it or it["label"] == "music":
            return
        py = env_manager.venv_python()
        if not py.is_file():
            QMessageBox.warning(self, "Setup Required", "Install .venv dependencies in Setup tab first.")
            return
        seg_wav = self.project.seg_dir / str(it.get("file", ""))
        if not seg_wav.is_file():
            seg_wav = self.project.extract_preview_clip(it["start"], it["end"], tag="asr_tmp")
        sroot = env_manager.get_script_root()
        dev = self._get_device()
        code = (
            f"import json, sys; sys.path.insert(0, {json.dumps(str(sroot))}); "
            "import asr; from dialect import Adi20DialectTagger; "
            f"dev = {json.dumps(dev)}; "
            "ba = asr.create_backend(asr.DEFAULT_MODEL_A, device=dev); ta = ba.transcribe_file(__import__('pathlib').Path("
            f"{json.dumps(str(seg_wav))})); ba.unload(); "
            "bb = asr.create_backend(asr.DEFAULT_MODEL_B, device=dev); tb = bb.transcribe_file(__import__('pathlib').Path("
            f"{json.dumps(str(seg_wav))})); bb.unload(); "
            "comp = asr.compare_transcripts(ta, tb); "
            "dt = Adi20DialectTagger(device=dev); dr = dt.predict_file("
            f"{json.dumps(str(seg_wav))}); dt.unload(); "
            "out = dict(asr_a=ta, asr_b=tb, **comp, **dr); "
            "print('__JSON__:' + json.dumps(out, ensure_ascii=False))"
        )
        self._run_single_helper(code, self._current_id)

    def _run_single_helper(self, code: str, target_id: str) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        sroot = env_manager.get_script_root()
        env = env_manager.build_pipeline_env()
        lines: List[str] = []
        self._worker = SubprocessWorker(
            [[str(env_manager.venv_python()), "-c", code]],
            cwd=str(sroot),
            env=env,
            parent=self,
        )
        self._worker.log_line.connect(lines.append)

        def _done(ok: bool, msg: str) -> None:
            self.btn_re_snr.setEnabled(True)
            self.btn_re_asr.setEnabled(True)
            if not ok or not lines or not self.project:
                QMessageBox.warning(self, "Segment Recalculation", msg)
                return
            json_lines = [ln[len("__JSON__:"):] for ln in lines if ln.startswith("__JSON__:")]
            raw_json = json_lines[-1] if json_lines else lines[-1]
            try:
                metrics = json.loads(raw_json)
                self.project.update_segment_metrics(target_id, metrics)
                self.refresh_table()
                self._load_item(target_id)
                self.project_modified.emit()
            except Exception as exc:
                QMessageBox.warning(self, "Parse Error", f"{exc}\n{raw_json}")

        self.btn_re_snr.setEnabled(False)
        self.btn_re_asr.setEnabled(False)
        self._worker.finished_ok.connect(_done)
        self._worker.start()

    def _save_project(self) -> None:
        if not self.project:
            return
        self.project.save()
        self.project_modified.emit()
        QMessageBox.information(self, "Saved", f"Saved progress to {self.project.corpus_csv}")

    def _show_summary(self) -> None:
        if not self.project:
            return
        SummaryAuditDialog(self.project, parent=self).exec()

    def _export_combined_transcript(self) -> None:
        if not self.project:
            return
        sp_items = [it for it in self.project.items if it.get("label") not in ("music", "silence")]
        n_final = sum(1 for it in sp_items if str(it.get("final_transcript") or "").strip())
        fallback = False
        if len(sp_items) > n_final:
            ans = QMessageBox.question(
                self,
                "Unreviewed Segments Found",
                f"{n_final} of {len(sp_items)} speech/mixed segments have a finalized transcript.\n"
                "Include remaining unreviewed/difficult segments using ASR-A (or ASR-B) fallback for a complete transcript?",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
            )
            if ans == QMessageBox.Cancel:
                return
            fallback = ans == QMessageBox.Yes

        default_suffix = "_transcript_full.txt" if fallback else "_transcript.txt"
        default_path = str(self.project.video_dir / f"{self.project.video_id}{default_suffix}")
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Export Combined Transcript",
            default_path,
            "Text Files (*.txt);;All Files (*)",
        )
        if not chosen:
            return
        res = self.project.export_combined_transcript(
            out_path=Path(chosen),
            include_timestamps=False,
            fallback_to_asr_a=fallback,
        )
        QMessageBox.information(
            self,
            "Transcript Exported",
            f"Combined transcript ({res['segment_count']} segment(s)) written to:\n{res['path']}",
        )

    def _export_all(self) -> None:
        if not self.project:
            return
        res = self.project.export_final_deliverables()
        self.project_modified.emit()
        QMessageBox.information(
            self,
            "Export Complete",
            f"Final Corpus CSV:\n{res['csv_path']}\n\n"
            f"Submission CSV (16-col format, {res['submission_row_count']} segments):\n"
            f"{res['submission_csv_path']}\n\n"
            f"Segment .txt files: {res['txt_count']} beside segment .wav files.\n\n"
            f"Verified transcript ({res['combined_segment_count']} segments):\n"
            f"{res['combined_transcript_path']}\n"
            f"Verified timestamped transcript:\n{res['timestamped_transcript_path']}\n\n"
            f"Complete full transcript ({res['full_segment_count']} segments, all categories):\n"
            f"{res['full_transcript_path']}\n"
            f"Complete timestamped transcript:\n{res['full_timestamped_transcript_path']}",
        )
