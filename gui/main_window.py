# gui/main_window.py -- Unified PySide6 Window for Steps 1-8 + Release Setup Manager
import sys
from pathlib import Path
from typing import Optional
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import env_manager
from gui.pipeline_tab import PipelineTab
from gui.regions_tab import RegionsTab
from gui.review_tab import ReviewTab
from gui.setup_tab import SetupTab
from project_state import CorpusProject, discover_videos


class MainWindow(QMainWindow):
    """Main desktop application window combining Setup, Pipeline, Spectrogram, and Review."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Arabic Speech Corpus Studio (Steps 1-8)")
        self.resize(1380, 880)

        self.project: Optional[CorpusProject] = None
        self._timer_paused = False

        self._build_ui()
        self._review_timer = QTimer(self)
        self._review_timer.setInterval(5000)
        self._review_timer.timeout.connect(self._tick_review_time)
        self._review_timer.start()

        QShortcut(QKeySequence("Ctrl+S"), self, activated=self._save_active_project)
        self.refresh_video_list()

        # Start on Setup tab if .venv or dependencies are missing
        if not self.setup_tab.env_info().get("all_deps_ready", False):
            self.tabs.setCurrentWidget(self.setup_tab)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # Persistent top toolbar
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Annotator:"))
        self.txt_annotator = QLineEdit("annotator")
        self.txt_annotator.setMaximumWidth(140)
        self.txt_annotator.textChanged.connect(self._on_annotator_changed)
        bar.addWidget(self.txt_annotator)

        bar.addWidget(QLabel("Loaded Video:"))
        self.cmb_project = QComboBox()
        self.cmb_project.setMinimumWidth(280)
        self.cmb_project.currentIndexChanged.connect(self._on_project_combo_changed)
        bar.addWidget(self.cmb_project, 1)

        self.btn_reload = QPushButton("Reload")
        self.btn_save = QPushButton("Save (Ctrl+S)")
        self.lbl_timer = QLabel("Review Timer: 0.0 min")
        self.btn_pause_timer = QPushButton("Pause Timer")
        self.lbl_dirty = QLabel("")

        self.btn_reload.clicked.connect(lambda: self.refresh_video_list(preserve_current=True))
        self.btn_save.clicked.connect(self._save_active_project)
        self.btn_pause_timer.clicked.connect(self._toggle_timer)

        for w in (self.btn_reload, self.btn_save, self.lbl_timer, self.btn_pause_timer, self.lbl_dirty):
            bar.addWidget(w)
        root.addLayout(bar)

        # 4 Tabs
        self.tabs = QTabWidget()
        self.setup_tab = SetupTab()
        self.pipeline_tab = PipelineTab(get_hf_token_cb=self.setup_tab.hf_token)
        self.regions_tab = RegionsTab(get_hf_token_cb=self.setup_tab.hf_token)
        self.review_tab = ReviewTab(get_hf_token_cb=self.setup_tab.hf_token)

        self.tabs.addTab(self.setup_tab, "Setup & Dependencies")
        self.tabs.addTab(self.pipeline_tab, "Pipeline (Steps 1-6)")
        self.tabs.addTab(self.regions_tab, "Spectrogram & Regions (Step 3)")
        self.tabs.addTab(self.review_tab, "Segment Review & Override (Step 8)")
        root.addWidget(self.tabs, 1)

        # Cross-tab synchronization
        self.pipeline_tab.project_ready.connect(self._on_pipeline_project_ready)
        self.regions_tab.project_modified.connect(self._on_project_modified_from_regions)
        self.review_tab.project_modified.connect(self._sync_dirty_badge)

    def refresh_video_list(self, select_dir: Optional[str] = None, preserve_current: bool = False) -> None:
        cur = select_dir or (str(self.project.video_dir) if preserve_current and self.project else None)
        dirs = discover_videos(env_manager.get_app_root() / "data")
        self.cmb_project.blockSignals(True)
        self.cmb_project.clear()
        for d in dirs:
            self.cmb_project.addItem(f"{d.name}", str(d))
        if cur:
            idx = self.cmb_project.findData(str(Path(cur)))
            if idx < 0:
                self.cmb_project.addItem(Path(cur).name, str(cur))
                idx = self.cmb_project.count() - 1
            self.cmb_project.setCurrentIndex(idx)
        self.cmb_project.blockSignals(False)

        chosen = self.cmb_project.currentData()
        if chosen:
            self.load_project(Path(chosen))

    def load_project(self, video_dir: Path) -> None:
        if self.project and self.project.dirty and str(self.project.video_dir) != str(video_dir):
            ans = QMessageBox.question(
                self,
                "Unsaved Changes",
                f"Save unsaved edits in {self.project.video_id} before switching?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans == QMessageBox.Yes:
                self.project.save()

        self.project = CorpusProject(video_dir, annotator=self.txt_annotator.text())
        self.regions_tab.set_project(self.project)
        self.review_tab.set_project(self.project)
        self._sync_dirty_badge()
        self._update_timer_label()

    def _on_project_combo_changed(self, idx: int) -> None:
        vdir = self.cmb_project.itemData(idx)
        if vdir:
            self.load_project(Path(vdir))

    def _on_pipeline_project_ready(self, vdir: str) -> None:
        self.refresh_video_list(select_dir=vdir)
        self.tabs.setCurrentWidget(self.review_tab)

    def _on_project_modified_from_regions(self) -> None:
        if self.project:
            self.review_tab.refresh_table()
        self._sync_dirty_badge()

    def _on_annotator_changed(self, text: str) -> None:
        if self.project:
            self.project.annotator = text.strip() or "annotator"

    def _save_active_project(self) -> None:
        if self.project:
            self.project.save()
            self._sync_dirty_badge()

    def _sync_dirty_badge(self) -> None:
        if self.project and self.project.dirty:
            self.lbl_dirty.setText("* Unsaved edits")
            self.lbl_dirty.setStyleSheet("color: #B45309; font-weight: bold;")
        else:
            self.lbl_dirty.setText("Saved" if self.project else "")
            self.lbl_dirty.setStyleSheet("color: #15803D;")

    def _toggle_timer(self) -> None:
        self._timer_paused = not self._timer_paused
        self.btn_pause_timer.setText("Resume Timer" if self._timer_paused else "Pause Timer")

    def _tick_review_time(self) -> None:
        if self._timer_paused or not self.project:
            return
        active = self.tabs.currentWidget()
        if active in (self.regions_tab, self.review_tab):
            self.project.add_review_seconds(5.0)
            self._update_timer_label()

    def _update_timer_label(self) -> None:
        mins = (self.project.review_seconds / 60.0) if self.project else 0.0
        self.lbl_timer.setText(f"Review Timer: {mins:.1f} min")

    def closeEvent(self, event) -> None:
        if self.project and self.project.dirty:
            ans = QMessageBox.question(
                self,
                "Unsaved Changes",
                "You have unsaved annotation edits. Save before exiting?",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
            )
            if ans == QMessageBox.Cancel:
                event.ignore()
                return
            if ans == QMessageBox.Yes:
                self.project.save()
        event.accept()


def launch() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
