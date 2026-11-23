# gui/main_window.py -- Unified PySide6 Window for Steps 1-8 + Release Setup Manager
import sys
from pathlib import Path
from typing import Optional
from PySide6.QtCore import QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import env_manager
from gui.pipeline_tab import PipelineTab
from gui.regions_tab import RegionsTab
from gui.review_tab import ReviewTab
from gui.setup_tab import SetupTab
from gui.theme import apply_pointer_cursors, apply_theme, set_hint, set_prop
from project_state import (
    CorpusProject,
    discover_videos,
    load_last_project,
    rename_video_project,
    save_last_project,
)


class MainWindow(QMainWindow):
    """Main desktop application window combining Setup, Pipeline, Spectrogram, and Review."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Arabic Speech Corpus Studio")
        self.resize(1260, 760)

        self.project: Optional[CorpusProject] = None
        self._timer_paused = False

        self._build_ui()
        self._review_timer = QTimer(self)
        self._review_timer.setInterval(5000)
        self._review_timer.timeout.connect(self._tick_review_time)
        self._review_timer.start()

        QShortcut(QKeySequence("Ctrl+S"), self, activated=self._save_active_project)
        QShortcut(QKeySequence.Undo, self, activated=self._on_undo_shortcut)
        QShortcut(QKeySequence.Redo, self, activated=self._on_redo_shortcut)
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, activated=self._on_redo_shortcut)
        self.refresh_video_list()

        # Sync initial environment & open Pipeline directly only when deps, compute mode, AND models are ready
        init_info = self.setup_tab.env_info()
        self.pipeline_tab.sync_environment(init_info, self.setup_tab.selected_device())
        deps_ready = bool(init_info.get("all_deps_ready", False))
        models_ready = bool(init_info.get("all_models_cached", False))
        cuda_ok_or_cpu = (
            self.setup_tab.selected_device() == "cpu"
            or not init_info.get("gpu", {}).get("has_nvidia", False)
            or bool(init_info.get("torch_cuda_ready", False))
        )
        if deps_ready and models_ready and cuda_ok_or_cpu:
            self.tabs.setCurrentWidget(self.pipeline_tab)
        else:
            self.tabs.setCurrentWidget(self.setup_tab)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Persistent top toolbar inside styled card
        top_card = QFrame()
        set_prop(top_card, "card", "true")
        top_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        bar = QHBoxLayout(top_card)
        bar.setContentsMargins(10, 8, 10, 8)
        bar.setSpacing(8)

        lbl_ann = QLabel("Annotator:")
        set_prop(lbl_ann, "muted", "true")
        bar.addWidget(lbl_ann)
        self.txt_annotator = QLineEdit("annotator")
        self.txt_annotator.setMaximumWidth(140)
        self.txt_annotator.textChanged.connect(self._on_annotator_changed)
        bar.addWidget(self.txt_annotator)

        lbl_vid = QLabel("Loaded Video:")
        set_prop(lbl_vid, "muted", "true")
        bar.addWidget(lbl_vid)
        self.cmb_project = QComboBox()
        self.cmb_project.setMinimumWidth(260)
        self.cmb_project.currentIndexChanged.connect(self._on_project_combo_changed)
        bar.addWidget(self.cmb_project, 1)

        self.btn_open_folder = QPushButton("Open Folder...")
        self.btn_rename = QPushButton("Rename")
        self.btn_rename.setEnabled(False)
        self.btn_undo = QPushButton("Undo")
        self.btn_redo = QPushButton("Redo")
        self.btn_undo.setEnabled(False)
        self.btn_redo.setEnabled(False)
        self.btn_reload = QPushButton("Reload")
        self.btn_save = QPushButton("Save (Ctrl+S)")
        set_prop(self.btn_save, "variant", "primary")
        self.lbl_timer = QLabel("Review Timer: 0.0 min")
        set_prop(self.lbl_timer, "muted", "true")
        self.btn_pause_timer = QPushButton("Pause Timer")
        self.lbl_dirty = QLabel("")

        self.btn_open_folder.clicked.connect(self._open_folder_dialog)
        self.btn_rename.clicked.connect(self._rename_active_project)
        self.btn_undo.clicked.connect(self._undo_project_edit)
        self.btn_redo.clicked.connect(self._redo_project_edit)
        self.btn_reload.clicked.connect(lambda: self.refresh_video_list(preserve_current=True))
        self.btn_save.clicked.connect(self._save_active_project)
        self.btn_pause_timer.clicked.connect(self._toggle_timer)

        for w in (
            self.btn_open_folder, self.btn_rename, self.btn_undo, self.btn_redo,
            self.btn_reload, self.btn_save, self.lbl_timer, self.btn_pause_timer, self.lbl_dirty,
        ):
            bar.addWidget(w)

        set_hint(
            "Name recorded in 'edited_by' and audit_log.jsonl for every manual change you make.",
            lbl_ann, self.txt_annotator,
        )
        set_hint(
            "Active video project folder loaded across Pipeline, Spectrogram, and Segment Review.",
            lbl_vid, self.cmb_project,
        )
        set_hint("Browse and open any existing video folder under data/.", self.btn_open_folder)
        set_hint("Rename the active video folder, media file, and all segment IDs/CSVs.", self.btn_rename)
        set_hint("Re-scan data/ and reload the active project from disk.", self.btn_reload)
        set_hint("Save all region edits, segment overrides, and review timer to disk (Ctrl+S).", self.btn_save)
        set_hint(
            "Pause or resume counting your active annotation minutes (used in the Step 7/IEEE review-time metric).",
            self.lbl_timer, self.btn_pause_timer,
        )
        root.addWidget(top_card)

        # 4 Tabs (double && escapes Qt mnemonic underscores)
        self.tabs = QTabWidget()
        self.setup_tab = SetupTab()
        self.pipeline_tab = PipelineTab(
            get_env_info_cb=self.setup_tab.env_info,
            get_device_cb=self.setup_tab.selected_device,
        )
        self.regions_tab = RegionsTab()
        self.review_tab = ReviewTab(get_device_cb=self.pipeline_tab.selected_device)

        self.tabs.addTab(self.setup_tab, "Setup && Dependencies")
        self.tabs.addTab(self.pipeline_tab, "Pipeline (Steps 1-6)")
        self.tabs.addTab(self.regions_tab, "Spectrogram && Regions (Step 3)")
        self.tabs.addTab(self.review_tab, "Segment Review && Override (Step 8)")
        root.addWidget(self.tabs, 1)

        # Cross-tab synchronization
        self.setup_tab.environment_changed.connect(
            lambda info: self.pipeline_tab.sync_environment(info)
        )
        self.setup_tab.compute_mode_changed.connect(
            lambda mode: self.pipeline_tab.sync_environment(None, device_mode=mode)
        )
        self.pipeline_tab.project_ready.connect(self._on_pipeline_project_ready)
        self.pipeline_tab.project_selected.connect(self._on_project_selected_from_pipeline)
        self.pipeline_tab.rename_requested.connect(self._rename_active_project)
        self.pipeline_tab.step_completed.connect(self._on_pipeline_step_completed)
        self.pipeline_tab.pipeline_completed.connect(self._on_pipeline_completed)
        self.regions_tab.project_modified.connect(self._on_project_modified_from_regions)
        self.review_tab.project_modified.connect(self._on_project_modified_from_review)
        apply_pointer_cursors(self)

    def refresh_video_list(self, select_dir: Optional[str] = None, preserve_current: bool = False) -> None:
        app_root = env_manager.get_app_root()
        dirs = discover_videos(app_root / "data")
        cur = select_dir or (str(self.project.video_dir) if preserve_current and self.project else None)
        if not cur:
            last_dir = load_last_project(app_root)
            if last_dir is not None:
                cur = str(last_dir)
            elif dirs:
                cur = str(max(dirs, key=lambda d: d.stat().st_mtime))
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
        else:
            self.btn_rename.setEnabled(False)
            self.pipeline_tab.sync_selected_project(None)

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
        save_last_project(self.project.video_dir, env_manager.get_app_root())
        self.cmb_project.blockSignals(True)
        idx = self.cmb_project.findData(str(self.project.video_dir))
        if idx < 0:
            self.cmb_project.addItem(self.project.video_dir.name, str(self.project.video_dir))
            idx = self.cmb_project.count() - 1
        self.cmb_project.setCurrentIndex(idx)
        self.cmb_project.blockSignals(False)

        self.btn_rename.setEnabled(True)
        self.regions_tab.set_project(self.project)
        self.review_tab.set_project(self.project)
        self.pipeline_tab.sync_selected_project(self.project)
        self._sync_dirty_badge()
        self._sync_history_buttons()
        self._update_timer_label()

    def _on_project_combo_changed(self, idx: int) -> None:
        vdir = self.cmb_project.itemData(idx)
        if vdir:
            self.load_project(Path(vdir))

    def _open_folder_dialog(self) -> None:
        start_dir = str(env_manager.get_app_root() / "data")
        chosen = QFileDialog.getExistingDirectory(self, "Select Video Folder", start_dir)
        if chosen:
            self.refresh_video_list(select_dir=chosen)

    def _rename_active_project(self) -> None:
        if not self.project:
            QMessageBox.information(self, "No Video Selected", "Select or download a video folder first.")
            return
        cur_name = self.project.video_dir.name
        new_name, ok = QInputDialog.getText(
            self,
            "Rename Video & Folder",
            "New video and folder name:",
            QLineEdit.Normal,
            cur_name,
        )
        if not ok:
            return
        new_name = new_name.strip()
        if not new_name or new_name == cur_name:
            return
        self.regions_tab._stop_playback()
        self.review_tab._stop_playback()
        if self.project.dirty:
            self.project.save()
        try:
            new_dir = rename_video_project(self.project.video_dir, new_name)
        except Exception as exc:
            QMessageBox.warning(self, "Rename Failed", str(exc))
            return
        self.project.dirty = False
        self.pipeline_tab.refresh_videos(select_dir=str(new_dir))
        self.refresh_video_list(select_dir=str(new_dir))

    def _on_project_selected_from_pipeline(self, vdir: str) -> None:
        self.load_project(Path(vdir))

    def _on_pipeline_project_ready(self, vdir: str) -> None:
        self.refresh_video_list(select_dir=vdir)
        self.tabs.setCurrentWidget(self.review_tab)

    def _on_pipeline_step_completed(self, vdir: str, step: int) -> None:
        p = Path(vdir)
        save_last_project(p, env_manager.get_app_root())
        if step == 1 or self.project is None or str(self.project.video_dir) != str(p):
            self.refresh_video_list(select_dir=vdir)
        elif step in (2, 3):
            self.load_project(p)
        elif step in (4, 5, 6, 7) and self.project:
            self.project.sync_from_pipeline_csvs(keep_human_edits=True)
            self.project.save()
            self.regions_tab.refresh_from_project()
            self.review_tab.refresh_from_project()
            self.pipeline_tab.sync_selected_project(self.project)
            self._sync_dirty_badge()
            self._sync_history_buttons()

    def _on_pipeline_completed(self, vdir: str, steps: list) -> None:
        self.refresh_video_list(select_dir=vdir)
        if self.project and any(s in steps for s in (3, 4, 5, 6, 7)):
            self.project.sync_from_pipeline_csvs(keep_human_edits=True)
            self.project.save()
            self.regions_tab.refresh_from_project()
            self.review_tab.refresh_from_project()
            self._sync_dirty_badge()
            self._sync_history_buttons()

    def _on_project_modified_from_regions(self) -> None:
        if self.project:
            self.review_tab.refresh_from_project()
        self._sync_dirty_badge()
        self._sync_history_buttons()

    def _on_project_modified_from_review(self) -> None:
        self._sync_dirty_badge()
        self._sync_history_buttons()

    def _delegate_text_history(self, is_redo: bool) -> bool:
        fw = QApplication.focusWidget()
        if isinstance(fw, QTextEdit) and not fw.isReadOnly():
            doc = fw.document()
            if doc.isRedoAvailable() if is_redo else doc.isUndoAvailable():
                fw.redo() if is_redo else fw.undo()
                return True
        elif isinstance(fw, QLineEdit) and not fw.isReadOnly():
            if fw.isRedoAvailable() if is_redo else fw.isUndoAvailable():
                fw.redo() if is_redo else fw.undo()
                return True
        return False

    def _on_undo_shortcut(self) -> None:
        if not self._delegate_text_history(is_redo=False):
            self._undo_project_edit()

    def _on_redo_shortcut(self) -> None:
        if not self._delegate_text_history(is_redo=True):
            self._redo_project_edit()

    def _undo_project_edit(self) -> None:
        if not self.project or not self.project.can_undo():
            return
        self.regions_tab._stop_playback()
        self.review_tab._stop_playback()
        self.project.undo()
        self.regions_tab.refresh_from_project()
        self.review_tab.refresh_from_project()
        self._sync_dirty_badge()
        self._sync_history_buttons()

    def _redo_project_edit(self) -> None:
        if not self.project or not self.project.can_redo():
            return
        self.regions_tab._stop_playback()
        self.review_tab._stop_playback()
        self.project.redo()
        self.regions_tab.refresh_from_project()
        self.review_tab.refresh_from_project()
        self._sync_dirty_badge()
        self._sync_history_buttons()

    def _sync_history_buttons(self) -> None:
        if not self.project:
            self.btn_undo.setEnabled(False)
            self.btn_redo.setEnabled(False)
            self.btn_undo.setToolTip("Undo (Ctrl+Z)")
            self.btn_redo.setToolTip("Redo (Ctrl+Y)")
            return
        can_u = self.project.can_undo()
        can_r = self.project.can_redo()
        self.btn_undo.setEnabled(can_u)
        self.btn_redo.setEnabled(can_r)
        ulbl = self.project.undo_label()
        rlbl = self.project.redo_label()
        self.btn_undo.setToolTip(f"Undo {ulbl} (Ctrl+Z)" if can_u else "Nothing to undo (Ctrl+Z)")
        self.btn_redo.setToolTip(f"Redo {rlbl} (Ctrl+Y)" if can_r else "Nothing to redo (Ctrl+Y)")

    def _on_annotator_changed(self, text: str) -> None:
        if self.project:
            self.project.annotator = text.strip() or "annotator"

    def _save_active_project(self) -> None:
        if self.project:
            self.project.save()
            self._sync_dirty_badge()
            self._sync_history_buttons()

    def _sync_dirty_badge(self) -> None:
        if self.project and self.project.dirty:
            self.lbl_dirty.setText("* Unsaved edits")
            self.lbl_dirty.setStyleSheet("color: #FBBF24; font-weight: bold;")
        else:
            self.lbl_dirty.setText("Saved" if self.project else "")
            self.lbl_dirty.setStyleSheet("color: #4ADE80; font-weight: bold;")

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
        if self.pipeline_tab._worker is not None and self.pipeline_tab._worker.isRunning():
            self.pipeline_tab._cancel()
            self.pipeline_tab._worker.wait(500)
        self.regions_tab.shutdown_renderer()
        event.accept()


def launch() -> None:
    app = QApplication(sys.argv)
    apply_theme(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
