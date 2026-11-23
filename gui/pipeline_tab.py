# gui/pipeline_tab.py -- Steps 1-6 Runner (Download, Audio, Regions, Segment, SNR, Dual ASR + Dialect)
import json
import sys
from pathlib import Path
from typing import List, Optional
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import env_manager
from gui.theme import set_hint, set_prop
from gui.workers import SubprocessWorker
from project_state import (
    discover_videos,
    find_existing_download,
    next_pipeline_steps,
    save_last_project,
)
from PySide6.QtCore import Qt, Signal


class PipelineTab(QWidget):
    """Run Steps 1-6 inside .venv sequentially."""

    project_ready = Signal(str)  # emits selected/created video folder path & switches tab
    project_selected = Signal(str)  # emits selected folder in-place without switching tab
    rename_requested = Signal()
    step_completed = Signal(str, int)  # emits (video_dir, step_num) live as each step finishes
    pipeline_completed = Signal(str, list)  # emits (video_dir, completed_steps)

    def __init__(self, get_env_info_cb=None, get_device_cb=None, parent=None) -> None:
        super().__init__(parent)
        self._get_env_info = get_env_info_cb or env_manager.check_environment
        self._get_device = get_device_cb or (lambda: "cuda")
        self._env_info: dict = {}
        self._worker: Optional[SubprocessWorker] = None
        self._current_project = None
        self._build_ui()
        self.refresh_videos()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        scroll.setWidget(body)
        outer.addWidget(scroll)

        root = QVBoxLayout(body)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(10)

        # Video selection / URL Download / Local Import
        src_box = QGroupBox("Video Input (URL Download, Local Video, or Existing Folder)")
        src_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        src_lay = QGridLayout(src_box)

        lbl_url = QLabel("Video URL:")
        src_lay.addWidget(lbl_url, 0, 0)
        url_row = QHBoxLayout()
        self.txt_url = QLineEdit()
        self.txt_url.setPlaceholderText("Paste video URL...")
        self.txt_save_name = QLineEdit()
        self.txt_save_name.setPlaceholderText("Optional folder/video name...")
        self.txt_save_name.setMaximumWidth(200)
        set_hint(
            "Paste a YouTube or online video URL to download (<=360p video + best audio). "
            "Already-downloaded URLs are reused automatically without re-downloading.",
            lbl_url, self.txt_url,
        )
        set_hint(
            "Optional: save the downloaded or imported video and its folder under this custom name.",
            self.txt_save_name,
        )
        url_row.addWidget(self.txt_url, 1)
        url_row.addWidget(self.txt_save_name)
        src_lay.addLayout(url_row, 0, 1)
        step1_row = QHBoxLayout()
        self.btn_download = QPushButton("Step 1: Download Only")
        self.btn_download.clicked.connect(lambda: self._run_steps([1]))
        self.btn_import_local = QPushButton("Import Local Video...")
        self.btn_import_local.setToolTip("Import a local video or audio file into a project folder.")
        self.btn_import_local.clicked.connect(self._import_local_video)
        step1_row.addWidget(self.btn_download)
        step1_row.addWidget(self.btn_import_local)
        src_lay.addLayout(step1_row, 0, 2)

        lbl_vfolder = QLabel("Active Video Folder:")
        src_lay.addWidget(lbl_vfolder, 1, 0)
        self.cmb_video = QComboBox()
        self.cmb_video.currentIndexChanged.connect(self._on_video_combo_changed)
        set_hint("Select which video folder under data/ to run or inspect.", lbl_vfolder, self.cmb_video)
        src_lay.addWidget(self.cmb_video, 1, 1)
        browse_row = QHBoxLayout()
        self.btn_browse = QPushButton("Browse...")
        self.btn_rename = QPushButton("Rename...")
        self.btn_open_tab = QPushButton("Open in Review / Spectrogram")
        set_prop(self.btn_open_tab, "variant", "primary")
        self.btn_browse.clicked.connect(self._browse_folder)
        self.btn_rename.clicked.connect(self.rename_requested.emit)
        self.btn_open_tab.clicked.connect(self._emit_selected)
        browse_row.addWidget(self.btn_browse)
        browse_row.addWidget(self.btn_rename)
        browse_row.addWidget(self.btn_open_tab)
        src_lay.addLayout(browse_row, 1, 2)

        self.lbl_folder_state = QLabel("No video folder selected.")
        set_prop(self.lbl_folder_state, "muted", "true")
        self.lbl_folder_state.setWordWrap(True)
        src_lay.addWidget(self.lbl_folder_state, 2, 0, 1, 3)
        root.addWidget(src_box)

        # Pipeline Options + Compute Device + VRAM Check
        opt_box = QGroupBox("Pipeline Parameters (Steps 5 && 6)")
        opt_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        opt_lay = QGridLayout(opt_box)

        lbl_snr = QLabel("SNR Threshold (dB):")
        opt_lay.addWidget(lbl_snr, 0, 0)
        self.spn_snr_thr = QDoubleSpinBox()
        self.spn_snr_thr.setRange(-10.0, 45.0)
        self.spn_snr_thr.setValue(20.0)
        self.spn_snr_thr.setSingleStep(1.0)
        set_hint(
            "Clean vs. noisy cutoff in dB (Step 5). Segments >= cutoff are labeled 'clean'; lower are 'noisy'. "
            "Default 20 dB; lower to 15-18 dB if clean lectures sound slightly reverberant.",
            lbl_snr, self.spn_snr_thr,
        )
        opt_lay.addWidget(self.spn_snr_thr, 0, 1)

        lbl_cer = QLabel("CER Auto-Agree:")
        opt_lay.addWidget(lbl_cer, 0, 2)
        self.spn_cer = QDoubleSpinBox()
        self.spn_cer.setRange(0.0, 0.5)
        self.spn_cer.setDecimals(3)
        self.spn_cer.setValue(0.020)
        self.spn_cer.setSingleStep(0.005)
        set_hint(
            "Maximum Character Error Rate (0.02 = 2%) between ASR-A and ASR-B to auto-accept without human review. "
            "Lower = stricter accuracy; raise = fewer segments sent to review.",
            lbl_cer, self.spn_cer,
        )
        opt_lay.addWidget(self.spn_cer, 0, 3)

        lbl_wdiff = QLabel("Max Word Diff (Review):")
        opt_lay.addWidget(lbl_wdiff, 0, 4)
        self.spn_wdiff = QSpinBox()
        self.spn_wdiff.setRange(0, 20)
        self.spn_wdiff.setValue(3)
        set_hint(
            "Maximum differing words between ASR-A and ASR-B labeled 'needs_review' for human A/B picking (default 3). "
            "Segments with more differences are marked 'difficult'.",
            lbl_wdiff, self.spn_wdiff,
        )
        opt_lay.addWidget(self.spn_wdiff, 0, 5)

        lbl_ma = QLabel("ASR Model A:")
        opt_lay.addWidget(lbl_ma, 1, 0)
        self.txt_model_a = QLineEdit("NAMAA-Space/cohere-transcribe-arabic-07-2026-int4")
        self.txt_model_a.setReadOnly(True)
        self.txt_model_a.setFocusPolicy(Qt.NoFocus)
        set_hint("Configured primary Arabic ASR checkpoint (4-bit quantized, locked).", lbl_ma, self.txt_model_a)
        opt_lay.addWidget(self.txt_model_a, 1, 1, 1, 2)

        lbl_mb = QLabel("ASR Model B:")
        opt_lay.addWidget(lbl_mb, 1, 3)
        self.txt_model_b = QLineEdit("audarai/Audar-ASR-V1-Flash")
        self.txt_model_b.setReadOnly(True)
        self.txt_model_b.setFocusPolicy(Qt.NoFocus)
        set_hint("Configured secondary Arabic ASR checkpoint (Audar Flash, locked).", lbl_mb, self.txt_model_b)
        opt_lay.addWidget(self.txt_model_b, 1, 4, 1, 2)

        self.chk_squim = QCheckBox("Use torchaudio SQUIM (Step 5)")
        self.chk_squim.setChecked(True)
        self.chk_dialect = QCheckBox("Include Dialect Tagging (Step 6b)")
        self.chk_dialect.setChecked(True)
        self.chk_4bit = QCheckBox("Force 4-bit Runtime Quantization")
        self.chk_4bit.setChecked(False)
        set_hint(
            "Enable torchaudio neural SQUIM (SI-SDR/STOI/PESQ) as the 3rd SNR estimator in Step 5; "
            "resolves Energy vs. WADA disagreements on speech over music.",
            self.chk_squim,
        )
        set_hint(
            "Run NADI-26 ADI-20 dialect tagging and VoxCeleb speaker-cluster pooling in Step 6b.",
            self.chk_dialect,
        )
        set_hint(
            "Quantize Model B / unquantized checkpoints to 4-bit at load time to save VRAM (only needed for non-INT4 larger models).",
            self.chk_4bit,
        )
        for chk in (self.chk_squim, self.chk_dialect, self.chk_4bit):
            set_prop(chk, "toggle", "true")
            chk.setCursor(Qt.PointingHandCursor)
        self.chk_dialect.toggled.connect(lambda _: self.update_step_indicators(self._current_project))
        opt_lay.addWidget(self.chk_squim, 2, 0, 1, 2)
        opt_lay.addWidget(self.chk_dialect, 2, 2, 1, 2)
        opt_lay.addWidget(self.chk_4bit, 2, 4, 1, 2)

        lbl_bs = QLabel("Model B Batch Size:")
        opt_lay.addWidget(lbl_bs, 3, 0)
        self.spn_bs = QSpinBox()
        self.spn_bs.setRange(1, 32)
        self.spn_bs.setValue(1)
        set_hint(
            "Segments processed together in Model B. Keep at 1 on 4 GB GPUs to prevent CUDA out-of-memory; "
            "raise (e.g. 4-8) on 12+ GB GPUs for faster speed.",
            lbl_bs, self.spn_bs,
        )
        opt_lay.addWidget(self.spn_bs, 3, 1)

        lbl_dev = QLabel("Run Device:")
        opt_lay.addWidget(lbl_dev, 3, 2)
        self.cmb_device = QComboBox()
        self.cmb_device.addItem("GPU (CUDA)", "cuda")
        self.cmb_device.addItem("CPU", "cpu")
        set_hint(
            "Hardware device used for Steps 3, 5, 6a, and 6b (GPU CUDA is much faster; CPU is fallback).",
            lbl_dev, self.cmb_device,
        )
        opt_lay.addWidget(self.cmb_device, 3, 3)

        lbl_dsim = QLabel("Speaker Cluster Sim:")
        opt_lay.addWidget(lbl_dsim, 3, 4)
        self.spn_dialect_sim = QDoubleSpinBox()
        self.spn_dialect_sim.setRange(0.10, 0.90)
        self.spn_dialect_sim.setSingleStep(0.05)
        self.spn_dialect_sim.setDecimals(2)
        self.spn_dialect_sim.setValue(0.38)
        set_hint(
            "How similar two voice embeddings must be (0.10-0.90) to be grouped as the same speaker before pooling dialects.\n"
            "- Raise (0.45-0.60) if different speakers are getting merged into one cluster.\n"
            "- Lower (0.28-0.35) if one speaker is splitting into too many clusters.\n"
            "Re-running Step 6b re-clusters in seconds from cache.",
            lbl_dsim, self.spn_dialect_sim,
        )
        opt_lay.addWidget(self.spn_dialect_sim, 3, 5)

        self.lbl_hw_detected = QLabel("Hardware: probing...")
        set_prop(self.lbl_hw_detected, "muted", "true")
        opt_lay.addWidget(self.lbl_hw_detected, 4, 0, 1, 6)

        # Live VRAM Check Banner
        self.vram_frame = QFrame()
        set_prop(self.vram_frame, "alert", "info")
        self.vram_frame.setMinimumHeight(38)
        self.vram_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        vf_lay = QVBoxLayout(self.vram_frame)
        vf_lay.setContentsMargins(10, 6, 10, 6)
        self.lbl_vram_check = QLabel("Evaluating VRAM and compute device...")
        self.lbl_vram_check.setWordWrap(True)
        vf_lay.addWidget(self.lbl_vram_check)
        opt_lay.addWidget(self.vram_frame, 5, 0, 1, 6)

        self.cmb_device.currentIndexChanged.connect(self._update_vram_banner)
        self.spn_bs.valueChanged.connect(self._update_vram_banner)
        self.chk_4bit.toggled.connect(self._update_vram_banner)

        root.addWidget(opt_box)

        # Execution controls (2 crisp rows so buttons never clip horizontally on 1280px displays)
        run_box = QGroupBox("Run Pipeline")
        run_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        run_lay = QVBoxLayout(run_box)
        run_lay.setSpacing(6)

        row_primary = QHBoxLayout()
        row_primary.setSpacing(8)
        self.btn_run_all = QPushButton("Run Full Pipeline (Steps 1 -> 6)")
        set_prop(self.btn_run_all, "variant", "primary")
        self.btn_cancel = QPushButton("Cancel")
        set_prop(self.btn_cancel, "variant", "danger")
        self.btn_cancel.setEnabled(False)
        row_primary.addWidget(self.btn_run_all)
        row_primary.addStretch(1)
        row_primary.addWidget(self.btn_cancel)
        run_lay.addLayout(row_primary)

        row_steps = QHBoxLayout()
        row_steps.setSpacing(8)
        self.btn_run_2 = QPushButton("Step 2: Audio")
        self.btn_run_3 = QPushButton("Step 3: Regions")
        self.btn_run_4 = QPushButton("Step 4: Segment")
        self.btn_run_5 = QPushButton("Step 5: SNR")
        self.btn_run_6 = QPushButton("Step 6a: Dual ASR")
        self.btn_run_dialect = QPushButton("Step 6b: Dialect")

        self.btn_run_all.clicked.connect(self._run_all_from_input)
        self.btn_run_2.clicked.connect(lambda: self._run_steps([2]))
        self.btn_run_3.clicked.connect(lambda: self._run_steps([3]))
        self.btn_run_4.clicked.connect(lambda: self._run_steps([4]))
        self.btn_run_5.clicked.connect(lambda: self._run_steps([5]))
        self.btn_run_6.clicked.connect(lambda: self._run_steps([6]))
        self.btn_run_dialect.clicked.connect(lambda: self._run_steps([7]))
        self.btn_cancel.clicked.connect(self._cancel)

        for b in (
            self.btn_run_2, self.btn_run_3,
            self.btn_run_4, self.btn_run_5, self.btn_run_6, self.btn_run_dialect,
        ):
            row_steps.addWidget(b)
        self._step_buttons = {
            1: (self.btn_download, "Step 1: Download Only"),
            2: (self.btn_run_2, "Step 2: Audio"),
            3: (self.btn_run_3, "Step 3: Regions"),
            4: (self.btn_run_4, "Step 4: Segment"),
            5: (self.btn_run_5, "Step 5: SNR"),
            6: (self.btn_run_6, "Step 6a: Dual ASR"),
            7: (self.btn_run_dialect, "Step 6b: Dialect"),
        }
        run_lay.addLayout(row_steps)
        root.addWidget(run_box)

        # Log console
        log_box = QGroupBox("Pipeline Output")
        log_lay = QVBoxLayout(log_box)
        self.log_view = QPlainTextEdit()
        set_prop(self.log_view, "console", "true")
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        self.log_view.setMinimumHeight(140)
        log_lay.addWidget(self.log_view)
        root.addWidget(log_box, 1)

    def selected_device(self) -> str:
        return str(self.cmb_device.currentData() or "cpu")

    def sync_environment(self, env_info: Optional[dict] = None, device_mode: Optional[str] = None) -> None:
        if env_info is not None:
            self._env_info = env_info
        elif not self._env_info:
            self._env_info = self._get_env_info()

        gpu = self._env_info.get("gpu", {"has_nvidia": False, "name": "None", "vram_mb": 0})
        vram_str = f"{gpu['vram_mb']} MB" if gpu.get("vram_mb", 0) > 0 else "CPU"
        self.lbl_hw_detected.setText(f"Detected: {gpu['name']} ({vram_str})")

        if device_mode in ("cuda", "cpu"):
            idx = self.cmb_device.findData(device_mode)
            if idx >= 0:
                self.cmb_device.blockSignals(True)
                self.cmb_device.setCurrentIndex(idx)
                self.cmb_device.blockSignals(False)
        self._update_vram_banner()

    def _update_vram_banner(self) -> None:
        if not self._env_info:
            self._env_info = self._get_env_info()
        gpu = self._env_info.get("gpu", {"has_nvidia": False, "name": "None", "vram_mb": 0})
        vram = env_manager.assess_vram(
            gpu=gpu,
            compute_mode=self.selected_device(),
            model_a=self.txt_model_a.text().strip(),
            model_b=self.txt_model_b.text().strip(),
            batch_size=self.spn_bs.value(),
            load_in_4bit=self.chk_4bit.isChecked(),
        )
        set_prop(self.vram_frame, "alert", vram["level"])
        self.lbl_vram_check.setText(f"<b>{vram['title']}:</b> {vram['message']}")

    def refresh_videos(self, select_dir: Optional[str] = None) -> None:
        data_root = env_manager.get_app_root() / "data"
        dirs = discover_videos(data_root)
        self.cmb_video.blockSignals(True)
        self.cmb_video.clear()
        for d in dirs:
            self.cmb_video.addItem(f"{d.name}  ({d})", str(d))
        if select_dir:
            target = str(Path(select_dir))
            idx = self.cmb_video.findData(target)
            if idx < 0:
                self.cmb_video.addItem(f"{Path(target).name}  ({target})", target)
                idx = self.cmb_video.count() - 1
            self.cmb_video.setCurrentIndex(idx)
        self.cmb_video.blockSignals(False)

    def sync_selected_project(self, project) -> None:
        """Keep Pipeline tab dropdown & status readout synced with the loaded project."""
        self._current_project = project
        if project is None:
            self.lbl_folder_state.setText("No video folder selected.")
            self.btn_rename.setEnabled(False)
            self.update_step_indicators(None)
            return
        target = str(project.video_dir)
        self.cmb_video.blockSignals(True)
        idx = self.cmb_video.findData(target)
        if idx < 0:
            self.refresh_videos(select_dir=target)
        else:
            self.cmb_video.setCurrentIndex(idx)
        self.cmb_video.blockSignals(False)

        st = project.summarize_state()
        d_str = (
            f"Dialects ({st['distinct_dialects']}): {st['dialect_breakdown']}"
            if st.get("dialect_breakdown")
            else f"Dialect: {st['dialect_count']}"
        )
        parts = [
            f"Video: {st['video_file'] or 'none'}",
            f"Audio: {'ready' if st['has_audio'] else 'not extracted'}",
            f"Regions: {st['regions_count']}",
            f"Segments: {st['segments_count']}",
            f"SNR: {st['snr_count']}",
            f"ASR: {st['asr_count']}",
            d_str,
        ]
        title_prefix = f"{st['title']}  |  " if st.get("title") else ""
        self.lbl_folder_state.setText(f"{title_prefix}{' | '.join(parts)}")
        self.btn_rename.setEnabled(True)
        self.update_step_indicators(project)

    def _set_step_button_state(self, step: int, state: str) -> None:
        entry = self._step_buttons.get(step)
        if entry is None:
            return
        btn, base_text = entry
        if state == "done":
            btn.setText(f"✓ {base_text}")
        elif state == "running":
            btn.setText(f"{base_text}...")
        else:
            btn.setText(base_text)
        set_prop(btn, "step_state", state)

    def update_step_indicators(self, project) -> None:
        """Turn step buttons green for every step already completed on disk and update Run Full Pipeline label."""
        tag_map = {1: "1", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6a", 7: "6b"}
        target = (1, 2, 3, 4, 5, 6, 7) if self.chk_dialect.isChecked() else (1, 2, 3, 4, 5, 6)
        end_tag = tag_map[target[-1]]
        if project is None:
            for s in self._step_buttons:
                self._set_step_button_state(s, "")
            self.btn_run_all.setText(f"Run Full Pipeline (Steps 1 -> {end_tag})")
            return
        comp = project.step_completion()
        for s in self._step_buttons:
            self._set_step_button_state(s, "done" if comp.get(s) else "")
        first_inc = next((s for s in target if not comp.get(s)), None)
        if first_inc is None:
            self.btn_run_all.setText(f"✓ Pipeline Complete (Re-run Steps 2 -> {end_tag})")
        elif first_inc == 1:
            self.btn_run_all.setText(f"Run Full Pipeline (Steps 1 -> {end_tag})")
        elif first_inc == target[-1]:
            self.btn_run_all.setText(f"Continue Pipeline (Step {tag_map[first_inc]})")
        else:
            self.btn_run_all.setText(f"Continue Pipeline (Steps {tag_map[first_inc]} -> {end_tag})")

    def _on_video_combo_changed(self, idx: int) -> None:
        vdir = self.cmb_video.itemData(idx)
        if vdir:
            self.project_selected.emit(str(vdir))

    def _browse_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Video Folder", str(env_manager.get_app_root() / "data"))
        if chosen:
            self.refresh_videos(select_dir=chosen)
            self.project_selected.emit(chosen)

    def _emit_selected(self) -> None:
        vdir = self.cmb_video.currentData()
        if vdir:
            self.project_ready.emit(str(vdir))

    def _set_busy(self, busy: bool) -> None:
        for b in (
            self.btn_download, self.btn_import_local, self.btn_rename,
            self.btn_run_all, self.btn_run_2,
            self.btn_run_3, self.btn_run_4, self.btn_run_5, self.btn_run_6, self.btn_run_dialect,
        ):
            b.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)

    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    def _import_local_video(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Select Local Video or Audio File",
            str(env_manager.get_app_root()),
            "Video / Audio Files (*.mp4 *.mkv *.webm *.mov *.avi *.m4v *.flv *.ts *.wmv *.mpg *.mpeg *.3gp *.mp3 *.m4a *.wav *.flac *.ogg *.opus *.aac);;All Files (*)",
        )
        if not chosen:
            return

        py = env_manager.venv_python()
        py_exe = str(py) if py.is_file() else sys.executable
        sroot = env_manager.get_script_root()
        data_root = env_manager.get_app_root() / "data"
        marker = str(env_manager.get_app_root() / ".last_pipeline_dir.txt")
        cfg = {
            "src": chosen,
            "out_root": str(data_root),
            "custom_name": self.txt_save_name.text().strip(),
            "marker": marker,
        }
        import_code = (
            "import json, sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {json.dumps(str(sroot))})\n"
            f"cfg = json.loads({json.dumps(json.dumps(cfg))})\n"
            "import project_state\n"
            "print('__STEP_START__:1', flush=True)\n"
            "print(f\"=== Importing Local Media: {cfg['src']} ===\", flush=True)\n"
            "meta = project_state.import_local_video(cfg['src'], out_root=cfg['out_root'], custom_name=cfg.get('custom_name') or None)\n"
            "vdir = Path(meta['out_dir'])\n"
            "Path(cfg['marker']).write_text(str(vdir), encoding='utf-8')\n"
            "print(f\"Saved local media: {meta['video_path']}\", flush=True)\n"
            "print(f'__STEP_DONE__:1:{vdir}', flush=True)\n"
        )
        self.log_view.clear()
        self._set_busy(True)
        env = env_manager.build_pipeline_env()
        self._worker = SubprocessWorker(
            commands=[[py_exe, "-u", "-c", import_code]],
            cwd=str(sroot),
            env=env,
            parent=self,
        )
        self._worker.log_line.connect(self._on_log_line)
        self._worker.finished_ok.connect(lambda ok, msg: self._on_finished(ok, msg, marker, [1]))
        self._worker.start()

    def _run_all_from_input(self) -> None:
        data_root = env_manager.get_app_root() / "data"
        inc_d = self.chk_dialect.isChecked()
        full_steps = [1, 2, 3, 4, 5, 6, 7] if inc_d else [1, 2, 3, 4, 5, 6]
        rerun_steps = full_steps[1:]
        end_lbl = "6b" if inc_d else "6a"

        url = self.txt_url.text().strip()
        if url:
            existing = find_existing_download(url, data_root)
            if existing is not None:
                edir = Path(existing["out_dir"])
                save_last_project(edir, env_manager.get_app_root())
                self.txt_url.clear()
                self.refresh_videos(select_dir=str(edir))
                self.project_selected.emit(str(edir))
                rem = next_pipeline_steps(edir, include_dialect=inc_d)
                if not rem:
                    ans = QMessageBox.question(
                        self,
                        "Pipeline Complete",
                        f"All steps 1-{end_lbl} are already complete for {edir.name}.\nRe-run Steps 2 -> {end_lbl} from scratch?",
                        QMessageBox.Yes | QMessageBox.No,
                    )
                    if ans != QMessageBox.Yes:
                        return
                    self._run_steps(rerun_steps)
                else:
                    self._run_steps(rem)
                return
            self._run_steps(full_steps)
            return

        vdir = self.cmb_video.currentData()
        if not vdir:
            QMessageBox.warning(
                self,
                "No Video Selected",
                "Paste a video URL, import a local video, or select an existing video folder first.",
            )
            return
        rem = next_pipeline_steps(Path(vdir), include_dialect=inc_d)
        if not rem:
            ans = QMessageBox.question(
                self,
                "Pipeline Complete",
                f"All steps 1-{end_lbl} are already complete for {Path(vdir).name}.\nRe-run Steps 2 -> {end_lbl} from scratch?",
                QMessageBox.Yes | QMessageBox.No,
            )
            if ans != QMessageBox.Yes:
                return
            self._run_steps(rerun_steps)
            return
        self._run_steps(rem)

    def _run_steps(self, steps: List[int]) -> None:
        py = env_manager.venv_python()
        if not py.is_file():
            QMessageBox.warning(self, "Setup Required", "Please create .venv and install dependencies in the Setup tab first.")
            return
        env_manager.ensure_ffmpeg_shim()

        url = self.txt_url.text().strip()
        vdir = self.cmb_video.currentData()
        if 1 in steps and not url:
            QMessageBox.warning(self, "Missing URL", "Paste a video URL before running Step 1.")
            return
        if 1 not in steps and not vdir:
            QMessageBox.warning(self, "No Video Selected", "Download a video or select an existing video folder first.")
            return

        dev = self.selected_device()
        if dev == "cuda" and any(s in steps for s in (3, 5, 6)):
            env_info = self._env_info or self._get_env_info()
            vram = env_manager.assess_vram(
                gpu=env_info.get("gpu", {}),
                compute_mode=dev,
                model_a=self.txt_model_a.text().strip(),
                model_b=self.txt_model_b.text().strip(),
                batch_size=self.spn_bs.value(),
                load_in_4bit=self.chk_4bit.isChecked(),
            )
            if vram["level"] == "error":
                ans = QMessageBox.warning(
                    self,
                    vram["title"],
                    f"{vram['message']}\n\nContinue anyway?",
                    QMessageBox.Yes | QMessageBox.No,
                )
                if ans != QMessageBox.Yes:
                    return

        sroot = env_manager.get_script_root()
        data_root = env_manager.get_app_root() / "data"
        marker = str(env_manager.get_app_root() / ".last_pipeline_dir.txt")

        cfg = {
            "steps": steps,
            "url": url,
            "custom_name": self.txt_save_name.text().strip(),
            "out_root": str(data_root),
            "vdir": str(vdir or ""),
            "marker": marker,
            "device": dev,
            "snr_thr": float(self.spn_snr_thr.value()),
            "use_squim": self.chk_squim.isChecked(),
            "model_a": self.txt_model_a.text().strip(),
            "model_b": self.txt_model_b.text().strip(),
            "run_dialect": self.chk_dialect.isChecked(),
            "cer_agree": float(self.spn_cer.value()),
            "wdiff": int(self.spn_wdiff.value()),
            "batch_size": int(self.spn_bs.value()),
            "load_in_4bit": self.chk_4bit.isChecked(),
            "dialect_sim": float(self.spn_dialect_sim.value()),
        }
        runner_code = (
            "import json, sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {json.dumps(str(sroot))})\n"
            f"cfg = json.loads({json.dumps(json.dumps(cfg))})\n"
            "vdir = Path(cfg['vdir']) if cfg['vdir'] else None\n"
            "if 1 in cfg['steps']:\n"
            "    import download, project_state\n"
            "    print('__STEP_START__:1', flush=True)\n"
            "    print('=== STEP 1: Download ===', flush=True)\n"
            "    meta = download.download(cfg['url'], out_root=cfg['out_root'], custom_name=cfg.get('custom_name') or None)\n"
            "    vdir = Path(meta['out_dir'])\n"
            "    Path(cfg['marker']).write_text(str(vdir), encoding='utf-8')\n"
            "    project_state.save_last_project(vdir, Path(cfg['out_root']).parent)\n"
            "    print(f'__STEP_DONE__:1:{vdir}', flush=True)\n"
            "else:\n"
            "    Path(cfg['marker']).write_text(str(vdir), encoding='utf-8')\n"
            "wav = vdir / 'audio.wav'\n"
            "if 2 in cfg['steps']:\n"
            "    import audio, verify_audio\n"
            "    print('__STEP_START__:2', flush=True)\n"
            "    print('=== STEP 2: Extract Audio ===', flush=True)\n"
            "    vid = audio.find_video(vdir)\n"
            "    print(audio.extract_audio(vid, wav), flush=True)\n"
            "    verify_audio.verify(vdir)\n"
            "    print(f'__STEP_DONE__:2:{vdir}', flush=True)\n"
            "if 3 in cfg['steps']:\n"
            "    import regions\n"
            "    print('__STEP_START__:3', flush=True)\n"
            "    print('=== STEP 3: Region Labelling ===', flush=True)\n"
            "    regions.run(wav, device=cfg['device'])\n"
            "    print(f'__STEP_DONE__:3:{vdir}', flush=True)\n"
            "if 4 in cfg['steps']:\n"
            "    import segment\n"
            "    print('__STEP_START__:4', flush=True)\n"
            "    print('=== STEP 4: Pause Segmentation ===', flush=True)\n"
            "    segment.run(wav)\n"
            "    print(f'__STEP_DONE__:4:{vdir}', flush=True)\n"
            "if 5 in cfg['steps']:\n"
            "    import snr\n"
            "    print('__STEP_START__:5', flush=True)\n"
            "    print('=== STEP 5: SNR Estimation ===', flush=True)\n"
            "    snr.run(wav, threshold_db=cfg['snr_thr'], use_squim=cfg['use_squim'], device=cfg['device'])\n"
            "    print(f'__STEP_DONE__:5:{vdir}', flush=True)\n"
            "if 6 in cfg['steps']:\n"
            "    import asr\n"
            "    print('__STEP_START__:6', flush=True)\n"
            "    print('=== STEP 6a: Dual ASR ===', flush=True)\n"
            "    asr.run(wav, model_a=cfg['model_a'], model_b=cfg['model_b'], "
            "run_dialect=False, cer_agree=cfg['cer_agree'], "
            "word_diff_review=cfg['wdiff'], batch_size=cfg['batch_size'], "
            "load_in_4bit=cfg['load_in_4bit'], device=cfg['device'], export_txt=False)\n"
            "    print(f'__STEP_DONE__:6:{vdir}', flush=True)\n"
            "if 7 in cfg['steps']:\n"
            "    import dialect\n"
            "    print('__STEP_START__:7', flush=True)\n"
            "    print('=== STEP 6b: Arabic Dialect Tagging & Clustering ===', flush=True)\n"
            "    dialect.run(wav, device=cfg['device'], cluster=True, sim_threshold=cfg['dialect_sim'])\n"
            "    print(f'__STEP_DONE__:7:{vdir}', flush=True)\n"
            "print('PIPELINE FINISHED:', vdir, flush=True)\n"
        )

        self.log_view.clear()
        self._set_busy(True)
        env = env_manager.build_pipeline_env()
        self._worker = SubprocessWorker(
            commands=[[str(py), "-u", "-c", runner_code]],
            cwd=str(sroot),
            env=env,
            parent=self,
        )
        self._worker.log_line.connect(self._on_log_line)
        self._worker.finished_ok.connect(lambda ok, msg: self._on_finished(ok, msg, marker, list(steps)))
        self._worker.start()

    def _on_log_line(self, line: str) -> None:
        if line.startswith("__STEP_START__:"):
            try:
                step_num = int(line.split(":", 1)[1].strip())
            except ValueError:
                step_num = 0
            if step_num:
                self._set_step_button_state(step_num, "running")
            return
        if line.startswith("__STEP_DONE__:"):
            parts = line.split(":", 2)
            if len(parts) == 3:
                try:
                    step_num = int(parts[1])
                except ValueError:
                    step_num = 0
                vdir = parts[2].strip()
                if step_num:
                    self._set_step_button_state(step_num, "done")
                if vdir:
                    if step_num == 1:
                        self.txt_url.clear()
                        self.txt_save_name.clear()
                        self.refresh_videos(select_dir=vdir)
                    self.step_completed.emit(vdir, step_num)
            return
        self.log_view.appendPlainText(line)

    def _on_finished(self, ok: bool, msg: str, marker: str, steps: List[int]) -> None:
        self._set_busy(False)
        self.log_view.appendPlainText(f"--- {msg} ---")
        vdir = None
        mp = Path(marker)
        if mp.is_file():
            vdir = mp.read_text(encoding="utf-8").strip()
            mp.unlink(missing_ok=True)
        self.refresh_videos(select_dir=vdir)
        if ok and vdir:
            if 1 in steps:
                self.txt_url.clear()
                self.txt_save_name.clear()
            self.pipeline_completed.emit(vdir, steps)
        elif not ok:
            for s_num, (btn, _) in self._step_buttons.items():
                if btn.property("step_state") == "running":
                    self._set_step_button_state(s_num, "")
            if vdir and Path(vdir).is_dir():
                save_last_project(Path(vdir), env_manager.get_app_root())
                self.project_selected.emit(vdir)
            QMessageBox.warning(self, "Pipeline Error", msg)
