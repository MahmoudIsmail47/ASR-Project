# gui/pipeline_tab.py -- Steps 1-6 Runner (Download, Audio, Regions, Segment, SNR, Dual ASR + Dialect)
import json
from pathlib import Path
from typing import List, Optional
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import env_manager
from gui.workers import SubprocessWorker
from project_state import discover_videos


class PipelineTab(QWidget):
    """Run Steps 1-6 inside .venv sequentially (great for both full videos and live demo)."""

    project_ready = Signal(str)  # emits selected/created video folder path

    def __init__(self, get_hf_token_cb=None, parent=None) -> None:
        super().__init__(parent)
        self._get_hf_token = get_hf_token_cb or (lambda: "")
        self._worker: Optional[SubprocessWorker] = None
        self._build_ui()
        self.refresh_videos()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # Video selection / URL Download
        src_box = QGroupBox("Video Input (Step 1 Download or Existing Folder)")
        src_lay = QGridLayout(src_box)

        src_lay.addWidget(QLabel("Video URL:"), 0, 0)
        self.txt_url = QLineEdit()
        self.txt_url.setPlaceholderText("Paste YouTube or video URL here for Step 1 / Live Demo...")
        src_lay.addWidget(self.txt_url, 0, 1)
        self.btn_download = QPushButton("Step 1: Download Only")
        self.btn_download.clicked.connect(lambda: self._run_steps([1]))
        src_lay.addWidget(self.btn_download, 0, 2)

        src_lay.addWidget(QLabel("Active Video Folder:"), 1, 0)
        self.cmb_video = QComboBox()
        src_lay.addWidget(self.cmb_video, 1, 1)
        browse_row = QHBoxLayout()
        self.btn_browse = QPushButton("Browse...")
        self.btn_open_tab = QPushButton("Open in Review / Spectrogram")
        self.btn_browse.clicked.connect(self._browse_folder)
        self.btn_open_tab.clicked.connect(self._emit_selected)
        browse_row.addWidget(self.btn_browse)
        browse_row.addWidget(self.btn_open_tab)
        src_lay.addLayout(browse_row, 1, 2)
        root.addWidget(src_box)

        # Pipeline Options (4 GB VRAM safe defaults)
        opt_box = QGroupBox("Pipeline Parameters (Steps 5 & 6 Defaults Tuned for 4 GB GTX 1650 Ti)")
        opt_lay = QGridLayout(opt_box)

        opt_lay.addWidget(QLabel("SNR Threshold (dB):"), 0, 0)
        self.spn_snr_thr = QDoubleSpinBox()
        self.spn_snr_thr.setRange(-10.0, 45.0)
        self.spn_snr_thr.setValue(20.0)
        self.spn_snr_thr.setSingleStep(1.0)
        opt_lay.addWidget(self.spn_snr_thr, 0, 1)

        opt_lay.addWidget(QLabel("CER Auto-Agree:"), 0, 2)
        self.spn_cer = QDoubleSpinBox()
        self.spn_cer.setRange(0.0, 0.5)
        self.spn_cer.setDecimals(3)
        self.spn_cer.setValue(0.020)
        self.spn_cer.setSingleStep(0.005)
        opt_lay.addWidget(self.spn_cer, 0, 3)

        opt_lay.addWidget(QLabel("Max Word Diff (Review):"), 0, 4)
        self.spn_wdiff = QSpinBox()
        self.spn_wdiff.setRange(0, 20)
        self.spn_wdiff.setValue(3)
        opt_lay.addWidget(self.spn_wdiff, 0, 5)

        opt_lay.addWidget(QLabel("ASR Model A:"), 1, 0)
        self.txt_model_a = QLineEdit("NAMAA-Space/cohere-transcribe-arabic-07-2026-int4")
        opt_lay.addWidget(self.txt_model_a, 1, 1, 1, 2)

        opt_lay.addWidget(QLabel("ASR Model B:"), 1, 3)
        self.txt_model_b = QLineEdit("audarai/Audar-ASR-V1-Flash")
        opt_lay.addWidget(self.txt_model_b, 1, 4, 1, 2)

        self.chk_squim = QCheckBox("Use torchaudio SQUIM (Step 5)")
        self.chk_squim.setChecked(True)
        self.chk_dialect = QCheckBox("Run ADI-20 Dialect Tagger (Step 6)")
        self.chk_dialect.setChecked(True)
        self.chk_4bit = QCheckBox("Force 4-bit Runtime Quantization")
        self.chk_4bit.setChecked(False)
        opt_lay.addWidget(self.chk_squim, 2, 0, 1, 2)
        opt_lay.addWidget(self.chk_dialect, 2, 2, 1, 2)
        opt_lay.addWidget(self.chk_4bit, 2, 4, 1, 2)

        opt_lay.addWidget(QLabel("Model B Batch Size:"), 3, 0)
        self.spn_bs = QSpinBox()
        self.spn_bs.setRange(1, 32)
        self.spn_bs.setValue(1)
        opt_lay.addWidget(self.spn_bs, 3, 1)
        root.addWidget(opt_box)

        # Execution controls
        run_box = QGroupBox("Run Pipeline")
        run_lay = QHBoxLayout(run_box)
        self.btn_run_all = QPushButton("Run Full Pipeline (Steps 1 -> 6)")
        self.btn_run_2 = QPushButton("Step 2: Audio")
        self.btn_run_3 = QPushButton("Step 3: Regions")
        self.btn_run_4 = QPushButton("Step 4: Segment")
        self.btn_run_5 = QPushButton("Step 5: SNR")
        self.btn_run_6 = QPushButton("Step 6: Dual ASR")
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)

        self.btn_run_all.clicked.connect(self._run_all_from_input)
        self.btn_run_2.clicked.connect(lambda: self._run_steps([2]))
        self.btn_run_3.clicked.connect(lambda: self._run_steps([3]))
        self.btn_run_4.clicked.connect(lambda: self._run_steps([4]))
        self.btn_run_5.clicked.connect(lambda: self._run_steps([5]))
        self.btn_run_6.clicked.connect(lambda: self._run_steps([6]))
        self.btn_cancel.clicked.connect(self._cancel)

        for b in (
            self.btn_run_all, self.btn_run_2, self.btn_run_3,
            self.btn_run_4, self.btn_run_5, self.btn_run_6, self.btn_cancel,
        ):
            run_lay.addWidget(b)
        root.addWidget(run_box)

        # Log console
        log_box = QGroupBox("Pipeline Output")
        log_lay = QVBoxLayout(log_box)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        log_lay.addWidget(self.log_view)
        root.addWidget(log_box, 1)

    def refresh_videos(self, select_dir: Optional[str] = None) -> None:
        data_root = env_manager.get_app_root() / "data"
        dirs = discover_videos(data_root)
        self.cmb_video.clear()
        for d in dirs:
            self.cmb_video.addItem(f"{d.name}  ({d})", str(d))
        if select_dir:
            idx = self.cmb_video.findData(str(Path(select_dir)))
            if idx >= 0:
                self.cmb_video.setCurrentIndex(idx)

    def _browse_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Select Video Folder", str(env_manager.get_app_root() / "data"))
        if chosen:
            if self.cmb_video.findData(chosen) < 0:
                self.cmb_video.addItem(f"{Path(chosen).name}  ({chosen})", chosen)
            self.cmb_video.setCurrentIndex(self.cmb_video.findData(chosen))
            self.project_ready.emit(chosen)

    def _emit_selected(self) -> None:
        vdir = self.cmb_video.currentData()
        if vdir:
            self.project_ready.emit(str(vdir))

    def _set_busy(self, busy: bool) -> None:
        for b in (
            self.btn_download, self.btn_run_all, self.btn_run_2, self.btn_run_3,
            self.btn_run_4, self.btn_run_5, self.btn_run_6,
        ):
            b.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)

    def _cancel(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    def _run_all_from_input(self) -> None:
        if self.txt_url.text().strip():
            self._run_steps([1, 2, 3, 4, 5, 6])
        else:
            self._run_steps([2, 3, 4, 5, 6])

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

        sroot = env_manager.get_script_root()
        data_root = env_manager.get_app_root() / "data"
        marker = str(env_manager.get_app_root() / ".last_pipeline_dir.txt")

        # Run selected steps cleanly in one sequential .venv python invocation so Step 1 resolves vdir -> Steps 2-6
        cfg = {
            "steps": steps,
            "url": url,
            "out_root": str(data_root),
            "vdir": str(vdir or ""),
            "marker": marker,
            "snr_thr": float(self.spn_snr_thr.value()),
            "use_squim": self.chk_squim.isChecked(),
            "model_a": self.txt_model_a.text().strip(),
            "model_b": self.txt_model_b.text().strip(),
            "run_dialect": self.chk_dialect.isChecked(),
            "cer_agree": float(self.spn_cer.value()),
            "wdiff": int(self.spn_wdiff.value()),
            "batch_size": int(self.spn_bs.value()),
            "load_in_4bit": self.chk_4bit.isChecked(),
        }
        runner_code = (
            "import json, sys\n"
            "from pathlib import Path\n"
            f"sys.path.insert(0, {json.dumps(str(sroot))})\n"
            f"cfg = json.loads({json.dumps(json.dumps(cfg))})\n"
            "vdir = Path(cfg['vdir']) if cfg['vdir'] else None\n"
            "if 1 in cfg['steps']:\n"
            "    import download\n"
            "    print('=== STEP 1: Download ===', flush=True)\n"
            "    meta = download.download(cfg['url'], out_root=cfg['out_root'])\n"
            "    vdir = Path(meta['out_dir'])\n"
            "Path(cfg['marker']).write_text(str(vdir), encoding='utf-8')\n"
            "wav = vdir / 'audio.wav'\n"
            "if 2 in cfg['steps']:\n"
            "    import audio, verify_audio\n"
            "    print('=== STEP 2: Extract Audio ===', flush=True)\n"
            "    vid = audio.find_video(vdir)\n"
            "    print(audio.extract_audio(vid, wav), flush=True)\n"
            "    verify_audio.verify(vdir)\n"
            "if 3 in cfg['steps']:\n"
            "    import regions\n"
            "    print('=== STEP 3: Region Labelling ===', flush=True)\n"
            "    regions.run(wav)\n"
            "if 4 in cfg['steps']:\n"
            "    import segment\n"
            "    print('=== STEP 4: Pause Segmentation ===', flush=True)\n"
            "    segment.run(wav)\n"
            "if 5 in cfg['steps']:\n"
            "    import snr\n"
            "    print('=== STEP 5: SNR Estimation ===', flush=True)\n"
            "    snr.run(wav, threshold_db=cfg['snr_thr'], use_squim=cfg['use_squim'])\n"
            "if 6 in cfg['steps']:\n"
            "    import asr\n"
            "    print('=== STEP 6: Dual ASR & Dialect Tagging ===', flush=True)\n"
            "    asr.run(wav, model_a=cfg['model_a'], model_b=cfg['model_b'], "
            "run_dialect=cfg['run_dialect'], cer_agree=cfg['cer_agree'], "
            "word_diff_review=cfg['wdiff'], batch_size=cfg['batch_size'], "
            "load_in_4bit=cfg['load_in_4bit'], export_txt=False)\n"
            "print('PIPELINE FINISHED:', vdir, flush=True)\n"
        )

        self.log_view.clear()
        self._set_busy(True)
        env = env_manager.build_pipeline_env(hf_token=self._get_hf_token())
        self._worker = SubprocessWorker(
            commands=[[str(py), "-u", "-c", runner_code]],
            cwd=str(sroot),
            env=env,
            parent=self,
        )
        self._worker.log_line.connect(self.log_view.appendPlainText)
        self._worker.finished_ok.connect(lambda ok, msg: self._on_finished(ok, msg, marker))
        self._worker.start()

    def _on_finished(self, ok: bool, msg: str, marker: str) -> None:
        self._set_busy(False)
        self.log_view.appendPlainText(f"--- {msg} ---")
        vdir = None
        mp = Path(marker)
        if mp.is_file():
            vdir = mp.read_text(encoding="utf-8").strip()
            mp.unlink(missing_ok=True)
        self.refresh_videos(select_dir=vdir)
        if ok and vdir:
            self.project_ready.emit(vdir)
        elif not ok:
            QMessageBox.warning(self, "Pipeline Error", msg)
