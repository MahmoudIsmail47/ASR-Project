# gui/setup_tab.py -- In-GUI .venv, CUDA/PyTorch, ffmpeg, Python deps, and Model Cache Manager
from pathlib import Path
from typing import Optional
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import env_manager
from gui.workers import SubprocessWorker


class SetupTab(QWidget):
    """GUI manager for .venv setup, ffmpeg shim, pip dependency groups, and model downloads."""

    environment_changed = Signal(dict)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._worker: Optional[SubprocessWorker] = None
        self._env_info: dict = {}
        self._build_ui()
        self.refresh_status()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(10)

        # System summary box
        sys_box = QGroupBox("System & Runtime Environment")
        sys_lay = QVBoxLayout(sys_box)
        self.lbl_venv = QLabel("Virtual Env (.venv): checking...")
        self.lbl_gpu = QLabel("GPU / CUDA: checking...")
        self.lbl_ffmpeg = QLabel("FFmpeg: checking...")
        sys_lay.addWidget(self.lbl_venv)
        sys_lay.addWidget(self.lbl_gpu)
        sys_lay.addWidget(self.lbl_ffmpeg)

        btn_row = QHBoxLayout()
        self.btn_refresh = QPushButton("Refresh Status")
        self.btn_create_venv = QPushButton("1. Create / Repair .venv")
        self.btn_install_all = QPushButton("2. Install All Missing Dependencies")
        self.btn_ffmpeg_shim = QPushButton("Link imageio-ffmpeg Shim")
        self.btn_cancel = QPushButton("Cancel Task")
        self.btn_cancel.setEnabled(False)

        self.btn_refresh.clicked.connect(self.refresh_status)
        self.btn_create_venv.clicked.connect(self._create_venv)
        self.btn_install_all.clicked.connect(self._install_all)
        self.btn_ffmpeg_shim.clicked.connect(self._link_ffmpeg)
        self.btn_cancel.clicked.connect(self._cancel_worker)

        for b in (self.btn_refresh, self.btn_create_venv, self.btn_install_all, self.btn_ffmpeg_shim, self.btn_cancel):
            btn_row.addWidget(b)
        sys_lay.addLayout(btn_row)
        root.addWidget(sys_box)

        # Dependency groups table
        dep_box = QGroupBox("Python Dependency Groups (installed into .venv)")
        dep_lay = QVBoxLayout(dep_box)
        self.dep_table = QTableWidget(0, 4)
        self.dep_table.setHorizontalHeaderLabels(["Group", "Status", "Missing Modules", "Action"])
        self.dep_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.dep_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.dep_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.dep_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.dep_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.dep_table.setSelectionMode(QTableWidget.NoSelection)
        dep_lay.addWidget(self.dep_table)
        root.addWidget(dep_box)

        # Model caches & HF Token
        mod_box = QGroupBox("Model Checkpoints & Hugging Face Access")
        mod_lay = QVBoxLayout(mod_box)
        self.lbl_models = QLabel("Model caches: checking...")
        self.lbl_models.setWordWrap(True)
        mod_lay.addWidget(self.lbl_models)

        hf_row = QHBoxLayout()
        hf_row.addWidget(QLabel("Optional HF Token (only needed for gated models):"))
        self.txt_hf_token = QLineEdit()
        self.txt_hf_token.setEchoMode(QLineEdit.Password)
        self.txt_hf_token.setPlaceholderText("hf_... (optional; defaults use non-gated Cohere INT4 & Audar Flash)")
        hf_row.addWidget(self.txt_hf_token, 1)
        self.btn_prefetch_models = QPushButton("3. Pre-download All Models (~3.6 GB)")
        self.btn_prefetch_models.clicked.connect(self._prefetch_models)
        hf_row.addWidget(self.btn_prefetch_models)
        mod_lay.addLayout(hf_row)
        root.addWidget(mod_box)

        # Streaming log console
        log_box = QGroupBox("Installer & Diagnostic Output")
        log_lay = QVBoxLayout(log_box)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        log_lay.addWidget(self.log_view)
        root.addWidget(log_box, 1)

    def hf_token(self) -> str:
        return self.txt_hf_token.text().strip()

    def env_info(self) -> dict:
        return self._env_info

    def _append_log(self, line: str) -> None:
        self.log_view.appendPlainText(line)

    def _set_busy(self, busy: bool) -> None:
        for b in (
            self.btn_refresh,
            self.btn_create_venv,
            self.btn_install_all,
            self.btn_ffmpeg_shim,
            self.btn_prefetch_models,
        ):
            b.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)

    def refresh_status(self) -> None:
        info = env_manager.check_environment()
        self._env_info = info

        v_ok = info["venv_exists"]
        self.lbl_venv.setText(
            f"Virtual Env (.venv): {'READY' if v_ok else 'MISSING'}  ({info['venv_dir']})"
        )
        gpu = info["gpu"]
        cuda_str = "PyTorch CUDA active" if info["torch_cuda_ready"] else "PyTorch CUDA not ready"
        self.lbl_gpu.setText(
            f"GPU: {gpu['name']} ({gpu['vram_mb']} MB VRAM) | {cuda_str}"
        )
        ff = info["ffmpeg"]
        self.lbl_ffmpeg.setText(
            f"FFmpeg: {'READY (' + ff['source'] + ')' if ff['found'] else 'MISSING'}  {ff['path']}"
        )

        groups = info["groups"]
        self.dep_table.setRowCount(len(groups))
        for row_idx, (gk, ginfo) in enumerate(groups.items()):
            self.dep_table.setItem(row_idx, 0, QTableWidgetItem(ginfo["title"]))
            status_item = QTableWidgetItem("READY" if ginfo["ready"] else "MISSING")
            status_item.setForeground(Qt.darkGreen if ginfo["ready"] else Qt.red)
            self.dep_table.setItem(row_idx, 1, status_item)
            miss_txt = "-" if not ginfo["missing"] else ", ".join(ginfo["missing"])
            self.dep_table.setItem(row_idx, 2, QTableWidgetItem(miss_txt))

            btn = QPushButton("Reinstall" if ginfo["ready"] else "Install")
            btn.clicked.connect(lambda _=False, key=gk: self._install_group(key))
            self.dep_table.setCellWidget(row_idx, 3, btn)

        m_tags = [f"{k}: {'cached' if ok else 'not cached'}" for k, ok in info["models"].items()]
        self.lbl_models.setText("Local Model Caches: " + " | ".join(m_tags))
        self.environment_changed.emit(info)

    def _run_commands(self, commands, post_hook=None) -> None:
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Busy", "Another setup task is currently running.")
            return
        self._set_busy(True)
        env = env_manager.build_pipeline_env(hf_token=self.hf_token())
        self._worker = SubprocessWorker(
            commands=commands,
            cwd=str(env_manager.get_script_root()),
            env=env,
            post_hook=post_hook,
            parent=self,
        )
        self._worker.log_line.connect(self._append_log)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.start()

    def _on_finished(self, ok: bool, msg: str) -> None:
        self._append_log(f"--- {msg} ---")
        self._set_busy(False)
        self.refresh_status()
        if not ok:
            QMessageBox.warning(self, "Setup Task", msg)

    def _cancel_worker(self) -> None:
        if self._worker is not None:
            self._worker.cancel()

    def _create_venv(self) -> None:
        base_py = env_manager.find_base_python()
        if not base_py:
            QMessageBox.critical(self, "Missing Python", "No system Python 3 found to create .venv.")
            return
        vd = env_manager.get_venv_dir()
        py = env_manager.venv_python(vd)
        cmds = [
            [base_py, "-m", "venv", str(vd)],
            [str(py), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
        ]
        self._run_commands(cmds)

    def _install_group(self, group_key: str) -> None:
        if not env_manager.venv_python().is_file():
            QMessageBox.information(self, "Create .venv First", "Click '1. Create / Repair .venv' first.")
            return
        cuda_tag = self._env_info.get("gpu", {}).get("recommended_cuda", "cpu")
        cmd = env_manager.build_install_command(group_key, cuda_tag=cuda_tag)
        hook = env_manager.ensure_ffmpeg_shim if group_key == "core" else None
        self._run_commands([cmd], post_hook=hook)

    def _install_all(self) -> None:
        cmds = []
        vd = env_manager.get_venv_dir()
        py = env_manager.venv_python(vd)
        if not py.is_file():
            base_py = env_manager.find_base_python()
            if not base_py:
                QMessageBox.critical(self, "Missing Python", "No system Python 3 found to create .venv.")
                return
            cmds.append([base_py, "-m", "venv", str(vd)])
            cmds.append([str(py), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])

        cuda_tag = self._env_info.get("gpu", {}).get("recommended_cuda", "cpu")
        groups = self._env_info.get("groups", {})
        for gk in env_manager.DEPENDENCY_GROUPS:
            if not py.is_file() or not groups.get(gk, {}).get("ready", False):
                cmds.append(env_manager.build_install_command(gk, cuda_tag=cuda_tag))
        if not cmds:
            env_manager.ensure_ffmpeg_shim()
            self.refresh_status()
            QMessageBox.information(self, "Ready", "All dependency groups are already installed.")
            return
        self._run_commands(cmds, post_hook=env_manager.ensure_ffmpeg_shim)

    def _link_ffmpeg(self) -> None:
        path = env_manager.ensure_ffmpeg_shim()
        self.refresh_status()
        if path:
            self._append_log(f"FFmpeg ready at {path}")
        else:
            QMessageBox.warning(
                self,
                "FFmpeg Not Found",
                "Install the 'Core Audio, Plotting & yt-dlp' group first (includes imageio-ffmpeg) or install ffmpeg on system PATH.",
            )

    def _prefetch_models(self) -> None:
        if not self._env_info.get("all_deps_ready"):
            QMessageBox.information(self, "Install Dependencies", "Please install all dependency groups before pre-downloading models.")
            return
        py = str(env_manager.venv_python())
        script = env_manager.build_model_prefetch_script()
        self._run_commands([[py, "-c", script]])
