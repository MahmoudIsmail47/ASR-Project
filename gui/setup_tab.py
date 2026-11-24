# gui/setup_tab.py -- In-GUI .venv, Compute Mode (CPU/GPU + CUDA), VRAM Check, ffmpeg & Model Caches
from typing import Dict, Optional
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import env_manager
from gui.theme import set_hint, set_prop
from gui.workers import SubprocessWorker


class SetupTab(QWidget):
    """GUI manager for .venv setup, CPU/GPU CUDA choice, VRAM check, ffmpeg shim, and models."""

    environment_changed = Signal(dict)
    compute_mode_changed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._worker: Optional[SubprocessWorker] = None
        self._env_info: dict = {}
        self._mode_initialized = False
        self._last_torch_err = ""
        self._model_chips: Dict[str, QLabel] = {}
        self._build_ui()
        self.refresh_status()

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

        # Card 1: System & Runtime Environment + CPU/GPU + CUDA + VRAM Check
        sys_box = QGroupBox("System && Runtime Environment")
        sys_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        sys_lay = QVBoxLayout(sys_box)
        sys_lay.setSpacing(8)

        cards_row = QHBoxLayout()
        cards_row.setSpacing(8)

        # Card 1a: .venv
        venv_card = QFrame()
        set_prop(venv_card, "subcard", "true")
        venv_card.setMinimumHeight(60)
        venv_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        vc_lay = QVBoxLayout(venv_card)
        vc_lay.setContentsMargins(10, 8, 10, 8)
        v_top = QHBoxLayout()
        v_lbl = QLabel("<b>Virtual Env (.venv):</b>")
        self.lbl_venv_badge = QLabel("checking...")
        v_top.addWidget(v_lbl)
        v_top.addWidget(self.lbl_venv_badge)
        v_top.addStretch(1)
        vc_lay.addLayout(v_top)
        self.lbl_venv_path = QLabel("")
        set_prop(self.lbl_venv_path, "muted", "true")
        self.lbl_venv_path.setWordWrap(True)
        vc_lay.addWidget(self.lbl_venv_path)
        cards_row.addWidget(venv_card, 1)

        # Card 1b: Dynamic GPU / CUDA status
        gpu_card = QFrame()
        set_prop(gpu_card, "subcard", "true")
        gpu_card.setMinimumHeight(60)
        gpu_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        gc_lay = QVBoxLayout(gpu_card)
        gc_lay.setContentsMargins(10, 8, 10, 8)
        g_top = QHBoxLayout()
        g_lbl = QLabel("<b>GPU / CUDA:</b>")
        self.lbl_cuda_badge = QLabel("checking...")
        g_top.addWidget(g_lbl)
        g_top.addWidget(self.lbl_cuda_badge)
        g_top.addStretch(1)
        gc_lay.addLayout(g_top)
        self.lbl_gpu_detail = QLabel("Discovering GPU hardware...")
        set_prop(self.lbl_gpu_detail, "muted", "true")
        self.lbl_gpu_detail.setWordWrap(True)
        gc_lay.addWidget(self.lbl_gpu_detail)
        cards_row.addWidget(gpu_card, 1)

        # Card 1c: FFmpeg
        ff_card = QFrame()
        set_prop(ff_card, "subcard", "true")
        ff_card.setMinimumHeight(60)
        ff_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        fc_lay = QVBoxLayout(ff_card)
        fc_lay.setContentsMargins(10, 8, 10, 8)
        f_top = QHBoxLayout()
        f_lbl = QLabel("<b>FFmpeg:</b>")
        self.lbl_ff_badge = QLabel("checking...")
        f_top.addWidget(f_lbl)
        f_top.addWidget(self.lbl_ff_badge)
        f_top.addStretch(1)
        fc_lay.addLayout(f_top)
        self.lbl_ff_path = QLabel("")
        set_prop(self.lbl_ff_path, "muted", "true")
        self.lbl_ff_path.setWordWrap(True)
        fc_lay.addWidget(self.lbl_ff_path)
        cards_row.addWidget(ff_card, 1)

        sys_lay.addLayout(cards_row)

        # Compute Device Selector + CUDA PyTorch Downloader + System Package Reuse
        mode_card = QFrame()
        set_prop(mode_card, "subcard", "true")
        mode_card.setMinimumHeight(74)
        mode_card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        mode_col = QVBoxLayout(mode_card)
        mode_col.setContentsMargins(10, 7, 10, 7)
        mode_col.setSpacing(6)

        mode_lay = QHBoxLayout()
        lbl_mode = QLabel("<b>Compute Mode:</b>")
        mode_lay.addWidget(lbl_mode)

        self.rb_gpu = QRadioButton("GPU (CUDA)")
        self.rb_cpu = QRadioButton("CPU Only")
        for rb in (self.rb_gpu, self.rb_cpu):
            set_prop(rb, "pill", "true")
            rb.setCursor(Qt.PointingHandCursor)
        set_hint(
            "Choose GPU (CUDA) for fast Steps 3/5/6 inference (4 GB+ VRAM with default INT4/Flash models), "
            "or CPU Only if no NVIDIA GPU is available.",
            lbl_mode, self.rb_gpu, self.rb_cpu,
        )
        self._mode_group = QButtonGroup(self)
        self._mode_group.addButton(self.rb_gpu)
        self._mode_group.addButton(self.rb_cpu)
        self.rb_gpu.toggled.connect(self._on_compute_mode_toggled)
        mode_lay.addWidget(self.rb_gpu)
        mode_lay.addWidget(self.rb_cpu)

        mode_lay.addSpacing(14)
        self.lbl_cuda_wheel = QLabel("CUDA Wheel:")
        set_prop(self.lbl_cuda_wheel, "muted", "true")
        self.cmb_cuda = QComboBox()
        self.cmb_cuda.setEditable(True)
        self.cmb_cuda.setInsertPolicy(QComboBox.NoInsert)
        self.cmb_cuda.setMinimumWidth(260)
        set_hint(
            "Auto-matched to your existing NVIDIA driver/CUDA. You can also pick or type "
            "any PyTorch tag (e.g. cu132, cu130, cu128); falls back automatically if a "
            "wheel index is unavailable.",
            self.lbl_cuda_wheel, self.cmb_cuda,
        )
        for tag, label in env_manager.get_cuda_wheel_options():
            self.cmb_cuda.addItem(label, tag)
        self.cmb_cuda.currentTextChanged.connect(self._update_torch_button)
        self.btn_install_torch = QPushButton("Download PyTorch (CUDA)")
        self.btn_install_torch.setMinimumWidth(175)
        set_prop(self.btn_install_torch, "variant", "primary")
        self.btn_install_torch.clicked.connect(lambda: self._install_group("pytorch"))
        mode_lay.addWidget(self.lbl_cuda_wheel)
        mode_lay.addWidget(self.cmb_cuda)
        mode_lay.addWidget(self.btn_install_torch)
        mode_lay.addStretch(1)
        mode_col.addLayout(mode_lay)

        sys_pkg_row = QHBoxLayout()
        self.chk_sys_pkgs = QCheckBox("Reuse system Python packages")
        self.chk_sys_pkgs.setChecked(True)
        set_prop(self.chk_sys_pkgs, "toggle", "true")
        self.chk_sys_pkgs.setCursor(Qt.PointingHandCursor)
        sys_pkg_hint = QLabel(
            "(Optional: lets .venv reuse existing global/conda packages such as CUDA PyTorch)"
        )
        set_prop(sys_pkg_hint, "muted", "true")
        set_hint(
            "Creates .venv with --system-site-packages so already-installed global/conda "
            "packages (like CUDA PyTorch) are reused without re-downloading.",
            self.chk_sys_pkgs, sys_pkg_hint,
        )
        sys_pkg_row.addWidget(self.chk_sys_pkgs)
        sys_pkg_row.addWidget(sys_pkg_hint)
        sys_pkg_row.addStretch(1)
        mode_col.addLayout(sys_pkg_row)
        sys_lay.addWidget(mode_card)

        # VRAM Check Banner
        self.vram_frame = QFrame()
        set_prop(self.vram_frame, "alert", "info")
        self.vram_frame.setMinimumHeight(38)
        self.vram_frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        vf_lay = QVBoxLayout(self.vram_frame)
        vf_lay.setContentsMargins(10, 7, 10, 7)
        self.lbl_vram_banner = QLabel("Checking GPU VRAM requirements...")
        self.lbl_vram_banner.setWordWrap(True)
        vf_lay.addWidget(self.lbl_vram_banner)
        sys_lay.addWidget(self.vram_frame)

        # Main action buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_refresh = QPushButton("Refresh Status")
        self.btn_create_venv = QPushButton("1. Create / Repair .venv")
        self.btn_install_all = QPushButton("2. Install All Missing Dependencies")
        set_prop(self.btn_install_all, "variant", "primary")
        self.btn_ffmpeg_shim = QPushButton("Link imageio-ffmpeg Shim")
        self.btn_cancel = QPushButton("Cancel Task")
        set_prop(self.btn_cancel, "variant", "danger")
        self.btn_cancel.setEnabled(False)

        self.btn_refresh.clicked.connect(self.refresh_status)
        self.btn_create_venv.clicked.connect(self._create_venv)
        self.btn_install_all.clicked.connect(self._install_all)
        self.btn_ffmpeg_shim.clicked.connect(self._link_ffmpeg)
        self.btn_cancel.clicked.connect(self._cancel_worker)

        for b in (self.btn_refresh, self.btn_create_venv, self.btn_install_all, self.btn_ffmpeg_shim, self.btn_cancel):
            btn_row.addWidget(b)
        set_hint("Create or repair the app's isolated .venv Python environment.", self.btn_create_venv)
        set_hint("Install every missing Python package group into .venv.", self.btn_install_all)
        set_hint("Create a local ffmpeg shim inside bin/ using imageio-ffmpeg if system ffmpeg is missing.", self.btn_ffmpeg_shim)
        sys_lay.addLayout(btn_row)
        root.addWidget(sys_box)

        # Card 2: Dependency groups table
        dep_box = QGroupBox("Python Dependency Groups (installed into .venv)")
        dep_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        dep_lay = QVBoxLayout(dep_box)
        self.dep_table = QTableWidget(0, 4)
        self.dep_table.setHorizontalHeaderLabels(["Group", "Status", "Missing Modules", "Action"])
        self.dep_table.verticalHeader().setVisible(False)
        self.dep_table.setAlternatingRowColors(True)
        self.dep_table.setShowGrid(False)
        self.dep_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.dep_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.dep_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.dep_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Fixed)
        self.dep_table.setColumnWidth(3, 118)
        self.dep_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.dep_table.setSelectionMode(QTableWidget.NoSelection)
        self.dep_table.setMinimumHeight(230)
        dep_lay.addWidget(self.dep_table)
        root.addWidget(dep_box)

        # Card 3: Model caches
        mod_box = QGroupBox("Model Checkpoints")
        mod_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        mod_lay = QVBoxLayout(mod_box)
        chips_row = QHBoxLayout()
        chips_row.setSpacing(6)
        for key in ("panns", "silero_vad", "squim", "cohere_int4", "audar_flash", "nadi_dialect"):
            chip = QLabel(f"{key}: not cached")
            set_prop(chip, "chip", "missing")
            self._model_chips[key] = chip
            chips_row.addWidget(chip)
        chips_row.addStretch(1)
        self.btn_prefetch_models = QPushButton("3. Pre-download All Models (~3.6 GB)")
        set_prop(self.btn_prefetch_models, "variant", "primary")
        self.btn_prefetch_models.clicked.connect(self._prefetch_models)
        set_hint("Pre-download PANNs, Silero VAD, SQUIM, Cohere INT4, Audar Flash, and NADI-26 checkpoints into cache.", self.btn_prefetch_models)
        chips_row.addWidget(self.btn_prefetch_models)
        mod_lay.addLayout(chips_row)
        root.addWidget(mod_box)

        # Card 4: Streaming log console
        log_box = QGroupBox("Installer && Diagnostic Output")
        log_lay = QVBoxLayout(log_box)
        self.log_view = QPlainTextEdit()
        set_prop(self.log_view, "console", "true")
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumBlockCount(4000)
        self.log_view.setMinimumHeight(130)
        log_lay.addWidget(self.log_view)
        root.addWidget(log_box, 1)

    def env_info(self) -> dict:
        return self._env_info

    def selected_device(self) -> str:
        return "cuda" if self.rb_gpu.isChecked() else "cpu"

    def selected_cuda_tag(self) -> str:
        if self.rb_gpu.isChecked():
            txt = self.cmb_cuda.currentText().strip()
            idx = self.cmb_cuda.findText(txt)
            if idx >= 0 and self.cmb_cuda.itemData(idx):
                return str(self.cmb_cuda.itemData(idx))
            parsed = env_manager.parse_cuda_tag(txt)
            if parsed is not None:
                return env_manager.cuda_tuple_to_tag(parsed)
            if txt.lower().startswith("cu"):
                return txt.lower()
            return str(self.cmb_cuda.currentData() or "cu132")
        return "cpu"

    def _update_torch_button(self) -> None:
        is_gpu = self.rb_gpu.isChecked()
        tag = self.selected_cuda_tag()
        info = self._env_info or {}
        if is_gpu and env_manager.is_pytorch_matching(info, tag):
            self.btn_install_torch.setText("PyTorch CUDA Ready (Reinstall)")
            set_prop(self.btn_install_torch, "variant", "")
        elif is_gpu and info.get("torch_cuda_ready"):
            self.btn_install_torch.setText(f"Switch PyTorch to {tag}")
            set_prop(self.btn_install_torch, "variant", "")
        elif (not is_gpu) and env_manager.is_pytorch_matching(info, "cpu"):
            self.btn_install_torch.setText("PyTorch CPU Ready (Reinstall)")
            set_prop(self.btn_install_torch, "variant", "")
        else:
            self.btn_install_torch.setText(
                "Download PyTorch (CUDA)" if is_gpu else "Download PyTorch (CPU)"
            )
            set_prop(self.btn_install_torch, "variant", "primary")

        if info:
            gpu = info.get("gpu", {})
            need_cuda_swap = (
                is_gpu
                and bool(gpu.get("has_nvidia"))
                and not bool(info.get("torch_cuda_ready"))
            )
            all_ready = bool(info.get("all_deps_ready")) and not need_cuda_swap
            set_prop(self.btn_install_all, "variant", "" if all_ready else "primary")

    def _on_compute_mode_toggled(self) -> None:
        is_gpu = self.rb_gpu.isChecked()
        self.lbl_cuda_wheel.setVisible(is_gpu)
        self.cmb_cuda.setVisible(is_gpu)
        self.cmb_cuda.setEnabled(is_gpu)
        self._update_vram_banner()
        self._update_torch_button()
        if self._env_info:
            self._render_dep_table(self._env_info)
        self.compute_mode_changed.emit(self.selected_device())

    def _update_vram_banner(self) -> None:
        gpu = self._env_info.get("gpu", {"has_nvidia": False, "name": "None", "vram_mb": 0})
        res = env_manager.assess_vram(gpu, self.selected_device())
        set_prop(self.vram_frame, "alert", res["level"])
        self.lbl_vram_banner.setText(f"<b>{res['title']}:</b> {res['message']}")

    def _update_prefetch_button(self, models: dict) -> None:
        all_cached = bool(models) and all(models.values())
        some_cached = bool(models) and any(models.values())
        if all_cached:
            self.btn_prefetch_models.setText("All Models Cached (Verify)")
            set_prop(self.btn_prefetch_models, "variant", "")
        elif some_cached:
            self.btn_prefetch_models.setText("3. Download Missing Models")
            set_prop(self.btn_prefetch_models, "variant", "primary")
        else:
            self.btn_prefetch_models.setText("3. Pre-download All Models (~3.6 GB)")
            set_prop(self.btn_prefetch_models, "variant", "primary")

    def _append_log(self, line: str) -> None:
        if line.startswith("__MODEL_DOWNLOADING__:"):
            key = line.split(":", 1)[1].strip()
            chip = self._model_chips.get(key)
            if chip is not None:
                chip.setText(f"{key}: downloading...")
                set_prop(chip, "chip", "downloading")
            return
        if line.startswith("__MODEL_READY__:"):
            key = line.split(":", 1)[1].strip()
            chip = self._model_chips.get(key)
            if chip is not None:
                chip.setText(f"{key}: cached")
                set_prop(chip, "chip", "cached")
            models = self._env_info.setdefault("models", {})
            models[key] = True
            self._env_info["all_models_cached"] = all(
                bool(models.get(k, False)) for k in self._model_chips
            )
            self._update_prefetch_button(models)
            return
        self.log_view.appendPlainText(line)

    def _set_busy(self, busy: bool) -> None:
        for b in (
            self.btn_refresh,
            self.btn_create_venv,
            self.btn_install_all,
            self.btn_install_torch,
            self.btn_ffmpeg_shim,
            self.btn_prefetch_models,
            self.rb_gpu,
            self.rb_cpu,
            self.cmb_cuda,
            self.chk_sys_pkgs,
        ):
            b.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)

    def refresh_status(self) -> None:
        info = env_manager.check_environment()
        self._env_info = info

        v_ok = info["venv_exists"]
        self.lbl_venv_badge.setText("READY" if v_ok else "MISSING")
        self.lbl_venv_badge.setStyleSheet(
            f"font-weight:700;color:{'#4ADE80' if v_ok else '#F87171'};"
        )
        self.lbl_venv_path.setText(info["venv_dir"])

        gpu = info["gpu"]
        torch_ver = info.get("torch_version", "")
        if info["torch_cuda_ready"]:
            cuda_badge = f"PyTorch CUDA active (torch {torch_ver})" if torch_ver else "PyTorch CUDA active"
            cuda_col = "#4ADE80"
        elif gpu["has_nvidia"] and torch_ver:
            cuda_badge = f"CPU PyTorch ({torch_ver}) — Switch to CUDA"
            cuda_col = "#FBBF24"
        elif gpu["has_nvidia"]:
            cuda_badge = "PyTorch CUDA not ready"
            cuda_col = "#FBBF24"
        else:
            cuda_badge = "CPU only"
            cuda_col = "#94A3B8"
        self.lbl_cuda_badge.setText(cuda_badge)
        self.lbl_cuda_badge.setStyleSheet(f"font-weight:700;color:{cuda_col};")
        vram_txt = f"{gpu['vram_mb']} MB VRAM" if gpu["vram_mb"] > 0 else "CPU"
        cuda_parts = []
        if gpu.get("driver_cuda"):
            cuda_parts.append(f"Driver CUDA {gpu['driver_cuda']}")
        if gpu.get("toolkit_cuda"):
            cuda_parts.append(f"Toolkit CUDA {gpu['toolkit_cuda']}")
        cuda_suffix = (" | " + " | ".join(cuda_parts)) if cuda_parts else ""
        self.lbl_gpu_detail.setText(f"{gpu['name']} ({vram_txt}{cuda_suffix})")

        torch_err = str(info.get("torch_error", "") or "")
        if torch_err and torch_err != self._last_torch_err:
            self._last_torch_err = torch_err
            self._append_log(f"[PyTorch Diagnostic] {torch_err}")
        elif not torch_err:
            self._last_torch_err = ""

        prev_tag = self.selected_cuda_tag() if self._mode_initialized else ""
        self.cmb_cuda.blockSignals(True)
        self.cmb_cuda.clear()
        for tag, label in env_manager.get_cuda_wheel_options(gpu):
            self.cmb_cuda.addItem(label, tag)
        if not self._mode_initialized:
            target_tag = gpu.get("recommended_cuda", "")
            if info.get("torch_cuda_ready") and info.get("torch_cuda_version"):
                inst_ver = env_manager.parse_cuda_tag(str(info["torch_cuda_version"]))
                if inst_ver is not None:
                    target_tag = env_manager.cuda_tuple_to_tag(inst_ver)
        else:
            target_tag = prev_tag
        if target_tag and target_tag != "cpu":
            c_idx = self.cmb_cuda.findData(target_tag)
            if c_idx >= 0:
                self.cmb_cuda.setCurrentIndex(c_idx)
            else:
                self.cmb_cuda.setCurrentText(target_tag)
        self.cmb_cuda.blockSignals(False)

        ff = info["ffmpeg"]
        ff_ok = bool(ff["found"])
        self.lbl_ff_badge.setText(f"READY ({ff['source']})" if ff_ok else "MISSING")
        self.lbl_ff_badge.setStyleSheet(
            f"font-weight:700;color:{'#4ADE80' if ff_ok else '#F87171'};"
        )
        self.lbl_ff_path.setText(ff["path"] or "Install 'Core' dependency group or system ffmpeg")

        if not self._mode_initialized:
            self._mode_initialized = True
            self.rb_gpu.blockSignals(True)
            self.rb_cpu.blockSignals(True)
            self.rb_gpu.setChecked(bool(gpu["has_nvidia"]))
            self.rb_cpu.setChecked(not bool(gpu["has_nvidia"]))
            self.rb_gpu.blockSignals(False)
            self.rb_cpu.blockSignals(False)
            self._on_compute_mode_toggled()
        else:
            self._update_vram_banner()
            self._update_torch_button()

        self._render_dep_table(info)

        for key, chip in self._model_chips.items():
            ok = bool(info["models"].get(key, False))
            chip.setText(f"{key}: {'cached' if ok else 'not cached'}")
            set_prop(chip, "chip", "cached" if ok else "missing")

        self._update_prefetch_button(info["models"])
        self.environment_changed.emit(info)

    def _render_dep_table(self, info: dict) -> None:
        gpu = info.get("gpu", {})
        groups = info["groups"]
        self.dep_table.setRowCount(len(groups))
        table_h = 38 * max(1, len(groups)) + 38
        self.dep_table.setMinimumHeight(table_h)
        self.dep_table.setMaximumHeight(table_h + 6)
        need_cuda_swap = (
            self.selected_device() == "cuda"
            and bool(gpu.get("has_nvidia"))
            and groups.get("pytorch", {}).get("ready", False)
            and not info.get("torch_cuda_ready", False)
        )
        for row_idx, (gk, ginfo) in enumerate(groups.items()):
            self.dep_table.setRowHeight(row_idx, 38)
            self.dep_table.setItem(row_idx, 0, QTableWidgetItem(ginfo["title"]))

            if gk == "pytorch" and need_cuda_swap:
                status_txt, status_col = "CPU ONLY", "#FBBF24"
                miss_txt = "CUDA build needed (click Install CUDA)"
                btn_txt, btn_primary = "Install CUDA", True
            else:
                ready = ginfo["ready"]
                status_txt = "READY" if ready else "MISSING"
                status_col = "#4ADE80" if ready else "#F87171"
                miss_txt = "-" if not ginfo["missing"] else ", ".join(ginfo["missing"])
                btn_txt = "Reinstall" if ready else "Install"
                btn_primary = not ready

            status_item = QTableWidgetItem(status_txt)
            status_item.setForeground(QColor(status_col))
            fnt = status_item.font()
            fnt.setBold(True)
            status_item.setFont(fnt)
            self.dep_table.setItem(row_idx, 1, status_item)
            self.dep_table.setItem(row_idx, 2, QTableWidgetItem(miss_txt))

            cell_wrap = QWidget()
            cell_wrap.setStyleSheet("background: transparent;")
            c_lay = QHBoxLayout(cell_wrap)
            c_lay.setContentsMargins(6, 4, 6, 4)
            btn = QPushButton(btn_txt)
            btn.setCursor(Qt.PointingHandCursor)
            set_prop(btn, "tablebtn", "true")
            if btn_primary:
                set_prop(btn, "variant", "primary")
            btn.clicked.connect(lambda _=False, key=gk: self._install_group(key))
            c_lay.addWidget(btn)
            self.dep_table.setCellWidget(row_idx, 3, cell_wrap)

    def _run_commands(self, commands, post_hook=None) -> None:
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "Busy", "Another setup task is currently running.")
            return
        self._set_busy(True)
        env = env_manager.build_pipeline_env()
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
            QMessageBox.critical(
                self,
                "Missing Python",
                "No working system Python 3 (with venv) was found.\n\n"
                "Please install Python 3.10–3.12 from python.org (check 'Add Python to PATH'), "
                "or disable the empty Microsoft Store python.exe/python3.exe aliases under "
                "Windows Settings > Apps > Advanced app settings > App execution aliases.",
            )
            return
        vd = env_manager.get_venv_dir()
        py = env_manager.venv_python(vd)
        venv_cmd = [base_py, "-m", "venv"]
        if self.chk_sys_pkgs.isChecked():
            venv_cmd.append("--system-site-packages")
        venv_cmd.append(str(vd))
        cmds = [
            venv_cmd,
            [str(py), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
        ]
        self._run_commands(cmds)

    def _install_group(self, group_key: str) -> None:
        if not env_manager.venv_python().is_file():
            QMessageBox.information(self, "Create .venv First", "Click '1. Create / Repair .venv' first.")
            return
        cuda_tag = self.selected_cuda_tag()
        drv_cuda = self._env_info.get("gpu", {}).get("driver_cuda", "")
        if group_key == "pytorch":
            torch_ver = str(self._env_info.get("torch_version", "") or "")
            if env_manager.is_pytorch_matching(self._env_info, cuda_tag):
                ans = QMessageBox.question(
                    self,
                    "PyTorch Already Installed",
                    f"PyTorch ({torch_ver}) is already installed and ready in .venv for {cuda_tag}.\n\n"
                    "Reinstall anyway?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if ans != QMessageBox.Yes:
                    return
            elif (
                self.selected_device() == "cuda"
                and f"+{cuda_tag.lower()}" in torch_ver.lower()
                and not self._env_info.get("torch_cuda_ready")
            ):
                err_note = f"\n\nDiagnostic: {self._env_info['torch_error']}" if self._env_info.get("torch_error") else ""
                ans = QMessageBox.warning(
                    self,
                    "CUDA Wheel Already Installed (Not Active)",
                    f"PyTorch {torch_ver} is already installed in .venv, yet torch.cuda.is_available() "
                    "returned False. Reinstalling the exact same wheel usually won't fix a driver mismatch "
                    "or missing Visual C++ Redistributable — consider choosing a lower CUDA tag (e.g. cu130 or cu128) "
                    f"or updating your NVIDIA driver.{err_note}\n\nDownload/reinstall {cuda_tag} anyway?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if ans != QMessageBox.Yes:
                    return

        cmds = env_manager.build_install_commands(
            group_key,
            cuda_tag=cuda_tag,
            force_reinstall=(group_key == "pytorch"),
            driver_cuda=drv_cuda,
        )
        hook = env_manager.ensure_ffmpeg_shim if group_key == "core" else None
        self._run_commands(cmds, post_hook=hook)

    def _install_all(self) -> None:
        cmds = []
        vd = env_manager.get_venv_dir()
        py = env_manager.venv_python(vd)
        if not py.is_file():
            base_py = env_manager.find_base_python()
            if not base_py:
                QMessageBox.critical(
                    self,
                    "Missing Python",
                    "No working system Python 3 (with venv) was found.\n\n"
                    "Please install Python 3.10–3.12 from python.org (check 'Add Python to PATH'), "
                    "or disable the empty Microsoft Store python.exe/python3.exe aliases under "
                    "Windows Settings > Apps > Advanced app settings > App execution aliases.",
                )
                return
            venv_cmd = [base_py, "-m", "venv"]
            if self.chk_sys_pkgs.isChecked():
                venv_cmd.append("--system-site-packages")
            venv_cmd.append(str(vd))
            cmds.append(venv_cmd)
            cmds.append([str(py), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])

        cuda_tag = self.selected_cuda_tag()
        drv_cuda = self._env_info.get("gpu", {}).get("driver_cuda", "")
        groups = self._env_info.get("groups", {})
        need_cuda_swap = (
            self.selected_device() == "cuda"
            and bool(self._env_info.get("gpu", {}).get("has_nvidia"))
            and not bool(self._env_info.get("torch_cuda_ready"))
        )
        for gk in env_manager.DEPENDENCY_GROUPS:
            if gk == "pytorch":
                if not py.is_file() or not groups.get(gk, {}).get("ready", False) or need_cuda_swap:
                    cmds.extend(
                        env_manager.build_install_commands(
                            gk,
                            cuda_tag=cuda_tag,
                            force_reinstall=need_cuda_swap or groups.get(gk, {}).get("ready", False),
                            driver_cuda=drv_cuda,
                        )
                    )
            elif not py.is_file() or not groups.get(gk, {}).get("ready", False):
                cmds.extend(env_manager.build_install_commands(gk, cuda_tag=cuda_tag))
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
                "Install the 'Core Audio, Plotting and yt-dlp' group first (includes imageio-ffmpeg) or install ffmpeg on system PATH.",
            )

    def _prefetch_models(self) -> None:
        if not self._env_info.get("all_deps_ready"):
            QMessageBox.information(self, "Install Dependencies", "Please install all dependency groups before pre-downloading models.")
            return
        py = str(env_manager.venv_python())
        script = env_manager.build_model_prefetch_script()
        self._run_commands([[py, "-u", "-c", script]])
