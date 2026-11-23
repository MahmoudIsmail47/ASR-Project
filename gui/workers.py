# gui/workers.py -- Background QThread runners for subprocess tasks and spectrogram rendering
import json
import os
import struct
import subprocess
import wave
from pathlib import Path
from typing import Dict, List, Optional
from PySide6.QtCore import QThread, Signal


class SubprocessWorker(QThread):
    """Run a list of commands sequentially in a background thread, streaming output."""

    log_line = Signal(str)
    finished_ok = Signal(bool, str)

    def __init__(
        self,
        commands: List[List[str]],
        cwd: str,
        env: Optional[Dict[str, str]] = None,
        post_hook=None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.commands = commands
        self.cwd = str(cwd)
        self.env = env
        self.post_hook = post_hook
        self._proc: Optional[subprocess.Popen] = None
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def run(self) -> None:
        creationflags = 0
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        try:
            for cmd in self.commands:
                if self._cancelled:
                    self.finished_ok.emit(False, "Cancelled by user.")
                    return
                self.log_line.emit(f"$ {' '.join(cmd)}")
                self._proc = subprocess.Popen(
                    cmd,
                    cwd=self.cwd,
                    env=self.env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    creationflags=creationflags,
                )
                assert self._proc.stdout is not None
                for line in self._proc.stdout:
                    self.log_line.emit(line.rstrip("\r\n"))
                    if self._cancelled:
                        break
                rc = self._proc.wait()
                self._proc = None
                if self._cancelled:
                    self.finished_ok.emit(False, "Cancelled by user.")
                    return
                if rc != 0:
                    self.finished_ok.emit(False, f"Command exited with status {rc}")
                    return

            if self.post_hook is not None:
                self.post_hook()
            self.finished_ok.emit(True, "Completed successfully.")
        except Exception as exc:
            self.finished_ok.emit(False, f"Error: {exc}")


_SPEC_HELPER_CODE = r"""
import json, sys
from pathlib import Path
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

wav_p = Path(sys.argv[1])
t0 = float(sys.argv[2])
span = float(sys.argv[3])
out_png = Path(sys.argv[4])

y, sr = librosa.load(str(wav_p), sr=16000, offset=t0, duration=span)
if len(y) > 0:
    S = librosa.power_to_db(
        librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=160, n_mels=80, fmax=8000),
        ref=np.max,
    )
    S_norm = np.clip((S + 80.0) / 80.0, 0.0, 1.0)[::-1]
    plt.imsave(str(out_png), S_norm, cmap="magma", vmin=0.0, vmax=1.0)

sp_vals, mu_vals, sg_vals = [], [], []
scores_p = wav_p.with_name(wav_p.stem + "_scores.npz")
if scores_p.is_file():
    d = np.load(scores_p)
    i0, i1 = int(round(t0 * 100)), int(round((t0 + span) * 100))
    n_tot = len(d["sp"])
    i0 = max(0, min(n_tot, i0))
    i1 = max(i0, min(n_tot, i1))
    step = max(1, (i1 - i0) // 600)
    sp_vals = [round(float(v), 3) for v in d["sp"][i0:i1:step]]
    mu_vals = [round(float(v), 3) for v in d["mu"][i0:i1:step]]
    if "sg" in d.files:
        sg_vals = [round(float(v), 3) for v in d["sg"][i0:i1:step]]

print(json.dumps({"img": str(out_png) if out_png.is_file() else "", "sp": sp_vals, "mu": mu_vals, "sg": sg_vals}))
"""


class SpectrogramWorker(QThread):
    """Render mel spectrogram + PANNs score curves (with stdlib waveform fallback)."""

    ready = Signal(dict)

    def __init__(
        self,
        wav_path: Path,
        t0: float,
        span: float,
        out_png: Path,
        venv_py: Optional[Path] = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.wav_path = Path(wav_path)
        self.t0 = float(t0)
        self.span = float(span)
        self.out_png = Path(out_png)
        self.venv_py = Path(venv_py) if venv_py else None

    def _stdlib_waveform_bins(self, n_bins: int = 400) -> List[float]:
        if not self.wav_path.is_file():
            return []
        try:
            with wave.open(str(self.wav_path), "rb") as w:
                sr = w.getframerate()
                tot = w.getnframes()
                f0 = max(0, min(tot, int(round(self.t0 * sr))))
                f1 = max(f0, min(tot, int(round((self.t0 + self.span) * sr))))
                w.setpos(f0)
                raw = w.readframes(f1 - f0)
            n_samp = len(raw) // 2
            if n_samp == 0:
                return []
            step = max(1, n_samp // n_bins)
            bins = []
            for idx in range(0, n_samp, step):
                sub = raw[idx * 2 : min(n_samp, idx + step) * 2]
                cnt = len(sub) // 2
                if cnt == 0:
                    continue
                # Sample sparsely inside each bin for fast UI responsiveness
                stride = max(1, cnt // 16)
                vals = [abs(struct.unpack_from("<h", sub, j * 2)[0]) / 32768.0 for j in range(0, cnt, stride)]
                bins.append(round(max(vals), 3))
            return bins[:n_bins]
        except Exception:
            return []

    def run(self) -> None:
        self.out_png.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "t0": self.t0,
            "span": self.span,
            "img": "",
            "sp": [],
            "mu": [],
            "sg": [],
            "wave_bins": [],
        }

        if self.venv_py and self.venv_py.is_file() and self.wav_path.is_file():
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            try:
                res = subprocess.run(
                    [str(self.venv_py), "-c", _SPEC_HELPER_CODE, str(self.wav_path), str(self.t0), str(self.span), str(self.out_png)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    creationflags=creationflags,
                )
                if res.returncode == 0 and res.stdout.strip():
                    data = json.loads(res.stdout.strip().splitlines()[-1])
                    payload.update(data)
            except Exception:
                pass

        if not payload["img"]:
            payload["wave_bins"] = self._stdlib_waveform_bins()

        self.ready.emit(payload)
