# gui/workers.py -- Background QThread runners for subprocess tasks and spectrogram rendering
import json
import os
import struct
import subprocess
import threading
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


_SPEC_SERVER_CODE = r"""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_score_cache = {}

def _load_scores(scores_p: Path):
    if not scores_p.is_file():
        return None
    mtime = scores_p.stat().st_mtime
    key = str(scores_p)
    cached = _score_cache.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    d = np.load(scores_p)
    entry = {
        "sp": d["sp"].astype(np.float32),
        "mu": d["mu"].astype(np.float32),
        "sg": d["sg"].astype(np.float32) if "sg" in d.files else None,
    }
    _score_cache.clear()
    _score_cache[key] = (mtime, entry)
    return entry

for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        if req.get("cmd") == "quit":
            break
        wav_p = Path(req["wav"])
        t0 = float(req["t0"])
        span = float(req["span"])
        out_png = Path(req["out"])

        img_out = ""
        img_span = span
        if wav_p.is_file():
            with sf.SoundFile(str(wav_p)) as f:
                sr = int(f.samplerate)
                tot = len(f)
                f0 = max(0, min(tot, int(round(t0 * sr))))
                f1 = max(f0, min(tot, int(round((t0 + span) * sr))))
                f.seek(f0)
                y = f.read(frames=f1 - f0, dtype="float32", always_2d=False)
            actual_sr = sr
            img_span = round(max(0.01, (f1 - f0) / float(actual_sr)), 4) if f1 > f0 else span
            if getattr(y, "ndim", 1) > 1:
                y = y.mean(axis=1)
            if sr != 16000 and len(y) > 0:
                y = librosa.resample(y, orig_sr=sr, target_sr=16000)
                sr = 16000
            if len(y) >= 256:
                S = librosa.power_to_db(
                    librosa.feature.melspectrogram(y=y, sr=sr, n_fft=512, hop_length=256, n_mels=64, fmax=8000),
                    ref=np.max,
                )
                S_norm = np.clip((S + 80.0) / 80.0, 0.0, 1.0)[::-1]
                if S_norm.shape[1] > 1200:
                    col_step = max(1, S_norm.shape[1] // 1200)
                    S_norm = S_norm[:, ::col_step]
                out_png.parent.mkdir(parents=True, exist_ok=True)
                plt.imsave(str(out_png), S_norm, cmap="magma", vmin=0.0, vmax=1.0)
                if out_png.is_file():
                    img_out = str(out_png)

        sp_vals, mu_vals, sg_vals = [], [], []
        scores_span = span
        sc = _load_scores(wav_p.with_name(wav_p.stem + "_scores.npz"))
        if sc is not None:
            n_tot = len(sc["sp"])
            i0 = max(0, min(n_tot, int(round(t0 * 100))))
            i1 = max(i0, min(n_tot, int(round((t0 + span) * 100))))
            scores_span = round(max(0.01, (i1 - i0) / 100.0), 4) if i1 > i0 else span
            step = max(1, (i1 - i0) // 600)
            sp_vals = [round(float(v), 3) for v in sc["sp"][i0:i1:step]]
            mu_vals = [round(float(v), 3) for v in sc["mu"][i0:i1:step]]
            if sc["sg"] is not None:
                sg_vals = [round(float(v), 3) for v in sc["sg"][i0:i1:step]]

        print("__SPEC_JSON__:" + json.dumps({
            "img": img_out, "img_span": img_span,
            "sp": sp_vals, "mu": mu_vals, "sg": sg_vals, "scores_span": scores_span,
        }), flush=True)
    except Exception as exc:
        print("__SPEC_JSON__:" + json.dumps({"error": str(exc)}), flush=True)
"""


class SpectrogramServer:
    """Persistent .venv Python worker that renders mel spectrograms cleanly in milliseconds."""

    def __init__(self, venv_py: Path) -> None:
        self.venv_py = Path(venv_py)
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None

    def _ensure_proc(self) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        self._proc = subprocess.Popen(
            [str(self.venv_py), "-u", "-c", _SPEC_SERVER_CODE],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )
        return self._proc

    def render(self, wav_path: Path, t0: float, span: float, out_png: Path) -> dict:
        req = json.dumps({"wav": str(wav_path), "t0": t0, "span": span, "out": str(out_png)})
        with self._lock:
            for attempt in range(2):
                proc = self._ensure_proc()
                try:
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(req + "\n")
                    proc.stdin.flush()
                    while True:
                        line = proc.stdout.readline()
                        if not line:
                            raise BrokenPipeError("SpectrogramServer terminated")
                        if line.startswith("__SPEC_JSON__:"):
                            return json.loads(line[len("__SPEC_JSON__:"):])
                except Exception:
                    self.close()
                    if attempt == 1:
                        return {}
        return {}

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=1.5)
        except Exception:
            try:
                proc.terminate()
            except Exception:
                pass


_SHARED_SPEC_SERVERS: Dict[str, SpectrogramServer] = {}
_SHARED_SERVERS_LOCK = threading.Lock()


def _get_spec_server(venv_py: Path) -> SpectrogramServer:
    key = str(Path(venv_py).resolve())
    with _SHARED_SERVERS_LOCK:
        srv = _SHARED_SPEC_SERVERS.get(key)
        if srv is None:
            srv = SpectrogramServer(Path(venv_py))
            _SHARED_SPEC_SERVERS[key] = srv
        return srv


def shutdown_spectrogram_servers() -> None:
    """Terminate all persistent spectrogram rendering processes cleanly."""
    with _SHARED_SERVERS_LOCK:
        servers = list(_SHARED_SPEC_SERVERS.values())
        _SHARED_SPEC_SERVERS.clear()
    for srv in servers:
        srv.close()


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
            data = _get_spec_server(self.venv_py).render(self.wav_path, self.t0, self.span, self.out_png)
            if data and not data.get("error"):
                payload.update(data)

        if not payload["img"]:
            payload["wave_bins"] = self._stdlib_waveform_bins()

        self.ready.emit(payload)
