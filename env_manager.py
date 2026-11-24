# env_manager.py -- Bootstrap & manage app-local .venv, GPU/CUDA, VRAM checks, ffmpeg, and model caches
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

CUDA_WHEEL_OPTIONS: List[Tuple[str, str]] = [
    ("cu132", "CUDA 13.2"),
    ("cu130", "CUDA 13.0"),
    ("cu129", "CUDA 12.9"),
    ("cu128", "CUDA 12.8"),
    ("cu126", "CUDA 12.6"),
    ("cu124", "CUDA 12.4"),
    ("cu118", "CUDA 11.8"),
]

PANNS_LABELS_URLS: List[str] = [
    "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv",
    "http://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv",
]
PANNS_SED_CKPT_NAME = "Cnn14_DecisionLevelMax.pth"
PANNS_SED_CKPT_URLS: List[str] = [
    "https://zenodo.org/api/records/3987831/files/Cnn14_DecisionLevelMax_mAP=0.385.pth/content",
    "https://huggingface.co/spaces/pauldarvin/wav_SED/resolve/main/panns_data/Cnn14_DecisionLevelMax.pth",
    "https://zenodo.org/records/3987831/files/Cnn14_DecisionLevelMax_mAP%3D0.385.pth?download=1",
]
PANNS_SED_MIN_BYTES = 300_000_000

DEPENDENCY_GROUPS: Dict[str, dict] = {
    "pytorch": {
        "title": "PyTorch + TorchAudio (GPU/CPU)",
        "packages": ["torch>=2.1", "torchaudio>=2.1"],
        "imports": ["torch", "torchaudio"],
    },
    "core": {
        "title": "Core Audio, Plotting and yt-dlp",
        "packages": [
            "numpy>=1.24,<2.0",
            "scipy>=1.11",
            "pandas>=2.0",
            "soundfile>=0.12",
            "librosa>=0.10,<0.11",
            "matplotlib>=3.8",
            "tqdm>=4.66",
            "yt-dlp>=2024.12.0",
            "imageio-ffmpeg>=0.5.1",
        ],
        "imports": ["numpy", "scipy", "pandas", "soundfile", "librosa", "matplotlib", "yt_dlp", "imageio_ffmpeg"],
    },
    "audio_ml": {
        "title": "Steps 3-5 Audio ML (PANNs + Silero VAD)",
        "packages": ["silero-vad>=5.1", "panns-inference>=0.1.1"],
        "imports": ["silero_vad", "panns_inference"],
    },
    "asr": {
        "title": "Step 6 Dual ASR + 4-bit Quantization + jiwer",
        "packages": [
            "transformers>=5.13.0",
            "accelerate>=1.0.0",
            "bitsandbytes>=0.43.0",
            "huggingface-hub>=0.26.0",
            "safetensors>=0.4.5",
            "sentencepiece>=0.2.0",
            "protobuf>=4.25.0",
            "jiwer>=3.0.4",
        ],
        "imports": ["transformers", "accelerate", "bitsandbytes", "huggingface_hub", "jiwer"],
    },
    "dialect": {
        "title": "Arabic Dialect Tagging (SpeechBrain)",
        "packages": ["speechbrain>=1.0.2"],
        "imports": ["speechbrain"],
    },
}


def get_app_root() -> Path:
    """Return writable application root (handles both source and PyInstaller frozen builds)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_script_root() -> Path:
    """Return directory containing pipeline Python scripts (source or PyInstaller _MEIPASS)."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            mp = Path(meipass)
            if (mp / "download.py").is_file():
                return mp
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def get_venv_dir(app_root: Optional[Path] = None) -> Path:
    return (Path(app_root) if app_root else get_app_root()) / ".venv"


def venv_python(venv_dir: Optional[Path] = None) -> Path:
    vd = Path(venv_dir) if venv_dir else get_venv_dir()
    if os.name == "nt":
        return vd / "Scripts" / "python.exe"
    return vd / "bin" / "python"


def _is_windows_store_stub(exe_path: str) -> bool:
    """Return True for Microsoft Store's dummy WindowsApps python.exe/python3.exe aliases."""
    norm = str(exe_path or "").strip().replace("\\", "/").lower()
    if not norm:
        return False
    base = norm.rsplit("/", 1)[-1]
    return "microsoft/windowsapps/" in norm and base.startswith("python")


def _probe_python_executable(cmd: List[str], frozen_exe: str) -> Optional[str]:
    """Verify cmd executes Python 3 with stdlib venv and is neither the frozen exe nor a Windows Store stub."""
    if not cmd or _is_windows_store_stub(cmd[0]):
        return None
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        res = subprocess.run(
            [*cmd, "-c", "import sys, venv; print(sys.executable)"],
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=creationflags,
        )
        if res.returncode != 0 or not res.stdout:
            return None
        lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        if not lines:
            return None
        resolved = lines[-1]
        if _is_windows_store_stub(resolved):
            return None
        resolved_p = Path(resolved)
        if not resolved_p.is_file():
            return None
        if str(resolved_p.resolve()) == frozen_exe:
            return None
        return str(resolved_p)
    except Exception:
        return None


def _iter_windows_python_candidates() -> List[Path]:
    """Enumerate Windows Python executables from Registry (PEP 514) and standard install locations."""
    candidates: List[Path] = []
    seen = set()

    def _add(p: Optional[Path]) -> None:
        if p is None:
            return
        try:
            key = str(p).lower()
        except Exception:
            return
        if key not in seen and p.is_file():
            seen.add(key)
            candidates.append(p)

    if os.name != "nt":
        return candidates

    # 1) Windows Registry (PEP 514): HKCU & HKLM PythonCore
    try:
        import winreg  # type: ignore

        reg_paths = []
        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            for base_sub in (r"SOFTWARE\Python\PythonCore", r"SOFTWARE\WOW6432Node\Python\PythonCore"):
                try:
                    with winreg.OpenKey(hive, base_sub) as core_key:
                        idx = 0
                        while True:
                            try:
                                ver_tag = winreg.EnumKey(core_key, idx)
                                idx += 1
                            except OSError:
                                break
                            try:
                                with winreg.OpenKey(core_key, f"{ver_tag}\\InstallPath") as ip_key:
                                    exe_val = None
                                    try:
                                        exe_val, _ = winreg.QueryValueEx(ip_key, "ExecutablePath")
                                    except OSError:
                                        pass
                                    if not exe_val:
                                        inst_dir, _ = winreg.QueryValueEx(ip_key, "")
                                        if inst_dir:
                                            exe_val = str(Path(inst_dir) / "python.exe")
                                    if exe_val:
                                        ver_nums = tuple(int(x) for x in re.findall(r"\d+", ver_tag)[:2])
                                        pref_order = {(3, 12): 0, (3, 11): 1, (3, 10): 2, (3, 13): 3}.get(ver_nums, 10)
                                        reg_paths.append((pref_order, [-n for n in ver_nums], Path(exe_val)))
                            except OSError:
                                pass
                except OSError:
                    pass
        for _, _, p in sorted(reg_paths, key=lambda item: (item[0], item[1], str(item[2]))):
            _add(p)
    except Exception:
        pass

    # 2) Standard Python / Conda / Scoop install folders
    local_app = os.environ.get("LOCALAPPDATA", "")
    prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    user_prof = os.environ.get("USERPROFILE", "")
    pref_dirs = ["Python312", "Python311", "Python310", "Python313", "Python39"]
    roots = [
        Path(local_app) / "Programs" / "Python" if local_app else None,
        Path(r"C:\Python312").parent,
        Path(prog_files),
    ]
    for root in roots:
        if root is None or not root.is_dir():
            continue
        for pd in pref_dirs:
            _add(root / pd / "python.exe")
        try:
            for d in sorted(root.glob("Python3*"), reverse=True):
                _add(d / "python.exe")
        except OSError:
            pass

    extra = [
        Path(user_prof) / "miniconda3" / "python.exe" if user_prof else None,
        Path(user_prof) / "anaconda3" / "python.exe" if user_prof else None,
        Path(local_app) / "miniconda3" / "python.exe" if local_app else None,
        Path(local_app) / "anaconda3" / "python.exe" if local_app else None,
        Path(r"C:\ProgramData\miniconda3\python.exe"),
        Path(r"C:\ProgramData\anaconda3\python.exe"),
        Path(user_prof) / "scoop" / "apps" / "python" / "current" / "python.exe" if user_prof else None,
    ]
    for ep in extra:
        _add(ep)
    return candidates


def find_base_python() -> Optional[str]:
    """Find a real system Python 3 + venv interpreter, skipping frozen exes and Windows Store stubs."""
    if not getattr(sys, "frozen", False):
        return sys.executable
    frozen_exe = str(Path(sys.executable).resolve())

    # 1) On Windows, check the PEP 397 py.exe launcher first across preferred versions
    if os.name == "nt":
        py_launcher = shutil.which("py")
        if not py_launcher and Path(r"C:\Windows\py.exe").is_file():
            py_launcher = r"C:\Windows\py.exe"
        if py_launcher:
            for flag in ("-3.12", "-3.11", "-3.10", "-3"):
                resolved = _probe_python_executable([py_launcher, flag], frozen_exe)
                if resolved:
                    return resolved

    # 2) Walk EVERY PATH directory (not just first shutil.which hit, which may be WindowsApps stub)
    exe_names = ("python.exe", "python3.exe") if os.name == "nt" else ("python3", "python")
    checked = set()
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        entry = entry.strip().strip('"')
        if not entry:
            continue
        dpath = Path(entry)
        if not dpath.is_dir():
            continue
        for name in exe_names:
            cand = dpath / name
            if not cand.is_file() or _is_windows_store_stub(str(cand)):
                continue
            key = str(cand).lower() if os.name == "nt" else str(cand)
            if key in checked:
                continue
            checked.add(key)
            resolved = _probe_python_executable([str(cand)], frozen_exe)
            if resolved:
                return resolved

    # 3) On Windows, check Registry (PEP 514) and standard installer directories
    if os.name == "nt":
        for cand in _iter_windows_python_candidates():
            resolved = _probe_python_executable([str(cand)], frozen_exe)
            if resolved:
                return resolved

    return None


def cuda_tuple_to_tag(ver: Tuple[int, int]) -> str:
    """Format (major, minor) CUDA version as a PyTorch wheel tag, e.g. (13, 2) -> 'cu132'."""
    return f"cu{int(ver[0])}{int(ver[1])}"


def parse_cuda_tag(tag: str) -> Optional[Tuple[int, int]]:
    """Parse 'cu132', 'cu128', '13.2', etc. into (major, minor) tuple."""
    s = (tag or "").strip().lower()
    if not s or s == "cpu":
        return None
    m = re.match(r"^cu(\d{2})(\d+)$", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.match(r"^(\d+)\.(\d+)$", s)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def _detect_driver_cuda_version() -> Optional[Tuple[int, int]]:
    """Parse max supported CUDA version (major, minor) from `nvidia-smi` output."""
    try:
        res = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
        if res.returncode == 0 and res.stdout:
            m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", res.stdout)
            if m:
                return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return None


def _detect_toolkit_cuda_version() -> Optional[Tuple[int, int]]:
    """Detect locally installed CUDA Toolkit version from CUDA_PATH / CUDA_HOME or nvcc."""
    for env_key in ("CUDA_PATH", "CUDA_HOME"):
        val = os.environ.get(env_key, "")
        if val:
            m = re.search(r"v(\d+)\.(\d+)", val)
            if m:
                return int(m.group(1)), int(m.group(2))
    try:
        res = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=5)
        if res.returncode == 0 and res.stdout:
            m = re.search(r"release\s+(\d+)\.(\d+)", res.stdout)
            if m:
                return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    return None


def pick_recommended_cuda(
    driver_cuda: Optional[Tuple[int, int]],
    toolkit_cuda: Optional[Tuple[int, int]] = None,
) -> str:
    """Pick the best PyTorch CUDA wheel tag matching the machine's local toolkit/driver."""
    known = [v for t, _ in CUDA_WHEEL_OPTIONS if (v := parse_cuda_tag(t)) is not None]
    if toolkit_cuda is not None and (driver_cuda is None or toolkit_cuda <= driver_cuda):
        return cuda_tuple_to_tag(toolkit_cuda)
    if driver_cuda is not None:
        drv_tag = cuda_tuple_to_tag(driver_cuda)
        if any(t == drv_tag for t, _ in CUDA_WHEEL_OPTIONS) or (known and driver_cuda > max(known)):
            return drv_tag
        compat = [v for v in known if v <= driver_cuda]
        return cuda_tuple_to_tag(max(compat)) if compat else "cu118"
    return "cu128"


def get_cuda_wheel_options(gpu: Optional[dict] = None) -> List[Tuple[str, str]]:
    """Build dynamic CUDA wheel options including detected system/driver CUDA versions."""
    opts: Dict[Tuple[int, int], str] = {}
    for tag, label in CUDA_WHEEL_OPTIONS:
        ver = parse_cuda_tag(tag)
        if ver is not None:
            opts[ver] = label

    drv = parse_cuda_tag(str((gpu or {}).get("driver_cuda", "")))
    tk = parse_cuda_tag(str((gpu or {}).get("toolkit_cuda", "")))
    rec_tag = str((gpu or {}).get("recommended_cuda", "") or "")
    rec_ver = parse_cuda_tag(rec_tag)
    for ver in (drv, tk, rec_ver):
        if ver is not None:
            opts.setdefault(ver, f"CUDA {ver[0]}.{ver[1]}")

    out: List[Tuple[str, str]] = []
    for ver in sorted(opts.keys(), reverse=True):
        tag = cuda_tuple_to_tag(ver)
        base = opts[ver]
        is_detected = ver == drv or ver == tk
        if tag == rec_tag and is_detected:
            label = f"{base} (Detected — Matches System)"
        elif is_detected:
            label = f"{base} (Detected)"
        elif tag == rec_tag:
            label = f"{base} (Recommended for Driver)"
        else:
            label = base
        out.append((tag, label))
    return out


def build_cuda_fallback_chain(
    preferred_tag: str,
    driver_cuda: Optional[str] = None,
) -> List[str]:
    """Return ordered CUDA wheel tags starting at preferred_tag, falling back to <= ceiling versions."""
    p_ver = parse_cuda_tag(preferred_tag)
    pref_clean = cuda_tuple_to_tag(p_ver) if p_ver is not None else ((preferred_tag or "cu128").strip().lower())
    if pref_clean == "cpu":
        return ["cpu"]

    d_ver = parse_cuda_tag(driver_cuda or "")
    ceiling = p_ver
    if d_ver is not None and (ceiling is None or d_ver < ceiling):
        ceiling = d_ver

    known_vers = sorted(
        (v for t, _ in CUDA_WHEEL_OPTIONS if (v := parse_cuda_tag(t)) is not None),
        reverse=True,
    )
    chain: List[str] = [pref_clean]
    for ver in known_vers:
        tag = cuda_tuple_to_tag(ver)
        if tag in chain:
            continue
        if ceiling is None or ver <= ceiling:
            chain.append(tag)
    return chain


def detect_gpu() -> dict:
    """Dynamically query nvidia-smi and local CUDA toolkit for GPU name, VRAM, and wheel tag."""
    tk_cuda = _detect_toolkit_cuda_version()
    tk_str = f"{tk_cuda[0]}.{tk_cuda[1]}" if tk_cuda else ""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            gpus: List[dict] = []
            for raw_line in res.stdout.strip().splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                name = parts[0]
                vram_mb = 0
                if len(parts) > 1:
                    digits = "".join(ch for ch in parts[1] if ch.isdigit())
                    if digits:
                        vram_mb = int(digits)
                gpus.append({"name": name, "vram_mb": vram_mb})
            if gpus:
                best = max(gpus, key=lambda g: g["vram_mb"])
                drv_cuda = _detect_driver_cuda_version()
                return {
                    "has_nvidia": True,
                    "name": best["name"],
                    "vram_mb": best["vram_mb"],
                    "gpus": gpus,
                    "driver_cuda": f"{drv_cuda[0]}.{drv_cuda[1]}" if drv_cuda else "",
                    "toolkit_cuda": tk_str,
                    "recommended_cuda": pick_recommended_cuda(drv_cuda, tk_cuda),
                }
    except Exception:
        pass
    return {
        "has_nvidia": False,
        "name": "None detected (CPU)",
        "vram_mb": 0,
        "gpus": [],
        "driver_cuda": "",
        "toolkit_cuda": tk_str,
        "recommended_cuda": "cpu",
    }


def _download_file_urllib(
    urls: List[str],
    dst: Path,
    min_bytes: int,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Cross-platform HTTPS/HTTP downloader using Python stdlib (zero external wget dependency)."""
    if dst.is_file() and dst.stat().st_size >= min_bytes:
        if log_cb:
            log_cb(f"  Already cached: {dst.name} ({dst.stat().st_size / (1024 * 1024):.1f} MB)")
        return dst

    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    last_exc: Optional[Exception] = None

    for url in urls:
        try:
            if log_cb:
                log_cb(f"  Downloading {dst.name} from {url} ...")
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "ASRCorpusStudio/1.0 (https://github.com/qiuqiangkong/panns_inference; academic speech corpus tool)",
                    "Accept": "*/*",
                },
            )
            downloaded = 0
            last_log_mb = 0
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as out:
                total_hdr = resp.headers.get("Content-Length")
                total_bytes = int(total_hdr) if total_hdr and total_hdr.isdigit() else 0
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    cur_mb = downloaded // (1024 * 1024)
                    if log_cb and cur_mb - last_log_mb >= 25:
                        last_log_mb = cur_mb
                        if total_bytes > 0:
                            pct = min(100.0, downloaded * 100.0 / total_bytes)
                            log_cb(
                                f"    {dst.name}: {cur_mb} / {total_bytes // (1024 * 1024)} MB ({pct:.0f}%)"
                            )
                        else:
                            log_cb(f"    {dst.name}: {cur_mb} MB downloaded")
            size = part.stat().st_size if part.is_file() else 0
            if size < min_bytes:
                raise RuntimeError(
                    f"Downloaded file {dst.name} is too small ({size} bytes < {min_bytes} bytes)"
                )
            part.replace(dst)
            if log_cb:
                log_cb(f"  Saved {dst.name} ({size / (1024 * 1024):.1f} MB)")
            return dst
        except Exception as exc:
            last_exc = exc
            if log_cb:
                log_cb(f"  Mirror failed ({exc}), trying next source...")
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass
    raise RuntimeError(
        f"Failed to download {dst.name} ({last_exc}). You can also place it manually at {dst}."
    ) from last_exc


def ensure_panns_assets(
    panns_dir: Optional[Path] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Ensure PANNs AudioSet CSV and Cnn14 SED checkpoint exist in ~/panns_data without wget."""
    base = Path(panns_dir) if panns_dir else (Path.home() / "panns_data")
    _download_file_urllib(PANNS_LABELS_URLS, base / "class_labels_indices.csv", min_bytes=10_000, log_cb=log_cb)
    return _download_file_urllib(PANNS_SED_CKPT_URLS, base / PANNS_SED_CKPT_NAME, min_bytes=PANNS_SED_MIN_BYTES, log_cb=log_cb)


def assess_vram(
    gpu: dict,
    compute_mode: str,
    model_a: str = "NAMAA-Space/cohere-transcribe-arabic-07-2026-int4",
    model_b: str = "audarai/Audar-ASR-V1-Flash",
    batch_size: int = 1,
    load_in_4bit: bool = False,
) -> dict:
    """Assess VRAM sufficiency and compute compatibility for selected device and ASR settings."""
    ma = (model_a or "").lower()
    mb = (model_b or "").lower()
    bs = max(1, int(batch_size or 1))

    a_is_4bit = bool(load_in_4bit) or any(t in ma for t in ("int4", "4bit", "bnb"))
    req_a = 2600 if a_is_4bit else (5600 if "cohere" in ma else 3200)

    if "flash" in mb or "0.6b" in mb:
        req_b = (1600 if load_in_4bit else 2200) + 350 * (bs - 1)
    elif "turbo" in mb or "1.7b" in mb or "audar" in mb or "qwen" in mb:
        req_b = (2600 if load_in_4bit else 4600) + 450 * (bs - 1)
    else:
        req_b = 2400 + 300 * (bs - 1)

    required_vram_mb = max(req_a, req_b)
    vram_mb = int(gpu.get("vram_mb") or 0)
    mode = (compute_mode or "cuda").lower()

    if mode == "cpu":
        if any(t in ma for t in ("int4", "4bit", "bnb")):
            return {
                "level": "warn",
                "title": "CPU Mode — Quantized Model Note",
                "message": (
                    "CPU mode selected. Note: pre-quantized bitsandbytes INT4 checkpoints (Model A) "
                    "target CUDA GPUs and may fail or run slowly on CPU; switch to GPU mode or choose "
                    "a non-INT4 Model A for pure CPU runs."
                ),
                "required_vram_mb": required_vram_mb,
                "detected_vram_mb": vram_mb,
            }
        return {
            "level": "info",
            "title": "CPU Execution Mode",
            "message": "Running on CPU — no CUDA GPU required. Steps 3, 5, and 6 will run slower than on GPU.",
            "required_vram_mb": required_vram_mb,
            "detected_vram_mb": vram_mb,
        }

    has_gpu = bool(gpu.get("has_nvidia"))
    gpu_name = gpu.get("name") or "Unknown GPU"
    if not has_gpu:
        return {
            "level": "error",
            "title": "No CUDA GPU Detected",
            "message": (
                "GPU (CUDA) mode is selected, but no NVIDIA GPU was detected. "
                "Switch to CPU mode or install NVIDIA drivers."
            ),
            "required_vram_mb": required_vram_mb,
            "detected_vram_mb": vram_mb,
        }
    if vram_mb > 0 and vram_mb < required_vram_mb:
        return {
            "level": "error",
            "title": "Insufficient GPU VRAM",
            "message": (
                f"Detected {gpu_name} ({vram_mb} MB VRAM), below the ~{required_vram_mb} MB peak VRAM "
                "needed for the selected models/batch size. Expect CUDA out-of-memory errors — switch "
                "to CPU, use INT4/Flash models, enable 4-bit quantization, or set batch size to 1."
            ),
            "required_vram_mb": required_vram_mb,
            "detected_vram_mb": vram_mb,
        }
    if vram_mb > 0 and vram_mb < required_vram_mb + 1600:
        return {
            "level": "warn",
            "title": "Low / Tight GPU VRAM",
            "message": (
                f"Detected {gpu_name} ({vram_mb} MB VRAM) vs ~{required_vram_mb} MB estimated peak VRAM. "
                "Close GPU-heavy apps (browsers/games) and keep batch size = 1 to avoid out-of-memory errors."
            ),
            "required_vram_mb": required_vram_mb,
            "detected_vram_mb": vram_mb,
        }
    return {
        "level": "ok",
        "title": "GPU VRAM Ready",
        "message": (
            f"Detected {gpu_name} ({vram_mb} MB VRAM) comfortably meets the "
            f"~{required_vram_mb} MB peak VRAM requirement."
        ),
        "required_vram_mb": required_vram_mb,
        "detected_vram_mb": vram_mb,
    }


def find_ffmpeg(venv_dir: Optional[Path] = None, app_root: Optional[Path] = None) -> dict:
    """Check local app bin shim, system PATH, or .venv imageio-ffmpeg binary."""
    root = Path(app_root) if app_root else get_app_root()
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    local_bin = root / "bin" / exe_name
    if local_bin.is_file():
        return {"found": True, "path": str(local_bin), "source": "local_shim"}

    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return {"found": True, "path": sys_ff, "source": "system_path"}

    py = venv_python(venv_dir or get_venv_dir(root))
    if py.is_file():
        try:
            res = subprocess.run(
                [str(py), "-c", "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if res.returncode == 0 and res.stdout.strip():
                p = Path(res.stdout.strip().splitlines()[-1])
                if p.is_file():
                    return {"found": True, "path": str(p), "source": "imageio_ffmpeg"}
        except Exception:
            pass

    return {"found": False, "path": "", "source": ""}


def ensure_ffmpeg_shim(
    venv_dir: Optional[Path] = None, app_root: Optional[Path] = None
) -> Optional[Path]:
    """Ensure `ffmpeg` is invokable by subprocesses via <app_root>/bin/ffmpeg."""
    root = Path(app_root) if app_root else get_app_root()
    info = find_ffmpeg(venv_dir=venv_dir, app_root=root)
    if not info["found"]:
        return None
    if info["source"] in ("local_shim", "system_path"):
        return Path(info["path"])

    src = Path(info["path"])
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    dst = bin_dir / exe_name
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        if os.name == "nt":
            shutil.copy2(src, dst)
        else:
            dst.symlink_to(src)
    except OSError:
        shutil.copy2(src, dst)
    try:
        dst.chmod(0o755)
    except OSError:
        pass
    return dst


def build_install_command(
    group_key: str,
    venv_dir: Optional[Path] = None,
    cuda_tag: str = "cu128",
) -> List[str]:
    """Build the pip install command for a dependency group inside .venv."""
    if group_key not in DEPENDENCY_GROUPS:
        raise KeyError(f"Unknown dependency group: {group_key}")
    py = venv_python(venv_dir)
    if group_key == "pytorch":
        tag = cuda_tag or "cu128"
        idx = (
            "https://download.pytorch.org/whl/cpu"
            if tag == "cpu"
            else f"https://download.pytorch.org/whl/{tag}"
        )
        return [
            str(py),
            "-m",
            "pip",
            "install",
            "--index-url",
            idx,
            *DEPENDENCY_GROUPS[group_key]["packages"],
        ]
    # Non-PyTorch groups omit --upgrade so pip keeps the already-installed CUDA torch wheel intact
    return [str(py), "-m", "pip", "install", *DEPENDENCY_GROUPS[group_key]["packages"]]


def is_pytorch_matching(env_info: dict, target_cuda_tag: str) -> bool:
    """Return True when .venv already has PyTorch installed matching target_cuda_tag ('cpu' or 'cuXXX')."""
    if not env_info or not env_info.get("groups", {}).get("pytorch", {}).get("ready", False):
        return False
    cuda_ready = bool(env_info.get("torch_cuda_ready", False))
    torch_ver = str(env_info.get("torch_version", "") or "").lower()
    torch_cu = str(env_info.get("torch_cuda_version", "") or "")
    tag = (target_cuda_tag or "").strip().lower()
    if tag == "cpu":
        return (not cuda_ready) and ("+cu" not in torch_ver)
    if not cuda_ready:
        return False
    if f"+{tag}" in torch_ver:
        return True
    parsed_target = parse_cuda_tag(tag)
    parsed_installed = parse_cuda_tag(torch_cu)
    return parsed_target is not None and parsed_installed is not None and parsed_target == parsed_installed


def build_pytorch_smart_install_command(
    venv_dir: Optional[Path] = None,
    cuda_tag: str = "cu128",
    driver_cuda: str = "",
) -> List[str]:
    """Install PyTorch trying the preferred CUDA wheel index first and falling back automatically."""
    if cuda_tag == "cpu":
        return build_install_command("pytorch", venv_dir=venv_dir, cuda_tag="cpu")
    py = venv_python(venv_dir)
    tags = build_cuda_fallback_chain(cuda_tag, driver_cuda=driver_cuda)
    pkgs = DEPENDENCY_GROUPS["pytorch"]["packages"]
    script = (
        "import subprocess, sys\n"
        f"tags = {json.dumps(tags)}\n"
        f"pkgs = {json.dumps(pkgs)}\n"
        "for tag in tags:\n"
        "    idx = f'https://download.pytorch.org/whl/{tag}'\n"
        "    print(f'Trying PyTorch CUDA index: {idx} ...', flush=True)\n"
        "    res = subprocess.run([sys.executable, '-m', 'pip', 'install', '--index-url', idx, *pkgs])\n"
        "    if res.returncode == 0:\n"
        "        try:\n"
        "            import torch\n"
        "            print(f'Installed torch {torch.__version__} (CUDA available: {torch.cuda.is_available()})', flush=True)\n"
        "        except Exception as exc:\n"
        "            print(f'Installed from {tag} (check note: {exc})', flush=True)\n"
        "        sys.exit(0)\n"
        "    print(f'No compatible torch+torchaudio wheels on {tag}, trying next compatible CUDA wheel...', flush=True)\n"
        "sys.exit(1)\n"
    )
    return [str(py), "-u", "-c", script]


def build_install_commands(
    group_key: str,
    venv_dir: Optional[Path] = None,
    cuda_tag: str = "cu128",
    force_reinstall: bool = False,
    driver_cuda: str = "",
) -> List[List[str]]:
    """Return ordered pip command(s) for a group; uninstalls mismatched torch/torchaudio first when switching."""
    py = venv_python(venv_dir)
    if group_key == "pytorch":
        inst = build_pytorch_smart_install_command(
            venv_dir=venv_dir,
            cuda_tag=cuda_tag,
            driver_cuda=driver_cuda,
        )
        if force_reinstall:
            return [[str(py), "-m", "pip", "uninstall", "-y", "torch", "torchaudio"], inst]
        return [inst]
    return [build_install_command(group_key, venv_dir=venv_dir, cuda_tag=cuda_tag)]


def create_venv(
    venv_dir: Optional[Path] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    system_site_packages: bool = False,
) -> Path:
    """Create the app-local .venv (optionally inheriting global/conda packages) and upgrade pip."""
    vd = Path(venv_dir) if venv_dir else get_venv_dir()
    base_py = find_base_python()
    if not base_py:
        raise RuntimeError("No base Python 3 interpreter found on PATH to create .venv")

    def _log(msg: str) -> None:
        if log_cb:
            log_cb(msg)

    _log(f"Creating virtual environment at {vd} using {base_py}...")
    venv_cmd = [base_py, "-m", "venv"]
    if system_site_packages:
        venv_cmd.append("--system-site-packages")
    venv_cmd.append(str(vd))
    subprocess.run(venv_cmd, check=True)
    py = venv_python(vd)
    _log("Upgrading pip, setuptools, and wheel inside .venv...")
    subprocess.run([str(py), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], check=True)
    return vd


def build_pipeline_env(
    venv_dir: Optional[Path] = None,
    app_root: Optional[Path] = None,
) -> dict:
    """Return environment dict with <app_root>/bin and .venv binaries on PATH + UTF-8."""
    root = Path(app_root) if app_root else get_app_root()
    vd = Path(venv_dir) if venv_dir else get_venv_dir(root)
    env = os.environ.copy()
    prefix_paths = [
        str(root / "bin"),
        str(vd / ("Scripts" if os.name == "nt" else "bin")),
    ]
    existing = env.get("PATH", "")
    env["PATH"] = os.pathsep.join(prefix_paths + ([existing] if existing else []))
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return env


def _extract_checkpoint_name(path_or_url: str) -> str:
    """Return the filename component from a relative path, Windows path, or URL."""
    cleaned = str(path_or_url or "").split("?", 1)[0].split("#", 1)[0].strip()
    if not cleaned:
        return ""
    cleaned = cleaned.replace("\\", "/").rstrip("/")
    return cleaned.rsplit("/", 1)[-1]


def _get_hf_hub_dir() -> Path:
    """Resolve the Hugging Face hub cache directory honoring standard env vars."""
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        val = os.environ.get(var, "").strip()
        if val:
            return Path(val).expanduser()
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "huggingface" / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _get_torch_hub_dir(override: Optional[Path] = None) -> Path:
    """Resolve the PyTorch hub directory honoring override, TORCH_HOME, and XDG_CACHE_HOME."""
    if override is not None and str(override).strip():
        return Path(override).expanduser()
    torch_home = os.environ.get("TORCH_HOME", "").strip()
    if torch_home:
        return Path(torch_home).expanduser() / "hub"
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "torch" / "hub"
    return Path.home() / ".cache" / "torch" / "hub"


def _find_squim_checkpoint(torch_hub: Path, squim_filename: str = "") -> Optional[Path]:
    """Recursively locate a cached torchaudio SQUIM_OBJECTIVE checkpoint file."""
    home = Path.home()
    raw_roots: List[Path] = []
    if torch_hub.parent != torch_hub:
        raw_roots.append(torch_hub.parent)
    raw_roots.extend(
        [
            torch_hub,
            home / ".cache" / "torch",
            home / ".cache" / "torchaudio",
        ]
    )
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        la_path = Path(local_app).expanduser()
        raw_roots.extend([la_path / "torch", la_path / "torchaudio"])

    resolved_dirs: List[Path] = []
    seen_resolved = set()
    for root in raw_roots:
        try:
            if not root.is_dir():
                continue
            res = root.resolve()
        except OSError:
            continue
        if res not in seen_resolved:
            seen_resolved.add(res)
            resolved_dirs.append(res)

    resolved_dirs.sort(key=lambda r: len(r.parts))
    scan_roots: List[Path] = []
    for cand in resolved_dirs:
        if any(cand.is_relative_to(parent) for parent in scan_roots):
            continue
        scan_roots.append(cand)

    target_name = _extract_checkpoint_name(squim_filename).lower()
    for root in scan_roots:
        try:
            for p in root.rglob("*"):
                try:
                    if not p.is_file():
                        continue
                    fname = p.name.lower()
                    if fname.endswith((".partial", ".tmp", ".lock")):
                        continue
                    if p.stat().st_size < 1_000_000:
                        continue
                    if target_name and fname == target_name:
                        return p
                    if "squim" in fname:
                        return p
                    if (
                        p.suffix.lower() in (".pth", ".pt", ".ckpt")
                        and "objective" in fname
                        and "dns" in fname
                    ):
                        return p
                except OSError:
                    continue
        except OSError:
            continue
    return None


def check_model_caches(
    venv_dir: Optional[Path] = None,
    torch_hub_dir: Optional[Path] = None,
    squim_filename: str = "",
) -> Dict[str, bool]:
    """Check whether required ML checkpoints exist in local user caches."""
    home = Path.home()
    panns_dir = home / "panns_data"
    hf_hub = _get_hf_hub_dir()
    torch_hub = _get_torch_hub_dir(torch_hub_dir)
    vd = Path(venv_dir) if venv_dir else get_venv_dir()

    def _has_hf_weights(repo_id: str, min_bytes: int = 10_000_000) -> bool:
        folder = hf_hub / ("models--" + repo_id.replace("/", "--"))
        if not folder.is_dir():
            return False
        for p in folder.rglob("*"):
            try:
                if p.is_file() and p.suffix in (".safetensors", ".bin") and p.stat().st_size >= min_bytes:
                    return True
            except OSError:
                continue
        return False

    panns_ok = (
        (panns_dir / "class_labels_indices.csv").is_file()
        and any(p.is_file() and p.stat().st_size >= PANNS_SED_MIN_BYTES for p in panns_dir.glob("*.pth"))
    )

    silero_ok = torch_hub.is_dir() and any(torch_hub.glob("*silero*"))
    if not silero_ok and vd.is_dir():
        silero_dirs = [vd / "Lib" / "site-packages" / "silero_vad" / "data"]
        lib_dir = vd / "lib"
        if lib_dir.is_dir():
            silero_dirs.extend(lib_dir.glob("python*/site-packages/silero_vad/data"))
        for sd in silero_dirs:
            if sd.is_dir() and any(
                (sd / fname).is_file() for fname in ("silero_vad.jit", "silero_vad.onnx")
            ):
                silero_ok = True
                break

    squim_ok = _find_squim_checkpoint(torch_hub, squim_filename=squim_filename) is not None

    nadi_base = home / ".cache" / "nadi26_ecapa_base"
    nadi_ok = (
        _has_hf_weights("NAMAA-Space/nadi26-adi20-ecapa-tdnn", min_bytes=1_000_000)
        and (nadi_base / "hyperparams.yaml").is_file()
        and any(p.is_file() and p.stat().st_size >= 1_000_000 for p in nadi_base.glob("*.ckpt"))
    )

    return {
        "panns": panns_ok,
        "silero_vad": silero_ok,
        "squim": squim_ok,
        "cohere_int4": _has_hf_weights("NAMAA-Space/cohere-transcribe-arabic-07-2026-int4", min_bytes=10_000_000),
        "audar_flash": _has_hf_weights("audarai/Audar-ASR-V1-Flash", min_bytes=10_000_000),
        "nadi_dialect": nadi_ok,
    }


def check_environment(
    venv_dir: Optional[Path] = None, app_root: Optional[Path] = None
) -> dict:
    """Inspect .venv, GPU, ffmpeg, all dependency groups, and model cache readiness."""
    root = Path(app_root) if app_root else get_app_root()
    vd = Path(venv_dir) if venv_dir else get_venv_dir(root)
    py = venv_python(vd)
    gpu = detect_gpu()
    ffmpeg_info = find_ffmpeg(venv_dir=vd, app_root=root)

    groups_status: Dict[str, dict] = {}
    for gk, gmeta in DEPENDENCY_GROUPS.items():
        groups_status[gk] = {
            "title": gmeta["title"],
            "ready": False,
            "missing": list(gmeta["imports"]),
        }

    torch_cuda_ready = False
    torch_version = ""
    torch_cuda_version = ""
    torch_error = ""
    torch_hub_dir = ""
    squim_path = ""
    if py.is_file():
        probe_payload = {gk: gmeta["imports"] for gk, gmeta in DEPENDENCY_GROUPS.items()}
        probe_code = (
            "import importlib.util, json\n"
            "from pathlib import Path\n"
            f"spec = {json.dumps(probe_payload)}\n"
            "res = {}\n"
            "for gk, mods in spec.items():\n"
            "    res[gk] = [m for m in mods if importlib.util.find_spec(m) is None]\n"
            "cuda_ok = False\n"
            "torch_ver = ''\n"
            "cuda_ver = ''\n"
            "gpu_name = ''\n"
            "gpu_vram = 0\n"
            "torch_err = ''\n"
            "torch_hub_dir = ''\n"
            "squim_path = ''\n"
            "if importlib.util.find_spec('torch') is not None:\n"
            "    try:\n"
            "        import torch\n"
            "        torch_ver = str(getattr(torch, '__version__', '') or '')\n"
            "        cuda_ver = str(getattr(getattr(torch, 'version', None), 'cuda', '') or '')\n"
            "        cuda_ok = bool(torch.cuda.is_available())\n"
            "        try:\n"
            "            torch_hub_dir = str(torch.hub.get_dir())\n"
            "        except Exception:\n"
            "            pass\n"
            "        if cuda_ok:\n"
            "            gpu_name = str(torch.cuda.get_device_name(0))\n"
            "            gpu_vram = int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024))\n"
            "    except Exception as exc:\n"
            "        torch_err = f'{type(exc).__name__}: {exc}'\n"
            "if importlib.util.find_spec('torchaudio') is not None:\n"
            "    try:\n"
            "        from torchaudio.pipelines import SQUIM_OBJECTIVE\n"
            "        sp = getattr(SQUIM_OBJECTIVE, '_path', '')\n"
            "        if isinstance(sp, (str, Path)) and str(sp):\n"
            "            squim_path = str(sp)\n"
            "        else:\n"
            "            for val in getattr(SQUIM_OBJECTIVE, '__dict__', {}).values():\n"
            "                if isinstance(val, str) and any(ext in val.lower() for ext in ('.pth', '.pt', '.ckpt', '.bin', '.safetensors')):\n"
            "                    squim_path = val\n"
            "                    break\n"
            "    except Exception:\n"
            "        pass\n"
            "payload = {\n"
            "    'missing': res, 'cuda_ok': cuda_ok, 'torch_ver': torch_ver,\n"
            "    'cuda_ver': cuda_ver, 'gpu_name': gpu_name, 'gpu_vram': gpu_vram,\n"
            "    'torch_err': torch_err, 'torch_hub_dir': torch_hub_dir, 'squim_path': squim_path,\n"
            "}\n"
            "print('__ENV_JSON__:' + json.dumps(payload))\n"
        )
        try:
            proc = subprocess.run(
                [str(py), "-c", probe_code],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode == 0 and proc.stdout:
                env_lines = [
                    ln[len("__ENV_JSON__:"):]
                    for ln in proc.stdout.splitlines()
                    if ln.startswith("__ENV_JSON__:")
                ]
                if env_lines:
                    parsed = json.loads(env_lines[-1])
                    torch_cuda_ready = bool(parsed.get("cuda_ok", False))
                    torch_version = str(parsed.get("torch_ver", "") or "")
                    torch_cuda_version = str(parsed.get("cuda_ver", "") or "")
                    torch_error = str(parsed.get("torch_err", "") or "")
                    torch_hub_dir = str(parsed.get("torch_hub_dir", "") or "")
                    squim_path = str(parsed.get("squim_path", "") or "")
                    if not gpu.get("has_nvidia") and torch_cuda_ready and parsed.get("gpu_name"):
                        drv_ver = parse_cuda_tag(torch_cuda_version)
                        tk_ver = parse_cuda_tag(str(gpu.get("toolkit_cuda", "")))
                        gpu = {
                            "has_nvidia": True,
                            "name": str(parsed["gpu_name"]),
                            "vram_mb": int(parsed.get("gpu_vram") or 0),
                            "gpus": [{"name": str(parsed["gpu_name"]), "vram_mb": int(parsed.get("gpu_vram") or 0)}],
                            "driver_cuda": torch_cuda_version,
                            "toolkit_cuda": str(gpu.get("toolkit_cuda", "")),
                            "recommended_cuda": pick_recommended_cuda(drv_ver, tk_ver),
                        }
                    for gk, miss in parsed.get("missing", {}).items():
                        if gk in groups_status:
                            groups_status[gk]["missing"] = miss
                            groups_status[gk]["ready"] = len(miss) == 0
        except Exception as exc:
            torch_error = f"{type(exc).__name__}: {exc}"

    models = check_model_caches(
        venv_dir=vd,
        torch_hub_dir=Path(torch_hub_dir) if torch_hub_dir else None,
        squim_filename=_extract_checkpoint_name(squim_path),
    )

    return {
        "app_root": str(root),
        "venv_dir": str(vd),
        "venv_exists": py.is_file(),
        "venv_python": str(py),
        "gpu": gpu,
        "torch_cuda_ready": torch_cuda_ready,
        "torch_version": torch_version,
        "torch_cuda_version": torch_cuda_version,
        "torch_error": torch_error,
        "ffmpeg": ffmpeg_info,
        "groups": groups_status,
        "models": models,
        "all_deps_ready": py.is_file() and all(g["ready"] for g in groups_status.values()),
        "all_models_cached": bool(models) and all(models.values()),
    }


def build_model_prefetch_script() -> str:
    """Return Python snippet executed in .venv to download only missing pipeline checkpoints."""
    return (
        "import sys, env_manager\n"
        "from pathlib import Path\n"
        "torch_hub_dir = None\n"
        "squim_fname = ''\n"
        "try:\n"
        "    import torch\n"
        "    torch_hub_dir = Path(torch.hub.get_dir())\n"
        "except Exception:\n"
        "    pass\n"
        "try:\n"
        "    from torchaudio.pipelines import SQUIM_OBJECTIVE\n"
        "    sp = getattr(SQUIM_OBJECTIVE, '_path', '')\n"
        "    if not isinstance(sp, (str, Path)) or not str(sp):\n"
        "        for val in getattr(SQUIM_OBJECTIVE, '__dict__', {}).values():\n"
        "            if isinstance(val, str) and any(ext in val.lower() for ext in ('.pth', '.pt', '.ckpt', '.bin', '.safetensors')):\n"
        "                sp = val\n"
        "                break\n"
        "    if sp:\n"
        "        squim_fname = env_manager._extract_checkpoint_name(str(sp))\n"
        "except Exception:\n"
        "    pass\n"
        "cached = env_manager.check_model_caches(torch_hub_dir=torch_hub_dir, squim_filename=squim_fname)\n"
        "failed = []\n"
        "print('1/6 Checking PANNs AudioSet CSV & SoundEventDetection checkpoint (~312 MB)...', flush=True)\n"
        "if cached.get('panns'):\n"
        "    print('  Already cached: panns', flush=True)\n"
        "    print('__MODEL_READY__:panns', flush=True)\n"
        "else:\n"
        "    print('__MODEL_DOWNLOADING__:panns', flush=True)\n"
        "    try:\n"
        "        panns_ckpt = env_manager.ensure_panns_assets(log_cb=lambda m: print(m, flush=True))\n"
        "        from panns_inference import SoundEventDetection\n"
        "        SoundEventDetection(checkpoint_path=str(panns_ckpt), device='cpu')\n"
        "        print('__MODEL_READY__:panns', flush=True)\n"
        "    except Exception as exc:\n"
        "        failed.append(f'panns: {exc}')\n"
        "        print(f'[ERROR] PANNs download failed: {exc}', flush=True)\n"
        "print('2/6 Checking Silero VAD...', flush=True)\n"
        "if cached.get('silero_vad'):\n"
        "    print('  Already cached: silero_vad', flush=True)\n"
        "    print('__MODEL_READY__:silero_vad', flush=True)\n"
        "else:\n"
        "    print('__MODEL_DOWNLOADING__:silero_vad', flush=True)\n"
        "    try:\n"
        "        from silero_vad import load_silero_vad\n"
        "        load_silero_vad()\n"
        "        print('__MODEL_READY__:silero_vad', flush=True)\n"
        "    except Exception as exc:\n"
        "        failed.append(f'silero_vad: {exc}')\n"
        "        print(f'[ERROR] Silero VAD download failed: {exc}', flush=True)\n"
        "print('3/6 Checking torchaudio SQUIM_OBJECTIVE...', flush=True)\n"
        "if cached.get('squim'):\n"
        "    print('  Already cached: squim', flush=True)\n"
        "    print('__MODEL_READY__:squim', flush=True)\n"
        "else:\n"
        "    print('__MODEL_DOWNLOADING__:squim', flush=True)\n"
        "    try:\n"
        "        from torchaudio.pipelines import SQUIM_OBJECTIVE\n"
        "        SQUIM_OBJECTIVE.get_model()\n"
        "        sq_file = env_manager._find_squim_checkpoint(env_manager._get_torch_hub_dir(torch_hub_dir), squim_filename=squim_fname)\n"
        "        if sq_file is not None:\n"
        "            print(f'  Cached SQUIM file: {sq_file}', flush=True)\n"
        "        else:\n"
        "            print(f'  Note: SQUIM loaded, cache file not matched in {env_manager._get_torch_hub_dir(torch_hub_dir)} (expected={squim_fname!r})', flush=True)\n"
        "        print('__MODEL_READY__:squim', flush=True)\n"
        "    except Exception as exc:\n"
        "        failed.append(f'squim: {exc}')\n"
        "        print(f'[ERROR] SQUIM download failed: {exc}', flush=True)\n"
        "print('4/6 Checking ASR-A checkpoint (Cohere INT4)...', flush=True)\n"
        "if cached.get('cohere_int4'):\n"
        "    print('  Already cached: cohere_int4', flush=True)\n"
        "    print('__MODEL_READY__:cohere_int4', flush=True)\n"
        "else:\n"
        "    print('__MODEL_DOWNLOADING__:cohere_int4', flush=True)\n"
        "    try:\n"
        "        from huggingface_hub import snapshot_download\n"
        "        snapshot_download('NAMAA-Space/cohere-transcribe-arabic-07-2026-int4')\n"
        "        print('__MODEL_READY__:cohere_int4', flush=True)\n"
        "    except Exception as exc:\n"
        "        failed.append(f'cohere_int4: {exc}')\n"
        "        print(f'[ERROR] Cohere INT4 download failed: {exc}', flush=True)\n"
        "print('5/6 Checking ASR-B checkpoint (Audar Flash)...', flush=True)\n"
        "if cached.get('audar_flash'):\n"
        "    print('  Already cached: audar_flash', flush=True)\n"
        "    print('__MODEL_READY__:audar_flash', flush=True)\n"
        "else:\n"
        "    print('__MODEL_DOWNLOADING__:audar_flash', flush=True)\n"
        "    try:\n"
        "        from huggingface_hub import snapshot_download\n"
        "        snapshot_download('audarai/Audar-ASR-V1-Flash')\n"
        "        print('__MODEL_READY__:audar_flash', flush=True)\n"
        "    except Exception as exc:\n"
        "        failed.append(f'audar_flash: {exc}')\n"
        "        print(f'[ERROR] Audar Flash download failed: {exc}', flush=True)\n"
        "print('6/6 Checking NADI-26 ADI-20 dialect tagger...', flush=True)\n"
        "if cached.get('nadi_dialect'):\n"
        "    print('  Already cached: nadi_dialect', flush=True)\n"
        "    print('__MODEL_READY__:nadi_dialect', flush=True)\n"
        "else:\n"
        "    print('__MODEL_DOWNLOADING__:nadi_dialect', flush=True)\n"
        "    try:\n"
        "        from dialect import Adi20DialectTagger\n"
        "        Adi20DialectTagger(device='cpu').unload()\n"
        "        print('__MODEL_READY__:nadi_dialect', flush=True)\n"
        "    except Exception as exc:\n"
        "        failed.append(f'nadi_dialect: {exc}')\n"
        "        print(f'[ERROR] Dialect tagger download failed: {exc}', flush=True)\n"
        "if failed:\n"
        "    print('FAILED MODELS: ' + '; '.join(failed), flush=True)\n"
        "    sys.exit(1)\n"
        "print('ALL MODELS CACHED SUCCESSFULLY', flush=True)\n"
    )
