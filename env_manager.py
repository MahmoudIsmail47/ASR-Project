# env_manager.py -- Bootstrap & manage app-local .venv, GPU/CUDA, ffmpeg, and model caches
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional

DEPENDENCY_GROUPS: Dict[str, dict] = {
    "pytorch": {
        "title": "PyTorch + TorchAudio (GPU/CPU)",
        "packages": ["torch>=2.1", "torchaudio>=2.1"],
        "imports": ["torch", "torchaudio"],
    },
    "core": {
        "title": "Core Audio, Plotting & yt-dlp",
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
            "transformers>=5.4.0",
            "accelerate>=1.0.0",
            "bitsandbytes>=0.43.0",
            "huggingface-hub>=0.26.0",
            "safetensors>=0.4.5",
            "sentencepiece>=0.2.0",
            "protobuf>=4.25.0",
            "qwen-asr",
            "jiwer>=3.0.4",
        ],
        "imports": ["transformers", "accelerate", "bitsandbytes", "huggingface_hub", "qwen_asr", "jiwer"],
    },
    "dialect": {
        "title": "Arabic Dialect Tagging (SpeechBrain)",
        "packages": ["speechbrain>=1.0.0"],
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


def find_base_python() -> Optional[str]:
    """Find a system Python executable suitable for creating .venv."""
    if not getattr(sys, "frozen", False):
        return sys.executable
    frozen_exe = str(Path(sys.executable).resolve())
    for cand in ("python3", "python", "py"):
        found = shutil.which(cand)
        if found and str(Path(found).resolve()) != frozen_exe:
            return found
    return None


def detect_gpu() -> dict:
    """Query nvidia-smi for GPU name, VRAM, and recommended PyTorch wheel tag."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            line = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            name = parts[0]
            vram_mb = 0
            if len(parts) > 1:
                digits = "".join(ch for ch in parts[1] if ch.isdigit())
                if digits:
                    vram_mb = int(digits)
            return {
                "has_nvidia": True,
                "name": name,
                "vram_mb": vram_mb,
                "recommended_cuda": "cu124",
            }
    except Exception:
        pass
    return {
        "has_nvidia": False,
        "name": "None (CPU only)",
        "vram_mb": 0,
        "recommended_cuda": "cpu",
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
    cuda_tag: str = "cu124",
) -> List[str]:
    """Build the pip install command for a dependency group inside .venv."""
    if group_key not in DEPENDENCY_GROUPS:
        raise KeyError(f"Unknown dependency group: {group_key}")
    py = venv_python(venv_dir)
    cmd = [str(py), "-m", "pip", "install", "--upgrade"]
    if group_key == "pytorch" and cuda_tag and cuda_tag != "cpu":
        cmd.extend(["--index-url", f"https://download.pytorch.org/whl/{cuda_tag}"])
    cmd.extend(DEPENDENCY_GROUPS[group_key]["packages"])
    return cmd


def create_venv(
    venv_dir: Optional[Path] = None,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Create the app-local .venv and upgrade pip."""
    vd = Path(venv_dir) if venv_dir else get_venv_dir()
    base_py = find_base_python()
    if not base_py:
        raise RuntimeError("No base Python 3 interpreter found on PATH to create .venv")

    def _log(msg: str) -> None:
        if log_cb:
            log_cb(msg)

    _log(f"Creating virtual environment at {vd} using {base_py}...")
    subprocess.run([base_py, "-m", "venv", str(vd)], check=True)
    py = venv_python(vd)
    _log("Upgrading pip, setuptools, and wheel inside .venv...")
    subprocess.run([str(py), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], check=True)
    return vd


def build_pipeline_env(
    venv_dir: Optional[Path] = None,
    app_root: Optional[Path] = None,
    hf_token: Optional[str] = None,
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
    if hf_token and hf_token.strip():
        env["HF_TOKEN"] = hf_token.strip()
    return env


def check_model_caches() -> Dict[str, bool]:
    """Check whether required ML checkpoints exist in local user caches."""
    home = Path.home()
    panns_dir = home / "panns_data"
    hf_hub = home / ".cache" / "huggingface" / "hub"
    torch_hub = home / ".cache" / "torch" / "hub"

    def _has_hf(repo_id: str) -> bool:
        folder = hf_hub / ("models--" + repo_id.replace("/", "--"))
        return folder.is_dir() and any(folder.rglob("*"))

    return {
        "panns": panns_dir.is_dir() and any(panns_dir.glob("*.pth")),
        "silero_vad": torch_hub.is_dir() and any(torch_hub.glob("*silero*")),
        "cohere_int4": _has_hf("NAMAA-Space/cohere-transcribe-arabic-07-2026-int4"),
        "audar_flash": _has_hf("audarai/Audar-ASR-V1-Flash"),
        "nadi_dialect": _has_hf("NAMAA-Space/nadi26-adi20-ecapa-tdnn")
        or (home / ".cache" / "nadi26_ecapa_base").is_dir(),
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
    models = check_model_caches()

    groups_status: Dict[str, dict] = {}
    for gk, gmeta in DEPENDENCY_GROUPS.items():
        groups_status[gk] = {
            "title": gmeta["title"],
            "ready": False,
            "missing": list(gmeta["imports"]),
        }

    torch_cuda_ready = False
    if py.is_file():
        probe_payload = {gk: gmeta["imports"] for gk, gmeta in DEPENDENCY_GROUPS.items()}
        probe_code = (
            "import importlib, json\n"
            f"spec = {json.dumps(probe_payload)}\n"
            "res = {}\n"
            "for gk, mods in spec.items():\n"
            "    miss = []\n"
            "    for m in mods:\n"
            "        try:\n"
            "            importlib.import_module(m)\n"
            "        except Exception:\n"
            "            miss.append(m)\n"
            "    res[gk] = miss\n"
            "cuda_ok = False\n"
            "try:\n"
            "    import torch\n"
            "    cuda_ok = bool(torch.cuda.is_available())\n"
            "except Exception:\n"
            "    pass\n"
            "print(json.dumps({'missing': res, 'cuda_ok': cuda_ok}))\n"
        )
        try:
            proc = subprocess.run(
                [str(py), "-c", probe_code],
                capture_output=True,
                text=True,
                timeout=25,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout.strip().splitlines()[-1])
                torch_cuda_ready = bool(parsed.get("cuda_ok", False))
                for gk, miss in parsed.get("missing", {}).items():
                    if gk in groups_status:
                        groups_status[gk]["missing"] = miss
                        groups_status[gk]["ready"] = len(miss) == 0
        except Exception:
            pass

    return {
        "app_root": str(root),
        "venv_dir": str(vd),
        "venv_exists": py.is_file(),
        "venv_python": str(py),
        "gpu": gpu,
        "torch_cuda_ready": torch_cuda_ready,
        "ffmpeg": ffmpeg_info,
        "groups": groups_status,
        "models": models,
        "all_deps_ready": py.is_file() and all(g["ready"] for g in groups_status.values()),
    }


def build_model_prefetch_script() -> str:
    """Return Python snippet executed in .venv to pre-download all pipeline checkpoints."""
    return (
        "print('1/5 Checking PANNs SoundEventDetection checkpoint...')\n"
        "from panns_inference import SoundEventDetection\n"
        "SoundEventDetection(checkpoint_path=None, device='cpu')\n"
        "print('2/5 Checking Silero VAD...')\n"
        "from silero_vad import load_silero_vad\n"
        "load_silero_vad()\n"
        "print('3/5 Checking torchaudio SQUIM_OBJECTIVE...')\n"
        "from torchaudio.pipelines import SQUIM_OBJECTIVE\n"
        "SQUIM_OBJECTIVE.get_model()\n"
        "print('4/5 Downloading ASR checkpoints (Cohere INT4 + Audar Flash)...')\n"
        "from huggingface_hub import snapshot_download\n"
        "snapshot_download('NAMAA-Space/cohere-transcribe-arabic-07-2026-int4')\n"
        "snapshot_download('audarai/Audar-ASR-V1-Flash')\n"
        "print('5/5 Downloading NADI-26 ADI-20 dialect tagger...')\n"
        "from dialect import Adi20DialectTagger\n"
        "Adi20DialectTagger(device='cpu').unload()\n"
        "print('ALL MODELS CACHED SUCCESSFULLY')\n"
    )
