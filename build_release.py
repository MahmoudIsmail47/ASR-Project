# build_release.py -- Build a thin standalone desktop release via PyInstaller
# Bundles the PySide6 GUI + pipeline scripts; heavy ML packages live in app-local .venv
# managed by the Setup & Dependencies tab on first launch.
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_FILES = [
    "download.py",
    "audio.py",
    "verify_audio.py",
    "regions.py",
    "segment.py",
    "snr.py",
    "asr.py",
    "dialect.py",
    "env_manager.py",
    "project_state.py",
    "requirements.txt",
    "README.md",
]


def build() -> None:
    sep = ";" if os.name == "nt" else ":"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name",
        "ASRCorpusStudio",
        "--exclude-module",
        "torch",
        "--exclude-module",
        "torchaudio",
        "--exclude-module",
        "transformers",
        "--exclude-module",
        "librosa",
        "--exclude-module",
        "matplotlib",
    ]
    for fn in DATA_FILES:
        fp = ROOT / fn
        if fp.is_file():
            cmd.extend(["--add-data", f"{fp}{sep}."])
    cmd.append(str(ROOT / "app.py"))

    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    print("\nRelease bundle built at:", ROOT / "dist" / "ASRCorpusStudio")


if __name__ == "__main__":
    build()
