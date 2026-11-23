# audio.py -- Step 2: extract 16 kHz mono 16-bit PCM WAV via ffmpeg
import json
import subprocess
import sys
from pathlib import Path
import soundfile as sf

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".flv", ".ts", ".wmv"}


def find_video(folder: Path) -> Path:
    """Resolve the downloaded video inside a video folder without picking sidecars."""
    folder = Path(folder)
    meta_path = folder / "meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        vp = meta.get("video_path")
        if vp:
            p = Path(vp)
            if p.is_file():
                return p
            rel = folder / p.name
            if rel.is_file():
                return rel

    candidates = [
        p for p in folder.glob("video.*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ]
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    any_vid = [
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ]
    if any_vid:
        any_vid.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return any_vid[0]

    raise FileNotFoundError(f"No video file found in {folder}")


def extract_audio(video_path, out_path=None) -> dict:
    """Extract 16 kHz mono 16-bit PCM WAV from video_path using ffmpeg."""
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    out_path = Path(out_path) if out_path else video_path.with_name("audio.wav")
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path), "-vn",
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + result.stderr[-1000:])

    info = sf.info(str(out_path))
    assert info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16"
    return {"path": str(out_path), "duration_sec": round(info.duration, 2)}


if __name__ == "__main__":
    target = Path(sys.argv[1])
    video = target if target.is_file() else find_video(target)
    print(extract_audio(video))
