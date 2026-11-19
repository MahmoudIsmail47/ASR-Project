# audio.py
import subprocess
import sys
from pathlib import Path
import soundfile as sf

def extract_audio(video_path, out_path=None):
    video_path = Path(video_path)
    out_path = Path(out_path) if out_path else video_path.with_name("audio.wav")
    cmd = ["ffmpeg", "-y", "-i", str(video_path), "-vn",
           "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(out_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("ffmpeg failed:\n" + result.stderr[-1000:])
    info = sf.info(str(out_path))
    assert info.samplerate == 16000 and info.channels == 1 and info.subtype == "PCM_16"
    return {"path": str(out_path), "duration_sec": round(info.duration, 2)}

if __name__ == "__main__":
    folder = Path(sys.argv[1])
    video = next(p for p in folder.glob("video.*") if p.suffix != ".json")
    print(extract_audio(video))