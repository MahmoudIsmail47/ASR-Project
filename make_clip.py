# make_clip.py  -- cut a time range out of a WAV file
# usage: python make_clip.py data\VIDEO_ID\audio.wav 720 600
#        (input, start in seconds, duration in seconds)
import sys
from pathlib import Path
import soundfile as sf

def make_clip(wav_path, start_s=0.0, dur_s=600.0, out_path=None):
    wav_path = Path(wav_path)
    info = sf.info(str(wav_path))
    sr = info.samplerate

    start = int(start_s * sr)
    if start >= info.frames:
        raise ValueError(f"start {start_s}s is beyond the end ({info.duration:.1f}s)")
    frames = int(dur_s * sr)                      # soundfile stops at the end of file if too long

    # read only the requested part, without loading the whole file
    audio, _ = sf.read(str(wav_path), start=start, frames=frames, dtype="int16")

    out_path = Path(out_path) if out_path else wav_path.with_name(
        f"clip_{int(start_s)}_{int(dur_s)}.wav")
    sf.write(str(out_path), audio, sr, subtype="PCM_16")

    out = sf.info(str(out_path))
    print(f"wrote {out_path}")
    print(f"  {out.samplerate} Hz, {out.channels} ch, {out.subtype}, {out.duration:.1f} s")
    return out_path

if __name__ == "__main__":
    wav = sys.argv[1]
    start = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    dur = float(sys.argv[3]) if len(sys.argv) > 3 else 600.0
    make_clip(wav, start, dur)