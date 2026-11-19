# verify_audio.py
import json, sys, wave
from pathlib import Path
import numpy as np

def verify(folder):
    folder = Path(folder)
    wav = folder / "audio.wav"
    ok = True

    with wave.open(str(wav), "rb") as w:
        ch, sr, bits = w.getnchannels(), w.getframerate(), w.getsampwidth() * 8
        n = w.getnframes()
        raw = w.readframes(n)
    dur = n / sr

    def check(name, cond, detail):
        nonlocal ok
        print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}")
        ok &= cond

    check("sample rate", sr == 16000, f"{sr} Hz")
    check("channels", ch == 1, ch)
    check("bit depth", bits == 16, f"{bits}-bit")

    # duration vs video metadata
    meta = folder / "meta.json"
    if meta.exists():
        expected = json.loads(meta.read_text(encoding="utf-8"))["duration_sec"]
        check("duration matches video", abs(dur - expected) <= 2,
              f"wav {dur:.1f}s vs video {expected}s")

    # signal sanity (only meaningful for 16-bit mono)
    if bits == 16:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
        peak = float(np.abs(x).max())
        rms_db = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-10)
        clipped = float(np.mean(np.abs(x) > 0.999)) * 100
        check("not silent", rms_db > -60, f"RMS {rms_db:.1f} dBFS")
        check("not clipped", clipped < 0.1, f"{clipped:.3f}% of samples at full scale")
        print(f"       peak {peak:.2f}, duration {dur/60:.1f} min")

    print("\nRESULT:", "all checks passed" if ok else "some checks FAILED")

if __name__ == "__main__":
    verify(sys.argv[1])