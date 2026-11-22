# verify_audio.py -- verify Step 2 audio WAV format, duration, and signal health
import json
import sys
import wave
from pathlib import Path
import numpy as np


def verify(folder) -> bool:
    """Validate audio.wav format, duration against meta.json, and clipping/silence."""
    target = Path(folder)
    wav = target if target.is_file() else target / "audio.wav"
    if not wav.is_file():
        print(f"[FAIL] audio file exists: missing {wav}")
        print("\nRESULT: some checks FAILED")
        return False

    ok = True

    def check(name, cond, detail):
        nonlocal ok
        print(f"[{'PASS' if cond else 'FAIL'}] {name}: {detail}")
        ok &= bool(cond)

    sum_sq = 0.0
    max_abs = 0.0
    clipped_count = 0
    total_samples = 0

    with wave.open(str(wav), "rb") as w:
        ch, sr, bits = w.getnchannels(), w.getframerate(), w.getsampwidth() * 8
        n = w.getnframes()
        dur = n / sr if sr else 0.0

        check("sample rate", sr == 16000, f"{sr} Hz")
        check("channels", ch == 1, ch)
        check("bit depth", bits == 16, f"{bits}-bit")

        meta = wav.parent / "meta.json"
        if meta.is_file():
            expected = json.loads(meta.read_text(encoding="utf-8")).get("duration_sec")
            if expected is not None:
                check(
                    "duration matches video",
                    abs(dur - float(expected)) <= 2,
                    f"wav {dur:.1f}s vs video {expected}s",
                )
            else:
                print("[SKIP] duration matches video: duration_sec not set in meta.json")

        if bits == 16 and n > 0:
            chunk_frames = 1_600_000  # stream in 100 s chunks at 16 kHz
            while True:
                raw = w.readframes(chunk_frames)
                if not raw:
                    break
                x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if x.size == 0:
                    break
                total_samples += x.size
                max_abs = max(max_abs, float(np.abs(x).max()))
                sum_sq += float(np.dot(x, x))
                clipped_count += int(np.sum(np.abs(x) > 0.999))

    if bits == 16 and total_samples > 0:
        rms_db = 20.0 * np.log10(np.sqrt(sum_sq / total_samples) + 1e-10)
        clipped = (clipped_count / total_samples) * 100.0
        check("not silent", rms_db > -60, f"RMS {rms_db:.1f} dBFS")
        check("not clipped", clipped < 0.1, f"{clipped:.3f}% of samples at full scale")
        print(f"       peak {max_abs:.2f}, duration {dur / 60:.1f} min")
    elif bits == 16:
        check("not silent", False, "empty audio (0 samples)")

    print("\nRESULT:", "all checks passed" if ok else "some checks FAILED")
    return bool(ok)


if __name__ == "__main__":
    sys.exit(0 if verify(sys.argv[1]) else 1)
