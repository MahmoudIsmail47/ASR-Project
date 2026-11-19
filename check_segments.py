# check_segments.py -- validate Step 4 and prepare evidence for the report
# usage: python check_segments.py data\VIDEO_ID\audio.wav [--export 20]
import argparse, random
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("wav"); ap.add_argument("--export", type=int, default=0)
a = ap.parse_args()
stem = str(Path(a.wav).with_suffix(""))
seg = pd.read_csv(f"{stem}_segments.csv").sort_values("start").reset_index(drop=True)
reg = pd.read_csv(f"{stem}_regions.csv")
tol, ok = 0.02, True

def check(name, cond, detail=""):
    global ok
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}"); ok &= bool(cond)

bad_len = seg[(seg.duration < 5 - tol) | (seg.duration > 15 + tol)]
check("all segments 5-15 s", len(bad_len) == 0, f"({len(bad_len)} outside)")
overlap = (seg.start.values[1:] < seg.end.values[:-1] - 1e-6).sum()
check("no overlaps", overlap == 0, f"({overlap} overlaps)")

def inside(r):
    m = reg[(reg.start <= r.start + tol) & (reg.end >= r.end - tol) & (reg.label == r.label)]
    return len(m) > 0
bad_reg = (~seg.apply(inside, axis=1)).sum()
check("each segment inside a region of its own label", bad_reg == 0, f"({bad_reg} outside)")

seg_dir = Path(f"{stem}_segments")
if seg_dir.exists():
    miss = sum(not (seg_dir / f).exists() for f in seg.file)
    check("all wav files exist", miss == 0, f"({miss} missing)")

print(f"\nsegments {len(seg)}, total {seg.duration.sum() / 60:.1f} min, "
      f"mean {seg.duration.mean():.1f} s, median {seg.duration.median():.1f} s, "
      f"min {seg.duration.min():.1f}, max {seg.duration.max():.1f}")
print(f"forced cuts (needs_check): {seg.needs_check.sum()} ({seg.needs_check.mean() * 100:.1f}%)")
print(seg.label.value_counts().to_string())

plt.figure(figsize=(7, 4))
plt.hist(seg.duration, bins=np.arange(4.5, 15.6, 0.5), edgecolor="k")
plt.xlabel("segment length (s)"); plt.ylabel("count"); plt.tight_layout()
plt.savefig(f"{stem}_seg_hist.png", dpi=150); print("saved", f"{stem}_seg_hist.png")

if a.export:     # 2 s clips around random cuts: listen and count cuts that fall inside a word
    out = Path(f"{stem}_cutcheck"); out.mkdir(exist_ok=True)
    cuts = [(r.seg_id, "end", r.end) for r in seg.itertuples() if r.end_edge != "region"]
    for sid, side, t in random.sample(cuts, min(a.export, len(cuts))):
        x, sr = sf.read(a.wav, start=max(0, int((t - 1) * 16000)), frames=32000, dtype="int16")
        sf.write(str(out / f"{sid}_{side}_{t:.2f}s.wav"), x, sr, subtype="PCM_16")
    print(f"exported clips to {out}  (the cut is at 1.0 s in each clip)")
print("\nRESULT:", "all checks passed" if ok else "some checks FAILED")