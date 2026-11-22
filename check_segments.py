# check_segments.py -- validate Step 4 and prepare evidence for the report
# usage: python check_segments.py data/VIDEO_ID/audio.wav [--export 20]
import argparse
import random
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

ap = argparse.ArgumentParser()
ap.add_argument("wav")
ap.add_argument("--export", type=int, default=0)
a = ap.parse_args()

stem = str(Path(a.wav).with_suffix(""))
seg = pd.read_csv(f"{stem}_segments.csv")
reg = pd.read_csv(f"{stem}_regions.csv")
tol, ok = 0.02, True


def check(name, cond, detail=""):
    global ok
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    ok &= bool(cond)


if seg.empty:
    check("segments exist", False, "(0 segments in CSV)")
    print("\nRESULT: some checks FAILED")
    sys.exit(1)

seg = seg.sort_values("start").reset_index(drop=True)
bad_len = seg[(seg.duration < 5 - tol) | (seg.duration > 15 + tol)]
check("all segments 5-15 s", len(bad_len) == 0, f"({len(bad_len)} outside)")
overlap = (seg.start.values[1:] < seg.end.values[:-1] - 1e-6).sum()
check("no overlaps", overlap == 0, f"({overlap} overlaps)")


def inside(r):
    ov = reg[(reg.end > r.start + tol) & (reg.start < r.end - tol)]
    if ov.empty:
        return False
    allowed = {r.label, "silence"}
    if not set(ov["label"]).issubset(allowed):
        return False
    return bool((ov["label"] == r.label).any())


bad_reg = (~seg.apply(inside, axis=1)).sum()
check("each segment aligns with regions of its own label", bad_reg == 0, f"({bad_reg} mismatched)")

seg_dir = Path(f"{stem}_segments")
if seg_dir.is_dir():
    miss = sum(not (seg_dir / f).is_file() for f in seg.file)
    check("all wav files exist", miss == 0, f"({miss} missing)")

print(
    f"\nsegments {len(seg)}, total {seg.duration.sum() / 60:.1f} min, "
    f"mean {seg.duration.mean():.1f} s, median {seg.duration.median():.1f} s, "
    f"min {seg.duration.min():.1f}, max {seg.duration.max():.1f}"
)
print(f"forced cuts (needs_check): {seg.needs_check.sum()} ({seg.needs_check.mean() * 100:.1f}%)")
edge_series = pd.concat([seg.start_edge, seg.end_edge], ignore_index=True)
edge_counts = edge_series[edge_series != "region"].value_counts()
if not edge_counts.empty:
    print("internal cut edges:\n" + edge_counts.to_string())
print(seg.label.value_counts().to_string())

plt.figure(figsize=(7, 4))
plt.hist(seg.duration, bins=np.arange(4.5, 15.6, 0.5), edgecolor="k")
plt.xlabel("segment length (s)")
plt.ylabel("count")
plt.tight_layout()
plt.savefig(f"{stem}_seg_hist.png", dpi=150)
print("saved", f"{stem}_seg_hist.png")

if a.export:  # 2 s clips around random start/end cuts: listen and count cuts inside a word
    out = Path(f"{stem}_cutcheck")
    out.mkdir(exist_ok=True)
    cuts = []
    for r in seg.itertuples():
        if r.start_edge != "region":
            cuts.append((r.seg_id, "start", float(r.start)))
        if r.end_edge != "region":
            cuts.append((r.seg_id, "end", float(r.end)))
    for sid, side, t in random.sample(cuts, min(a.export, len(cuts))):
        start_sample = max(0, int(round((t - 1.0) * 16000)))
        x, sr = sf.read(a.wav, start=start_sample, frames=32000, dtype="int16")
        cut_offset = t - start_sample / 16000.0
        sf.write(
            str(out / f"{sid}_{side}_{t:.2f}s_cut{cut_offset:.2f}s.wav"),
            x,
            sr,
            subtype="PCM_16",
        )
    print(f"exported clips to {out}  (cut offset is shown in each filename)")
print("\nRESULT:", "all checks passed" if ok else "some checks FAILED")
