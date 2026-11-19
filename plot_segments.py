# plot_segments.py -- usage: python plot_segments.py data\VIDEO_ID\audio.wav 120 60
#                    (start second, seconds to show)
import sys
from pathlib import Path
import numpy as np, pandas as pd, librosa
import matplotlib.pyplot as plt

wav, t0, span = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
stem = str(Path(wav).with_suffix(""))
seg = pd.read_csv(f"{stem}_segments.csv")
y, sr = librosa.load(wav, sr=16000, offset=t0, duration=span)
S = librosa.power_to_db(librosa.feature.melspectrogram(
    y=y, sr=sr, n_fft=1024, hop_length=160, n_mels=80, fmax=8000), ref=np.max)

fig, ax = plt.subplots(2, 1, figsize=(15, 6), sharex=True)
ax[0].plot(t0 + np.arange(len(y)) / sr, y, lw=0.4)
ax[1].imshow(S, origin="lower", aspect="auto", extent=[t0, t0 + span, 0, 8000], cmap="magma")
col = {"pause": "limegreen", "forced": "red", "region": "gray"}
for r in seg.itertuples():
    if r.end < t0 or r.start > t0 + span:
        continue
    for t, edge in ((r.start, r.start_edge), (r.end, r.end_edge)):
        for a_ in ax:
            a_.axvline(t, color=col[edge], lw=1.3)
    ax[0].axvspan(r.start, r.end, color="tab:blue" if r.Index % 2 == 0 else "tab:cyan", alpha=0.12)
    ax[0].text((max(r.start, t0) + min(r.end, t0 + span)) / 2, ax[0].get_ylim()[1] * 0.85,
               f"{r.seg_id[-5:]}\n{r.duration:.1f}s", ha="center", fontsize=7)
ax[0].set_xlim(t0, t0 + span); ax[1].set_xlabel("time (s)")
plt.tight_layout(); plt.show()