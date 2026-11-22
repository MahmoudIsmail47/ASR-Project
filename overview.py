# overview.py -- usage: python overview.py data/VIDEO_ID/audio.wav
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

stem = str(Path(sys.argv[1]).with_suffix(""))
d = np.load(stem + "_scores.npz")
regs = pd.read_csv(stem + "_regions.csv")
col = dict(speech="tab:blue", music="tab:orange", mixed="tab:purple", silence="tab:gray")

k = 100  # average over 1 s so an hour plots quickly
n = len(d["sp"]) // k * k
if n == 0:
    print("Audio too short (< 1 s) for 1 s overview plot")
    sys.exit(0)

t = np.arange(n // k) / 60.0  # minutes
sp = d["sp"][:n].reshape(-1, k).mean(1)
mu = d["mu"][:n].reshape(-1, k).mean(1)

fig, ax = plt.subplots(2, 1, figsize=(15, 5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
ax[0].plot(t, sp, lw=0.6, label="P(speech)")
ax[0].plot(t, mu, lw=0.6, label="P(music)")
ax[0].axhline(0.4, ls="--", c="k", lw=0.5)
ax[0].legend()
for _, r in regs.iterrows():
    ax[1].axvspan(r.start / 60.0, r.end / 60.0, color=col.get(r.label, "tab:gray"), alpha=0.8)
ax[1].set_yticks([])
ax[1].set_xlabel("minutes")
plt.tight_layout()
plt.savefig(stem + "_overview.png", dpi=150)
plt.show()
