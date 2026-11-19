# overview.py  -- usage: python overview.py data\VIDEO_ID\audio.wav
import sys
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

stem = sys.argv[1][:-4]
d = np.load(stem + "_scores.npz")
regs = pd.read_csv(stem + "_regions.csv")
col = dict(speech="tab:blue", music="tab:orange", mixed="tab:purple", silence="tab:gray")

k = 100                                         # average over 1 s so an hour plots quickly
n = len(d["sp"]) // k * k
t = np.arange(n // k) / 60                      # minutes
sp = d["sp"][:n].reshape(-1, k).mean(1); mu = d["mu"][:n].reshape(-1, k).mean(1)

fig, ax = plt.subplots(2, 1, figsize=(15, 5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
ax[0].plot(t, sp, lw=0.6, label="P(speech)"); ax[0].plot(t, mu, lw=0.6, label="P(music)")
ax[0].axhline(0.4, ls="--", c="k", lw=0.5); ax[0].legend()
for _, r in regs.iterrows():
    ax[1].axvspan(r.start / 60, r.end / 60, color=col[r.label], alpha=0.8)
ax[1].set_yticks([]); ax[1].set_xlabel("minutes")
plt.tight_layout(); plt.savefig(stem + "_overview.png", dpi=150); plt.show()