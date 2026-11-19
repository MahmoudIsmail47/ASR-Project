# plot_check.py  -- usage: python plot_check.py data\VIDEO_ID\test10.wav 0 120
import sys
import numpy as np, pandas as pd, librosa
import matplotlib.pyplot as plt

wav, t0, span = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
stem = wav[:-4]
y, sr = librosa.load(wav, sr=16000, offset=t0, duration=span)
S = librosa.power_to_db(librosa.feature.melspectrogram(
    y=y, sr=sr, n_fft=1024, hop_length=160, n_mels=80, fmax=8000), ref=np.max)

d = np.load(stem + "_scores.npz")
i0, i1 = int(t0 * 100), int((t0 + span) * 100)
t = np.arange(i0, min(i1, len(d["sp"]))) / 100
regs = pd.read_csv(stem + "_regions.csv")
col = dict(speech="tab:blue", music="tab:orange", mixed="tab:purple", silence="tab:gray")

fig, ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True,
                       gridspec_kw=dict(height_ratios=[3, 2, 1]))
ax[0].imshow(S, origin="lower", aspect="auto", extent=[t0, t0 + span, 0, 8000], cmap="magma")
ax[0].set_ylabel("Hz")
ax[1].plot(t, d["sp"][i0:i0 + len(t)], label="P(speech)")
ax[1].plot(t, d["mu"][i0:i0 + len(t)], label="P(music)")
ax[1].axhline(0.4, ls="--", c="k", lw=0.5); ax[1].legend(loc="upper right")
for _, r in regs.iterrows():
    if r.end > t0 and r.start < t0 + span:
        ax[2].axvspan(max(r.start, t0), min(r.end, t0 + span), color=col[r.label], alpha=0.7)
        ax[2].text((max(r.start, t0) + min(r.end, t0 + span)) / 2, 0.5,
                   f"{r.label}\n{r.confidence:.2f}", ha="center", va="center", fontsize=8)
ax[2].set_yticks([]); ax[2].set_xlabel("time (s)")
plt.tight_layout(); plt.show()