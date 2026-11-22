# plot_check.py -- usage: python plot_check.py data/VIDEO_ID/test10.wav 0 120
import sys
from pathlib import Path
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

wav, t0, span = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
stem = str(Path(wav).with_suffix(""))
y, sr = librosa.load(wav, sr=16000, offset=t0, duration=span)
S = librosa.power_to_db(
    librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=160, n_mels=80, fmax=8000),
    ref=np.max,
)

d = np.load(stem + "_scores.npz")
i0, i1 = int(t0 * 100), int((t0 + span) * 100)
t = np.arange(i0, min(i1, len(d["sp"]))) / 100.0
regs = pd.read_csv(stem + "_regions.csv")
col = dict(speech="tab:blue", music="tab:orange", mixed="tab:purple", silence="tab:gray")

fig, ax = plt.subplots(3, 1, figsize=(14, 8), sharex=True, gridspec_kw=dict(height_ratios=[3, 2, 1]))
x_coords = t0 + librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=160)
librosa.display.specshow(
    S, sr=sr, hop_length=160, x_coords=x_coords,
    x_axis="time", y_axis="mel", fmax=8000, cmap="magma", ax=ax[0],
)
ax[0].set_xlim(t0, t0 + span)
ax[0].set_ylabel("Hz (mel)")

ax[1].plot(t, d["sp"][i0 : i0 + len(t)], label="P(speech)")
ax[1].plot(t, d["mu"][i0 : i0 + len(t)], label="P(music)")
if "sg" in d.files:
    ax[1].plot(t, d["sg"][i0 : i0 + len(t)], ls="--", alpha=0.8, label="P(singing)")
ax[1].axhline(0.4, ls="--", c="k", lw=0.5)
ax[1].legend(loc="upper right")

for _, r in regs.iterrows():
    if r.end > t0 and r.start < t0 + span:
        s_clamped, e_clamped = max(r.start, t0), min(r.end, t0 + span)
        ax[2].axvspan(s_clamped, e_clamped, color=col.get(r.label, "tab:gray"), alpha=0.7)
        ax[2].text(
            (s_clamped + e_clamped) / 2.0,
            0.5,
            f"{r.label}\n{r.confidence:.2f}",
            ha="center",
            va="center",
            fontsize=8,
        )
ax[2].set_yticks([])
ax[2].set_xlabel("time (s)")
plt.tight_layout()
plt.show()
