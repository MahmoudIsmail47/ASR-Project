# regions.py  -- Step 3: speech / music / silence / mixed regions
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
from scipy.ndimage import uniform_filter1d
import time
from tqdm import tqdm


CLASSES = ["silence", "speech", "music", "mixed"]
FPS = 100                      # 10 ms frames
PARAMS = dict(t_sp=0.4, t_mu=0.4, sil_db=-55.0, win_s=1.0, min_dur=1.5)

def compute_scores(wav, device="cuda", chunk_s=30, ctx_s=2):
    """Slow part. Resumable: saves progress every 10 chunks."""
    from panns_inference import SoundEventDetection, labels
    wav = Path(wav)
    part = wav.with_name(wav.stem + "_partial.npz")

    y, _ = librosa.load(str(wav), sr=16000, mono=True)       # 1 h = ~230 MB, fine
    dur = len(y) / 16000

    # energy (fast, always recomputed)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=160)[0]
    db = 20 * np.log10(rms + 1e-8)

    sed = SoundEventDetection(checkpoint_path=None, device=device)
    SP, MU = labels.index("Speech"), labels.index("Music")

    n16, ctx = chunk_s * 16000, ctx_s * 16000
    n_chunks = int(np.ceil(len(y) / n16))
    sp_l, mu_l, done = [], [], 0
    if part.exists():                                         # resume
        d = np.load(part)
        sp_l, mu_l, done = [d["sp"]], [d["mu"]], int(d["done"])
        print(f"resuming from chunk {done}/{n_chunks}")

    t0 = time.time()
    for k in tqdm(range(done, n_chunks), desc="PANNs", initial=done, total=n_chunks):
        i = k * n16
        s0, e0 = max(0, i - ctx), min(len(y), i + n16 + ctx)  # chunk plus context
        c16 = y[s0:e0]
        c32 = librosa.resample(c16, orig_sr=16000, target_sr=32000)
        if len(c32) < 32000:                                  # model needs >= 1 s
            c32 = np.pad(c32, (0, 32000 - len(c32)))
        out = sed.inference(c32[None, :])[0]                  # (frames, 527)

        lead = int(round((i - s0) / 160))                     # frames of left context to drop
        nfr = int(round((min(len(y), i + n16) - i) / 160))    # frames this chunk really owns
        need = lead + nfr
        if len(out) < need:                                   # guard against a short output
            out = np.pad(out, ((0, need - len(out)), (0, 0)), mode="edge")
        sp_l.append(out[lead:need, SP]); mu_l.append(out[lead:need, MU])

        if (k + 1) % 10 == 0 or k == n_chunks - 1:            # checkpoint
            np.savez(part, sp=np.concatenate(sp_l), mu=np.concatenate(mu_l), done=k + 1)
            sp_l, mu_l = [np.concatenate(sp_l)], [np.concatenate(mu_l)]

    sp, mu = np.concatenate(sp_l), np.concatenate(mu_l)
    n = min(len(sp), len(mu), len(db))

    # Change 4: frame-rate sanity check
    expected = int(dur * FPS)
    print(f"frames: {n}, expected about {expected}, audio {dur/60:.1f} min, "
          f"took {(time.time()-t0)/60:.1f} min")
    assert abs(n - expected) < 200, "frame count does not match duration, timestamps would drift"

    part.unlink(missing_ok=True)                              # done, remove the checkpoint
    return sp[:n], mu[:n], db[:n]


def summarize(df, db):
    # Change 5: energy percentiles (use them to choose sil_db)
    print("\nenergy dB percentiles (5, 25, 50, 75, 95):",
          np.round(np.percentile(db, [5, 25, 50, 75, 95]), 1))

    # Change 6: totals and review hints
    df = df.copy(); df["dur"] = df.end - df.start
    tot = df.groupby("label")["dur"].sum() / 60
    print("\nminutes per label:\n", tot.round(1).to_string())
    print("regions:", len(df), "| mean confidence:", round(df.confidence.mean(), 3))
    print("\nlowest-confidence regions (check these first):")
    print(df.nsmallest(10, "confidence")[["region_id", "start", "end", "label", "confidence"]]
          .to_string(index=False))
    print("\nlongest regions (a long music/silence region may hide missed speech):")
    print(df.nlargest(5, "dur")[["region_id", "start", "end", "label", "dur"]]
          .to_string(index=False))


def run(wav, device="cuda", force=False):
    wav = Path(wav)
    cache = wav.with_name(wav.stem + "_scores.npz")
    if cache.exists() and not force:
        d = np.load(cache); sp, mu, db = d["sp"], d["mu"], d["db"]
    else:
        sp, mu, db = compute_scores(wav, device)
        np.savez(cache, sp=sp, mu=mu, db=db)
    df = build_regions(sp, mu, db)
    out = wav.with_name(wav.stem + "_regions.csv")
    df.to_csv(out, index=False)
    summarize(df, db)
    print("\nwritten:", out)
    return df

def label_frames(sp, mu, db, p):
    ids = np.zeros(len(sp), dtype=int)                   # 0 = silence
    is_sp, is_mu = sp >= p["t_sp"], mu >= p["t_mu"]
    ids[is_sp & ~is_mu] = 1                              # speech
    ids[~is_sp & is_mu] = 2                              # music
    ids[is_sp & is_mu] = 3                               # mixed
    ids[db < p["sil_db"]] = 0                            # too quiet -> silence
    return ids


def smooth(ids, win_s):
    onehot = np.eye(4)[ids]
    votes = uniform_filter1d(onehot, size=max(1, int(win_s * FPS)), axis=0, mode="nearest")
    return votes.argmax(1), votes


def to_regions(ids, min_dur):
    regs, s = [], 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or ids[i] != ids[s]:
            regs.append([int(ids[s]), s, i]); s = i
    while len(regs) > 1:
        short = [k for k, r in enumerate(regs) if (r[2] - r[1]) / FPS < min_dur]
        if not short:
            break
        k = min(short, key=lambda k: regs[k][2] - regs[k][1])
        nb = [j for j in (k - 1, k + 1) if 0 <= j < len(regs)]
        j = max(nb, key=lambda j: regs[j][2] - regs[j][1])
        regs[j][1] = min(regs[j][1], regs[k][1]); regs[j][2] = max(regs[j][2], regs[k][2])
        regs.pop(k)
        merged = [regs[0]]
        for r in regs[1:]:
            if r[0] == merged[-1][0]: merged[-1][2] = r[2]
            else: merged.append(r)
        regs = merged
    return regs


def build_regions(sp, mu, db, p=PARAMS):
    ids = label_frames(sp, mu, db, p)
    ids, votes = smooth(ids, p["win_s"])
    regs = to_regions(ids, p["min_dur"])
    rows = [dict(region_id=i, start=round(s / FPS, 2), end=round(e / FPS, 2),
                 label=CLASSES[l], confidence=round(float(votes[s:e, l].mean()), 3),
                 source="auto") for i, (l, s, e) in enumerate(regs)]
    return pd.DataFrame(rows)


def run(wav, device="cpu", force=False):
    wav = Path(wav)
    cache = wav.with_name(wav.stem + "_scores.npz")
    if cache.exists() and not force:
        d = np.load(cache); sp, mu, db = d["sp"], d["mu"], d["db"]
    else:
        sp, mu, db = compute_scores(wav, device)
        np.savez(cache, sp=sp, mu=mu, db=db)
    df = build_regions(sp, mu, db)
    out = wav.with_name(wav.stem + "_regions.csv")
    df.to_csv(out, index=False)
    print(df.groupby("label").apply(lambda g: (g.end - g.start).sum()).round(1).to_string())
    print("regions:", len(df), "->", out)
    return df


if __name__ == "__main__":
    run(sys.argv[1], device=sys.argv[2] if len(sys.argv) > 2 else "cpu")