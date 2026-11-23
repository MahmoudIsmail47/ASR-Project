# regions.py -- Step 3: speech / music / silence / mixed regions
import argparse
import sys
import time
from pathlib import Path
from typing import Optional
import librosa
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
import torch
from tqdm import tqdm

CLASSES = ["silence", "speech", "music", "mixed"]
REGION_COLS = ["region_id", "start", "end", "label", "confidence", "source"]
FPS = 100  # 10 ms frames
PARAMS = dict(
    t_sp=0.40,
    t_mu=0.40,
    t_sp_mixed=0.25,    # lower speech bar when music is active (background music depresses PANNs Speech)
    t_sp_low=0.20,
    t_mu_low=0.20,
    t_sing=0.30,        # Singing guard: keep vocals/singing as music, not mixed
    vad_mixed_boost=0.55,  # rescue talking-over-music when VAD is confident and PANNs sp >= 0.5*t_sp_mixed
    sil_db=None,        # None -> adaptive threshold from 95th energy percentile
    sil_drop_db=35.0,
    sil_db_min=-65.0,
    sil_db_max=-35.0,
    win_s=1.0,
    min_dur=1.5,
)


def default_device() -> str:
    """Use CUDA automatically when available, otherwise CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def compute_sil_db(db: np.ndarray, p: dict = PARAMS) -> float:
    """Compute fixed or adaptive per-video silence floor in dBFS."""
    if p.get("sil_db") is not None:
        return float(p["sil_db"])
    if len(db) == 0:
        return float(p.get("sil_db_min", -65.0))
    ref_db = float(np.percentile(db, 95))
    return float(np.clip(ref_db - p["sil_drop_db"], p["sil_db_min"], p["sil_db_max"]))


def _compute_silero_vad_mask(y: np.ndarray, n_frames: int) -> Optional[np.ndarray]:
    """Build a 100 FPS speech indicator mask with Silero VAD to rescue soft speech."""
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError:
        return None

    vad = load_silero_vad()
    ts = get_speech_timestamps(
        torch.from_numpy(y),
        vad,
        sampling_rate=16000,
        return_seconds=True,
        threshold=0.35,
        min_speech_duration_ms=100,
        min_silence_duration_ms=100,
        speech_pad_ms=30,
    )
    mask = np.zeros(n_frames, dtype=np.float32)
    for t in ts:
        i0 = max(0, int(round(t["start"] * FPS)))
        i1 = min(n_frames, int(round(t["end"] * FPS)))
        if i1 > i0:
            mask[i0:i1] = 1.0
    return mask


def compute_scores(wav, device: Optional[str] = None, chunk_s: int = 30, ctx_s: int = 2):
    """Run PANNs SED (Speech, Music, Singing), frame energy, and Silero VAD mask."""
    import env_manager

    ckpt_path = env_manager.ensure_panns_assets()
    from panns_inference import SoundEventDetection, labels

    device = device or default_device()
    wav = Path(wav)
    part = wav.with_name(wav.stem + "_partial.npz")

    y, _ = librosa.load(str(wav), sr=16000, mono=True)
    dur = len(y) / 16000.0

    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=160)[0]
    db = 20.0 * np.log10(rms + 1e-8)

    sed = SoundEventDetection(checkpoint_path=str(ckpt_path), device=device)
    SP, MU = labels.index("Speech"), labels.index("Music")
    SG = labels.index("Singing") if "Singing" in labels else None

    n16, ctx = chunk_s * 16000, ctx_s * 16000
    n_chunks = int(np.ceil(len(y) / n16))
    sp_l, mu_l, sg_l, done = [], [], [], 0
    if part.is_file():
        d = np.load(part)
        sp_prev = d["sp"]
        mu_prev = d["mu"]
        sg_prev = d["sg"] if "sg" in d.files else np.zeros_like(sp_prev)
        sp_l, mu_l, sg_l, done = [sp_prev], [mu_prev], [sg_prev], int(d["done"])
        print(f"resuming from chunk {done}/{n_chunks}")

    t0 = time.time()
    for k in tqdm(range(done, n_chunks), desc="PANNs", initial=done, total=n_chunks):
        i = k * n16
        s0, e0 = max(0, i - ctx), min(len(y), i + n16 + ctx)
        c16 = y[s0:e0]
        c32 = librosa.resample(c16, orig_sr=16000, target_sr=32000)
        if len(c32) < 32000:  # PANNs CNN requires >= 1 s
            c32 = np.pad(c32, (0, 32000 - len(c32)))
        out = sed.inference(c32[None, :])[0]  # (frames, 527)

        lead = int(round((i - s0) / 160))
        nfr = int(round((min(len(y), i + n16) - i) / 160))
        need = lead + nfr
        if len(out) < need:
            out = np.pad(out, ((0, need - len(out)), (0, 0)), mode="edge")
        sp_l.append(out[lead:need, SP])
        mu_l.append(out[lead:need, MU])
        sg_l.append(out[lead:need, SG] if SG is not None else np.zeros(nfr, dtype=np.float32))

        if (k + 1) % 10 == 0 or k == n_chunks - 1:
            sp_cat = np.concatenate(sp_l)
            mu_cat = np.concatenate(mu_l)
            sg_cat = np.concatenate(sg_l)
            np.savez(part, sp=sp_cat, mu=mu_cat, sg=sg_cat, done=k + 1)
            sp_l, mu_l, sg_l = [sp_cat], [mu_cat], [sg_cat]

    sp = np.concatenate(sp_l) if sp_l else np.zeros(0, dtype=np.float32)
    mu = np.concatenate(mu_l) if mu_l else np.zeros(0, dtype=np.float32)
    sg = np.concatenate(sg_l) if sg_l else np.zeros(0, dtype=np.float32)
    n = min(len(sp), len(mu), len(sg), len(db))

    expected = int(dur * FPS)
    print(
        f"frames: {n}, expected about {expected}, audio {dur / 60:.1f} min, "
        f"took {(time.time() - t0) / 60:.1f} min (device={device})"
    )
    assert abs(n - expected) < 200, "frame count does not match duration, timestamps would drift"

    vad = _compute_silero_vad_mask(y, n)
    part.unlink(missing_ok=True)
    return sp[:n], mu[:n], db[:n], sg[:n], vad


def classify_frames(
    sp: np.ndarray,
    mu: np.ndarray,
    db: np.ndarray,
    sg: Optional[np.ndarray] = None,
    vad: Optional[np.ndarray] = None,
    p: dict = PARAMS,
):
    """Smooth continuous signals first, then assign class IDs and probability-based confidence."""
    n = len(sp)
    sil_thr = compute_sil_db(db, p)
    if n == 0:
        return np.zeros(0, dtype=int), np.zeros((0, 4), dtype=np.float32), sil_thr

    sp = np.asarray(sp, dtype=np.float32)
    mu = np.asarray(mu, dtype=np.float32)
    db = np.asarray(db, dtype=np.float32)
    sg_arr = np.zeros_like(sp) if sg is None else np.asarray(sg, dtype=np.float32)

    win = max(1, int(round(p["win_s"] * FPS)))
    sp_s = uniform_filter1d(sp, size=win, mode="nearest")
    mu_s = uniform_filter1d(mu, size=win, mode="nearest")
    db_s = uniform_filter1d(db, size=win, mode="nearest")
    sg_s = uniform_filter1d(sg_arr, size=win, mode="nearest")
    vad_s = (
        uniform_filter1d(np.asarray(vad, dtype=np.float32), size=win, mode="nearest")
        if vad is not None
        else None
    )

    # Singing often activates PANNs Speech+Music together; treat strong singing as music, not mixed
    is_sing = (sg_s >= p["t_sing"]) & ((mu_s >= p["t_mu"] * 0.5) | (sg_s >= sp_s))
    t_sp_mixed = float(p.get("t_sp_mixed", p["t_sp"]))
    vad_mixed_boost = float(p.get("vad_mixed_boost", 0.55))
    if vad_s is not None:
        eff_sp = np.where((mu_s < p["t_mu"]) & (~is_sing), np.maximum(sp_s, 0.8 * vad_s), sp_s)
        # Background music depresses PANNs Speech; rescue with Silero VAD only when Speech > 0.5*t_sp_mixed
        eff_sp = np.where(
            (mu_s >= p["t_mu"]) & (~is_sing) & (sp_s >= 0.5 * t_sp_mixed),
            np.maximum(eff_sp, vad_mixed_boost * vad_s),
            eff_sp,
        )
    else:
        eff_sp = sp_s

    ids = np.zeros(n, dtype=int)
    is_sil_energy = db_s < sil_thr
    sp_thr = np.where(mu_s >= p["t_mu"], t_sp_mixed, p["t_sp"])
    is_sp = (eff_sp >= sp_thr) & (~is_sing) & (~is_sil_energy)
    is_mu = ((mu_s >= p["t_mu"]) | is_sing) & (~is_sil_energy)

    ids[is_sp & (~is_mu)] = 1  # speech
    ids[(~is_sp) & is_mu] = 2  # music
    ids[is_sp & is_mu] = 3     # mixed

    # Rescue uncertain non-silent frames instead of dropping loud speech/music into silence
    uncertain = (~is_sil_energy) & (~is_sp) & (~is_mu)
    rescue = uncertain & ((eff_sp >= p["t_sp_low"]) | (mu_s >= p["t_mu_low"]))
    ids[rescue & (eff_sp >= mu_s)] = 1
    ids[rescue & (eff_sp < mu_s)] = 2

    scores = np.zeros((n, 4), dtype=np.float32)
    sil_conf_e = np.clip(0.5 + (sil_thr - db_s) / 20.0, 0.5, 1.0) * (1.0 - np.maximum(eff_sp, mu_s))
    sil_conf_q = (1.0 - eff_sp) * (1.0 - mu_s)
    scores[:, 0] = np.clip(np.where(is_sil_energy, sil_conf_e, sil_conf_q), 0.0, 1.0)
    scores[:, 1] = np.clip(eff_sp * (1.0 - mu_s), 0.0, 1.0)
    mu_eff = np.maximum(mu_s, np.where(is_sing, sg_s, 0.0))
    sp_pen = np.where(is_sing, 0.0, eff_sp)
    scores[:, 2] = np.clip(mu_eff * (1.0 - sp_pen), 0.0, 1.0)
    scores[:, 3] = np.clip(np.minimum(eff_sp, mu_s), 0.0, 1.0)
    return ids, scores, sil_thr


def to_regions(ids: np.ndarray, scores: np.ndarray, min_dur: float):
    """Run-length encode frame labels and merge short regions into the best-matching neighbor."""
    if len(ids) == 0:
        return []

    regs, s = [], 0
    for i in range(1, len(ids) + 1):
        if i == len(ids) or ids[i] != ids[s]:
            regs.append([int(ids[s]), s, i])
            s = i

    while len(regs) > 1:
        short = [k for k, r in enumerate(regs) if (r[2] - r[1]) / FPS < min_dur]
        if not short:
            break
        k = min(short, key=lambda idx: regs[idx][2] - regs[idx][1])
        rs, re = regs[k][1], regs[k][2]
        nb = [j for j in (k - 1, k + 1) if 0 <= j < len(regs)]
        j = max(
            nb,
            key=lambda idx: (float(scores[rs:re, regs[idx][0]].mean()), regs[idx][2] - regs[idx][1]),
        )
        regs[j][1] = min(regs[j][1], rs)
        regs[j][2] = max(regs[j][2], re)
        regs.pop(k)

        merged = [regs[0]]
        for r in regs[1:]:
            if r[0] == merged[-1][0]:
                merged[-1][2] = r[2]
            else:
                merged.append(r)
        regs = merged
    return regs


def build_regions(
    sp: np.ndarray,
    mu: np.ndarray,
    db: np.ndarray,
    sg: Optional[np.ndarray] = None,
    vad: Optional[np.ndarray] = None,
    p: dict = PARAMS,
) -> pd.DataFrame:
    """Segment frame scores into labeled regions with calibrated probability confidence."""
    ids, scores, _ = classify_frames(sp, mu, db, sg=sg, vad=vad, p=p)
    regs = to_regions(ids, scores, p["min_dur"])
    rows = []
    for i, (l, s, e) in enumerate(regs):
        frame_match = float(np.mean(ids[s:e] == l))
        conf = float(np.clip(scores[s:e, l].mean() * (0.5 + 0.5 * frame_match), 0.0, 1.0))
        rows.append(
            dict(
                region_id=i,
                start=round(s / FPS, 2),
                end=round(e / FPS, 2),
                label=CLASSES[l],
                confidence=round(conf, 3),
                source="auto",
            )
        )
    return pd.DataFrame(rows, columns=REGION_COLS)


def summarize(df: pd.DataFrame, db: np.ndarray, sil_db: Optional[float] = None) -> None:
    """Print energy distribution, adaptive threshold, class totals, and review hints."""
    if len(db) > 0:
        print(
            "\nenergy dB percentiles (5, 25, 50, 75, 95):",
            np.round(np.percentile(db, [5, 25, 50, 75, 95]), 1),
        )
    if sil_db is not None:
        print(f"silence threshold used: {sil_db:.1f} dBFS")

    if df.empty:
        print("\nregions: 0 (empty)")
        return

    df = df.copy()
    df["dur"] = df.end - df.start
    tot = df.groupby("label")["dur"].sum() / 60.0
    print("\nminutes per label:\n", tot.round(1).to_string())
    print("regions:", len(df), "| mean confidence:", round(float(df.confidence.mean()), 3))
    print("\nlowest-confidence regions (check these first):")
    print(
        df.nsmallest(10, "confidence")[["region_id", "start", "end", "label", "confidence"]]
        .to_string(index=False)
    )
    print("\nlongest regions (a long music/silence region may hide missed speech):")
    print(
        df.nlargest(5, "dur")[["region_id", "start", "end", "label", "dur"]]
        .to_string(index=False)
    )


def run(wav, device: Optional[str] = None, force: bool = False, params: Optional[dict] = None) -> pd.DataFrame:
    """Compute or load cached frame scores, build regions CSV, and print summary."""
    p = {**PARAMS, **(params or {})}
    wav = Path(wav)
    cache = wav.with_name(wav.stem + "_scores.npz")
    if cache.is_file() and not force:
        d = np.load(cache)
        sp, mu, db = d["sp"], d["mu"], d["db"]
        sg = d["sg"] if "sg" in d.files else np.zeros_like(sp)
        vad = d["vad"] if "vad" in d.files else None
    else:
        sp, mu, db, sg, vad = compute_scores(wav, device=device)
        save_kw = dict(sp=sp, mu=mu, db=db, sg=sg)
        if vad is not None:
            save_kw["vad"] = vad
        np.savez(cache, **save_kw)

    sil_thr = compute_sil_db(db, p)
    df = build_regions(sp, mu, db, sg=sg, vad=vad, p=p)
    out = wav.with_name(wav.stem + "_regions.csv")
    df.to_csv(out, index=False)
    summarize(df, db, sil_db=sil_thr)
    print("\nwritten:", out)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Label speech/music/silence/mixed regions (Step 3)")
    ap.add_argument("wav", help="Path to 16 kHz mono WAV")
    ap.add_argument("device", nargs="?", default=None, help="cuda or cpu (auto-detected if omitted)")
    ap.add_argument("--force", action="store_true", help="Recompute scores even if cache exists")
    ap.add_argument("--t-sp", type=float, default=None, help="Speech probability threshold")
    ap.add_argument("--t-mu", type=float, default=None, help="Music probability threshold")
    ap.add_argument("--t-sp-mixed", type=float, default=None, help="Speech threshold during background music")
    ap.add_argument("--t-sing", type=float, default=None, help="Singing probability guard threshold")
    ap.add_argument("--min-dur", type=float, default=None, help="Minimum region duration (s)")
    args = ap.parse_args()
    cli_params = {}
    if args.t_sp is not None:
        cli_params["t_sp"] = args.t_sp
    if args.t_mu is not None:
        cli_params["t_mu"] = args.t_mu
    if args.t_sp_mixed is not None:
        cli_params["t_sp_mixed"] = args.t_sp_mixed
    if args.t_sing is not None:
        cli_params["t_sing"] = args.t_sing
    if args.min_dur is not None:
        cli_params["min_dur"] = args.min_dur
    run(args.wav, device=args.device, force=args.force, params=cli_params or None)
