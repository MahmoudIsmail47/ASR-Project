# snr.py -- Step 5: Segment SNR estimation (VAD-Energy + WADA-SNR + torchaudio SQUIM)
# usage: python snr.py data/VIDEO_ID/audio.wav [--threshold 20.0] [--no-squim] [--export-border 20]
import argparse
import math
import random
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

SR = 16000
FPS = 100  # 10 ms frame rate matching regions.py and segment.py

P = dict(
    threshold_db=20.0,
    frame_len=400,         # 25 ms analysis window
    hop_len=160,           # 10 ms hop (100 FPS)
    vad_speech_thr=0.45,   # Silero VAD threshold for speech frames
    vad_noise_thr=0.30,    # stricter threshold so speech tails do not enter noise frames
    guard_ms=50,           # expand active regions by +/-50 ms when finding noise frames
    min_noise_frames=15,   # require >=150 ms of pause frames inside segment/context
    context_pad_s=5.0,     # local search window around pause-starved segments (s)
    snr_min_db=-10.0,
    snr_max_db=60.0,
    combine_cap_db=40.0,   # cap WADA/Energy saturation before blending & averaging
    disagree_spread_db=8.0,
)

SNR_COLS = [
    "snr_energy_db",
    "snr_energy_source",
    "snr_wada_db",
    "snr_squim_db",
    "squim_stoi",
    "squim_pesq",
    "snr_combined_db",
    "snr_label",
    "snr_disagree",
    "snr_source",
]

# Precomputed exact WADA-SNR lookup table for Gamma(alpha=0.4) speech + Gaussian noise
# (Kim & Stern, Interspeech 2008), verified via singularity-free numerical quadrature.
WADA_DB_VALS = np.array(
    [-20, -18, -16, -14, -12, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10,
     12, 14, 16, 18, 20, 25, 30, 35, 40, 50, 60, 80, 100],
    dtype=np.float64,
)
WADA_G_VALS = np.array(
    [0.409433, 0.409496, 0.409642, 0.409972, 0.410685, 0.412146, 0.414968,
     0.420065, 0.428652, 0.442126, 0.461836, 0.488794, 0.523422, 0.565433,
     0.613880, 0.667345, 0.724190, 0.782784, 0.841670, 0.899653, 0.955824,
     1.084657, 1.194064, 1.284208, 1.357265, 1.462844, 1.529975, 1.599243, 1.626839],
    dtype=np.float64,
)


def default_device() -> str:
    """Use CUDA automatically when available, otherwise CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def frame_powers(x: np.ndarray, frame_len: int = 400, hop_len: int = 160) -> np.ndarray:
    """Compute short-time mean-square power per 10 ms frame."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) == 0:
        return np.zeros(0, dtype=np.float32)
    n_frames = max(1, (len(x) + hop_len - 1) // hop_len)
    half = frame_len // 2
    powers = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        c = i * hop_len
        seg = x[max(0, c - half) : min(len(x), c + half)]
        if len(seg) > 0:
            powers[i] = float(np.dot(seg, seg) / len(seg))
    return powers


def _vad_masks(
    x: np.ndarray, vad, n_frames: int, p: dict
) -> Tuple[np.ndarray, np.ndarray]:
    """Build boolean speech and guarded-pause frame masks using Silero VAD."""
    from silero_vad import get_speech_timestamps

    t_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32))
    ts_sp = get_speech_timestamps(
        t_tensor,
        vad,
        sampling_rate=SR,
        return_seconds=True,
        threshold=p["vad_speech_thr"],
        min_speech_duration_ms=80,
        min_silence_duration_ms=80,
        speech_pad_ms=20,
    )
    speech_mask = np.zeros(n_frames, dtype=bool)
    for t in ts_sp:
        i0 = max(0, int(round(t["start"] * FPS)))
        i1 = min(n_frames, int(round(t["end"] * FPS)))
        if i1 > i0:
            speech_mask[i0:i1] = True

    ts_act = get_speech_timestamps(
        t_tensor,
        vad,
        sampling_rate=SR,
        return_seconds=True,
        threshold=p["vad_noise_thr"],
        min_speech_duration_ms=60,
        min_silence_duration_ms=60,
        speech_pad_ms=0,
    )
    guard_frames = int(round(p["guard_ms"] / 10.0))
    active_mask = np.zeros(n_frames, dtype=bool)
    for t in ts_act:
        i0 = max(0, int(round(t["start"] * FPS)) - guard_frames)
        i1 = min(n_frames, int(round(t["end"] * FPS)) + guard_frames)
        if i1 > i0:
            active_mask[i0:i1] = True

    noise_mask = ~active_mask
    return speech_mask, noise_mask


def _context_window(
    seg_start: float,
    seg_end: float,
    total_dur: float,
    reg_bounds: Optional[Tuple[float, float]],
    pad_s: float,
) -> Tuple[float, float]:
    ctx_s = max(0.0, seg_start - pad_s)
    ctx_e = min(total_dur, seg_end + pad_s)
    if reg_bounds is not None:
        ctx_s = max(ctx_s, float(reg_bounds[0]))
        ctx_e = min(ctx_e, float(reg_bounds[1]))
    return ctx_s, ctx_e


def compute_energy_snr(
    x: np.ndarray,
    vad=None,
    full_wav: Optional[np.ndarray] = None,
    seg_start: Optional[float] = None,
    seg_end: Optional[float] = None,
    reg_bounds: Optional[Tuple[float, float]] = None,
    scores_npz=None,
    p: dict = P,
) -> Tuple[float, str]:
    """Estimate power-subtracted SNR (dB) via Silero VAD speech vs. pause frames."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) == 0 or float(np.abs(x).max()) < 1e-7:
        return float(p["snr_min_db"]), "silent"

    powers = frame_powers(x, p["frame_len"], p["hop_len"])
    n_frames = len(powers)

    speech_mask, noise_mask = (
        _vad_masks(x, vad, n_frames, p) if vad is not None else (None, None)
    )

    if speech_mask is not None and int(np.sum(speech_mask)) >= 5:
        p_speech_tot = float(np.mean(powers[speech_mask]))
    else:
        med = float(np.median(powers))
        hi = powers >= med
        p_speech_tot = float(np.mean(powers[hi])) if int(np.sum(hi)) > 0 else float(np.mean(powers))

    p_noise: Optional[float] = None
    source: Optional[str] = None

    # Tier 1: pauses directly inside the segment
    if (
        noise_mask is not None
        and int(np.sum(noise_mask)) >= p["min_noise_frames"]
        and (speech_mask is None or int(np.sum(speech_mask)) >= 5)
    ):
        p_noise = float(np.median(powers[noise_mask]))
        source = "segment_vad"

    # Tier 2a: nearby pause frames in the same region of the full WAV
    if (
        p_noise is None
        and vad is not None
        and full_wav is not None
        and seg_start is not None
        and seg_end is not None
    ):
        ctx_s, ctx_e = _context_window(
            seg_start, seg_end, len(full_wav) / float(SR), reg_bounds, p["context_pad_s"]
        )
        i0, i1 = int(round(ctx_s * SR)), int(round(ctx_e * SR))
        if i1 - i0 >= p["frame_len"]:
            x_ctx = np.asarray(full_wav[i0:i1], dtype=np.float32)
            p_ctx = frame_powers(x_ctx, p["frame_len"], p["hop_len"])
            _, ctx_noise = _vad_masks(x_ctx, vad, len(p_ctx), p)
            if int(np.sum(ctx_noise)) >= p["min_noise_frames"]:
                p_noise = float(np.median(p_ctx[ctx_noise]))
                source = "context_vad"

    # Tier 2b: nearby non-speech frames from Step 3 audio_scores.npz
    if (
        p_noise is None
        and scores_npz is not None
        and seg_start is not None
        and seg_end is not None
    ):
        has_key = (lambda k: k in scores_npz.files) if hasattr(scores_npz, "files") else (lambda k: k in scores_npz)
        if has_key("db"):
            db_arr = scores_npz["db"]
            ctx_s, ctx_e = _context_window(
                seg_start, seg_end, len(db_arr) / float(FPS), reg_bounds, p["context_pad_s"]
            )
            f0 = max(0, int(round(ctx_s * FPS)))
            f1 = min(len(db_arr), int(round(ctx_e * FPS)))
            sub_db = np.asarray(db_arr[f0:f1], dtype=np.float64)
            if len(sub_db) > 0:
                if has_key("vad"):
                    sub_vad = np.asarray(scores_npz["vad"][f0:f1], dtype=np.float32)
                    quiet_db = sub_db[sub_vad == 0]
                else:
                    thr25 = float(np.percentile(sub_db, 25))
                    quiet_db = sub_db[sub_db <= thr25]
                if len(quiet_db) >= p["min_noise_frames"]:
                    p_noise = float(10.0 ** (float(np.median(quiet_db)) / 10.0))
                    source = "context_scores"

    # Tier 3: last-resort low-percentile floor inside the segment
    if p_noise is None:
        p_noise = float(np.percentile(powers, 5))
        source = "percentile_fallback"

    p_sig = max(p_speech_tot - p_noise, 1e-12)
    p_noise_safe = max(p_noise, 1e-12)
    snr_db = float(np.clip(10.0 * np.log10(p_sig / p_noise_safe), p["snr_min_db"], p["snr_max_db"]))
    return round(snr_db, 2), source


def compute_wada_snr(x: np.ndarray, p: dict = P) -> float:
    """Estimate blind SNR (dB) using WADA-SNR (Kim & Stern, Interspeech 2008)."""
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) < 160:
        return float(p["snr_min_db"])
    arr = arr - float(np.mean(arr))
    peak = float(np.abs(arr).max())
    if peak < 1e-8:
        return float(p["snr_min_db"])
    arr = arr / peak
    abs_x = np.maximum(np.abs(arr), 1e-10)
    g = float(np.log(np.mean(abs_x)) - np.mean(np.log(abs_x)))
    snr_db = float(np.interp(g, WADA_G_VALS, WADA_DB_VALS))
    return round(snr_db, 2)


def load_squim(device: Optional[str] = None):
    """Load torchaudio SQUIM_OBJECTIVE model; return (None, device) if unavailable."""
    dev = device or default_device()
    try:
        from torchaudio.pipelines import SQUIM_OBJECTIVE

        model = SQUIM_OBJECTIVE.get_model().to(dev)
        model.eval()
        return model, dev
    except Exception as exc:
        print(f"[WARN] SQUIM unavailable ({exc}); continuing with Energy + WADA only")
        return None, dev


def compute_squim_metrics(
    x: np.ndarray, squim_model, device: str = "cpu"
) -> Tuple[float, float, float]:
    """Predict non-intrusive (SI-SDR dB, STOI, PESQ) using torchaudio SQUIM."""
    if squim_model is None:
        return (float("nan"), float("nan"), float("nan"))

    arr = np.asarray(x, dtype=np.float32)
    if len(arr) < 1600 or float(np.abs(arr).max()) < 1e-7:
        return (-10.0, 0.0, 1.0)

    wf = torch.from_numpy(arr[None, :])
    if hasattr(wf, "to"):
        wf = wf.to(device)
    with torch.no_grad():
        stoi_t, pesq_t, si_sdr_t = squim_model(wf)
    return (
        round(float(si_sdr_t[0].item()), 2),
        round(float(stoi_t[0].item()), 3),
        round(float(pesq_t[0].item()), 3),
    )


def combine_snr(
    snr_energy_db: float,
    energy_source: str,
    snr_wada_db: float,
    snr_squim_db: float,
    label: str = "speech",
    threshold_db: float = 20.0,
    p: dict = P,
) -> dict:
    """Combine SNR estimators into snr_combined_db, clean/noisy label, and disagreement flag."""
    lo, cap = float(p["snr_min_db"]), float(p["combine_cap_db"])
    e_cap = float(np.clip(snr_energy_db, lo, cap))
    w_cap = float(np.clip(snr_wada_db, lo, cap))
    has_squim = not (snr_squim_db is None or math.isnan(float(snr_squim_db)))
    is_fallback = energy_source == "percentile_fallback"
    is_mixed = label == "mixed"

    if has_squim:
        s_cap = float(np.clip(snr_squim_db, lo, cap))
        if is_mixed:
            w_e, w_w, w_s = (0.15, 0.15, 0.70) if is_fallback else (0.35, 0.15, 0.50)
        else:
            w_e, w_w, w_s = (0.15, 0.35, 0.50) if is_fallback else (0.35, 0.25, 0.40)
        combined = w_e * e_cap + w_w * w_cap + w_s * s_cap
        snr_source = "energy+wada+squim"
        vals = [e_cap, w_cap, s_cap]
    else:
        if is_mixed:
            w_e, w_w = (0.40, 0.60) if is_fallback else (0.70, 0.30)
        else:
            w_e, w_w = (0.30, 0.70) if is_fallback else (0.60, 0.40)
        combined = w_e * e_cap + w_w * w_cap
        snr_source = "energy+wada"
        vals = [e_cap, w_cap]

    snr_label = "clean" if combined >= threshold_db else "noisy"
    has_clean = any(v >= threshold_db for v in vals)
    has_noisy = any(v < threshold_db for v in vals)
    spread = max(vals) - min(vals)
    snr_disagree = bool(has_clean and has_noisy and spread >= p["disagree_spread_db"])

    return dict(
        snr_combined_db=round(combined, 2),
        snr_label=snr_label,
        snr_disagree=snr_disagree,
        snr_source=snr_source,
    )


def score_segment(
    x_seg: np.ndarray,
    label: str = "speech",
    vad=None,
    squim_model=None,
    device: str = "cpu",
    full_wav: Optional[np.ndarray] = None,
    seg_start: Optional[float] = None,
    seg_end: Optional[float] = None,
    reg_bounds: Optional[Tuple[float, float]] = None,
    scores_npz=None,
    threshold_db: float = 20.0,
    p: dict = P,
) -> dict:
    """Run all Step 5 SNR estimators on a single audio segment."""
    e_db, e_src = compute_energy_snr(
        x_seg,
        vad=vad,
        full_wav=full_wav,
        seg_start=seg_start,
        seg_end=seg_end,
        reg_bounds=reg_bounds,
        scores_npz=scores_npz,
        p=p,
    )
    w_db = compute_wada_snr(x_seg, p=p)
    s_db, stoi_v, pesq_v = compute_squim_metrics(x_seg, squim_model, device=device)
    comb = combine_snr(e_db, e_src, w_db, s_db, label=label, threshold_db=threshold_db, p=p)
    return dict(
        snr_energy_db=e_db,
        snr_energy_source=e_src,
        snr_wada_db=w_db,
        snr_squim_db=s_db,
        squim_stoi=stoi_v,
        squim_pesq=pesq_v,
        **comb,
    )


def relabel_threshold(snr_df_or_csv, threshold_db: float, p: dict = P) -> pd.DataFrame:
    """Recompute combined score, clean/noisy label, and disagreement at a new threshold."""
    is_path = isinstance(snr_df_or_csv, (str, Path))
    df = pd.read_csv(snr_df_or_csv) if is_path else snr_df_or_csv.copy()
    if df.empty:
        if is_path:
            df.to_csv(snr_df_or_csv, index=False)
        return df

    upd = [
        combine_snr(
            float(r.snr_energy_db),
            str(r.snr_energy_source),
            float(r.snr_wada_db),
            float(r.snr_squim_db),
            label=str(getattr(r, "label", "speech")),
            threshold_db=threshold_db,
            p=p,
        )
        for r in df.itertuples()
    ]
    for col in ("snr_combined_db", "snr_label", "snr_disagree", "snr_source"):
        df[col] = [u[col] for u in upd]

    if is_path:
        df.to_csv(snr_df_or_csv, index=False)
    return df


def plot_snr_histograms(df: pd.DataFrame, out_path, threshold_db: float = 20.0) -> None:
    """Plot speech vs. mixed SNR histograms for Energy, WADA, SQUIM, and Combined."""
    if df.empty:
        return
    import matplotlib.pyplot as plt

    specs = [
        ("snr_energy_db", "VAD-Energy SNR (dB)"),
        ("snr_wada_db", "WADA-SNR (dB)"),
        ("snr_squim_db", "SQUIM SI-SDR (dB)"),
        ("snr_combined_db", "Combined SNR (dB)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    bins = np.arange(-10, 46, 2.5)
    sp_mask = df["label"] == "speech"
    mx_mask = df["label"] == "mixed"

    for ax, (col, title) in zip(axes.flat, specs):
        vals = df[col].dropna()
        if vals.empty:
            ax.text(0.5, 0.5, "Not run / N/A", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(title)
            continue
        v_sp = np.clip(df.loc[sp_mask, col].dropna().values, -10, 45)
        v_mx = np.clip(df.loc[mx_mask, col].dropna().values, -10, 45)
        if len(v_sp) > 0:
            ax.hist(v_sp, bins=bins, alpha=0.65, label=f"speech (n={len(v_sp)})", edgecolor="k")
        if len(v_mx) > 0:
            ax.hist(v_mx, bins=bins, alpha=0.65, label=f"mixed (n={len(v_mx)})", edgecolor="k")
        ax.axvline(threshold_db, color="red", ls="--", lw=1.4, label=f"thr={threshold_db:.1f} dB")
        ax.set_title(title)
        ax.set_xlabel("dB (clipped to [-10, 45])")
        ax.set_ylabel("segments")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=150)
    plt.close(fig)
    print("saved", out_path)


def export_threshold_samples(
    wav,
    snr_df: pd.DataFrame,
    out_dir,
    threshold_db: float = 20.0,
    band_db: float = 5.0,
    n_samples: int = 20,
) -> Path:
    """Export borderline and method-disagreement segments for ear-check threshold tuning."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if snr_df.empty:
        return out_dir / "border_samples.csv"

    df = snr_df.copy()
    df["dist_thr"] = (df["snr_combined_db"] - threshold_db).abs()
    border = df[df["dist_thr"] <= band_db].sort_values("dist_thr")
    disagree = df[(df["snr_disagree"] == True) & (df["dist_thr"] > band_db)]  # noqa: E712

    rng = random.Random(42)
    half = max(1, n_samples // 2)
    pick_border = border.head(half).to_dict("records")
    dis_records = disagree.to_dict("records")
    if len(dis_records) > n_samples - len(pick_border):
        pick_dis = rng.sample(dis_records, n_samples - len(pick_border))
    else:
        pick_dis = dis_records

    picked = pick_border + pick_dis
    if len(picked) < n_samples:
        seen = {r["seg_id"] for r in picked}
        rest = [r for r in border.to_dict("records") if r["seg_id"] not in seen]
        picked.extend(rest[: n_samples - len(picked)])

    full_wav, sr = sf.read(str(wav), dtype="int16")
    assert sr == SR, f"expected {SR} Hz WAV, got {sr}"

    manifest = []
    for r in picked:
        s_i = max(0, int(round(float(r["start"]) * SR)))
        e_i = min(len(full_wav), int(round(float(r["end"]) * SR)))
        clip_name = (
            f"{r['seg_id']}_comb{r['snr_combined_db']:.1f}"
            f"_E{r['snr_energy_db']:.1f}_W{r['snr_wada_db']:.1f}"
            f"_S{r['snr_squim_db']:.1f}.wav"
        )
        sf.write(str(out_dir / clip_name), full_wav[s_i:e_i], SR, subtype="PCM_16")
        row = dict(r)
        row["export_file"] = clip_name
        row["human_clean_or_noisy"] = ""
        manifest.append(row)

    manifest_path = out_dir / "border_samples.csv"
    cols = list(snr_df.columns) + ["export_file", "human_clean_or_noisy"]
    pd.DataFrame(manifest, columns=cols).to_csv(manifest_path, index=False)
    print(f"exported {len(manifest)} threshold check clips to {out_dir}")
    return manifest_path


def _print_summary(df: pd.DataFrame, threshold_db: float) -> None:
    if df.empty:
        print("\nsnr: 0 segments (empty)")
        return
    clean_pct = float((df["snr_label"] == "clean").mean() * 100.0)
    dis_pct = float(df["snr_disagree"].mean() * 100.0)
    print(f"\nsegments scored: {len(df)} | threshold: {threshold_db:.1f} dB")
    print(f"clean: {clean_pct:.1f}% | noisy: {100.0 - clean_pct:.1f}% | method disagree: {dis_pct:.1f}%")
    for col, name in [
        ("snr_energy_db", "Energy  "),
        ("snr_wada_db", "WADA    "),
        ("snr_squim_db", "SQUIM   "),
        ("snr_combined_db", "Combined"),
    ]:
        vals = df[col].dropna()
        if not vals.empty:
            print(f"  {name}: mean {vals.mean():5.1f} dB | median {vals.median():5.1f} dB")
    print("\nmean Combined SNR by region label:\n" + df.groupby("label")["snr_combined_db"].mean().round(1).to_string())
    print("\nenergy noise source counts:\n" + df["snr_energy_source"].value_counts().to_string())


def run(
    wav,
    threshold_db: float = 20.0,
    use_squim: bool = True,
    device: Optional[str] = None,
    save_plot: bool = True,
    export_border: int = 0,
    p: dict = P,
) -> pd.DataFrame:
    """Compute Energy, WADA, and SQUIM SNR for all segments in <stem>_segments.csv."""
    from silero_vad import load_silero_vad

    wav = Path(wav)
    stem = wav.with_suffix("")
    segs = pd.read_csv(f"{stem}_segments.csv")
    out_csv = Path(f"{stem}_snr.csv")

    if segs.empty:
        empty_cols = list(segs.columns) + [c for c in SNR_COLS if c not in segs.columns]
        empty_df = pd.DataFrame([], columns=empty_cols)
        empty_df.to_csv(out_csv, index=False)
        _print_summary(empty_df, threshold_db)
        return empty_df

    regs_path = Path(f"{stem}_regions.csv")
    reg_bounds_map: Dict[int, Tuple[float, float]] = {}
    if regs_path.is_file():
        regs_df = pd.read_csv(regs_path)
        for rr in regs_df.itertuples():
            reg_bounds_map[int(rr.region_id)] = (float(rr.start), float(rr.end))

    scores_path = Path(f"{stem}_scores.npz")
    scores_npz = np.load(scores_path) if scores_path.is_file() else None

    try:
        full_wav, sr = sf.read(str(wav), dtype="float32")
        assert sr == SR and full_wav.ndim == 1, "audio must be 16 kHz mono"

        vad = load_silero_vad()
        dev = device or default_device()
        squim_model, dev = load_squim(dev) if use_squim else (None, dev)

        results = []
        for r in tqdm(list(segs.itertuples()), desc="SNR"):
            s_i = max(0, int(round(float(r.start) * SR)))
            e_i = min(len(full_wav), int(round(float(r.end) * SR)))
            x_seg = full_wav[s_i:e_i]
            rid = int(getattr(r, "region_id", -1))
            res = score_segment(
                x_seg,
                label=str(r.label),
                vad=vad,
                squim_model=squim_model,
                device=dev,
                full_wav=full_wav,
                seg_start=float(r.start),
                seg_end=float(r.end),
                reg_bounds=reg_bounds_map.get(rid),
                scores_npz=scores_npz,
                threshold_db=threshold_db,
                p=p,
            )
            results.append(res)
    finally:
        if scores_npz is not None and hasattr(scores_npz, "close"):
            scores_npz.close()

    df = segs.copy()
    for col in SNR_COLS:
        df[col] = [res[col] for res in results]

    df.to_csv(out_csv, index=False)
    print("\nwritten:", out_csv)
    _print_summary(df, threshold_db)

    if save_plot:
        plot_snr_histograms(df, f"{stem}_snr_hist.png", threshold_db=threshold_db)
    if export_border > 0:
        export_threshold_samples(
            wav, df, f"{stem}_snr_bordercheck", threshold_db=threshold_db, n_samples=export_border
        )
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compute segment SNR (Step 5: Energy + WADA + SQUIM)")
    ap.add_argument("wav", help="Path to 16 kHz mono WAV")
    ap.add_argument("--threshold", type=float, default=20.0, help="Clean/noisy dB cutoff (default 20.0)")
    ap.add_argument("--no-squim", action="store_true", help="Skip torchaudio SQUIM (Energy + WADA only)")
    ap.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted)")
    ap.add_argument("--no-plot", action="store_true", help="Skip saving <stem>_snr_hist.png")
    ap.add_argument(
        "--export-border",
        type=int,
        default=0,
        help="Export N borderline/disagreement segments for threshold listening check",
    )
    args = ap.parse_args()
    run(
        args.wav,
        threshold_db=args.threshold,
        use_squim=not args.no_squim,
        device=args.device,
        save_plot=not args.no_plot,
        export_border=args.export_border,
    )
