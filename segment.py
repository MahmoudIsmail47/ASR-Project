# segment.py -- Step 4: cut speech/mixed regions into 5-15 s segments at pauses
# usage: python segment.py data/VIDEO_ID/audio.wav [--no-wav]
# needs: <stem>_regions.csv from Step 3 (same folder, same name stem)
import argparse
import bisect
from pathlib import Path
from typing import List, Optional, Tuple
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from silero_vad import get_speech_timestamps, load_silero_vad
from tqdm import tqdm

SR = 16000
P = dict(
    min_len=5.0,
    max_len=15.0,
    target=10.0,            # segment length rules (s)
    min_pause=0.25,         # primary pause threshold (s)
    min_short_pause=0.12,   # secondary shorter real-pause tier (s)
    margin=0.15,            # silence kept at each edge (s)
    grid=0.5,
    snap=0.25,              # forced-cut candidates: spacing / search radius (s)
    pause_bonus=0.3,        # reward for cutting in a longer pause
    short_pause_penalty=0.4,  # mild penalty vs primary pause, strongly preferred over forced
    forced_penalty=2.0,     # high cost for a cut with no real pause
    max_bridge_silence=2.5, # bridge short silences between adjacent same-label regions (s)
    max_internal_silence=3.0,  # split regions across long internal silences before DP (s)
    vad_threshold={"speech": 0.5, "mixed": 0.6},
)

SEG_COLS = [
    "video_id", "seg_id", "start", "end", "duration", "label",
    "region_id", "region_confidence", "start_edge", "end_edge",
    "needs_check", "file",
]
SKIP_COLS = ["region_id", "start", "end", "duration", "label", "confidence", "reason"]


def make_seg_id(vid: str, start_s: float, end_s: float) -> str:
    """Create a deterministic segment ID tied to millisecond timestamps."""
    return f"{vid}_{int(round(start_s * 1000)):08d}_{int(round(end_s * 1000)):08d}"


def bridge_regions(regs: pd.DataFrame, max_bridge_silence: float) -> pd.DataFrame:
    """Merge adjacent same-label speech/mixed regions separated by short silences."""
    if regs.empty:
        return pd.DataFrame(columns=regs.columns)

    ordered = regs.sort_values("start").reset_index(drop=True).to_dict("records")
    merged = []
    i = 0
    while i < len(ordered):
        cur = dict(ordered[i])
        if cur["label"] in ("speech", "mixed"):
            while True:
                # Case 1: immediately adjacent same-label region (e.g. after manual relabel)
                if (
                    i + 1 < len(ordered)
                    and ordered[i + 1]["label"] == cur["label"]
                    and (float(ordered[i + 1]["start"]) - float(cur["end"])) <= max_bridge_silence
                ):
                    nxt = ordered[i + 1]
                    step = 1
                # Case 2: short silence region separating two same-label regions
                elif (
                    i + 2 < len(ordered)
                    and ordered[i + 1]["label"] == "silence"
                    and (float(ordered[i + 1]["end"]) - float(ordered[i + 1]["start"])) <= max_bridge_silence
                    and ordered[i + 2]["label"] == cur["label"]
                ):
                    nxt = ordered[i + 2]
                    step = 2
                else:
                    break

                d1 = max(float(cur["end"]) - float(cur["start"]), 1e-6)
                d2 = max(float(nxt["end"]) - float(nxt["start"]), 1e-6)
                c1 = float(cur.get("confidence", 1.0))
                c2 = float(nxt.get("confidence", 1.0))
                cur["end"] = float(nxt["end"])
                cur["confidence"] = round((c1 * d1 + c2 * d2) / (d1 + d2), 3)
                i += step
        merged.append(cur)
        i += 1

    out = pd.DataFrame(merged, columns=regs.columns)
    return out[out["label"].isin(["speech", "mixed"])].reset_index(drop=True)


def compute_vad_probs(xf: np.ndarray, vad, sr: int = SR, fps: int = 100) -> np.ndarray:
    """Compute a 100 FPS Silero VAD speech probability curve over xf."""
    n_frames = max(1, int(np.ceil(len(xf) / (sr / fps))))
    if len(xf) == 0:
        return np.zeros(n_frames, dtype=np.float32)

    win = 512 if sr == 16000 else 256
    try:
        if hasattr(vad, "reset_states"):
            vad.reset_states()
        times, probs = [], []
        with torch.no_grad():
            for idx in range(0, len(xf), win):
                chunk = xf[idx : idx + win]
                if len(chunk) < win:
                    chunk = np.pad(chunk, (0, win - len(chunk)))
                prob = float(vad(torch.from_numpy(chunk), sr).item())
                times.append((idx + win / 2.0) / sr)
                probs.append(prob)
        if hasattr(vad, "reset_states"):
            vad.reset_states()
        if probs:
            target_t = np.arange(n_frames) / float(fps)
            return np.interp(target_t, times, probs).astype(np.float32)
    except Exception:
        pass

    ts = get_speech_timestamps(
        torch.from_numpy(xf),
        vad,
        sampling_rate=sr,
        return_seconds=True,
        threshold=0.35,
        min_speech_duration_ms=80,
        min_silence_duration_ms=80,
        speech_pad_ms=20,
    )
    fallback = np.zeros(n_frames, dtype=np.float32)
    for t in ts:
        i0 = max(0, int(round(t["start"] * fps)))
        i1 = min(n_frames, int(round(t["end"] * fps)))
        if i1 > i0:
            fallback[i0:i1] = 1.0
    return fallback


def find_pauses(xf: np.ndarray, offset: float, label: str, p: dict, vad):
    """Detect speech chunks plus primary (>=min_pause) and secondary short pauses."""
    ts = get_speech_timestamps(
        torch.from_numpy(xf),
        vad,
        sampling_rate=SR,
        return_seconds=True,
        threshold=p["vad_threshold"][label],
        min_silence_duration_ms=int(p["min_pause"] * 1000) + 60,
        min_speech_duration_ms=100,
        speech_pad_ms=30,
    )
    speech = [(offset + t["start"], offset + t["end"]) for t in ts]
    primary_pauses = [
        (a[1], b[0]) for a, b in zip(speech, speech[1:])
        if b[0] - a[1] >= p["min_pause"]
    ]

    ts_short = get_speech_timestamps(
        torch.from_numpy(xf),
        vad,
        sampling_rate=SR,
        return_seconds=True,
        threshold=p["vad_threshold"][label],
        min_silence_duration_ms=int(p["min_short_pause"] * 1000) + 40,
        min_speech_duration_ms=100,
        speech_pad_ms=20,
    )
    sp_short = [(offset + t["start"], offset + t["end"]) for t in ts_short]
    short_pauses = []
    for a, b in zip(sp_short, sp_short[1:]):
        gap = b[0] - a[1]
        if p["min_short_pause"] <= gap < p["min_pause"]:
            if not any(ps < b[0] and pe > a[1] for ps, pe in primary_pauses):
                short_pauses.append((a[1], b[0]))

    return speech, primary_pauses, short_pauses


def split_speech_groups(
    speech: List[Tuple[float, float]], max_internal_silence: float
) -> List[List[Tuple[float, float]]]:
    """Split VAD speech intervals at long internal silences so DP never hits dead gaps."""
    if not speech:
        return []
    groups = [[speech[0]]]
    for seg in speech[1:]:
        if seg[0] - groups[-1][-1][1] >= max_internal_silence:
            groups.append([seg])
        else:
            groups[-1].append(seg)
    return groups


def _forced_score_curve(vad_prob: np.ndarray, db: np.ndarray) -> np.ndarray:
    n_sc = min(len(vad_prob), len(db))
    if n_sc == 0:
        return np.zeros(0, dtype=np.float32)
    db_c = db[:n_sc]
    db_span = max(float(db_c.max() - db_c.min()), 1e-6)
    norm_db = (db_c - db_c.min()) / db_span
    return (vad_prob[:n_sc] + 0.15 * norm_db).astype(np.float32)


def build_nodes(
    primary_pauses: List[Tuple[float, float]],
    short_pauses: List[Tuple[float, float]],
    vad_prob: np.ndarray,
    db: np.ndarray,
    r0: float,
    t_start: float,
    t_end: float,
    p: dict,
):
    """Build cut candidates: primary pauses, secondary short pauses, then VAD-guided forced cuts."""
    m, nodes = p["margin"], []
    for ps, pe in primary_pauses:
        if ps > t_start and pe < t_end:
            mid = (ps + pe) / 2.0
            nodes.append(
                dict(
                    pos=mid,
                    seg_end=min(ps + m, mid),
                    seg_start=max(pe - m, mid),
                    cost=-p["pause_bonus"] * min(pe - ps, 1.0),
                    kind="pause",
                )
            )

    for ps, pe in short_pauses:
        if ps > t_start and pe < t_end:
            mid = (ps + pe) / 2.0
            nodes.append(
                dict(
                    pos=mid,
                    seg_end=min(ps + m, mid),
                    seg_start=max(pe - m, mid),
                    cost=p["short_pause_penalty"],
                    kind="short_pause",
                )
            )

    all_pauses = primary_pauses + short_pauses
    ps_a = np.array([a for a, _ in all_pauses])
    pe_a = np.array([b for _, b in all_pauses])

    forced_score = _forced_score_curve(vad_prob, db)
    n_sc = len(forced_score)
    seen_forced = set()
    g = t_start + p["min_len"]
    while g <= t_end - p["min_len"]:
        lo = max(0, int(round((g - p["snap"] - r0) * 100)))
        hi = min(n_sc, int(round((g + p["snap"] - r0) * 100)) + 1)
        if hi > lo:
            t = round(r0 + (lo + int(np.argmin(forced_score[lo:hi]))) / 100.0, 3)
            in_pause = len(ps_a) > 0 and bool(np.any((ps_a <= t) & (t <= pe_a)))
            if not in_pause and t_start < t < t_end and t not in seen_forced:
                seen_forced.add(t)
                nodes.append(
                    dict(pos=t, seg_end=t, seg_start=t, cost=p["forced_penalty"], kind="forced")
                )
        g += p["grid"]

    nodes.sort(key=lambda n: n["pos"])
    return nodes


def choose_cuts(nodes, t_start: float, t_end: float, p: dict):
    """Dynamic programming: every segment 5-15 s, close to target, preferring real pauses."""
    m = len(nodes)
    pos = [t_start] + [n["pos"] for n in nodes] + [t_end]
    s_t = [t_start] + [n["seg_start"] for n in nodes] + [None]
    e_t = [None] + [n["seg_end"] for n in nodes] + [t_end]
    maxhalf = max([n["seg_start"] - n["pos"] for n in nodes] + [0.0])
    INF = 1e18
    best, prev = [INF] * (m + 2), [-1] * (m + 2)
    best[0] = 0.0
    for b in range(1, m + 2):
        lo = bisect.bisect_left(pos, e_t[b] - p["max_len"] - maxhalf, 0, b)
        for a in range(b - 1, lo - 1, -1):
            if best[a] >= INF / 2:
                continue
            d = e_t[b] - s_t[a]
            if d < p["min_len"] or d > p["max_len"]:
                continue
            c = best[a] + ((d - p["target"]) / p["target"]) ** 2
            if b <= m:
                c += nodes[b - 1]["cost"]
            if c < best[b]:
                best[b], prev[b] = c, a
    if best[m + 1] >= INF / 2:
        return None
    cuts, b = [], prev[m + 1]
    while b > 0:
        cuts.append(b - 1)
        b = prev[b]
    return cuts[::-1]


def make_segments(cuts, nodes, t_start: float, t_end: float):
    segs, s, s_edge = [], t_start, "region"
    for i in cuts:
        n = nodes[i]
        segs.append((s, n["seg_end"], s_edge, n["kind"]))
        s, s_edge = n["seg_start"], n["kind"]
    segs.append((s, t_end, s_edge, "region"))
    return segs


def _fallback_split_group(
    t_start: float,
    t_end: float,
    vad_prob: np.ndarray,
    db: np.ndarray,
    r0: float,
    p: dict,
):
    """Balanced VAD-guided fallback split when DP finds no feasible cut in >max_len spans."""
    dur = t_end - t_start
    k = max(2, int(np.ceil(dur / p["target"])))
    while k > 2 and dur / k < p["min_len"]:
        k -= 1
    while dur / k > p["max_len"]:
        k += 1

    forced_score = _forced_score_curve(vad_prob, db)
    n_sc = len(forced_score)
    cut_pts = []
    prev_t = t_start
    for idx in range(1, k):
        g = t_start + idx * (dur / k)
        min_allowed = max(prev_t + p["min_len"], t_end - (k - idx) * p["max_len"])
        max_allowed = min(prev_t + p["max_len"], t_end - (k - idx) * p["min_len"])
        lo_t = max(min_allowed, g - p["snap"])
        hi_t = min(max_allowed, g + p["snap"])
        if lo_t <= hi_t and n_sc > 0:
            lo_i = max(0, int(round((lo_t - r0) * 100)))
            hi_i = min(n_sc, int(round((hi_t - r0) * 100)) + 1)
            if hi_i > lo_i:
                t = r0 + (lo_i + int(np.argmin(forced_score[lo_i:hi_i]))) / 100.0
                t = float(np.clip(t, min_allowed, max_allowed))
            else:
                t = float(np.clip(g, min_allowed, max_allowed))
        else:
            t = float(np.clip(g, min_allowed, max_allowed))
        t = round(t, 3)
        cut_pts.append(t)
        prev_t = t

    segs, s, s_edge = [], t_start, "region"
    for ct in cut_pts:
        segs.append((s, ct, s_edge, "forced"))
        s, s_edge = ct, "forced"
    segs.append((s, t_end, s_edge, "region"))
    return segs


def process_region(x: np.ndarray, r, p: dict, vad):
    """Segment one speech/mixed region, splitting across long internal silences."""
    r0 = max(0.0, float(r.start))
    r1 = min(len(x) / SR, float(r.end))
    xf = x[int(round(r0 * SR)) : int(round(r1 * SR))].astype(np.float32) / 32768.0
    if len(xf) < SR:
        return [], [dict(start=round(r0, 3), end=round(r1, 3), reason="region shorter than 1 s")]

    speech, primary_pauses, short_pauses = find_pauses(xf, r0, r.label, p, vad)
    if not speech:
        return [], [dict(start=round(r0, 3), end=round(r1, 3), reason="VAD found no speech")]

    vad_prob = compute_vad_probs(xf, vad, sr=SR, fps=100)
    rms = librosa.feature.rms(y=xf, frame_length=400, hop_length=160)[0]
    db = 20.0 * np.log10(rms + 1e-8)

    groups = split_speech_groups(speech, p["max_internal_silence"])
    all_segs, skipped_reasons = [], []

    for grp in groups:
        t_start = max(r0, grp[0][0] - p["margin"])
        t_end = min(r1, grp[-1][1] + p["margin"])
        if t_end - t_start < p["min_len"]:
            skipped_reasons.append(
                dict(start=round(t_start, 3), end=round(t_end, 3), reason="shorter than min_len")
            )
            continue

        gp_primary = [(ps, pe) for ps, pe in primary_pauses if ps > t_start and pe < t_end]
        gp_short = [(ps, pe) for ps, pe in short_pauses if ps > t_start and pe < t_end]
        nodes = build_nodes(gp_primary, gp_short, vad_prob, db, r0, t_start, t_end, p)
        cuts = choose_cuts(nodes, t_start, t_end, p)
        if cuts is None:
            if t_end - t_start > p["max_len"]:
                all_segs.extend(_fallback_split_group(t_start, t_end, vad_prob, db, r0, p))
            else:
                skipped_reasons.append(
                    dict(start=round(t_start, 3), end=round(t_end, 3), reason="no feasible cut")
                )
            continue

        all_segs.extend(make_segments(cuts, nodes, t_start, t_end))

    return all_segs, skipped_reasons


def _rows_from_region(
    x: np.ndarray, r, vid: str, out_dir: Path, write_wav: bool, p: dict, vad
):
    segs, skipped_items = process_region(x, r, p, vad)
    conf = round(float(getattr(r, "confidence", 1.0)), 3)
    rows, skipped = [], []
    for sk in skipped_items:
        s_sk, e_sk = sk["start"], sk["end"]
        skipped.append(
            dict(
                region_id=int(r.region_id),
                start=s_sk,
                end=e_sk,
                duration=round(e_sk - s_sk, 3),
                label=r.label,
                confidence=conf,
                reason=sk["reason"],
            )
        )

    for s, e, se, ee in segs:
        s, e = round(s, 3), round(e, 3)
        sid = make_seg_id(vid, s, e)
        fname = f"{sid}.wav"
        rows.append(
            dict(
                video_id=vid,
                seg_id=sid,
                start=s,
                end=e,
                duration=round(e - s, 3),
                label=r.label,
                region_id=int(r.region_id),
                region_confidence=conf,
                start_edge=se,
                end_edge=ee,
                needs_check=("forced" in (se, ee)),
                file=fname,
            )
        )
        if write_wav:
            sf.write(
                str(out_dir / fname),
                x[int(round(s * SR)) : int(round(e * SR))],
                SR,
                subtype="PCM_16",
            )
    return rows, skipped


def _print_summary(df: pd.DataFrame, skipped_count: int, stem: Path) -> None:
    if df.empty:
        print("\nsegments: 0 | total 0.0 min")
    else:
        print(
            f"\nsegments: {len(df)} | total {df.duration.sum() / 60:.1f} min | "
            f"mean {df.duration.mean():.1f} s | "
            f"needs_check (forced cuts): {df.needs_check.mean() * 100:.1f}%"
        )
        print(df.groupby("label").duration.agg(["count", "sum"]).round(1).to_string())
    print(f"skipped spans: {skipped_count} (see {stem}_segments_skipped.csv)")


def run(wav, write_wav: bool = True, p: dict = P) -> pd.DataFrame:
    """Segment all speech/mixed regions in <stem>_regions.csv into 5-15 s clips."""
    wav = Path(wav)
    stem = wav.with_suffix("")
    regs_all = pd.read_csv(f"{stem}_regions.csv")
    regs = bridge_regions(regs_all, p["max_bridge_silence"])

    x, sr = sf.read(str(wav), dtype="int16")
    assert sr == SR and x.ndim == 1, "audio must be 16 kHz mono"

    vad, vid = load_silero_vad(), wav.parent.name
    out_dir = Path(f"{stem}_segments")
    if write_wav:
        out_dir.mkdir(exist_ok=True)

    rows, skipped = [], []
    for r in tqdm(list(regs.itertuples()), desc="regions"):
        r_rows, r_skip = _rows_from_region(x, r, vid, out_dir, write_wav, p, vad)
        rows.extend(r_rows)
        skipped.extend(r_skip)

    df = pd.DataFrame(rows, columns=SEG_COLS)
    if not df.empty:
        df = df.sort_values("start").reset_index(drop=True)
    skip_df = pd.DataFrame(skipped, columns=SKIP_COLS)

    if write_wav and out_dir.is_dir():
        keep = set(df["file"]) if not df.empty else set()
        for f in out_dir.glob("*.wav"):
            if f.name not in keep:
                f.unlink()

    df.to_csv(f"{stem}_segments.csv", index=False)
    skip_df.to_csv(f"{stem}_segments_skipped.csv", index=False)
    _print_summary(df, len(skip_df), stem)
    return df


def resegment_region(wav, region_id: int, write_wav: bool = True, p: dict = P) -> pd.DataFrame:
    """Re-segment one edited region_id without renumbering or overwriting other segments."""
    wav = Path(wav)
    stem = wav.with_suffix("")
    regs = pd.read_csv(f"{stem}_regions.csv")
    seg_csv = Path(f"{stem}_segments.csv")
    existing = pd.read_csv(seg_csv) if seg_csv.is_file() else pd.DataFrame(columns=SEG_COLS)

    out_dir = Path(f"{stem}_segments")
    if write_wav:
        out_dir.mkdir(exist_ok=True)
        if not existing.empty:
            for fname in existing.loc[existing["region_id"] == region_id, "file"]:
                (out_dir / str(fname)).unlink(missing_ok=True)

    kept = existing[existing["region_id"] != region_id].copy() if not existing.empty else existing
    target_regs = regs[regs["region_id"] == region_id]
    new_rows = []
    if not target_regs.empty:
        r = next(target_regs.itertuples())
        if r.label in ("speech", "mixed"):
            x, sr = sf.read(str(wav), dtype="int16")
            assert sr == SR and x.ndim == 1, "audio must be 16 kHz mono"
            vad, vid = load_silero_vad(), wav.parent.name
            new_rows, _ = _rows_from_region(x, r, vid, out_dir, write_wav, p, vad)

    new_df = pd.DataFrame(new_rows, columns=SEG_COLS)
    combined = pd.concat([kept, new_df], ignore_index=True)
    if not combined.empty:
        combined = combined.sort_values("start").reset_index(drop=True)
    combined.to_csv(seg_csv, index=False)
    return combined


def build_corpus_skeleton(wav, include_silence: bool = False) -> pd.DataFrame:
    """Merge speech/mixed segments (plus Step 5 SNR & Step 6 ASR/dialect if present) with music regions."""
    wav = Path(wav)
    stem = wav.with_suffix("")
    vid = wav.parent.name
    regs = pd.read_csv(f"{stem}_regions.csv")
    segs = pd.read_csv(f"{stem}_segments.csv")

    snr_map = {}
    snr_path = Path(f"{stem}_snr.csv")
    if snr_path.is_file():
        snr_df = pd.read_csv(snr_path)
        if not snr_df.empty:
            snr_map = {row["seg_id"]: row for row in snr_df.to_dict("records")}

    asr_map = {}
    asr_path = Path(f"{stem}_asr.csv")
    if asr_path.is_file():
        asr_df = pd.read_csv(asr_path)
        if not asr_df.empty:
            asr_map = {row["seg_id"]: row for row in asr_df.to_dict("records")}

    dialect_map = {}
    dialect_path = Path(f"{stem}_dialect.csv")
    if dialect_path.is_file():
        d_df = pd.read_csv(dialect_path)
        if not d_df.empty:
            dialect_map = {row["seg_id"]: row for row in d_df.to_dict("records")}

    records = []
    for r in segs.itertuples():
        srow = snr_map.get(r.seg_id, {})
        arow = asr_map.get(r.seg_id, {})
        drow = dialect_map.get(r.seg_id, {})
        records.append(
            dict(
                video_id=getattr(r, "video_id", vid),
                item_id=r.seg_id,
                start=float(r.start),
                end=float(r.end),
                duration=round(float(r.duration), 3),
                label=r.label,
                region_id=int(r.region_id),
                region_confidence=float(getattr(r, "region_confidence", 1.0)),
                source="segment",
                start_edge=r.start_edge,
                end_edge=r.end_edge,
                needs_check=bool(r.needs_check),
                file=r.file,
                snr_energy_db=arow.get("snr_energy_db", srow.get("snr_energy_db", getattr(r, "snr_energy_db", np.nan))),
                snr_energy_source=arow.get("snr_energy_source", srow.get("snr_energy_source", getattr(r, "snr_energy_source", ""))),
                snr_wada_db=arow.get("snr_wada_db", srow.get("snr_wada_db", getattr(r, "snr_wada_db", np.nan))),
                snr_squim_db=arow.get("snr_squim_db", srow.get("snr_squim_db", getattr(r, "snr_squim_db", np.nan))),
                squim_stoi=arow.get("squim_stoi", srow.get("squim_stoi", getattr(r, "squim_stoi", np.nan))),
                squim_pesq=arow.get("squim_pesq", srow.get("squim_pesq", getattr(r, "squim_pesq", np.nan))),
                snr_combined_db=arow.get("snr_combined_db", srow.get("snr_combined_db", getattr(r, "snr_combined_db", np.nan))),
                snr_label=arow.get("snr_label", srow.get("snr_label", getattr(r, "snr_label", ""))),
                snr_disagree=bool(arow.get("snr_disagree", srow.get("snr_disagree", getattr(r, "snr_disagree", False)))),
                snr_source=arow.get("snr_source", srow.get("snr_source", getattr(r, "snr_source", ""))),
                asr_a=arow.get("asr_a", ""),
                asr_b=arow.get("asr_b", ""),
                asr_a_norm=arow.get("asr_a_norm", ""),
                asr_b_norm=arow.get("asr_b_norm", ""),
                wer=arow.get("wer", np.nan),
                cer=arow.get("cer", np.nan),
                word_diff=arow.get("word_diff", np.nan),
                final_transcript=arow.get("final_transcript", ""),
                status=arow.get("status", "pending") or "pending",
                transcript_source=arow.get("transcript_source", ""),
                asr_model_a=arow.get("asr_model_a", ""),
                asr_model_b=arow.get("asr_model_b", ""),
                dialect=drow.get("dialect", arow.get("dialect", "")),
                dialect_conf=drow.get("dialect_conf", arow.get("dialect_conf", np.nan)),
                dialect_top2=drow.get("dialect_top2", arow.get("dialect_top2", "")),
                dialect_raw=drow.get("dialect_raw", arow.get("dialect_raw", "")),
                dialect_raw_conf=drow.get("dialect_raw_conf", arow.get("dialect_raw_conf", np.nan)),
                dialect_cluster=drow.get("dialect_cluster", arow.get("dialect_cluster", "")),
                edited_by="",
                edit_notes="",
            )
        )

    keep_labels = ["music", "silence"] if include_silence else ["music"]
    for r in regs[regs["label"].isin(keep_labels)].itertuples():
        s, e = float(r.start), float(r.end)
        records.append(
            dict(
                video_id=vid,
                item_id=f"{vid}_reg_{int(r.region_id):05d}",
                start=s,
                end=e,
                duration=round(e - s, 3),
                label=r.label,
                region_id=int(r.region_id),
                region_confidence=float(getattr(r, "confidence", 1.0)),
                source=getattr(r, "source", "auto"),
                start_edge="region",
                end_edge="region",
                needs_check=False,
                file="",
                snr_energy_db=np.nan,
                snr_energy_source="",
                snr_wada_db=np.nan,
                snr_squim_db=np.nan,
                squim_stoi=np.nan,
                squim_pesq=np.nan,
                snr_combined_db=np.nan,
                snr_label="",
                snr_disagree=False,
                snr_source="",
                asr_a="",
                asr_b="",
                asr_a_norm="",
                asr_b_norm="",
                wer=np.nan,
                cer=np.nan,
                word_diff=np.nan,
                final_transcript="",
                status="no_asr",
                transcript_source="",
                asr_model_a="",
                asr_model_b="",
                dialect="",
                dialect_conf=np.nan,
                dialect_top2="",
                dialect_raw="",
                dialect_raw_conf=np.nan,
                dialect_cluster="",
                edited_by="",
                edit_notes="",
            )
        )

    cols = [
        "video_id", "item_id", "start", "end", "duration", "label",
        "region_id", "region_confidence", "source", "start_edge", "end_edge",
        "needs_check", "file", "snr_energy_db", "snr_energy_source",
        "snr_wada_db", "snr_squim_db", "squim_stoi", "squim_pesq",
        "snr_combined_db", "snr_label", "snr_disagree", "snr_source",
        "asr_a", "asr_b", "asr_a_norm", "asr_b_norm", "wer", "cer", "word_diff",
        "final_transcript", "status", "transcript_source", "asr_model_a", "asr_model_b",
        "dialect", "dialect_conf", "dialect_top2", "dialect_raw", "dialect_raw_conf",
        "dialect_cluster", "edited_by", "edit_notes",
    ]
    df = pd.DataFrame(records, columns=cols)
    if not df.empty:
        df = df.sort_values("start").reset_index(drop=True)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--no-wav", action="store_true", help="only write the CSV (faster while tuning)")
    a = ap.parse_args()
    run(a.wav, write_wav=not a.no_wav)
