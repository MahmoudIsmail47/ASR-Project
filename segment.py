# segment.py  -- Step 4: cut speech/mixed regions into 5-15 s segments at pauses
# usage: python segment.py data\VIDEO_ID\audio.wav [--no-wav]
# needs: <stem>_regions.csv from Step 3 (same folder, same name stem)
import argparse, bisect
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, librosa, torch
from tqdm import tqdm
from silero_vad import load_silero_vad, get_speech_timestamps

SR = 16000
P = dict(
    min_len=5.0, max_len=15.0, target=10.0,   # segment length rules (s)
    min_pause=0.25,                           # shortest gap that counts as a pause (s)
    margin=0.15,                              # silence kept at each edge (s)
    grid=0.5, snap=0.25,                      # forced-cut candidates: spacing / search radius (s)
    pause_bonus=0.3,                          # reward for cutting in a longer pause
    forced_penalty=2.0,                       # cost of a cut with no real pause
    vad_threshold={"speech": 0.5, "mixed": 0.6},
)


def find_pauses(xf, offset, label, p, vad):
    ts = get_speech_timestamps(
        torch.from_numpy(xf), vad, sampling_rate=SR, return_seconds=True,
        threshold=p["vad_threshold"][label],
        min_silence_duration_ms=int(p["min_pause"] * 1000) + 60,  # +60: VAD padding shrinks gaps
        min_speech_duration_ms=100, speech_pad_ms=30)
    speech = [(offset + t["start"], offset + t["end"]) for t in ts]
    pauses = [(a[1], b[0]) for a, b in zip(speech, speech[1:])
              if b[0] - a[1] >= p["min_pause"]]
    return speech, pauses


def build_nodes(pauses, db, r0, t_start, t_end, p):
    """Candidate cut points: real pauses, plus 'forced' low-energy points as a last resort."""
    m, nodes = p["margin"], []
    for ps, pe in pauses:
        if ps > t_start and pe < t_end:
            mid = (ps + pe) / 2
            nodes.append(dict(pos=mid, seg_end=min(ps + m, mid), seg_start=max(pe - m, mid),
                              cost=-p["pause_bonus"] * min(pe - ps, 1.0), kind="pause"))
    ps_a = np.array([a for a, _ in pauses]); pe_a = np.array([b for _, b in pauses])
    g = t_start + p["min_len"]
    while g <= t_end - p["min_len"]:
        lo = max(0, int(round((g - p["snap"] - r0) * 100)))
        hi = min(len(db), int(round((g + p["snap"] - r0) * 100)) + 1)
        if hi > lo:
            t = r0 + (lo + int(np.argmin(db[lo:hi]))) / 100
            if not np.any((ps_a <= t) & (t <= pe_a)):      # skip points already inside a pause
                nodes.append(dict(pos=t, seg_end=t, seg_start=t,
                                  cost=p["forced_penalty"], kind="forced"))
        g += p["grid"]
    nodes.sort(key=lambda n: n["pos"])
    return nodes


def choose_cuts(nodes, t_start, t_end, p):
    """Dynamic programming: every segment 5-15 s, close to the target, cuts at good pauses."""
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
        cuts.append(b - 1); b = prev[b]
    return cuts[::-1]


def make_segments(cuts, nodes, t_start, t_end):
    segs, s, s_edge = [], t_start, "region"
    for i in cuts:
        n = nodes[i]
        segs.append((s, n["seg_end"], s_edge, n["kind"]))
        s, s_edge = n["seg_start"], n["kind"]
    segs.append((s, t_end, s_edge, "region"))
    return segs


def process_region(x, r, p, vad):
    r0, r1 = float(r.start), float(r.end)
    xf = x[int(r0 * SR):int(r1 * SR)].astype(np.float32) / 32768
    if len(xf) < SR:
        return None, "region shorter than 1 s"
    speech, pauses = find_pauses(xf, r0, r.label, p, vad)
    if not speech:
        return None, "VAD found no speech"
    t_start = max(r0, speech[0][0] - p["margin"])
    t_end = min(r1, speech[-1][1] + p["margin"])
    if t_end - t_start < p["min_len"]:
        return None, "shorter than min_len"
    rms = librosa.feature.rms(y=xf, frame_length=400, hop_length=160)[0]
    db = 20 * np.log10(rms + 1e-8)
    nodes = build_nodes(pauses, db, r0, t_start, t_end, p)
    cuts = choose_cuts(nodes, t_start, t_end, p)
    if cuts is None:
        return None, "no feasible cut"
    return make_segments(cuts, nodes, t_start, t_end), None


def run(wav, write_wav=True, p=P):
    wav = Path(wav); stem = wav.with_suffix("")
    regs = pd.read_csv(f"{stem}_regions.csv")
    regs = regs[regs.label.isin(["speech", "mixed"])]
    x, sr = sf.read(str(wav), dtype="int16")
    assert sr == SR and x.ndim == 1, "audio must be 16 kHz mono"
    vad, vid = load_silero_vad(), wav.parent.name
    out_dir = Path(f"{stem}_segments")
    if write_wav:
        out_dir.mkdir(exist_ok=True)
        for f in out_dir.glob("*.wav"):                 # remove old results of earlier runs
            f.unlink()

    rows, skipped, n = [], [], 0
    for r in tqdm(list(regs.itertuples()), desc="regions"):
        segs, why = process_region(x, r, p, vad)
        if why:
            skipped.append(dict(region_id=r.region_id, start=r.start, end=r.end,
                                label=r.label, reason=why))
            continue
        for s, e, se, ee in segs:
            s, e = round(s, 3), round(e, 3)
            n += 1; sid = f"{vid}_{n:05d}"
            rows.append(dict(video_id=vid, seg_id=sid, start=s, end=e, duration=round(e - s, 3),
                             label=r.label, region_id=r.region_id, start_edge=se, end_edge=ee,
                             needs_check=("forced" in (se, ee)), file=f"{sid}.wav"))
            if write_wav:
                sf.write(str(out_dir / f"{sid}.wav"), x[int(s * SR):int(e * SR)], SR, subtype="PCM_16")

    df = pd.DataFrame(rows)
    df.to_csv(f"{stem}_segments.csv", index=False)
    pd.DataFrame(skipped).to_csv(f"{stem}_segments_skipped.csv", index=False)
    print(f"\nsegments: {len(df)} | total {df.duration.sum() / 60:.1f} min | "
          f"mean {df.duration.mean():.1f} s | needs_check (forced cuts): {df.needs_check.mean() * 100:.1f}%")
    print(df.groupby("label").duration.agg(["count", "sum"]).round(1).to_string())
    print(f"skipped regions: {len(skipped)} (see {stem}_segments_skipped.csv)")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav"); ap.add_argument("--no-wav", action="store_true",
                                           help="only write the CSV (faster while tuning)")
    a = ap.parse_args()
    run(a.wav, write_wav=not a.no_wav)