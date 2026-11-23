# dialect.py -- Arabic Dialect Identification via NAMAA-Space/nadi26-adi20-ecapa-tdnn
# usage: python dialect.py data/VIDEO_ID/audio.wav [--device cuda|cpu] [--force]
import argparse
import gc
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

DEFAULT_MODEL = "NAMAA-Space/nadi26-adi20-ecapa-tdnn"
BASE_HPARAMS_REPO = "speechbrain/lang-id-voxlingua107-ecapa"
SR = 16000
MAX_DURATION_S = 30.0
DIALECT_COLS = [
    "dialect",
    "dialect_conf",
    "dialect_top2",
    "dialect_raw",
    "dialect_raw_conf",
    "dialect_cluster",
]
CACHE_SCHEMA_VERSION = 3


def default_device() -> str:
    """Use CUDA automatically when available, otherwise CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def parse_labels(labels_obj) -> List[str]:
    """Parse labels.json / config.json into an index-ordered list of dialect names."""
    if isinstance(labels_obj, list):
        return [str(x) for x in labels_obj]
    if isinstance(labels_obj, dict):
        if "id2label" in labels_obj and isinstance(labels_obj["id2label"], dict):
            return parse_labels(labels_obj["id2label"])
        if "label2id" in labels_obj and isinstance(labels_obj["label2id"], dict):
            items = sorted(labels_obj["label2id"].items(), key=lambda kv: int(kv[1]))
            return [str(k) for k, _ in items]
        if "labels" in labels_obj and isinstance(labels_obj["labels"], list):
            return [str(x) for x in labels_obj["labels"]]
        if all(str(k).isdigit() for k in labels_obj.keys()):
            items = sorted(labels_obj.items(), key=lambda kv: int(kv[0]))
            return [str(v) for _, v in items]
    raise ValueError(f"Unrecognized dialect labels structure: {type(labels_obj)}")


def _extract_unit_embedding(emb) -> List[float]:
    """Flatten and L2-normalize an ECAPA utterance embedding into a rounded Python float list."""
    if emb is None:
        return []
    raw = emb
    if hasattr(raw, "detach"):
        raw = raw.detach()
    if hasattr(raw, "cpu"):
        raw = raw.cpu()
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    while isinstance(raw, (list, tuple)) and len(raw) == 1 and isinstance(raw[0], (list, tuple)):
        raw = raw[0]
    if not isinstance(raw, (list, tuple)) or len(raw) < 4:
        return []
    try:
        vals = [float(v) for v in raw]
    except (TypeError, ValueError):
        return []
    norm = math.sqrt(sum(v * v for v in vals))
    if norm <= 1e-12 or math.isnan(norm):
        return []
    return [round(v / norm, 5) for v in vals]


def cluster_and_pool_dialects(
    preds: Dict[str, dict],
    durations: Optional[Dict[str, float]] = None,
    sim_threshold: float = 0.55,
    pool_alpha: float = 0.80,
) -> Dict[str, dict]:
    """Cluster segments by ECAPA speaker-embedding cosine similarity and pool dialect probabilities per cluster."""
    dur_map = durations or {}
    out: Dict[str, dict] = {}
    eligible_sids: List[str] = []
    unit_embs: List[List[float]] = []

    for sid, raw_entry in preds.items():
        e = dict(raw_entry)
        raw_d = str(e.get("dialect_raw") or e.get("dialect") or "")
        raw_c = e.get("dialect_raw_conf") if e.get("dialect_raw_conf") not in (None, "") else e.get("dialect_conf", 0.0)
        try:
            raw_cf = round(float(raw_c), 3)
        except (TypeError, ValueError):
            raw_cf = 0.0
        entry = dict(
            dialect=str(e.get("dialect") or raw_d),
            dialect_conf=raw_cf,
            dialect_top2=str(e.get("dialect_top2") or ""),
            dialect_raw=raw_d,
            dialect_raw_conf=raw_cf,
            dialect_cluster="",
        )
        out[sid] = entry

        emb = e.get("embedding")
        probs = e.get("probs")
        if (
            raw_d != "UNK"
            and isinstance(emb, (list, tuple))
            and len(emb) >= 4
            and isinstance(probs, dict)
            and probs
        ):
            norm = math.sqrt(sum(float(v) * float(v) for v in emb))
            if norm > 1e-12:
                eligible_sids.append(sid)
                unit_embs.append([float(v) / norm for v in emb])

    n = len(eligible_sids)
    if n == 0:
        return out

    # Average-linkage agglomerative clustering on cosine similarity using Lance-Williams updates
    clusters: Dict[int, List[int]] = {i: [i] for i in range(n)}
    active = list(range(n))
    sim: Dict[tuple, float] = {}
    for i in range(n):
        ei = unit_embs[i]
        for j in range(i + 1, n):
            sim[(i, j)] = sum(a * b for a, b in zip(ei, unit_embs[j]))

    while len(active) > 1:
        best_pair = None
        best_sim = -2.0
        for a_idx in range(len(active)):
            ca = active[a_idx]
            for b_idx in range(a_idx + 1, len(active)):
                cb = active[b_idx]
                s_val = sim[(ca, cb) if ca < cb else (cb, ca)]
                if s_val > best_sim:
                    best_sim = s_val
                    best_pair = (ca, cb)
        if best_pair is None or best_sim < sim_threshold:
            break

        ca, cb = best_pair
        sz_a = len(clusters[ca])
        sz_b = len(clusters[cb])
        sz_tot = sz_a + sz_b
        new_sims: Dict[int, float] = {}
        for ck in active:
            if ck in (ca, cb):
                continue
            sa = sim[(ca, ck) if ca < ck else (ck, ca)]
            sb = sim[(cb, ck) if cb < ck else (ck, cb)]
            new_sims[ck] = (sz_a * sa + sz_b * sb) / sz_tot

        clusters[ca].extend(clusters[cb])
        del clusters[cb]
        active = [cid for cid in active if cid != cb]
        for ck, s_val in new_sims.items():
            sim[(ca, ck) if ca < ck else (ck, ca)] = s_val

    def _cluster_sort_key(idxs: List[int]) -> tuple:
        tot_dur = sum(max(0.5, float(dur_map.get(eligible_sids[i], 3.0) or 3.0)) for i in idxs)
        return (tot_dur, len(idxs))

    sorted_clusters = sorted(clusters.values(), key=_cluster_sort_key, reverse=True)
    for spk_idx, member_idxs in enumerate(sorted_clusters):
        c_name = f"spk_{spk_idx}"
        m = len(member_idxs)
        member_sids = [eligible_sids[i] for i in member_idxs]
        if m == 1:
            out[member_sids[0]]["dialect_cluster"] = c_name
            continue

        pooled: Dict[str, float] = {}
        w_total = 0.0
        for sid in member_sids:
            dur_w = max(0.5, float(dur_map.get(sid, 3.0) or 3.0))
            conf_w = max(0.15, float(out[sid]["dialect_raw_conf"] or 0.0))
            w = dur_w * conf_w
            w_total += w
            for lbl, pr in preds[sid]["probs"].items():
                pooled[lbl] = pooled.get(lbl, 0.0) + w * float(pr)

        if w_total <= 0 or not pooled:
            for sid in member_sids:
                out[sid]["dialect_cluster"] = c_name
            continue

        p_sum = sum(pooled.values()) or 1.0
        p_cluster = {lbl: val / p_sum for lbl, val in pooled.items()}
        alpha = pool_alpha if m >= 3 else min(pool_alpha, 0.65)

        for sid in member_sids:
            p_raw = preds[sid]["probs"]
            all_lbls = set(p_cluster.keys()) | set(p_raw.keys())
            blended = {
                lbl: (1.0 - alpha) * float(p_raw.get(lbl, 0.0)) + alpha * float(p_cluster.get(lbl, 0.0))
                for lbl in all_lbls
            }
            b_sum = sum(blended.values()) or 1.0
            normed = {lbl: val / b_sum for lbl, val in blended.items()}
            ranked = sorted(normed.items(), key=lambda kv: kv[1], reverse=True)
            lbl1, p1 = ranked[0]
            if len(ranked) > 1:
                lbl2, p2 = ranked[1]
                top2_str = f"{lbl1}:{p1:.2f}|{lbl2}:{p2:.2f}"
            else:
                top2_str = f"{lbl1}:{p1:.2f}"
            out[sid]["dialect"] = lbl1
            out[sid]["dialect_conf"] = round(p1, 3)
            out[sid]["dialect_top2"] = top2_str
            out[sid]["dialect_cluster"] = c_name

    return out


class Adi20DialectTagger:
    """SpeechBrain ECAPA-TDNN classifier fine-tuned for 20-way Arabic dialect tagging."""

    def __init__(
        self,
        repo_id: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        savedir: Optional[str] = None,
    ) -> None:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        from speechbrain.inference.classifiers import EncoderClassifier
        try:
            from speechbrain.utils.fetching import LocalStrategy
        except ImportError:
            LocalStrategy = None
        try:
            from speechbrain.nnet.linear import Linear as SBLinear
        except ImportError:
            SBLinear = None
        try:
            from speechbrain.dataio.encoder import CategoricalEncoder
        except ImportError:
            CategoricalEncoder = None

        self.repo_id = repo_id
        self.device = device or default_device()

        # Load 20-class dialect label list from labels.json (fallback config.json)
        labels_obj = None
        for fname in ("labels.json", "config.json"):
            try:
                lp = hf_hub_download(repo_id=repo_id, filename=fname)
                raw = json.loads(Path(lp).read_text(encoding="utf-8"))
                try:
                    labels_obj = parse_labels(raw)
                    break
                except ValueError:
                    continue
            except Exception:
                continue
        if not labels_obj:
            raise RuntimeError(f"Could not parse dialect labels from {repo_id}")
        self.labels = labels_obj

        cache_dir = savedir or str(Path.home() / ".cache" / "nadi26_ecapa_base")
        hparam_kw = {
            "source": BASE_HPARAMS_REPO,
            "savedir": cache_dir,
            "run_opts": {"device": self.device},
        }
        # Avoid Windows WinError 1314 when creating symlinks without Administrator/Developer Mode
        if os.name == "nt" and LocalStrategy is not None:
            hparam_kw["local_strategy"] = LocalStrategy.COPY
        classifier = EncoderClassifier.from_hparams(**hparam_kw)

        weights_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
        state_dict = load_file(weights_path)

        clf_mod = (
            classifier.get_submodule("mods.classifier")
            if hasattr(classifier, "get_submodule")
            else classifier.mods.classifier
        )
        cur_out = clf_mod["out"] if isinstance(clf_mod, dict) or (hasattr(clf_mod, "__getitem__") and not hasattr(clf_mod, "out")) else getattr(clf_mod, "out", None)
        head_w = state_dict.get("mods.classifier.out.w.weight")
        if head_w is None:
            head_w = state_dict.get("mods.classifier.out.weight")
        if head_w is not None and hasattr(head_w, "shape") and len(head_w.shape) == 2:
            in_features = int(head_w.shape[1])
        else:
            in_features = getattr(getattr(cur_out, "w", cur_out), "in_features", 512)

        use_sb_linear = (
            "mods.classifier.out.w.weight" in state_dict
            or (SBLinear is not None and "mods.classifier.out.weight" not in state_dict)
        )
        if use_sb_linear and SBLinear is not None:
            new_head = SBLinear(n_neurons=len(self.labels), input_size=in_features)
        else:
            new_head = torch.nn.Linear(in_features, len(self.labels))

        try:
            clf_mod["out"] = new_head
        except TypeError:
            clf_mod.out = new_head

        if CategoricalEncoder is not None and hasattr(classifier, "hparams"):
            enc = CategoricalEncoder()
            enc.update_from_iterable(self.labels)
            classifier.hparams.label_encoder = enc

        load_res = classifier.load_state_dict(state_dict, strict=False)
        missing = list(getattr(load_res, "missing_keys", []) or [])
        unexpected = list(getattr(load_res, "unexpected_keys", []) or [])
        if any("classifier.out" in k for k in missing):
            raise RuntimeError(
                f"Dialect classifier head weights failed to load from {repo_id} "
                f"(missing: {missing[:5]}, unexpected: {unexpected[:5]})"
            )
        classifier.to(self.device)
        classifier.eval()
        self.classifier = classifier

    def predict_waveform(
        self,
        x: np.ndarray,
        sr: int = SR,
        return_details: bool = False,
    ) -> Dict[str, object]:
        """Predict top-1 dialect, confidence, and top-2 breakdown for a 16 kHz mono array."""
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if len(arr) < 1600 or float(np.abs(arr).max()) < 1e-7:
            res: Dict[str, object] = dict(
                dialect="UNK",
                dialect_conf=0.0,
                dialect_top2="",
                dialect_raw="UNK",
                dialect_raw_conf=0.0,
                dialect_cluster="",
            )
            if return_details:
                res["probs"] = {}
                res["embedding"] = []
            return res

        if sr != SR:
            import librosa

            arr = librosa.resample(arr, orig_sr=sr, target_sr=SR)

        max_samples = int(MAX_DURATION_S * SR)
        if len(arr) > max_samples:
            arr = arr[:max_samples]

        wav_t = torch.from_numpy(arr[None, :])
        if hasattr(wav_t, "to"):
            wav_t = wav_t.to(self.device)

        with torch.no_grad():
            emb = self.classifier.encode_batch(wav_t)
            out = self.classifier.mods.classifier(emb)

        vec = out.squeeze()
        # SpeechBrain's classifier emits log-probabilities (<= 0); apply exp() rather than softmax()
        max_val = float(vec.max().item())
        if max_val <= 1e-4:
            probs = torch.exp(vec)
        else:
            probs = torch.softmax(vec, dim=-1)
        probs = probs / probs.sum().clamp(min=1e-12)

        p_list = [float(v) for v in probs.detach().cpu().tolist()]
        ranked = sorted(enumerate(p_list), key=lambda kv: kv[1], reverse=True)
        idx1, p1 = ranked[0]
        lbl1 = self.labels[idx1] if idx1 < len(self.labels) else str(idx1)
        if len(ranked) > 1:
            idx2, p2 = ranked[1]
            lbl2 = self.labels[idx2] if idx2 < len(self.labels) else str(idx2)
            top2_str = f"{lbl1}:{p1:.2f}|{lbl2}:{p2:.2f}"
        else:
            top2_str = f"{lbl1}:{p1:.2f}"

        conf_r = round(p1, 3)
        res = dict(
            dialect=lbl1,
            dialect_conf=conf_r,
            dialect_top2=top2_str,
            dialect_raw=lbl1,
            dialect_raw_conf=conf_r,
            dialect_cluster="",
        )
        if return_details:
            probs_dict = {
                (self.labels[i] if i < len(self.labels) else str(i)): round(float(pr), 5)
                for i, pr in enumerate(p_list)
            }
            res["probs"] = probs_dict
            res["embedding"] = _extract_unit_embedding(emb)
        return res

    def predict_file(self, wav_path, return_details: bool = False) -> Dict[str, object]:
        """Load a WAV file and predict its Arabic dialect tag."""
        audio, sr = sf.read(str(wav_path), dtype="float32")
        return self.predict_waveform(audio, sr=sr, return_details=return_details)

    def unload(self) -> None:
        """Release model weights and clear GPU cache."""
        self.classifier = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _pick_input_csv(stem: Path) -> Path:
    for suffix in ("_asr.csv", "_snr.csv", "_segments.csv"):
        cand = Path(f"{stem}{suffix}")
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"No segments/SNR/ASR CSV found for {stem}")


def run(
    wav,
    repo_id: str = DEFAULT_MODEL,
    device: Optional[str] = None,
    force: bool = False,
    cluster: bool = True,
    sim_threshold: float = 0.55,
) -> pd.DataFrame:
    """Tag every segment in the latest video CSV with NADI-26 ADI-20 dialect labels."""
    wav = Path(wav)
    stem = wav.with_suffix("")
    in_csv = _pick_input_csv(stem)
    df = pd.read_csv(in_csv)
    out_csv = Path(f"{stem}_dialect.csv")

    if df.empty:
        for c in DIALECT_COLS:
            if c not in df.columns:
                df[c] = []
        df.to_csv(out_csv, index=False)
        print("\ndialect: 0 segments (empty)")
        return df

    cache_path = Path(f"{stem}_dialect_cache.json")
    preds: Dict[str, dict] = {}
    if cache_path.is_file() and not force:
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        if loaded.get("model") == repo_id and loaded.get("schema_version") == CACHE_SCHEMA_VERSION:
            preds = dict(loaded.get("preds", {}))

    missing_rows = [r for r in df.itertuples() if r.seg_id not in preds]
    if missing_rows:
        seg_dir = Path(f"{stem}_segments")
        full_wav = None
        tagger = Adi20DialectTagger(repo_id=repo_id, device=device)
        try:
            for idx, r in enumerate(tqdm(missing_rows, desc="Dialect"), start=1):
                seg_file = seg_dir / str(r.file) if getattr(r, "file", "") else None
                if seg_file is not None and seg_file.is_file():
                    try:
                        res = tagger.predict_file(seg_file, return_details=True)
                    except TypeError:
                        res = tagger.predict_file(seg_file)
                else:
                    if full_wav is None:
                        full_wav, sr_w = sf.read(str(wav), dtype="float32")
                        assert sr_w == SR, f"expected {SR} Hz WAV, got {sr_w}"
                    s_i = max(0, int(round(float(r.start) * SR)))
                    e_i = min(len(full_wav), int(round(float(r.end) * SR)))
                    try:
                        res = tagger.predict_waveform(full_wav[s_i:e_i], sr=SR, return_details=True)
                    except TypeError:
                        res = tagger.predict_waveform(full_wav[s_i:e_i], sr=SR)
                preds[r.seg_id] = res
                if idx % 20 == 0 or idx == len(missing_rows):
                    cache_path.write_text(
                        json.dumps(
                            {"model": repo_id, "schema_version": CACHE_SCHEMA_VERSION, "preds": preds},
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
        finally:
            tagger.unload()

    dur_map = {
        r.seg_id: max(0.0, float(r.end) - float(r.start))
        for r in df.itertuples()
        if hasattr(r, "start") and hasattr(r, "end")
    }
    if cluster:
        final_preds = cluster_and_pool_dialects(preds, durations=dur_map, sim_threshold=sim_threshold)
    else:
        final_preds = cluster_and_pool_dialects(preds, durations=dur_map, sim_threshold=2.0, pool_alpha=0.0)

    out = df.copy()
    for col in DIALECT_COLS:
        out[col] = [final_preds[sid][col] for sid in out["seg_id"]]
    out.to_csv(out_csv, index=False)

    print("\nwritten:", out_csv)
    clusters = {final_preds[sid]["dialect_cluster"] for sid in out["seg_id"] if final_preds[sid]["dialect_cluster"]}
    if clusters:
        print(f"dialect speaker clusters: {len(clusters)}")
    print("dialect counts (processed):\n" + out["dialect"].value_counts().to_string())
    if any(str(final_preds[sid]["dialect_raw"]) != str(final_preds[sid]["dialect"]) for sid in out["seg_id"]):
        print("dialect counts (raw):\n" + out["dialect_raw"].value_counts().to_string())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Arabic dialect tagging via NADI-26 ECAPA-TDNN")
    ap.add_argument("wav", help="Path to 16 kHz mono WAV")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face dialect model ID")
    ap.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted)")
    ap.add_argument("--no-cluster", action="store_true", help="Disable speaker-embedding clustering")
    ap.add_argument("--force", action="store_true", help="Ignore dialect cache and recompute")
    args = ap.parse_args()
    run(args.wav, repo_id=args.model, device=args.device, force=args.force, cluster=not args.no_cluster)
