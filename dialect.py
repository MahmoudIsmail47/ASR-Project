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
SPEAKER_EMBED_REPO = "speechbrain/spkrec-ecapa-voxceleb"
DEFAULT_SIM_THRESHOLD = 0.38
DEFAULT_POOL_ALPHA = 0.75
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
CACHE_SCHEMA_VERSION = 4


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


def _is_valid_embedding(emb) -> bool:
    if not isinstance(emb, (list, tuple)) or len(emb) < 4:
        return False
    try:
        norm_sq = sum(float(v) * float(v) for v in emb)
        return norm_sq > 1e-24 and not math.isnan(norm_sq)
    except (TypeError, ValueError):
        return False


def _unit_vec(vals: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vals))
    if norm <= 1e-12 or math.isnan(norm):
        return []
    return [v / norm for v in vals]


def compute_pairwise_cosine_stats(unit_embs: List[List[float]]) -> Dict[str, float]:
    """Return pairwise cosine similarity quantiles across embeddings for cluster diagnostics."""
    n = len(unit_embs)
    if n < 2:
        return {}
    # Subsample deterministically if > 250 segments so diagnostic summary stays O(1) ms
    if n > 250:
        step = max(1, n // 250)
        sample = unit_embs[::step][:250]
    else:
        sample = unit_embs
    m = len(sample)
    sims: List[float] = []
    for i in range(m):
        ei = sample[i]
        for j in range(i + 1, m):
            sims.append(sum(a * b for a, b in zip(ei, sample[j])))
    if not sims:
        return {}
    sims.sort()

    def _q(frac: float) -> float:
        idx = int(round(frac * (len(sims) - 1)))
        return round(float(sims[idx]), 3)

    return {"p10": _q(0.10), "p50": _q(0.50), "p90": _q(0.90)}


def cluster_and_pool_dialects(
    preds: Dict[str, dict],
    durations: Optional[Dict[str, float]] = None,
    qualities: Optional[Dict[str, float]] = None,
    sim_threshold: Optional[float] = None,
    pool_alpha: float = DEFAULT_POOL_ALPHA,
    center_fallback: bool = False,
    min_cluster_size: int = 4,
    absorb_margin: float = 0.14,
) -> Dict[str, dict]:
    """Cluster segments by speaker-embedding cosine similarity and pool dialect probabilities per speaker."""
    dur_map = durations or {}
    qual_map = qualities or {}
    out: Dict[str, dict] = {}
    cand_sids: List[str] = []

    for sid, raw_entry in preds.items():
        e = dict(raw_entry)
        raw_d = str(e.get("dialect_raw") or e.get("dialect") or "")
        raw_c = e.get("dialect_raw_conf") if e.get("dialect_raw_conf") not in (None, "") else e.get("dialect_conf", 0.0)
        try:
            raw_cf = round(float(raw_c), 3)
        except (TypeError, ValueError):
            raw_cf = 0.0
        out[sid] = dict(
            dialect=str(e.get("dialect") or raw_d),
            dialect_conf=raw_cf,
            dialect_top2=str(e.get("dialect_top2") or ""),
            dialect_raw=raw_d,
            dialect_raw_conf=raw_cf,
            dialect_cluster="",
        )
        probs = e.get("probs")
        if raw_d != "UNK" and isinstance(probs, dict) and probs:
            cand_sids.append(sid)

    has_spk_embs = any(_is_valid_embedding(preds[sid].get("spk_embedding")) for sid in cand_sids)
    emb_key = "spk_embedding" if has_spk_embs else "embedding"

    eligible_sids: List[str] = []
    raw_vecs: List[List[float]] = []
    for sid in cand_sids:
        emb = preds[sid].get(emb_key)
        if not _is_valid_embedding(emb) and has_spk_embs:
            # Never mix VoxCeleb and dialect-ID embedding spaces inside the same cosine matrix
            continue
        if _is_valid_embedding(emb):
            uv = _unit_vec([float(v) for v in emb])
            if uv:
                eligible_sids.append(sid)
                raw_vecs.append(uv)

    n = len(eligible_sids)
    if n == 0:
        return out

    unit_embs = raw_vecs
    if not has_spk_embs and center_fallback and n >= 3:
        dim = len(raw_vecs[0])
        mean_v = [sum(vec[d] for vec in raw_vecs) / float(n) for d in range(dim)]
        centered = []
        for vec in raw_vecs:
            cv = _unit_vec([vec[d] - mean_v[d] for d in range(dim)])
            centered.append(cv if cv else vec)
        unit_embs = centered

    if sim_threshold is None:
        eff_threshold = DEFAULT_SIM_THRESHOLD if (has_spk_embs or center_fallback) else 0.72
    else:
        eff_threshold = float(sim_threshold)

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
        if best_pair is None or best_sim < eff_threshold:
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

    # Tiny-cluster absorption: fold small 1..3-segment splinters into the closest major speaker cluster
    if (
        pool_alpha > 0.0
        and min_cluster_size > 1
        and n >= max(12, min_cluster_size * 2)
        and len(clusters) > 1
    ):
        major_cids = [cid for cid, idxs in clusters.items() if len(idxs) >= min_cluster_size]
        minor_cids = [cid for cid, idxs in clusters.items() if len(idxs) < min_cluster_size]
        if major_cids and minor_cids:
            absorb_floor = max(0.20, eff_threshold - absorb_margin)

            def _cluster_centroid(idxs: List[int]) -> List[float]:
                dim = len(unit_embs[0])
                summed = [sum(unit_embs[idx][d] for idx in idxs) for d in range(dim)]
                return _unit_vec(summed) or unit_embs[idxs[0]]

            maj_centroids = {cid: _cluster_centroid(clusters[cid]) for cid in major_cids}
            for mcid in minor_cids:
                mc_vec = _cluster_centroid(clusters[mcid])
                best_maj = max(
                    major_cids,
                    key=lambda cid: sum(a * b for a, b in zip(mc_vec, maj_centroids[cid])),
                )
                best_c_sim = sum(a * b for a, b in zip(mc_vec, maj_centroids[best_maj]))
                if best_c_sim >= absorb_floor:
                    clusters[best_maj].extend(clusters[mcid])
                    del clusters[mcid]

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
            qual_w = max(0.2, float(qual_map.get(sid, 1.0) or 1.0))
            w = dur_w * conf_w * qual_w
            w_total += w
            for lbl, pr in preds[sid]["probs"].items():
                pooled[lbl] = pooled.get(lbl, 0.0) + w * float(pr)

        if w_total <= 0 or not pooled:
            for sid in member_sids:
                out[sid]["dialect_cluster"] = c_name
            continue

        p_sum = sum(pooled.values()) or 1.0
        p_cluster = {lbl: val / p_sum for lbl, val in pooled.items()}
        alpha = pool_alpha if m >= 3 else min(pool_alpha, 0.60)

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


def summarize_dialect_clusters(
    final_preds: Dict[str, dict],
    durations: Optional[Dict[str, float]] = None,
) -> List[str]:
    """Format per-cluster speaker dialect summary lines for diagnostic logs."""
    dur_map = durations or {}
    groups: Dict[str, List[dict]] = {}
    for sid, entry in final_preds.items():
        cid = str(entry.get("dialect_cluster") or "")
        if cid:
            groups.setdefault(cid, []).append({"sid": sid, **entry})

    def _c_order(k: str) -> tuple:
        if k.startswith("spk_") and k[4:].isdigit():
            return (0, int(k[4:]), k)
        return (1, 0, k)

    lines: List[str] = []
    for cid in sorted(groups.keys(), key=_c_order):
        items = groups[cid]
        tot_min = sum(float(dur_map.get(it["sid"], 0.0) or 0.0) for it in items) / 60.0
        proc_counts: Dict[str, int] = {}
        raw_counts: Dict[str, int] = {}
        for it in items:
            pd_lbl = str(it.get("dialect") or "UNK")
            rd_lbl = str(it.get("dialect_raw") or pd_lbl)
            proc_counts[pd_lbl] = proc_counts.get(pd_lbl, 0) + 1
            raw_counts[rd_lbl] = raw_counts.get(rd_lbl, 0) + 1
        dom_lbl = max(proc_counts.items(), key=lambda kv: kv[1])[0]
        mean_conf = sum(float(it.get("dialect_conf") or 0.0) for it in items) / len(items)
        raw_str = ", ".join(
            f"{k}:{v}" for k, v in sorted(raw_counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
        )
        lines.append(
            f"  {cid} (n={len(items)}, {tot_min:.1f} min) -> {dom_lbl} (conf {mean_conf:.2f}) | raw: {raw_str}"
        )
    return lines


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


class SpeakerEmbedder:
    """SpeechBrain ECAPA-TDNN speaker-verification embedder for separating multiple talkers."""

    def __init__(
        self,
        repo_id: str = SPEAKER_EMBED_REPO,
        device: Optional[str] = None,
        savedir: Optional[str] = None,
    ) -> None:
        from speechbrain.inference.classifiers import EncoderClassifier
        try:
            from speechbrain.utils.fetching import LocalStrategy
        except ImportError:
            LocalStrategy = None

        self.repo_id = repo_id
        self.device = device or default_device()
        cache_dir = savedir or str(Path.home() / ".cache" / "spkrec_ecapa_voxceleb")
        hparam_kw = {
            "source": repo_id,
            "savedir": cache_dir,
            "run_opts": {"device": self.device},
        }
        if os.name == "nt" and LocalStrategy is not None:
            hparam_kw["local_strategy"] = LocalStrategy.COPY
        self.classifier = EncoderClassifier.from_hparams(**hparam_kw)
        self.classifier.to(self.device)
        self.classifier.eval()

    def embed_waveform(self, x: np.ndarray, sr: int = SR) -> List[float]:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if len(arr) < 1600 or float(np.abs(arr).max()) < 1e-7:
            return []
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
        return _extract_unit_embedding(emb)

    def embed_file(self, wav_path) -> List[float]:
        audio, sr = sf.read(str(wav_path), dtype="float32")
        return self.embed_waveform(audio, sr=sr)

    def unload(self) -> None:
        self.classifier = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def try_load_speaker_embedder(
    repo_id: str = SPEAKER_EMBED_REPO,
    device: Optional[str] = None,
) -> Optional[SpeakerEmbedder]:
    """Load VoxCeleb speaker verification embedder, returning None gracefully if unavailable."""
    try:
        return SpeakerEmbedder(repo_id=repo_id, device=device)
    except Exception as exc:
        print(f"[WARN] Could not load speaker embedder '{repo_id}' ({exc}); using dialect embeddings.")
        return None


def _pick_input_csv(stem: Path) -> Path:
    for suffix in ("_asr.csv", "_snr.csv", "_segments.csv"):
        cand = Path(f"{stem}{suffix}")
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"No segments/SNR/ASR CSV found for {stem}")


def _extract_quality_map(df: pd.DataFrame) -> Dict[str, float]:
    qual: Dict[str, float] = {}
    for r in df.itertuples():
        w = 1.0
        if getattr(r, "label", "") == "mixed":
            w *= 0.5
        snr_v = getattr(r, "snr_combined_db", None)
        try:
            if snr_v is not None and not math.isnan(float(snr_v)) and float(snr_v) < 10.0:
                w *= 0.5
        except (TypeError, ValueError):
            pass
        qual[r.seg_id] = w
    return qual


def _save_dialect_cache(
    cache_path: Path,
    repo_id: str,
    speaker_model: str,
    preds: Dict[str, dict],
) -> None:
    cache_path.write_text(
        json.dumps(
            {
                "model": repo_id,
                "speaker_model": speaker_model,
                "schema_version": CACHE_SCHEMA_VERSION,
                "preds": preds,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def collect_dialect_predictions(
    df: pd.DataFrame,
    wav: Path,
    seg_dir: Path,
    seg_paths: Optional[Dict[str, Path]] = None,
    repo_id: str = DEFAULT_MODEL,
    speaker_model: str = SPEAKER_EMBED_REPO,
    device: Optional[str] = None,
    cache_path: Optional[Path] = None,
    force: bool = False,
    use_speaker_embed: bool = True,
    tagger_cls=None,
) -> Dict[str, dict]:
    """Load/compute NADI-26 dialect posteriors + VoxCeleb speaker embeddings with v3->v4 cache upgrade."""
    preds: Dict[str, dict] = {}
    loaded_spk_model = ""
    if cache_path is not None and cache_path.is_file() and not force:
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        sv = int(loaded.get("schema_version") or 0)
        if loaded.get("model") == repo_id and sv in (3, CACHE_SCHEMA_VERSION):
            preds = dict(loaded.get("preds", {}))
            loaded_spk_model = str(loaded.get("speaker_model") or "")

    full_wav = None

    def _read_seg_audio(row_obj):
        nonlocal full_wav
        sid = row_obj.seg_id
        if seg_paths is not None and sid in seg_paths and Path(seg_paths[sid]).is_file():
            return Path(seg_paths[sid]), None
        seg_file = seg_dir / str(row_obj.file) if getattr(row_obj, "file", "") else None
        if seg_file is not None and seg_file.is_file():
            return seg_file, None
        if full_wav is None:
            full_wav, sr_w = sf.read(str(wav), dtype="float32")
            assert sr_w == SR, f"expected {SR} Hz WAV, got {sr_w}"
        s_i = max(0, int(round(float(row_obj.start) * SR)))
        e_i = min(len(full_wav), int(round(float(row_obj.end) * SR)))
        return None, full_wav[s_i:e_i]

    # Pass A: ADI-20 dialect tagging (reused on v3 -> v4 upgrade!)
    missing_rows = [r for r in df.itertuples() if r.seg_id not in preds]
    if missing_rows:
        t_cls = tagger_cls or Adi20DialectTagger
        tagger = t_cls(repo_id=repo_id, device=device)
        try:
            for idx, r in enumerate(tqdm(missing_rows, desc="Dialect"), start=1):
                fpath, arr = _read_seg_audio(r)
                if fpath is not None:
                    try:
                        res = tagger.predict_file(fpath, return_details=True)
                    except TypeError:
                        res = tagger.predict_file(fpath)
                else:
                    try:
                        res = tagger.predict_waveform(arr, sr=SR, return_details=True)
                    except TypeError:
                        res = tagger.predict_waveform(arr, sr=SR)
                preds[r.seg_id] = res
                if cache_path is not None and (idx % 20 == 0 or idx == len(missing_rows)):
                    _save_dialect_cache(cache_path, repo_id, loaded_spk_model or speaker_model, preds)
        finally:
            tagger.unload()

    # Pass B: VoxCeleb speaker-verification embeddings for multi-speaker separation
    if use_speaker_embed:
        need_spk = [
            r for r in df.itertuples()
            if str(preds.get(r.seg_id, {}).get("dialect_raw") or "") != "UNK"
            and (
                not _is_valid_embedding(preds.get(r.seg_id, {}).get("spk_embedding"))
                or (loaded_spk_model and loaded_spk_model != speaker_model)
            )
        ]
        if need_spk:
            embedder = try_load_speaker_embedder(repo_id=speaker_model, device=device)
            if embedder is not None:
                try:
                    for idx, r in enumerate(tqdm(need_spk, desc="Speaker-Embed"), start=1):
                        fpath, arr = _read_seg_audio(r)
                        spk_emb = embedder.embed_file(fpath) if fpath is not None else embedder.embed_waveform(arr, sr=SR)
                        if spk_emb:
                            preds[r.seg_id]["spk_embedding"] = spk_emb
                        if cache_path is not None and (idx % 20 == 0 or idx == len(need_spk)):
                            _save_dialect_cache(cache_path, repo_id, speaker_model, preds)
                finally:
                    embedder.unload()

    return preds


def run(
    wav,
    repo_id: str = DEFAULT_MODEL,
    device: Optional[str] = None,
    force: bool = False,
    cluster: bool = True,
    sim_threshold: float = DEFAULT_SIM_THRESHOLD,
    speaker_model: str = SPEAKER_EMBED_REPO,
    use_speaker_embed: bool = True,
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
    seg_dir = Path(f"{stem}_segments")
    preds = collect_dialect_predictions(
        df=df,
        wav=wav,
        seg_dir=seg_dir,
        repo_id=repo_id,
        speaker_model=speaker_model,
        device=device,
        cache_path=cache_path,
        force=force,
        use_speaker_embed=use_speaker_embed,
    )

    dur_map = {
        r.seg_id: max(0.0, float(r.end) - float(r.start))
        for r in df.itertuples()
        if hasattr(r, "start") and hasattr(r, "end")
    }
    qual_map = _extract_quality_map(df)
    if cluster:
        final_preds = cluster_and_pool_dialects(
            preds,
            durations=dur_map,
            qualities=qual_map,
            sim_threshold=sim_threshold,
        )
    else:
        final_preds = cluster_and_pool_dialects(
            preds,
            durations=dur_map,
            qualities=qual_map,
            sim_threshold=2.0,
            pool_alpha=0.0,
        )

    out = df.copy()
    for col in DIALECT_COLS:
        out[col] = [final_preds[sid][col] for sid in out["seg_id"]]
    out.to_csv(out_csv, index=False)

    print("\nwritten:", out_csv)
    has_spk = any(_is_valid_embedding(preds.get(sid, {}).get("spk_embedding")) for sid in out["seg_id"])
    emb_key = "spk_embedding" if has_spk else "embedding"
    used_embs = [
        preds[sid][emb_key]
        for sid in out["seg_id"]
        if sid in preds and _is_valid_embedding(preds[sid].get(emb_key))
    ]
    cos_stats = compute_pairwise_cosine_stats(used_embs)
    clusters = {final_preds[sid]["dialect_cluster"] for sid in out["seg_id"] if final_preds[sid]["dialect_cluster"]}
    if clusters:
        stat_str = (
            f" | cosine p10={cos_stats['p10']:.2f}, p50={cos_stats['p50']:.2f}, p90={cos_stats['p90']:.2f} (thr={sim_threshold:.2f})"
            if cos_stats else ""
        )
        print(f"dialect speaker clusters: {len(clusters)} [{'VoxCeleb' if has_spk else 'Dialect-fallback'}]{stat_str}")
        for line in summarize_dialect_clusters(final_preds, durations=dur_map):
            print(line)
    d_vc: Dict[str, int] = {}
    for val in out["dialect"]:
        sv = str(val).strip()
        if sv and sv != "UNK":
            d_vc[sv] = d_vc.get(sv, 0) + 1
    if d_vc:
        d_str = ", ".join(f"{k}:{v}" for k, v in sorted(d_vc.items(), key=lambda kv: (-kv[1], kv[0])))
        print(f"distinct dialects (processed): {len(d_vc)} -> {d_str}")
    print("dialect counts (processed):\n" + out["dialect"].value_counts().to_string())
    if any(str(final_preds[sid]["dialect_raw"]) != str(final_preds[sid]["dialect"]) for sid in out["seg_id"]):
        print("dialect counts (raw):\n" + out["dialect_raw"].value_counts().to_string())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Arabic dialect tagging via NADI-26 ECAPA-TDNN")
    ap.add_argument("wav", help="Path to 16 kHz mono WAV")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face dialect model ID")
    ap.add_argument("--speaker-model", default=SPEAKER_EMBED_REPO, help="Hugging Face speaker embedding model ID")
    ap.add_argument("--sim-threshold", type=float, default=DEFAULT_SIM_THRESHOLD, help="Speaker cluster cosine threshold (default 0.42)")
    ap.add_argument("--no-speaker-embed", action="store_true", help="Skip VoxCeleb speaker embeddings")
    ap.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted)")
    ap.add_argument("--no-cluster", action="store_true", help="Disable speaker-embedding clustering")
    ap.add_argument("--force", action="store_true", help="Ignore dialect cache and recompute")
    args = ap.parse_args()
    run(
        args.wav,
        repo_id=args.model,
        device=args.device,
        force=args.force,
        cluster=not args.no_cluster,
        sim_threshold=args.sim_threshold,
        speaker_model=args.speaker_model,
        use_speaker_embed=not args.no_speaker_embed,
    )
