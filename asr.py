# asr.py -- Step 6: Dual Arabic ASR + Normalization + jiwer Agreement + Dialect Tagging
# usage: python asr.py data/VIDEO_ID/audio.wav [--no-dialect] [--export-txt]
import argparse
import gc
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from tqdm import tqdm

import dialect
from dialect import (
    CACHE_SCHEMA_VERSION as DIALECT_CACHE_VERSION,
    DEFAULT_MODEL as DEFAULT_DIALECT_MODEL,
    DEFAULT_SIM_THRESHOLD as DEFAULT_DIALECT_SIM_THRESHOLD,
    DIALECT_COLS,
    SPEAKER_EMBED_REPO as DEFAULT_SPEAKER_EMBED_MODEL,
    Adi20DialectTagger,
    cluster_and_pool_dialects,
)

SR = 16000
DEFAULT_MODEL_A = "NAMAA-Space/cohere-transcribe-arabic-07-2026-int4"
DEFAULT_MODEL_B = "audarai/Audar-ASR-V1-Flash"

P = dict(
    max_cer_agree=0.02,          # PDF rule: identical or CER <= 2% -> auto-accepted
    max_word_diff_review=3,      # PDF rule: <= 3 different words -> human chooses/edits; > 3 -> difficult
    max_new_tokens=256,
    language_a="ar",
    language_b="Arabic",
    punctuation_a=True,
    batch_size_b=1,              # Low-VRAM-safe default (4 GB+); raise via --batch-size
    load_in_4bit=False,          # pass --load-in-4bit if swapping in non-quantized 2B+ models
    hallucination_max_repeat=4,  # block degenerate repetition loops from auto-accept
)

ASR_COLS = [
    "asr_a",
    "asr_b",
    "asr_a_norm",
    "asr_b_norm",
    "wer",
    "cer",
    "word_diff",
    "final_transcript",
    "status",
    "transcript_source",
    "asr_model_a",
    "asr_model_b",
    "dialect",
    "dialect_conf",
    "dialect_top2",
    "dialect_raw",
    "dialect_raw_conf",
    "dialect_cluster",
]

# Arabic diacritics / tashkeel, Quranic marks, and tatweel
_AR_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_ALEF_VARIANTS_RE = re.compile(r"[أإآٱ]")
_WS_RE = re.compile(r"\s+")
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")


def _clean_asr_text(text) -> str:
    """Strip Qwen/Whisper special tokens (e.g. <|im_end|>) and prompt prefixes from ASR output."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    s = str(text).strip()
    if not s:
        return ""
    if "<asr_text>" in s:
        s = s.split("<asr_text>")[-1]
    s = _SPECIAL_TOKEN_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def default_device() -> str:
    """Use CUDA automatically when available, otherwise CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _pick_torch_dtype(device: str):
    if device == "cuda":
        cap = torch.cuda.get_device_capability() if hasattr(torch.cuda, "get_device_capability") else (0, 0)
        if cap[0] >= 8 and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def _make_bnb_4bit_config(dtype):
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )


def normalize_arabic(text) -> str:
    """Normalize Arabic (and Latin casing) for fair ASR comparison per PDF Steps 6 rules 1-4."""
    s = _clean_asr_text(text)
    if not s:
        return ""

    # 1. Remove diacritics and tatweel
    s = _AR_DIACRITICS_RE.sub("", s)
    # 2. Normalize Hamzat / Alef variants to bare Alef
    s = _ALEF_VARIANTS_RE.sub("ا", s)
    # 3. Convert Taa Marbuta -> Haa
    s = s.replace("ة", "ه")
    # 4. Convert Alef Maqsura -> Yaa
    s = s.replace("ى", "ي")
    # 5. Lowercase Latin terms, strip punctuation into spaces & collapse whitespace
    s = s.lower()
    s = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in s)
    return _WS_RE.sub(" ", s).strip()


def is_degenerate_transcript(norm_text: str, max_repeat: int = 4) -> bool:
    """Detect repetitive ASR hallucination loops (e.g. same n-gram >= max_repeat times)."""
    words = norm_text.split()
    if len(words) < max_repeat:
        return False
    for n in (1, 2, 3):
        if len(words) < n * max_repeat:
            continue
        streak = 1
        prev = tuple(words[:n])
        for idx in range(n, len(words) - n + 1, n):
            cur = tuple(words[idx : idx + n])
            if cur == prev:
                streak += 1
                if streak >= max_repeat:
                    return True
            else:
                prev = cur
                streak = 1
    return False


def _edit_distance(a: Sequence, b: Sequence) -> int:
    """Standard Levenshtein edit distance used when jiwer is unavailable."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def _compute_error_metrics(norm_a: str, norm_b: str) -> Tuple[float, float, int]:
    """Compute (wer, cer, word_diff) via jiwer when available, else exact Levenshtein."""
    try:
        import jiwer

        w_out = jiwer.process_words(norm_a, norm_b)
        word_diff = int(w_out.substitutions + w_out.insertions + w_out.deletions)
        wer = float(w_out.wer)
        cer = float(jiwer.cer(norm_a, norm_b))
        return wer, cer, word_diff
    except ImportError:
        wa, wb = norm_a.split(), norm_b.split()
        word_diff = _edit_distance(wa, wb)
        wer = word_diff / max(1, len(wa))
        char_diff = _edit_distance(list(norm_a), list(norm_b))
        cer = char_diff / max(1, len(norm_a))
        return wer, cer, word_diff


def compare_transcripts(asr_a: str, asr_b: str, p: dict = P) -> dict:
    """Apply Arabic normalization + jiwer WER/CER + 3-way agreement rules."""
    raw_a = _clean_asr_text(asr_a)
    raw_b = _clean_asr_text(asr_b)
    norm_a = normalize_arabic(raw_a)
    norm_b = normalize_arabic(raw_b)

    if not norm_a and not norm_b:
        return dict(
            asr_a_norm="",
            asr_b_norm="",
            wer=1.0,
            cer=1.0,
            word_diff=0,
            final_transcript="",
            status="difficult",
            transcript_source="",
        )

    if not norm_a or not norm_b:
        wdiff = len((norm_a or norm_b).split())
        status = "needs_review" if wdiff <= p["max_word_diff_review"] else "difficult"
        return dict(
            asr_a_norm=norm_a,
            asr_b_norm=norm_b,
            wer=1.0,
            cer=1.0,
            word_diff=wdiff,
            final_transcript="",
            status=status,
            transcript_source="",
        )

    wer, cer, word_diff = _compute_error_metrics(norm_a, norm_b)
    max_rep = int(p.get("hallucination_max_repeat", 4))
    if is_degenerate_transcript(norm_a, max_rep) or is_degenerate_transcript(norm_b, max_rep):
        return dict(
            asr_a_norm=norm_a,
            asr_b_norm=norm_b,
            wer=round(wer, 4),
            cer=round(cer, 4),
            word_diff=word_diff,
            final_transcript="",
            status="difficult",
            transcript_source="",
        )

    if norm_a == norm_b or cer <= p["max_cer_agree"]:
        status = "accepted"
        transcript_source = "auto_agree"
        final_transcript = raw_a  # store raw asr_a on auto-agree
    elif word_diff <= p["max_word_diff_review"]:
        status = "needs_review"
        transcript_source = ""
        final_transcript = ""
    else:
        status = "difficult"
        transcript_source = ""
        final_transcript = ""

    return dict(
        asr_a_norm=norm_a,
        asr_b_norm=norm_b,
        wer=round(wer, 4),
        cer=round(cer, 4),
        word_diff=word_diff,
        final_transcript=final_transcript,
        status=status,
        transcript_source=transcript_source,
    )


class BaseASRBackend:
    """Common pluggable ASR engine interface with explicit GPU cleanup."""

    def __init__(self, model_id: str, device: Optional[str] = None) -> None:
        self.model_id = model_id
        self.device = device or default_device()

    def transcribe_file(self, wav_path: Path) -> str:
        raise NotImplementedError

    def transcribe_batch(self, wav_paths: List[Path]) -> List[str]:
        return [self.transcribe_file(p) for p in wav_paths]

    def unload(self) -> None:
        for attr in ("model", "processor", "pipe"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _load_16k_mono(wav_path: Path) -> np.ndarray:
    audio, sr = sf.read(str(wav_path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    return np.asarray(audio, dtype=np.float32)


def _align_model_dtype_for_cuda(model, target_dtype) -> None:
    """Align stray bfloat16 modules/params/quant_states to target_dtype on float16 GPUs."""
    bf16 = getattr(torch, "bfloat16", None)
    if bf16 is None or target_dtype != getattr(torch, "float16", None):
        return
    if hasattr(model, "modules"):
        for mod in model.modules():
            if getattr(mod, "compute_dtype", None) == bf16:
                mod.compute_dtype = target_dtype
            w = getattr(mod, "weight", None)
            qs = getattr(w, "quant_state", None) if w is not None else None
            if qs is not None and getattr(qs, "dtype", None) == bf16:
                qs.dtype = target_dtype
    if hasattr(model, "parameters"):
        for p in model.parameters():
            if (
                getattr(p, "quant_state", None) is None
                and hasattr(p, "is_floating_point")
                and p.is_floating_point()
                and getattr(p, "dtype", None) == bf16
            ):
                p.data = p.data.to(target_dtype)
    if hasattr(model, "buffers"):
        for b in model.buffers():
            if hasattr(b, "is_floating_point") and b.is_floating_point() and getattr(b, "dtype", None) == bf16:
                b.data = b.data.to(target_dtype)
    cfg = getattr(model, "config", None)
    if cfg is not None and getattr(cfg, "torch_dtype", None) == bf16:
        cfg.torch_dtype = target_dtype


def _get_input_dtype(model, fallback_dtype):
    """Return the actual floating-point dtype expected by audio front-end layers."""
    for attr_path in (
        ("encoder", "subsampling"),
        ("model", "encoder", "subsampling"),
        ("audio_tower",),
        ("encoder",),
    ):
        cur = model
        for attr in attr_path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None and hasattr(cur, "parameters"):
            for p in cur.parameters():
                if hasattr(p, "is_floating_point") and p.is_floating_point():
                    return p.dtype
    if hasattr(model, "parameters"):
        for p in model.parameters():
            if hasattr(p, "is_floating_point") and p.is_floating_point():
                return p.dtype
    return getattr(model, "dtype", fallback_dtype)


class CohereTranscribeBackend(BaseASRBackend):
    """Hugging Face CohereAsrForConditionalGeneration backend (supports pre-quantized INT4 & runtime 4-bit)."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_A,
        device: Optional[str] = None,
        language: str = "ar",
        punctuation: bool = True,
        max_new_tokens: int = 256,
        load_in_4bit: bool = False,
    ) -> None:
        super().__init__(model_id, device)
        self.language = language
        self.punctuation = punctuation
        self.max_new_tokens = max_new_tokens

        from transformers import AutoProcessor, CohereAsrForConditionalGeneration

        dtype = _pick_torch_dtype(self.device)
        self.dtype = dtype
        is_prequant = any(tok in model_id.lower() for tok in ("int4", "4bit", "bnb"))
        load_kw = {
            "device_map": "auto" if self.device == "cuda" else None,
            "torch_dtype": dtype,
        }
        if load_in_4bit and not is_prequant and self.device == "cuda":
            load_kw["quantization_config"] = _make_bnb_4bit_config(dtype)

        try:
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = CohereAsrForConditionalGeneration.from_pretrained(model_id, **load_kw)
            if self.device != "cuda" and not is_prequant:
                self.model.to(self.device)
            if self.device == "cuda" and dtype == getattr(torch, "float16", None):
                _align_model_dtype_for_cuda(self.model, dtype)
            self.model.eval()
        except Exception as exc:
            msg = str(exc)
            if self.device != "cuda" and (is_prequant or load_in_4bit):
                raise RuntimeError(
                    f"Failed to load 4-bit quantized model '{model_id}' on CPU ({msg}). "
                    "bitsandbytes INT4 checkpoints require a CUDA GPU; switch to GPU (CUDA) mode "
                    "or set Model A to a non-quantized checkpoint for CPU execution."
                ) from exc
            if any(tok in msg.lower() for tok in ("401", "403", "gated", "restricted", "token")):
                raise RuntimeError(
                    f"Access denied loading gated model '{model_id}'. "
                    "Accept the model terms on its Hugging Face page, then run "
                    "`huggingface-cli login` or set `HF_TOKEN`."
                ) from exc
            raise

    def transcribe_file(self, wav_path: Path) -> str:
        audio = _load_16k_mono(wav_path)
        if len(audio) < 800 or float(np.abs(audio).max()) < 1e-7:
            return ""
        inputs = self.processor(
            audio,
            sampling_rate=SR,
            return_tensors="pt",
            language=self.language,
            punctuation=self.punctuation,
        )
        dev = getattr(self.model, "device", self.device)
        m_dtype = _get_input_dtype(self.model, self.dtype)
        moved = {}
        for k, v in inputs.items():
            if hasattr(v, "to"):
                if hasattr(v, "is_floating_point") and v.is_floating_point():
                    moved[k] = v.to(device=dev, dtype=m_dtype)
                else:
                    moved[k] = v.to(device=dev)
            else:
                moved[k] = v
        with torch.no_grad():
            outputs = self.model.generate(**moved, max_new_tokens=self.max_new_tokens)
        return self.processor.batch_decode(outputs, skip_special_tokens=True)[0].strip()


def _remap_qwen3_thinker_state_dict(raw_sd: dict, target_keys: Optional[set] = None) -> dict:
    """Remap thinker-prefixed Qwen3-ASR weights to native transformers Qwen3ASR keys."""
    def _pick(candidates: List[str]) -> str:
        if target_keys:
            for cand in candidates:
                if cand in target_keys:
                    return cand
        return candidates[0]

    remapped = {}
    for k, v in raw_sd.items():
        if k.startswith("thinker.audio_tower.proj1."):
            rest = k[len("thinker.audio_tower.proj1."):]
            nk = _pick([
                "model.multi_modal_projector.linear_1." + rest,
                "model.audio_tower.proj1." + rest,
                "audio_tower.proj1." + rest,
            ])
        elif k.startswith("thinker.audio_tower.proj2."):
            rest = k[len("thinker.audio_tower.proj2."):]
            nk = _pick([
                "model.multi_modal_projector.linear_2." + rest,
                "model.audio_tower.proj2." + rest,
                "audio_tower.proj2." + rest,
            ])
        elif k.startswith("thinker.audio_tower."):
            rest = k[len("thinker.audio_tower."):]
            nk = _pick([
                "model.audio_tower." + rest,
                "model.audio_encoder." + rest,
                "audio_tower." + rest,
            ])
        elif k.startswith("thinker.model."):
            rest = k[len("thinker.model."):]
            nk = _pick([
                "model.language_model." + rest,
                "language_model.model." + rest,
                "model." + rest,
            ])
        elif k.startswith("thinker.lm_head."):
            rest = k[len("thinker.lm_head."):]
            nk = _pick([
                "lm_head." + rest,
                "language_model.lm_head." + rest,
            ])
        elif k.startswith("thinker."):
            rest = k[len("thinker."):]
            nk = _pick([rest, "model." + rest])
        else:
            nk = k
        remapped[nk] = v

    lm_key = _pick(["lm_head.weight", "language_model.lm_head.weight"])
    if lm_key not in remapped:
        for emb_k in (
            "model.language_model.embed_tokens.weight",
            "language_model.model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ):
            if emb_k in remapped:
                remapped[lm_key] = remapped[emb_k]
                break
    return remapped


def _build_qwen3_config_from_thinker(raw_cfg: dict, config_cls):
    """Build Qwen3ASRConfig from nested thinker_config matching installed transformers field names."""
    tc = dict(raw_cfg.get("thinker_config") or {})
    ac = dict(tc.get("audio_config") or {})
    tx = dict(tc.get("text_config") or {})

    try:
        probe_cfg = config_cls()
        probe_ac = getattr(probe_cfg, "audio_config", None)
        probe_tx = getattr(probe_cfg, "text_config", None)
    except Exception:
        probe_cfg = None
        probe_ac = None
        probe_tx = None

    ac_model_type = getattr(probe_ac, "model_type", None)
    if ac_model_type:
        ac["model_type"] = ac_model_type
    else:
        ac.pop("model_type", None)

    tx_model_type = getattr(probe_tx, "model_type", None)
    if tx_model_type:
        tx["model_type"] = tx_model_type
    else:
        tx.pop("model_type", None)

    for rk in ("rope_scaling", "rope_parameters"):
        rp = tx.get(rk)
        if isinstance(rp, dict):
            rtype = rp.get("rope_type") or rp.get("type") or "default"
            if rtype == "default":
                cleaned = dict(rp)
                for bad_k in ("mrope_interleaved", "interleaved", "mrope_section"):
                    cleaned.pop(bad_k, None)
                tx[rk] = cleaned

    if probe_ac is not None:
        for k_a, k_b in (
            ("encoder_layers", "num_hidden_layers"),
            ("d_model", "hidden_size"),
            ("encoder_ffn_dim", "intermediate_size"),
            ("encoder_attention_heads", "num_attention_heads"),
        ):
            if hasattr(probe_ac, k_a) and k_a not in ac and k_b in ac:
                ac[k_a] = ac[k_b]
            if hasattr(probe_ac, k_b) and k_b not in ac and k_a in ac:
                ac[k_b] = ac[k_a]

    top_kw = {"audio_config": ac, "text_config": tx}
    for k, v in tc.items():
        if k not in ("audio_config", "text_config", "model_type", "architectures"):
            top_kw[k] = v
    for k in (
        "audio_token_id", "audio_token_index", "audio_start_token_id", "audio_end_token_id",
        "pad_token_id", "eos_token_id", "bos_token_id", "tie_word_embeddings",
    ):
        if k in raw_cfg and k not in top_kw:
            top_kw[k] = raw_cfg[k]

    if probe_cfg is not None:
        if hasattr(probe_cfg, "audio_token_id") and "audio_token_id" not in top_kw and "audio_token_index" in top_kw:
            top_kw["audio_token_id"] = top_kw["audio_token_index"]
        if hasattr(probe_cfg, "audio_token_index") and "audio_token_index" not in top_kw and "audio_token_id" in top_kw:
            top_kw["audio_token_index"] = top_kw["audio_token_id"]

    return config_cls(**top_kw)


def _load_qwen3_thinker_model(local_dir: Path, dtype, device: str):
    """Load thinker-formatted Qwen3-ASR checkpoints cleanly into native transformers."""
    from transformers import GenerationConfig, Qwen3ASRConfig, Qwen3ASRForConditionalGeneration

    raw_cfg = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
    cfg = _build_qwen3_config_from_thinker(raw_cfg, Qwen3ASRConfig)

    raw_sd = {}
    st_shards = sorted(local_dir.glob("*.safetensors"))
    if st_shards:
        from safetensors.torch import load_file

        for sf_path in st_shards:
            raw_sd.update(load_file(str(sf_path), device="cpu"))
    else:
        bin_shards = sorted(local_dir.glob("pytorch_model*.bin"))
        if not bin_shards:
            raise FileNotFoundError(f"No .safetensors or .bin weight shards found in {local_dir}")
        for bp in bin_shards:
            raw_sd.update(torch.load(str(bp), map_location="cpu", weights_only=True))

    model = Qwen3ASRForConditionalGeneration(cfg)
    target_keys = set(model.state_dict().keys()) if hasattr(model, "state_dict") else None
    remapped = _remap_qwen3_thinker_state_dict(raw_sd, target_keys=target_keys)
    if not remapped:
        raise RuntimeError(f"Empty checkpoint weights loaded from {local_dir}")

    load_res = model.load_state_dict(remapped, strict=False)
    missing = [k for k in getattr(load_res, "missing_keys", []) if k != "lm_head.weight"]
    if len(missing) > max(4, int(0.1 * len(remapped))):
        unexp = list(getattr(load_res, "unexpected_keys", []) or [])
        raise RuntimeError(
            f"Thinker-to-Qwen3ASR weight mapping incomplete ({len(missing)} missing keys, "
            f"sample: {missing[:5]}; unexpected sample: {unexp[:5]})"
        )
    if hasattr(model, "tie_weights"):
        model.tie_weights()
    gen_cfg_path = local_dir / "generation_config.json"
    if gen_cfg_path.is_file():
        model.generation_config = GenerationConfig.from_pretrained(str(local_dir))
    return model.to(device=device, dtype=dtype)


def _prepare_qwen3_inputs(processor, audio_arr: np.ndarray, wav_path: Path, language: str) -> dict:
    """Prepare Qwen3-ASR inputs with automatic fallback when apply_chat_template rejects continue_final_message."""
    if hasattr(processor, "apply_transcription_request"):
        try:
            return processor.apply_transcription_request(audio=str(wav_path), language=language)
        except ValueError as exc:
            if "continue_final_message" not in str(exc) and "chat template" not in str(exc).lower():
                raise

    audio_bos = str(getattr(processor, "audio_bos_token", None) or "<|audio_start|>")
    audio_tok = str(getattr(processor, "audio_token", None) or "<|audio_pad|>")
    audio_eos = str(getattr(processor, "audio_eos_token", None) or "<|audio_end|>")
    prompt = (
        "<|im_start|>system\n<|im_end|>\n"
        f"<|im_start|>user\n{audio_bos}{audio_tok}{audio_eos}<|im_end|>\n"
        f"<|im_start|>assistant\nlanguage {language}<asr_text>"
    )
    try:
        return processor(text=[prompt], audio=[audio_arr], sampling_rate=SR, return_tensors="pt")
    except TypeError:
        try:
            return processor(text=[prompt], audios=[audio_arr], sampling_rate=SR, return_tensors="pt")
        except TypeError:
            return processor(audio_arr, sampling_rate=SR, return_tensors="pt")


def _qwen3_feat_output_length(feat_len: int, n_window: int = 50) -> int:
    """Compute Qwen3ASREncoder output token count after 3x stride-2 CNN downsampling per chunk."""
    if feat_len <= 0:
        return 0
    chunk = max(1, int(n_window) * 2)

    def _conv3(n: int) -> int:
        if n <= 0:
            return 0
        for _ in range(3):
            n = (n - 1) // 2 + 1
        return n

    return (feat_len // chunk) * _conv3(chunk) + _conv3(feat_len % chunk)


def _align_qwen3_inputs(inputs: dict, model) -> dict:
    """Pad mel features/masks to a multiple of 2*n_window and sync audio placeholder token count."""
    out = dict(inputs)
    feat = out.get("input_features")

    if "input_features_mask" not in out or out["input_features_mask"] is None:
        if out.get("feature_attention_mask") is not None:
            out["input_features_mask"] = out.pop("feature_attention_mask")
        elif (
            feat is not None
            and hasattr(feat, "shape")
            and len(feat.shape) >= 2
            and hasattr(torch, "ones")
            and hasattr(torch, "long")
        ):
            out["input_features_mask"] = torch.ones((feat.shape[0], feat.shape[-1]), dtype=torch.long)
    out.pop("feature_attention_mask", None)

    cfg = getattr(model, "config", None)
    ac = getattr(cfg, "audio_config", None)
    n_window = int(getattr(ac, "n_window", 50) or 50)
    multiple = max(1, n_window * 2)
    f_pad = getattr(getattr(torch, "nn", None), "functional", None)

    mask = out.get("input_features_mask")
    unpadded_len: Optional[int] = None
    if mask is not None and hasattr(mask, "sum"):
        try:
            s_val = mask.sum(dim=-1)
            unpadded_len = int(s_val[0].item() if hasattr(s_val[0], "item") else s_val[0])
        except Exception:
            unpadded_len = None

    if feat is not None and hasattr(feat, "shape") and len(feat.shape) >= 2:
        cur_len = int(feat.shape[-1])
        if unpadded_len is None:
            unpadded_len = cur_len
        pad_len = (multiple - (cur_len % multiple)) % multiple
        target_len = cur_len
        if pad_len > 0 and f_pad is not None and hasattr(f_pad, "pad"):
            feat = f_pad.pad(feat, (0, pad_len), value=0.0)
            out["input_features"] = feat
            target_len = cur_len + pad_len
        if mask is not None and hasattr(mask, "shape") and len(mask.shape) >= 1 and f_pad is not None and hasattr(f_pad, "pad"):
            m_pad = target_len - int(mask.shape[-1])
            if m_pad > 0:
                mask = f_pad.pad(mask, (0, m_pad), value=0)
                out["input_features_mask"] = mask

    ids = out.get("input_ids")
    if (
        ids is not None
        and hasattr(ids, "shape")
        and len(ids.shape) == 2
        and ids.shape[0] == 1
        and hasattr(torch, "cat")
        and hasattr(torch, "full")
        and hasattr(torch, "ones")
    ):
        audio_token_id = getattr(cfg, "audio_token_id", None)
        if audio_token_id is None:
            audio_token_id = getattr(cfg, "audio_token_index", None)
        if audio_token_id is not None:
            expected_n: Optional[int] = None
            mask_now = out.get("input_features_mask")
            feat_lens_tensor = None
            if mask_now is not None and hasattr(mask_now, "sum"):
                try:
                    feat_lens_tensor = mask_now.sum(dim=-1)
                except Exception:
                    feat_lens_tensor = None
            if feat_lens_tensor is not None:
                for holder in (
                    getattr(getattr(model, "model", None), "audio_tower", None),
                    getattr(model, "model", None),
                    model,
                ):
                    fn = getattr(holder, "_get_feat_extract_output_lengths", None) if holder is not None else None
                    if callable(fn):
                        try:
                            res = fn(feat_lens_tensor)
                            r0 = res[0] if hasattr(res, "__getitem__") else res
                            expected_n = int(r0.item() if hasattr(r0, "item") else r0)
                            break
                        except Exception:
                            pass
            if expected_n is None:
                raw_len = unpadded_len if unpadded_len is not None else (int(feat.shape[-1]) if feat is not None and hasattr(feat, "shape") else 0)
                expected_n = _qwen3_feat_output_length(raw_len, n_window)

            try:
                pos = (ids[0] == int(audio_token_id)).nonzero(as_tuple=False).reshape(-1)
                cur_n = int(pos.numel()) if hasattr(pos, "numel") else len(pos)
            except Exception:
                cur_n = 0
                pos = []
            if cur_n > 0 and expected_n > 0 and cur_n != expected_n:
                first = int(pos[0].item() if hasattr(pos[0], "item") else pos[0])
                last = int(pos[-1].item() if hasattr(pos[-1], "item") else pos[-1])
                orig_shape = ids.shape
                id_fill = torch.full(
                    (1, expected_n), int(audio_token_id),
                    dtype=getattr(ids, "dtype", None), device=getattr(ids, "device", None),
                )
                out["input_ids"] = torch.cat([ids[:, :first], id_fill, ids[:, last + 1 :]], dim=1)
                am = out.get("attention_mask")
                if am is not None and hasattr(am, "shape") and am.shape == orig_shape:
                    am_fill = torch.ones(
                        (1, expected_n),
                        dtype=getattr(am, "dtype", None), device=getattr(am, "device", None),
                    )
                    out["attention_mask"] = torch.cat([am[:, :first], am_fill, am[:, last + 1 :]], dim=1)
    return out


class QwenAsrBackend(BaseASRBackend):
    """Audar-ASR / Qwen3-ASR backend via native transformers>=5.13.0 or fallback pipeline."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_B,
        device: Optional[str] = None,
        language: str = "Arabic",
        batch_size: int = 1,
        max_new_tokens: int = 256,
        load_in_4bit: bool = False,
    ) -> None:
        super().__init__(model_id, device)
        self.language = language
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.mode = "hf_qwen3_asr"

        dtype = _pick_torch_dtype(self.device)
        self.dtype = dtype
        try:
            from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration

            local_dir: Optional[Path] = Path(model_id) if Path(model_id).is_dir() else None
            if local_dir is None:
                try:
                    from huggingface_hub import snapshot_download

                    snap = snapshot_download(model_id)
                    if snap and Path(snap).is_dir():
                        local_dir = Path(snap)
                except Exception:
                    local_dir = None

            is_thinker_ckpt = False
            if local_dir is not None and (local_dir / "config.json").is_file():
                try:
                    raw_cfg = json.loads((local_dir / "config.json").read_text(encoding="utf-8"))
                    is_thinker_ckpt = ("thinker_config" in raw_cfg) and ("audio_config" not in raw_cfg)
                except Exception:
                    is_thinker_ckpt = False

            if is_thinker_ckpt and local_dir is not None:
                self.processor = AutoProcessor.from_pretrained(str(local_dir))
                self.model = _load_qwen3_thinker_model(local_dir, dtype=dtype, device=self.device)
            else:
                load_kw = {
                    "torch_dtype": dtype,
                    "device_map": "auto" if self.device == "cuda" else None,
                }
                if load_in_4bit and self.device == "cuda":
                    load_kw["quantization_config"] = _make_bnb_4bit_config(dtype)
                self.processor = AutoProcessor.from_pretrained(model_id)
                self.model = Qwen3ASRForConditionalGeneration.from_pretrained(model_id, **load_kw)
                if self.device != "cuda" and not load_in_4bit:
                    self.model.to(self.device)
            if self.device == "cuda" and dtype == getattr(torch, "float16", None):
                _align_model_dtype_for_cuda(self.model, dtype)
            self.model.eval()
        except ImportError:
            try:
                from qwen_asr import Qwen3ASRModel

                self.mode = "qwen_asr"
                load_kw = dict(
                    dtype=dtype,
                    device_map="cuda:0" if self.device == "cuda" else "cpu",
                    max_inference_batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                )
                if load_in_4bit and self.device == "cuda":
                    load_kw["quantization_config"] = _make_bnb_4bit_config(dtype)
                self.model = Qwen3ASRModel.from_pretrained(model_id, **load_kw)
            except ImportError:
                from transformers import pipeline

                self.mode = "hf_pipe"
                pipe_kw = dict(
                    model=model_id,
                    trust_remote_code=True,
                    torch_dtype=dtype,
                    device=0 if self.device == "cuda" else -1,
                )
                if load_in_4bit and self.device == "cuda":
                    pipe_kw["model_kwargs"] = {"quantization_config": _make_bnb_4bit_config(dtype)}
                self.pipe = pipeline("automatic-speech-recognition", **pipe_kw)

    def transcribe_file(self, wav_path: Path) -> str:
        return self.transcribe_batch([wav_path])[0]

    def transcribe_batch(self, wav_paths: List[Path]) -> List[str]:
        if self.mode == "hf_qwen3_asr":
            dev = getattr(self.model, "device", self.device)
            m_dtype = _get_input_dtype(self.model, self.dtype)
            out: List[str] = []
            for p in wav_paths:
                audio_arr = _load_16k_mono(p)
                if len(audio_arr) < 800 or float(np.abs(audio_arr).max()) < 1e-7:
                    out.append("")
                    continue
                inputs = _align_qwen3_inputs(
                    _prepare_qwen3_inputs(self.processor, audio_arr, p, self.language),
                    self.model,
                )
                moved = {}
                for k, v in inputs.items():
                    if hasattr(v, "to"):
                        if hasattr(v, "is_floating_point") and v.is_floating_point():
                            moved[k] = v.to(device=dev, dtype=m_dtype)
                        else:
                            moved[k] = v.to(device=dev)
                    else:
                        moved[k] = v
                with torch.no_grad():
                    outputs = self.model.generate(**moved, max_new_tokens=self.max_new_tokens)
                if "input_ids" in moved and hasattr(outputs, "__getitem__"):
                    prompt_len = moved["input_ids"].shape[1]
                    gen_ids = outputs[:, prompt_len:]
                else:
                    gen_ids = outputs
                decoded = None
                for dec_kw in (
                    {"return_format": "transcription_only", "skip_special_tokens": True},
                    {"return_format": "transcription_only"},
                ):
                    try:
                        cand = self.processor.batch_decode(gen_ids, **dec_kw)
                        cand_txt = cand[0] if isinstance(cand, (list, tuple)) and cand else ("" if isinstance(cand, (list, tuple)) else cand)
                        if _clean_asr_text(cand_txt):
                            decoded = cand
                            break
                    except (TypeError, ValueError):
                        decoded = None
                if decoded is None:
                    decoded = self.processor.batch_decode(gen_ids, skip_special_tokens=True)
                txt = decoded[0] if isinstance(decoded, (list, tuple)) and decoded else ("" if isinstance(decoded, (list, tuple)) else decoded)
                out.append(_clean_asr_text(txt))
            return out
        if self.mode == "qwen_asr":
            results = self.model.transcribe(
                audio=[str(p) for p in wav_paths],
                language=[self.language] * len(wav_paths),
            )
            return [_clean_asr_text(getattr(r, "text", str(r))) for r in results]
        out = []
        for p in wav_paths:
            res = self.pipe(str(p))
            out.append(_clean_asr_text(res.get("text", "") if isinstance(res, dict) else str(res)))
        return out


class FasterWhisperBackend(BaseASRBackend):
    """Optional faster-whisper backend for model swaps / comparisons."""

    def __init__(self, model_id: str, device: Optional[str] = None, language: str = "ar") -> None:
        super().__init__(model_id, device)
        from faster_whisper import WhisperModel

        clean_id = model_id.split("whisper:", 1)[-1]
        compute_type = "float16" if self.device == "cuda" else "int8"
        self.language = language
        self.model = WhisperModel(clean_id, device=self.device, compute_type=compute_type)

    def transcribe_file(self, wav_path: Path) -> str:
        segs, _ = self.model.transcribe(
            str(wav_path),
            language=self.language,
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segs).strip()


class HfPipelineBackend(BaseASRBackend):
    """Generic Hugging Face ASR pipeline backend (supports MMS adapter='ara')."""

    def __init__(self, model_id: str, device: Optional[str] = None) -> None:
        super().__init__(model_id, device)
        from transformers import pipeline

        clean_id = model_id.split("hf:", 1)[-1]
        kw = {}
        if "mms" in clean_id.lower():
            kw["model_kwargs"] = {"target_lang": "ara", "ignore_mismatched_sizes": True}
        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=clean_id,
            device=0 if self.device == "cuda" else -1,
            **kw,
        )

    def transcribe_file(self, wav_path: Path) -> str:
        res = self.pipe(str(wav_path))
        return (res.get("text", "") if isinstance(res, dict) else str(res)).strip()


def create_backend(model_spec: str, device: Optional[str] = None, p: dict = P) -> BaseASRBackend:
    """Instantiate the matching ASR backend from a Hugging Face repo ID or prefix."""
    low = model_spec.lower()
    use_4bit = bool(p.get("load_in_4bit", False))
    if low.startswith("cohere:") or "cohere-transcribe" in low:
        return CohereTranscribeBackend(
            model_id=model_spec.split("cohere:", 1)[-1],
            device=device,
            language=p["language_a"],
            punctuation=p["punctuation_a"],
            max_new_tokens=p["max_new_tokens"],
            load_in_4bit=use_4bit,
        )
    if low.startswith("qwen:") or "audar" in low or "qwen" in low:
        return QwenAsrBackend(
            model_id=model_spec.split("qwen:", 1)[-1],
            device=device,
            language=p["language_b"],
            batch_size=p["batch_size_b"],
            max_new_tokens=p["max_new_tokens"],
            load_in_4bit=use_4bit,
        )
    if low.startswith("whisper:") or "faster-whisper" in low or low in {
        "tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo", "turbo",
    }:
        return FasterWhisperBackend(model_id=model_spec, device=device, language=p["language_a"])
    return HfPipelineBackend(model_id=model_spec, device=device)


def transcribe_segment(
    wav_path,
    backend_a: BaseASRBackend,
    backend_b: BaseASRBackend,
    dialect_tagger: Optional[Adi20DialectTagger] = None,
    p: dict = P,
) -> dict:
    """Transcribe and score one WAV segment (reusable in Step 8 after manual edits)."""
    wav_path = Path(wav_path)
    text_a = backend_a.transcribe_file(wav_path)
    text_b = backend_b.transcribe_file(wav_path)
    comp = compare_transcripts(text_a, text_b, p=p)
    if dialect_tagger is not None:
        raw_d = dialect_tagger.predict_file(wav_path)
        d_res = {
            "dialect": raw_d.get("dialect", ""),
            "dialect_conf": raw_d.get("dialect_conf", np.nan),
            "dialect_top2": raw_d.get("dialect_top2", ""),
            "dialect_raw": raw_d.get("dialect_raw", raw_d.get("dialect", "")),
            "dialect_raw_conf": raw_d.get("dialect_raw_conf", raw_d.get("dialect_conf", np.nan)),
            "dialect_cluster": raw_d.get("dialect_cluster", ""),
        }
    else:
        d_res = dict(
            dialect="",
            dialect_conf=np.nan,
            dialect_top2="",
            dialect_raw="",
            dialect_raw_conf=np.nan,
            dialect_cluster="",
        )
    return dict(
        asr_a=text_a,
        asr_b=text_b,
        **comp,
        asr_model_a=backend_a.model_id,
        asr_model_b=backend_b.model_id,
        **d_res,
    )


def recompute_agreement(
    asr_df_or_csv,
    max_cer_agree: float = 0.02,
    max_word_diff_review: int = 3,
    p: dict = P,
) -> pd.DataFrame:
    """Re-apply agreement thresholds without re-running ASR; preserves human_* rows."""
    is_path = isinstance(asr_df_or_csv, (str, Path))
    df = pd.read_csv(asr_df_or_csv) if is_path else asr_df_or_csv.copy()
    if df.empty:
        if is_path:
            df.to_csv(asr_df_or_csv, index=False)
        return df

    local_p = {
        **p,
        "max_cer_agree": max_cer_agree,
        "max_word_diff_review": max_word_diff_review,
    }
    rows = df.to_dict("records")
    for row in rows:
        tsrc = str(row.get("transcript_source", "") or "")
        if tsrc.startswith("human_"):
            continue
        clean_a = _clean_asr_text(row.get("asr_a", ""))
        clean_b = _clean_asr_text(row.get("asr_b", ""))
        row["asr_a"] = clean_a
        row["asr_b"] = clean_b
        comp = compare_transcripts(clean_a, clean_b, p=local_p)
        row.update(comp)

    out = pd.DataFrame(rows, columns=list(df.columns))
    if is_path:
        out.to_csv(asr_df_or_csv, index=False)
    return out


def export_transcript_txts(
    asr_df_or_csv,
    out_dir: Optional[Path] = None,
    only_accepted: bool = True,
) -> int:
    """Write matching UTF-8 <seg_id>.txt files alongside segment .wav deliverables."""
    if isinstance(asr_df_or_csv, (str, Path)):
        src_path = Path(asr_df_or_csv)
        df = pd.read_csv(src_path)
        if out_dir is None:
            stem_name = src_path.stem.replace("_asr", "")
            out_dir = src_path.parent / f"{stem_name}_segments"
    else:
        df = asr_df_or_csv
        if out_dir is None:
            raise ValueError("out_dir must be specified when passing a DataFrame")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for r in df.itertuples():
        if only_accepted and getattr(r, "status", "") != "accepted":
            continue
        text = getattr(r, "final_transcript", "")
        if text is None or (isinstance(text, float) and math.isnan(text)):
            text = ""
        text = str(text).strip()
        if not text:
            continue
        (out_dir / f"{r.seg_id}.txt").write_text(text + "\n", encoding="utf-8")
        written += 1
    print(f"exported {written} .txt transcripts to {out_dir}")
    return written


def _ensure_segment_wavs(df: pd.DataFrame, wav: Path, seg_dir: Path) -> Dict[str, Path]:
    seg_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    full_wav = None
    for r in df.itertuples():
        fname = str(getattr(r, "file", "") or f"{r.seg_id}.wav")
        fp = seg_dir / fname
        if not fp.is_file():
            if full_wav is None:
                full_wav, sr_w = sf.read(str(wav), dtype="int16")
                assert sr_w == SR, f"expected {SR} Hz WAV, got {sr_w}"
            s_i = max(0, int(round(float(r.start) * SR)))
            e_i = min(len(full_wav), int(round(float(r.end) * SR)))
            sf.write(str(fp), full_wav[s_i:e_i], SR, subtype="PCM_16")
        paths[r.seg_id] = fp
    return paths


def _load_asr_cache(cache_path: Path, model_a: str, model_b: str, force: bool) -> dict:
    if cache_path.is_file() and not force:
        c = json.loads(cache_path.read_text(encoding="utf-8"))
        cache_a = dict(c.get("asr_a", {})) if c.get("asr_a_model") == model_a else {}
        cache_b = dict(c.get("asr_b", {})) if c.get("asr_b_model") == model_b else {}
        return {
            "asr_a_model": model_a,
            "asr_b_model": model_b,
            "asr_a": cache_a,
            "asr_b": cache_b,
        }
    return {"asr_a_model": model_a, "asr_b_model": model_b, "asr_a": {}, "asr_b": {}}


def _save_asr_cache(cache_path: Path, cache: dict) -> None:
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def _print_summary(df: pd.DataFrame) -> None:
    if df.empty:
        print("\nasr: 0 segments (empty)")
        return
    n = len(df)
    counts = df["status"].value_counts()
    acc = sum(1 for s in df["status"] if s == "accepted")
    rev = sum(1 for s in df["status"] if s == "needs_review")
    diff = sum(1 for s in df["status"] if s == "difficult")
    print(
        f"\nasr segments: {n} | accepted: {acc} ({acc / n * 100:.1f}%) | "
        f"needs_review: {rev} ({rev / n * 100:.1f}%) | difficult: {diff} ({diff / n * 100:.1f}%)"
    )
    print(f"mean WER: {df['wer'].mean():.3f} | mean CER: {df['cer'].mean():.3f}")
    if "snr_label" in df.columns:
        for grp in ("clean", "noisy"):
            sub = df[df["snr_label"] == grp]
            if not sub.empty:
                a_pct = sum(1 for s in sub["status"] if s == "accepted") / len(sub) * 100.0
                print(f"  {grp:5s} (n={len(sub)}): accepted {a_pct:.1f}% | mean CER {sub['cer'].mean():.3f}")
    if "dialect" in df.columns and any(str(d) for d in df["dialect"]):
        if "dialect_cluster" in df.columns:
            clusters = {str(c) for c in df["dialect_cluster"] if str(c)}
            if clusters:
                print(f"dialect speaker clusters: {len(clusters)}")
        print("dialect counts (processed):\n" + df["dialect"].value_counts().to_string())
        if "dialect_raw" in df.columns and any(
            str(r) != str(p) for r, p in zip(df["dialect_raw"], df["dialect"])
        ):
            print("dialect counts (raw):\n" + df["dialect_raw"].value_counts().to_string())


def run(
    wav,
    model_a: str = DEFAULT_MODEL_A,
    model_b: str = DEFAULT_MODEL_B,
    run_dialect: bool = True,
    dialect_model: str = DEFAULT_DIALECT_MODEL,
    cer_agree: float = 0.02,
    word_diff_review: int = 3,
    batch_size: Optional[int] = None,
    load_in_4bit: bool = False,
    device: Optional[str] = None,
    force: bool = False,
    export_txt: bool = False,
    p: dict = P,
) -> pd.DataFrame:
    """Run dual ASR, Arabic normalization, agreement rules, and optional dialect tagging."""
    local_p = {
        **p,
        "max_cer_agree": cer_agree,
        "max_word_diff_review": word_diff_review,
        "batch_size_b": batch_size if batch_size is not None else p.get("batch_size_b", 1),
        "load_in_4bit": load_in_4bit or bool(p.get("load_in_4bit", False)),
    }
    wav = Path(wav)
    stem = wav.with_suffix("")
    snr_csv = Path(f"{stem}_snr.csv")
    seg_csv = Path(f"{stem}_segments.csv")
    in_csv = snr_csv if snr_csv.is_file() else seg_csv
    df_in = pd.read_csv(in_csv)
    out_csv = Path(f"{stem}_asr.csv")

    if df_in.empty:
        empty_cols = list(df_in.columns) + [c for c in ASR_COLS if c not in df_in.columns]
        empty_df = pd.DataFrame([], columns=empty_cols)
        empty_df.to_csv(out_csv, index=False)
        _print_summary(empty_df)
        return empty_df

    seg_dir = Path(f"{stem}_segments")
    seg_paths = _ensure_segment_wavs(df_in, wav, seg_dir)
    dev = device or default_device()
    cache_path = Path(f"{stem}_asr_cache.json")
    cache = _load_asr_cache(cache_path, model_a, model_b, force)
    cache_dirty = False
    for sec in ("asr_a", "asr_b"):
        sec_map = cache.get(sec, {})
        if isinstance(sec_map, dict):
            for sid_k, raw_v in list(sec_map.items()):
                cleaned_v = _clean_asr_text(raw_v)
                if cleaned_v != raw_v:
                    sec_map[sid_k] = cleaned_v
                    cache_dirty = True
    if cache_dirty:
        _save_asr_cache(cache_path, cache)

    # Pass 1: Model A (Cohere Transcribe Arabic by default) -> unload to free VRAM
    missing_a = [sid for sid in df_in["seg_id"] if sid not in cache["asr_a"]]
    cached_a = len(df_in) - len(missing_a)
    if cached_a > 0:
        print(f"ASR-A: reusing {cached_a}/{len(df_in)} cached segments", flush=True)
    if missing_a:
        backend_a = create_backend(model_a, device=dev, p=local_p)
        try:
            for idx, sid in enumerate(tqdm(missing_a, desc="ASR-A"), start=1):
                cache["asr_a"][sid] = backend_a.transcribe_file(seg_paths[sid])
                if idx % 10 == 0 or idx == len(missing_a):
                    _save_asr_cache(cache_path, cache)
        finally:
            backend_a.unload()

    # Pass 2: Model B (Audar ASR V1 Turbo by default) -> unload to free VRAM
    missing_b = [sid for sid in df_in["seg_id"] if sid not in cache["asr_b"]]
    cached_b = len(df_in) - len(missing_b)
    if cached_b > 0:
        print(f"ASR-B: reusing {cached_b}/{len(df_in)} cached segments", flush=True)
    if missing_b:
        backend_b = create_backend(model_b, device=dev, p=local_p)
        bs = max(1, int(local_p.get("batch_size_b", 8)))
        try:
            for start in tqdm(range(0, len(missing_b), bs), desc="ASR-B"):
                batch_ids = missing_b[start : start + bs]
                texts = backend_b.transcribe_batch([seg_paths[sid] for sid in batch_ids])
                for sid, txt in zip(batch_ids, texts):
                    cache["asr_b"][sid] = txt
                _save_asr_cache(cache_path, cache)
        finally:
            backend_b.unload()

    # Pass 3: Arabic dialect tagging (NADI-26 ECAPA-TDNN + VoxCeleb speaker clustering)
    dialect_preds: Dict[str, dict] = {}
    if run_dialect:
        d_cache_path = Path(f"{stem}_dialect_cache.json")
        dialect_preds = dialect.collect_dialect_predictions(
            df=df_in,
            wav=wav,
            seg_dir=seg_dir,
            seg_paths=seg_paths,
            repo_id=dialect_model,
            speaker_model=DEFAULT_SPEAKER_EMBED_MODEL,
            device=dev,
            cache_path=d_cache_path,
            force=force,
            use_speaker_embed=True,
            tagger_cls=Adi20DialectTagger,
        )

    dur_map = {
        r.seg_id: max(0.0, float(r.end) - float(r.start))
        for r in df_in.itertuples()
        if hasattr(r, "start") and hasattr(r, "end")
    }
    qual_map = dialect._extract_quality_map(df_in)
    dialect_final = (
        cluster_and_pool_dialects(
            dialect_preds,
            durations=dur_map,
            qualities=qual_map,
            sim_threshold=DEFAULT_DIALECT_SIM_THRESHOLD,
        )
        if run_dialect
        else {}
    )

    # Pass 4: Agreement scoring & output CSV
    rows = []
    for r in df_in.itertuples():
        sid = r.seg_id
        ta = cache["asr_a"].get(sid, "")
        tb = cache["asr_b"].get(sid, "")
        comp = compare_transcripts(ta, tb, p=local_p)
        if run_dialect:
            df_entry = dialect_final.get(sid, {})
            d_res = {
                "dialect": df_entry.get("dialect", "UNK"),
                "dialect_conf": df_entry.get("dialect_conf", 0.0),
                "dialect_top2": df_entry.get("dialect_top2", ""),
                "dialect_raw": df_entry.get("dialect_raw", df_entry.get("dialect", "UNK")),
                "dialect_raw_conf": df_entry.get("dialect_raw_conf", df_entry.get("dialect_conf", 0.0)),
                "dialect_cluster": df_entry.get("dialect_cluster", ""),
            }
        else:
            d_res = dict(
                dialect="",
                dialect_conf=np.nan,
                dialect_top2="",
                dialect_raw="",
                dialect_raw_conf=np.nan,
                dialect_cluster="",
            )
        rows.append(
            dict(
                asr_a=ta,
                asr_b=tb,
                **comp,
                asr_model_a=model_a,
                asr_model_b=model_b,
                **d_res,
            )
        )

    df = df_in.copy()
    for col in ASR_COLS:
        df[col] = [row[col] for row in rows]

    df.to_csv(out_csv, index=False)
    print("\nwritten:", out_csv)
    _print_summary(df)

    if export_txt:
        export_transcript_txts(df, out_dir=seg_dir, only_accepted=True)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Dual Arabic ASR + Agreement + Dialect Tagging (Step 6)")
    ap.add_argument("wav", help="Path to 16 kHz mono WAV")
    ap.add_argument("--model-a", default=DEFAULT_MODEL_A, help="Primary ASR model A")
    ap.add_argument("--model-b", default=DEFAULT_MODEL_B, help="Secondary ASR model B")
    ap.add_argument("--no-dialect", action="store_true", help="Skip ADI-20 dialect tagging")
    ap.add_argument("--dialect-model", default=DEFAULT_DIALECT_MODEL, help="Dialect tagger model ID")
    ap.add_argument("--cer-agree", type=float, default=0.02, help="Auto-agree CER ceiling (default 0.02)")
    ap.add_argument("--word-diff-review", type=int, default=3, help="Max word diffs for needs_review")
    ap.add_argument("--batch-size", type=int, default=1, help="Batch size for Model B (default 1 for 4 GB VRAM)")
    ap.add_argument("--load-in-4bit", action="store_true", help="Enable runtime NF4 4-bit quantization (CUDA)")
    ap.add_argument("--device", default=None, help="cuda or cpu (auto-detected if omitted)")
    ap.add_argument("--force", action="store_true", help="Ignore caches and re-run models")
    ap.add_argument("--export-txt", action="store_true", help="Write <seg_id>.txt beside accepted WAVs")
    args = ap.parse_args()
    run(
        args.wav,
        model_a=args.model_a,
        model_b=args.model_b,
        run_dialect=not args.no_dialect,
        dialect_model=args.dialect_model,
        cer_agree=args.cer_agree,
        word_diff_review=args.word_diff_review,
        batch_size=args.batch_size,
        load_in_4bit=args.load_in_4bit,
        device=args.device,
        force=args.force,
        export_txt=args.export_txt,
    )
