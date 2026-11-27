# project_state.py -- Pure-stdlib state model, overrides, audit log & WAV slicing for Step 8 GUI
import copy
import csv
import datetime as dt
import difflib
import html
import json
import math
import re
import shutil
import urllib.parse
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SR = 16000
VIDEO_EXTS = {
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v",
    ".flv", ".ts", ".wmv", ".mpg", ".mpeg", ".3gp",
}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma"}
MEDIA_EXTS = VIDEO_EXTS | AUDIO_EXTS
REGION_LABELS = ["speech", "music", "silence", "mixed"]
SEGMENT_LABELS = ["speech", "mixed", "music"]
SNR_LABELS = ["clean", "noisy"]

REGION_COLS = ["region_id", "start", "end", "label", "confidence", "source"]
SEG_COLS = [
    "video_id", "seg_id", "start", "end", "duration", "label",
    "region_id", "region_confidence", "start_edge", "end_edge",
    "needs_check", "file",
]
DIALECT_NAMES: Dict[str, str] = {
    "MSA": "Modern Standard Arabic",
    "ALG": "Algerian Arabic",
    "BAH": "Bahraini Arabic",
    "EGY": "Egyptian Arabic",
    "IRA": "Iraqi Arabic",
    "IRQ": "Iraqi Arabic",
    "JOR": "Jordanian Arabic",
    "KSA": "Saudi Arabic",
    "KUW": "Kuwaiti Arabic",
    "LEB": "Lebanese Arabic",
    "LIB": "Libyan Arabic",
    "MAU": "Mauritanian Arabic",
    "MOR": "Moroccan Arabic",
    "OMA": "Omani Arabic",
    "PAL": "Palestinian Arabic",
    "QAT": "Qatari Arabic",
    "SUD": "Sudanese Arabic",
    "SYR": "Syrian Arabic",
    "TUN": "Tunisian Arabic",
    "UAE": "Emirati Arabic",
    "YEM": "Yemeni Arabic",
    "UNK": "Unknown / Silent",
}
CORPUS_COLS = [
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
SUBMISSION_COLS = [
    "start", "end", "label", "snr", "quality",
    "model_A_transcript", "model_B_transcript", "final_transcript",
    "status", "review_status", "automatic_status",
    "segment_id", "audio_file", "changed_by", "changed_at", "change_log",
]
_SNR_OWNED_COLS = (
    "snr_energy_db", "snr_energy_source", "snr_wada_db", "snr_squim_db",
    "squim_stoi", "squim_pesq", "snr_combined_db", "snr_label", "snr_disagree", "snr_source",
)
_ASR_OWNED_COLS = (
    "asr_a", "asr_b", "asr_a_norm", "asr_b_norm", "wer", "cer", "word_diff",
    "final_transcript", "status", "transcript_source", "asr_model_a", "asr_model_b",
)
_DIALECT_OWNED_COLS = (
    "dialect", "dialect_conf", "dialect_top2", "dialect_raw", "dialect_raw_conf", "dialect_cluster",
)


def _parse_opt_float(val) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if math.isnan(f) else f
    except (ValueError, TypeError):
        return None


def expand_dialect_name(code: str) -> str:
    """Expand a 3-letter NADI ADI-20 dialect code to its full English name."""
    clean = str(code or "").strip()
    if not clean:
        return ""
    return DIALECT_NAMES.get(clean.upper(), clean)


def format_dialect_cell(item: dict) -> str:
    """Format compact dialect code + confidence percentage for table display."""
    code = str(item.get("dialect") or "").strip()
    if not code:
        return "-"
    conf = _parse_opt_float(item.get("dialect_conf"))
    if conf is not None and 0.0 <= conf <= 1.0:
        return f"{code} ({conf * 100:.0f}%)"
    return code


def format_dialect_tooltip(item: dict) -> str:
    """Format multi-line hover tooltip with expanded dialect name, confidence, raw verdict & cluster."""
    code = str(item.get("dialect") or "").strip()
    if not code:
        return "No dialect prediction available."
    full = expand_dialect_name(code)
    lines = [f"{code} — {full}" if full != code else code]
    conf = _parse_opt_float(item.get("dialect_conf"))
    if conf is not None and 0.0 <= conf <= 1.0:
        lines.append(f"Processed Confidence: {conf * 100:.1f}%")
    raw_code = str(item.get("dialect_raw") or "").strip()
    raw_conf = _parse_opt_float(item.get("dialect_raw_conf"))
    if raw_code:
        raw_full = expand_dialect_name(raw_code)
        raw_desc = f"{raw_code} — {raw_full}" if raw_full != raw_code else raw_code
        raw_c_str = f" ({raw_conf * 100:.1f}%)" if (raw_conf is not None and 0.0 <= raw_conf <= 1.0) else ""
        if raw_code != code:
            lines.append(f"Raw Segment Verdict: {raw_desc}{raw_c_str} (adjusted by speaker clustering)")
        else:
            lines.append(f"Raw Segment Verdict: {raw_desc}{raw_c_str}")
    cluster = str(item.get("dialect_cluster") or "").strip()
    if cluster:
        lines.append(f"Speaker Cluster: {cluster}")
    top2 = str(item.get("dialect_top2") or "").strip()
    if top2:
        lines.append(f"Top-2: {top2}")
    return "\n".join(lines)


def make_seg_id(vid: str, start_s: float, end_s: float) -> str:
    """Create deterministic timestamp-based segment ID matching segment.py."""
    return f"{vid}_{int(round(start_s * 1000)):08d}_{int(round(end_s * 1000)):08d}"


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _to_float(val, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        f = float(val)
        return default if math.isnan(f) else f
    except (ValueError, TypeError):
        return default


def _to_int(val, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


def _to_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes")


def wav_duration_sec(wav_path: Path) -> float:
    if not wav_path.is_file():
        return 0.0
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        return w.getnframes() / float(sr) if sr else 0.0


def slice_wav_pcm16(src_wav: Path, start_s: float, end_s: float, dst_wav: Path) -> Path:
    """Slice [start_s, end_s] from src_wav into dst_wav using pure stdlib wave."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(src_wav), "rb") as r:
        ch = r.getnchannels()
        sw = r.getsampwidth()
        sr = r.getframerate()
        tot = r.getnframes()
        f0 = max(0, min(tot, int(round(start_s * sr))))
        f1 = max(f0, min(tot, int(round(end_s * sr))))
        r.setpos(f0)
        raw = r.readframes(f1 - f0)

    with wave.open(str(dst_wav), "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(sw)
        w.setframerate(sr)
        w.writeframes(raw)
    return dst_wav


def highlight_word_diffs(text_a: str, text_b: str) -> Tuple[str, str]:
    """Return RTL HTML snippets highlighting differing words between ASR-A and ASR-B."""
    wa = (text_a or "").split()
    wb = (text_b or "").split()
    sm = difflib.SequenceMatcher(a=wa, b=wb)
    out_a: List[str] = []
    out_b: List[str] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        seg_a = " ".join(html.escape(w) for w in wa[i1:i2])
        seg_b = " ".join(html.escape(w) for w in wb[j1:j2])
        if tag == "equal":
            if seg_a:
                out_a.append(seg_a)
            if seg_b:
                out_b.append(seg_b)
        elif tag == "replace":
            if seg_a:
                out_a.append(f'<span style="background:#713F12;color:#FEF08A;padding:1px 4px;border-radius:3px;">{seg_a}</span>')
            if seg_b:
                out_b.append(f'<span style="background:#713F12;color:#FEF08A;padding:1px 4px;border-radius:3px;">{seg_b}</span>')
        elif tag == "delete":
            if seg_a:
                out_a.append(f'<span style="background:#7F1D1D;color:#FECACA;padding:1px 4px;border-radius:3px;">{seg_a}</span>')
        elif tag == "insert":
            if seg_b:
                out_b.append(f'<span style="background:#14532D;color:#BBF7D0;padding:1px 4px;border-radius:3px;">{seg_b}</span>')
    return (
        f'<div dir="rtl" style="font-size:14px;line-height:1.7;color:#F1F5F9;">{" ".join(out_a) or "<i>(empty)</i>"}</div>',
        f'<div dir="rtl" style="font-size:14px;line-height:1.7;color:#F1F5F9;">{" ".join(out_b) or "<i>(empty)</i>"}</div>',
    )


def compute_word_diff_chunks(text_a: str, text_b: str) -> List[dict]:
    """Split text_a and text_b into ordered equal/diff chunks with sequential diff IDs."""
    wa = (text_a or "").split()
    wb = (text_b or "").split()
    sm = difflib.SequenceMatcher(a=wa, b=wb)
    chunks: List[dict] = []
    diff_id = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        seg_a = " ".join(wa[i1:i2])
        seg_b = " ".join(wb[j1:j2])
        if tag == "equal":
            if seg_a:
                chunks.append({"kind": "equal", "tag": "equal", "a": seg_a, "b": seg_b, "diff_id": None})
        else:
            chunks.append({"kind": "diff", "tag": tag, "a": seg_a, "b": seg_b, "diff_id": diff_id})
            diff_id += 1
    return chunks


def assemble_diff_choices(
    chunks: List[dict],
    choices: Optional[Dict[int, str]] = None,
    default_side: str = "a",
) -> str:
    """Assemble final transcript from diff chunks and per-diff A/B choices."""
    picked = choices or {}
    parts: List[str] = []
    for c in chunks:
        if c["kind"] == "equal":
            txt = c["a"]
        else:
            side = picked.get(c["diff_id"], default_side)
            txt = c["b"] if side == "b" else c["a"]
        if txt:
            parts.append(txt)
    return " ".join(parts)


def render_interactive_word_diffs(
    text_a: str,
    text_b: str,
    choices: Optional[Dict[int, str]] = None,
) -> Tuple[str, str, List[dict]]:
    """Render clickable RTL HTML diff views for ASR-A and ASR-B plus parsed chunk metadata."""
    chunks = compute_word_diff_chunks(text_a, text_b)
    picked = choices or {}
    out_a: List[str] = []
    out_b: List[str] = []

    def _anchor(did: int, side: str, label_html: str, style: str) -> str:
        return f'<a href="pick:{did}:{side}" style="{style}">{label_html}</a>'

    for c in chunks:
        if c["kind"] == "equal":
            esc = html.escape(c["a"])
            out_a.append(esc)
            out_b.append(esc)
            continue

        did = int(c["diff_id"])
        tag = c["tag"]
        sel = picked.get(did)
        txt_a = html.escape(c["a"]) if c["a"] else ("✓ omitted" if sel == "a" else "omit")
        txt_b = html.escape(c["b"]) if c["b"] else ("✓ omitted" if sel == "b" else "omit")

        if sel == "a":
            st_a = "background:#14532D;color:#BBF7D0;border:1px solid #22C55E;font-weight:700;text-decoration:none;padding:1px 6px;border-radius:4px;"
            st_b = "background:#1E293B;color:#64748B;text-decoration:line-through;padding:1px 6px;border-radius:4px;"
        elif sel == "b":
            st_a = "background:#1E293B;color:#64748B;text-decoration:line-through;padding:1px 6px;border-radius:4px;"
            st_b = "background:#14532D;color:#BBF7D0;border:1px solid #22C55E;font-weight:700;text-decoration:none;padding:1px 6px;border-radius:4px;"
        elif tag == "replace":
            st_a = "background:#713F12;color:#FEF08A;text-decoration:underline;padding:1px 6px;border-radius:4px;"
            st_b = st_a
        elif tag == "delete":
            st_a = "background:#7F1D1D;color:#FECACA;text-decoration:underline;padding:1px 6px;border-radius:4px;"
            st_b = "background:#1E293B;color:#94A3B8;border:1px dashed #475569;text-decoration:none;padding:1px 5px;border-radius:4px;font-size:12px;"
        else:  # insert
            st_a = "background:#1E293B;color:#94A3B8;border:1px dashed #475569;text-decoration:none;padding:1px 5px;border-radius:4px;font-size:12px;"
            st_b = "background:#1E3A8A;color:#BFDBFE;text-decoration:underline;padding:1px 6px;border-radius:4px;"

        out_a.append(_anchor(did, "a", txt_a if c["a"] else f"[{txt_a}]", st_a))
        out_b.append(_anchor(did, "b", txt_b if c["b"] else f"[{txt_b}]", st_b))

    wrap_style = "font-size:15px;line-height:1.9;color:#F1F5F9;"
    return (
        f'<div dir="rtl" style="{wrap_style}">{" ".join(out_a) or "<i>(empty)</i>"}</div>',
        f'<div dir="rtl" style="{wrap_style}">{" ".join(out_b) or "<i>(empty)</i>"}</div>',
        chunks,
    )


def _is_source_media(p: Path) -> bool:
    if not p.is_file():
        return False
    low = p.name.lower()
    if low == "audio.wav" or low.endswith(".part") or low.endswith(".ytdl"):
        return False
    return p.suffix.lower() in MEDIA_EXTS


def find_video_in_folder(folder: Path) -> Optional[Path]:
    """Locate the video or source audio file inside folder (respecting meta.json and renamed filenames)."""
    folder = Path(folder)
    if not folder.is_dir():
        return None
    meta_path = folder / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            vp = meta.get("video_path")
            if vp:
                p = Path(vp)
                if _is_source_media(p):
                    return p
                rel = folder / p.name
                if _is_source_media(rel):
                    return rel
        except Exception:
            pass

    named = [p for p in folder.glob("video.*") if _is_source_media(p)]
    if named:
        named.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return named[0]

    any_vid = [p for p in folder.iterdir() if _is_source_media(p)]
    if any_vid:
        any_vid.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return any_vid[0]
    return None


def discover_videos(data_root: Path = Path("data")) -> List[Path]:
    """List video project folders under data_root containing video, audio, metadata, or saved CSVs."""
    root = Path(data_root)
    if not root.is_dir():
        return []
    found = []
    markers = ("audio.wav", "meta.json", "corpus.csv", "audio_segments.csv", "audio_regions.csv")
    for p in sorted(root.iterdir()):
        if not p.is_dir() or p.name.startswith("."):
            continue
        if any((p / fn).is_file() for fn in markers) or find_video_in_folder(p) is not None:
            found.append(p)
    return found


def save_last_project(video_dir: Optional[Path], app_root: Optional[Path] = None) -> None:
    """Persist the last active video project directory across app restarts."""
    root = Path(app_root) if app_root else Path(__file__).resolve().parent
    state_file = root / ".last_project.json"
    if video_dir is None:
        state_file.unlink(missing_ok=True)
        return
    resolved = Path(video_dir).resolve()
    state_file.write_text(
        json.dumps({"video_dir": str(resolved)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_last_project(app_root: Optional[Path] = None) -> Optional[Path]:
    """Return the last active video project folder if it still exists on disk."""
    root = Path(app_root) if app_root else Path(__file__).resolve().parent
    state_file = root / ".last_project.json"
    if not state_file.is_file():
        return None
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        vp = Path(str(data.get("video_dir") or ""))
        if vp.is_dir():
            return vp
    except Exception:
        pass
    return None


_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_DROP_URL_PARAMS = {"si", "pp", "t", "feature", "ab_channel", "list", "index"}


def extract_youtube_id(url: str) -> Optional[str]:
    """Extract canonical 11-char YouTube video ID from watch/youtu.be/shorts/live/embed URLs."""
    raw = (url or "").strip()
    if not raw:
        return None
    try:
        parsed = urllib.parse.urlparse(raw)
    except Exception:
        return None
    host = parsed.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path_parts = [p for p in parsed.path.split("/") if p]
    cand = None
    if host == "youtu.be" and path_parts:
        cand = path_parts[0]
    elif host in ("youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"):
        if path_parts[:1] == ["watch"]:
            qs = urllib.parse.parse_qs(parsed.query)
            cand = (qs.get("v") or [None])[0]
        elif len(path_parts) >= 2 and path_parts[0] in ("shorts", "live", "embed", "v"):
            cand = path_parts[1]
    if cand and _YT_ID_RE.match(cand):
        return cand
    return None


def normalize_video_url(url: str) -> str:
    """Normalize a video URL by lowercasing scheme/host and stripping transient tracking query params."""
    raw = (url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urllib.parse.urlparse(raw)
    except Exception:
        return raw.rstrip("/")
    if not parsed.scheme or not parsed.netloc:
        return raw.rstrip("/")
    pairs = [
        (k, v)
        for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        if k.lower() not in _DROP_URL_PARAMS
    ]
    pairs.sort()
    clean_query = urllib.parse.urlencode(pairs)
    clean_path = parsed.path.rstrip("/")
    return urllib.parse.urlunparse((
        parsed.scheme.lower(),
        parsed.netloc.lower(),
        clean_path,
        parsed.params,
        clean_query,
        "",
    ))


def find_existing_download(url: str, out_root: Path = Path("data")) -> Optional[dict]:
    """Return existing saved metadata if url already has a downloaded video under out_root."""
    clean_url = (url or "").strip()
    root = Path(out_root)
    if not clean_url or not root.is_dir():
        return None
    norm_url = normalize_video_url(clean_url)
    yt_id = extract_youtube_id(clean_url)

    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        vid_path = find_video_in_folder(sub)
        if vid_path is None:
            continue
        meta_path = sub / "meta.json"
        meta: dict = {}
        meta_existed = meta_path.is_file()
        if meta_existed:
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}

        raw_links = [str(meta.get("link") or "").strip(), str(meta.get("source_url") or "").strip()]
        norm_links = {normalize_video_url(lk) for lk in raw_links if lk}
        url_match = clean_url in raw_links or (bool(norm_url) and norm_url in norm_links)

        candidate_ids = {
            str(meta.get("video_id") or "").strip(),
            str(meta.get("original_video_id") or "").strip(),
            sub.name,
            extract_youtube_id(raw_links[0]) or "",
            extract_youtube_id(raw_links[1]) or "",
        }
        id_match = bool(yt_id) and yt_id in candidate_ids
        if not (url_match or id_match):
            continue

        changed = not meta_existed
        resolved_dir = str(sub.resolve())
        resolved_vid = str(vid_path.resolve())
        if not meta.get("video_id"):
            meta["video_id"] = sub.name
            changed = True
        if not meta.get("link"):
            meta["link"] = clean_url
            changed = True
        if not meta.get("source_url"):
            meta["source_url"] = clean_url
            changed = True
        if meta.get("out_dir") != resolved_dir:
            meta["out_dir"] = resolved_dir
            changed = True
        if meta.get("video_path") != resolved_vid:
            meta["video_path"] = resolved_vid
            changed = True
        if changed:
            tmp_meta = sub / "meta.json.tmp"
            tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_meta.replace(meta_path)
        return meta
    return None


_WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_INVALID_NAME_CHARS = set('<>:"/\\|?*')


def validate_video_name(name: str) -> str:
    """Validate and normalize a folder/video name across Windows and Linux filesystems."""
    clean = (name or "").strip().rstrip(". ")
    if not clean or clean in (".", ".."):
        raise ValueError("Video/folder name cannot be empty or '.' / '..'.")
    if any(ord(ch) < 32 or ch in _INVALID_NAME_CHARS for ch in clean):
        raise ValueError('Name contains illegal characters (< > : " / \\ | ? *).')
    if clean.split(".", 1)[0].upper() in _WIN_RESERVED_NAMES:
        raise ValueError(f"'{clean}' is a reserved system filename.")
    return clean


def rename_video_project(video_dir: Path, new_name: str) -> Path:
    """Rename a video project folder, video file, meta.json, and any saved segments/CSVs/caches."""
    clean_name = validate_video_name(new_name)
    old_dir = Path(video_dir).resolve()
    if not old_dir.is_dir():
        raise FileNotFoundError(f"Folder not found: {old_dir}")

    meta_path_pre = old_dir / "meta.json"
    meta_pre: dict = {}
    if meta_path_pre.is_file():
        try:
            meta_pre = json.loads(meta_path_pre.read_text(encoding="utf-8"))
        except Exception:
            meta_pre = {}
    old_id = str(meta_pre.get("video_id") or old_dir.name)

    new_dir = old_dir.parent / clean_name
    if old_dir.name != clean_name:
        if new_dir.exists():
            is_same = False
            try:
                is_same = new_dir.samefile(old_dir)
            except OSError:
                is_same = False
            if not is_same:
                raise FileExistsError(f"A folder named '{clean_name}' already exists in {old_dir.parent}.")
            tmp_dir = old_dir.parent / f".tmp_rename_{old_dir.name}"
            idx = 0
            while tmp_dir.exists():
                idx += 1
                tmp_dir = old_dir.parent / f".tmp_rename_{old_dir.name}_{idx}"
            old_dir.rename(tmp_dir)
            tmp_dir.rename(new_dir)
        else:
            old_dir.rename(new_dir)
    else:
        new_dir = old_dir

    # Rename primary video file & info.json sidecar if present
    old_vid = find_video_in_folder(new_dir)
    new_vid: Optional[Path] = old_vid
    if old_vid is not None and old_vid.parent == new_dir:
        old_stem = old_vid.stem
        target_vid = new_dir / f"{clean_name}{old_vid.suffix}"
        if old_vid.name != target_vid.name:
            if target_vid.exists():
                try:
                    same_v = target_vid.samefile(old_vid)
                except OSError:
                    same_v = False
                if same_v:
                    tmp_vid = new_dir / f".tmp_{target_vid.name}"
                    old_vid.rename(tmp_vid)
                    tmp_vid.rename(target_vid)
                else:
                    target_vid = old_vid
            else:
                old_vid.rename(target_vid)
        new_vid = target_vid

        info_sidecar = new_dir / f"{old_stem}.info.json"
        target_sidecar = new_dir / f"{clean_name}.info.json"
        if info_sidecar.is_file() and info_sidecar.name != target_sidecar.name and not target_sidecar.exists():
            info_sidecar.rename(target_sidecar)

    # Update and save meta.json immediately
    meta_path = new_dir / "meta.json"
    meta = dict(meta_pre)
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            pass
    if old_id != clean_name and not meta.get("original_video_id"):
        meta["original_video_id"] = old_id
    meta["video_id"] = clean_name
    meta["out_dir"] = str(new_dir)
    if new_vid is not None:
        meta["video_path"] = str(new_vid)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Retarget saved segment WAVs, TXTs, CSVs, and ASR cache when video_id changed
    if old_id != clean_name:
        old_prefix = f"{old_id}_"
        new_prefix = f"{clean_name}_"

        def _retarget_id(val: str) -> str:
            if val == old_id:
                return clean_name
            if val.startswith(old_prefix):
                return new_prefix + val[len(old_prefix):]
            return val

        def _retarget_file(val: str) -> str:
            if val.startswith(old_prefix):
                return new_prefix + val[len(old_prefix):]
            return val

        seg_dir = new_dir / "audio_segments"
        if seg_dir.is_dir():
            for p in list(seg_dir.iterdir()):
                if p.is_file() and p.name.startswith(old_prefix):
                    dst = seg_dir / (new_prefix + p.name[len(old_prefix):])
                    if not dst.exists():
                        p.rename(dst)

        csv_names = ["audio_segments.csv", "audio_snr.csv", "audio_asr.csv", "audio_dialect.csv", "corpus.csv"]
        old_final = new_dir / f"{old_id}_corpus_final.csv"
        if old_final.is_file():
            csv_names.append(old_final.name)

        for cname in csv_names:
            cpath = new_dir / cname
            if not cpath.is_file():
                continue
            with open(cpath, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                cols = list(reader.fieldnames or [])
                rows = list(reader)
            if not cols:
                continue
            for r in rows:
                if "video_id" in r:
                    r["video_id"] = clean_name
                for id_col in ("seg_id", "item_id"):
                    if id_col in r and r[id_col]:
                        r[id_col] = _retarget_id(str(r[id_col]))
                if "file" in r and r["file"]:
                    r["file"] = _retarget_file(str(r["file"]))
            _write_csv_dicts(cpath, rows, cols)

        if old_final.is_file():
            new_final = new_dir / f"{clean_name}_corpus_final.csv"
            if not new_final.exists():
                old_final.rename(new_final)

        old_sub = new_dir / f"{old_id}_submission.csv"
        if old_sub.is_file():
            with open(old_sub, newline="", encoding="utf-8-sig") as f:
                sreader = csv.DictReader(f)
                scols = list(sreader.fieldnames or [])
                srows = list(sreader)
            if scols:
                old_seg_dir_prefix = f"data/{old_id}/audio_segments/"
                new_seg_dir_prefix = f"data/{clean_name}/audio_segments/"
                for sr in srows:
                    if sr.get("segment_id"):
                        sr["segment_id"] = _retarget_id(str(sr["segment_id"]))
                    af = str(sr.get("audio_file") or "")
                    if af:
                        if af.startswith(old_seg_dir_prefix):
                            af = new_seg_dir_prefix + _retarget_file(af[len(old_seg_dir_prefix):])
                        elif af.startswith(f"data/{old_id}/"):
                            af = f"data/{clean_name}/" + af[len(f"data/{old_id}/"):]
                        sr["audio_file"] = af
                _write_csv_dicts(old_sub, srows, scols, encoding="utf-8-sig")
            new_sub = new_dir / f"{clean_name}_submission.csv"
            if not new_sub.exists():
                old_sub.rename(new_sub)

        cache_path = new_dir / "audio_asr_cache.json"
        if cache_path.is_file():
            try:
                cdata = json.loads(cache_path.read_text(encoding="utf-8"))
                for sec in ("asr_a", "asr_b", "dialect"):
                    if isinstance(cdata.get(sec), dict):
                        cdata[sec] = {_retarget_id(str(k)): v for k, v in cdata[sec].items()}
                cache_path.write_text(json.dumps(cdata, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

    return new_dir


def _sanitize_folder_stem(stem: str) -> str:
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", (stem or "").strip())
    clean = re.sub(r"\s+", " ", clean).strip(". ")
    return clean or "local_video"


def import_local_video(
    source_path: Path,
    out_root: Path = Path("data"),
    custom_name: Optional[str] = None,
) -> dict:
    """Copy a local video/audio file into data/<name>/, write meta.json immediately, and persist project selection."""
    src = Path(source_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Local media file not found: {src}")
    ext = src.suffix.lower()
    if ext not in MEDIA_EXTS:
        raise ValueError(f"Unsupported media format '{ext}'. Supported: {', '.join(sorted(MEDIA_EXTS))}")

    root = Path(out_root).resolve()
    root.mkdir(parents=True, exist_ok=True)

    # Reuse existing imported folder if this exact local file was already imported
    for sub in sorted(root.iterdir()):
        if not sub.is_dir() or sub.name.startswith("."):
            continue
        meta_p = sub / "meta.json"
        if not meta_p.is_file():
            continue
        try:
            existing = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(existing.get("source_local_path") or "") != str(src):
            continue
        if find_video_in_folder(sub) is None:
            continue
        if custom_name and custom_name.strip():
            target_name = validate_video_name(custom_name)
            if sub.name != target_name:
                sub = rename_video_project(sub, target_name)
                existing = json.loads((sub / "meta.json").read_text(encoding="utf-8"))
        save_last_project(sub, root.parent)
        return existing

    base_name = (
        validate_video_name(custom_name)
        if (custom_name and custom_name.strip())
        else validate_video_name(_sanitize_folder_stem(src.stem))
    )
    out_dir = root / base_name
    suffix_idx = 2
    while out_dir.exists():
        out_dir = root / f"{base_name}_{suffix_idx}"
        suffix_idx += 1
    out_dir.mkdir(parents=True, exist_ok=True)

    folder_name = out_dir.name
    dst_name = f"{folder_name}_src{ext}" if (folder_name.lower() == "audio" and ext == ".wav") else f"{folder_name}{ext}"
    dst_path = out_dir / dst_name
    shutil.copy2(str(src), str(dst_path))

    meta = {
        "link": "",
        "source_url": "",
        "source_local_path": str(src),
        "source_type": "local",
        "title": src.stem,
        "channel": "Local File",
        "duration_sec": None,
        "license": "Local",
        "video_id": folder_name,
        "video_path": str(dst_path.resolve()),
        "out_dir": str(out_dir.resolve()),
    }
    meta_path = out_dir / "meta.json"
    tmp_meta = out_dir / "meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_path)
    save_last_project(out_dir, root.parent)
    return meta


def next_pipeline_steps(video_dir: Optional[Path], include_dialect: bool = True) -> List[int]:
    """Return remaining pipeline steps [s..end] starting from the earliest incomplete step."""
    target_steps = (1, 2, 3, 4, 5, 6, 7) if include_dialect else (1, 2, 3, 4, 5, 6)
    if video_dir is None:
        return list(target_steps)
    vdir = Path(video_dir)
    if not vdir.is_dir():
        return list(target_steps)
    comp = CorpusProject(vdir).step_completion()
    for s in target_steps:
        if not comp.get(s, False):
            return [x for x in target_steps if x >= s]
    return []


def _read_csv_dicts(path: Path) -> List[dict]:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv_dicts(path: Path, rows: List[dict], cols: List[str], encoding: str = "utf-8") -> None:
    with open(path, "w", newline="", encoding=encoding) as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({c: r.get(c, "") for c in cols})


def _map_submission_status(raw_status: str) -> str:
    st = str(raw_status or "").strip().lower()
    if st == "needs_review":
        return "human_choice"
    if st in ("accepted", "difficult", "no_asr"):
        return st
    return "pending"


def _map_review_status(raw_status: str) -> str:
    st = str(raw_status or "").strip().lower()
    if st in ("accepted", "difficult", "no_asr"):
        return st
    return "pending"


def _exported_final_transcript(item: dict) -> str:
    """Return final_transcript for exported CSVs, falling back to System A (asr_a)
    for speech/mixed segments when final_transcript is empty."""
    final_txt = str(item.get("final_transcript") or "")
    if final_txt.strip():
        return final_txt
    label = str(item.get("label") or "").strip().lower()
    status = str(item.get("status") or "").strip().lower()
    if label in ("music", "silence") or status == "no_asr":
        return final_txt
    return str(item.get("asr_a") or "").strip()


def item_has_asr(item: dict) -> bool:
    """Return True if ASR was applied to this segment (skips music/silence/no_asr and un-run rows)."""
    if not isinstance(item, dict):
        return False
    status = str(item.get("status") or "").strip().lower()
    label = str(item.get("label") or "").strip().lower()
    if status == "no_asr" or label in ("music", "silence"):
        return False
    for k in ("asr_a", "asr_b", "final_transcript", "asr_model_a", "asr_model_b"):
        if str(item.get(k) or "").strip():
            return True
    return False


def find_next_asr_index(items: List[dict], cur_idx: int, delta: int) -> Optional[int]:
    """Find next/prev index skipping rows where ASR wasn't applied (falls back if no ASR rows exist)."""
    n = len(items)
    if n == 0:
        return None
    step = 1 if delta >= 0 else -1
    has_any_asr = any(item_has_asr(it) for it in items)
    if has_any_asr:
        i = cur_idx + step
        while 0 <= i < n:
            if item_has_asr(items[i]):
                return i
            i += step
        return None
    target = max(0, min(n - 1, cur_idx + step))
    return target


def compute_region_window_start(
    reg_start: float,
    reg_end: float,
    cur_t0: float,
    span: float,
    total_dur: float,
    force_frame: bool = False,
) -> float:
    """Compute a clamped spectrogram window start time that cleanly frames [reg_start, reg_end]."""
    sp = max(1.0, float(span))
    tot = max(0.0, float(total_dur))
    rs = max(0.0, float(reg_start))
    re_t = max(rs, float(reg_end))
    cur = max(0.0, float(cur_t0))
    max_t0 = max(0.0, tot - sp) if tot > 0.0 else rs

    if not force_frame:
        # Clicking directly inside the visible canvas should never yank the window back
        if re_t > cur + 0.05 and rs < cur + sp - 0.05:
            return round(max(0.0, min(max_t0, cur)), 1)
    else:
        dur = re_t - rs
        if dur <= sp:
            if cur <= rs + 0.05 and re_t <= cur + sp - 0.05:
                return round(max(0.0, min(max_t0, cur)), 1)
        else:
            if cur - 1.0 <= rs <= cur + sp * 0.5:
                return round(max(0.0, min(max_t0, cur)), 1)

    dur = re_t - rs
    if dur <= sp * 0.85:
        pad = min(5.0, (sp - dur) * 0.35)
    else:
        pad = min(5.0, sp * 0.10)
    target = rs - pad
    return round(max(0.0, min(max_t0, target)), 1)


class CorpusProject:
    """In-memory project state for Step 3 regions, Step 8 segment overrides, and audit logs."""

    def __init__(self, video_dir: Path, annotator: str = "annotator") -> None:
        self.video_dir = Path(video_dir)
        self.annotator = annotator.strip() or "annotator"
        self.stem = self.video_dir / "audio"
        self.wav_path = self.video_dir / "audio.wav"
        self.regions_csv = self.video_dir / "audio_regions.csv"
        self.segments_csv = self.video_dir / "audio_segments.csv"
        self.snr_csv = self.video_dir / "audio_snr.csv"
        self.asr_csv = self.video_dir / "audio_asr.csv"
        self.dialect_csv = self.video_dir / "audio_dialect.csv"
        self.corpus_csv = self.video_dir / "corpus.csv"
        self.audit_path = self.video_dir / "audit_log.jsonl"
        self.stats_path = self.video_dir / "session_stats.json"
        self.seg_dir = self.video_dir / "audio_segments"
        self.tmp_dir = self.video_dir / ".ui_tmp"

        meta_path = self.video_dir / "meta.json"
        self.meta: dict = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        self.video_id: str = str(self.meta.get("video_id") or self.video_dir.name)
        self.duration_sec: float = (
            wav_duration_sec(self.wav_path) or _to_float(self.meta.get("duration_sec"), 0.0)
        )

        self.regions: List[dict] = []
        self.items: List[dict] = []
        self.review_seconds: float = 0.0
        self.dirty: bool = False
        self._undo_stack: List[Tuple[str, List[dict], List[dict]]] = []
        self._redo_stack: List[Tuple[str, List[dict], List[dict]]] = []
        self._max_history: int = 100
        self.load()

    def _normalize_region(self, row: dict) -> dict:
        return {
            "region_id": _to_int(row.get("region_id")),
            "start": round(_to_float(row.get("start")), 2),
            "end": round(_to_float(row.get("end")), 2),
            "label": str(row.get("label") or "speech"),
            "confidence": round(_to_float(row.get("confidence"), 1.0), 3),
            "source": str(row.get("source") or "auto"),
        }

    def _normalize_item(self, row: dict) -> dict:
        item = {c: row.get(c, "") for c in CORPUS_COLS}
        item["video_id"] = str(item["video_id"] or self.video_id)
        item["start"] = round(_to_float(item["start"]), 3)
        item["end"] = round(_to_float(item["end"]), 3)
        item["duration"] = round(max(0.0, item["end"] - item["start"]), 3)
        item["region_id"] = _to_int(item["region_id"], -1)
        item["region_confidence"] = round(_to_float(item["region_confidence"], 1.0), 3)
        item["needs_check"] = _to_bool(item["needs_check"])
        item["snr_disagree"] = _to_bool(item["snr_disagree"])
        item["word_diff"] = "" if item["word_diff"] in ("", None) else _to_int(item["word_diff"])
        if not item["status"]:
            item["status"] = "no_asr" if item["label"] in ("music", "silence") else "pending"
        return item

    def load(self) -> None:
        self._undo_stack.clear()
        self._redo_stack.clear()
        self.regions = [self._normalize_region(r) for r in _read_csv_dicts(self.regions_csv)]
        self.regions.sort(key=lambda r: r["start"])

        if self.corpus_csv.is_file():
            self.items = [self._normalize_item(r) for r in _read_csv_dicts(self.corpus_csv)]
            self.items.sort(key=lambda r: r["start"])
            if self._pipeline_csvs_newer_than_corpus():
                if self.sync_from_pipeline_csvs(keep_human_edits=True):
                    _write_csv_dicts(self.corpus_csv, self.items, CORPUS_COLS)
        else:
            self.items = self._build_initial_items()

        if self.stats_path.is_file():
            st = json.loads(self.stats_path.read_text(encoding="utf-8"))
            self.review_seconds = float(st.get("review_seconds", 0.0))
        self.dirty = False

    def _pipeline_csvs_newer_than_corpus(self) -> bool:
        if not self.corpus_csv.is_file():
            return False
        corpus_mtime = self.corpus_csv.stat().st_mtime
        for p in (self.segments_csv, self.snr_csv, self.asr_csv, self.dialect_csv):
            if p.is_file() and p.stat().st_mtime > corpus_mtime:
                return True

        by_id = {it["item_id"]: it for it in self.items}
        if self.segments_csv.is_file():
            segs = _read_csv_dicts(self.segments_csv)
            seg_ids = {r.get("seg_id", "") for r in segs if r.get("seg_id")}
            cur_seg_ids = {it["item_id"] for it in self.items if it.get("source") == "segment"}
            if seg_ids and seg_ids != cur_seg_ids:
                return True
        if self.snr_csv.is_file():
            for r in _read_csv_dicts(self.snr_csv):
                sid = r.get("seg_id", "")
                if sid in by_id and str(r.get("snr_combined_db", "")) != "" and str(by_id[sid].get("snr_combined_db", "")) == "":
                    return True
        if self.asr_csv.is_file():
            for r in _read_csv_dicts(self.asr_csv):
                sid = r.get("seg_id", "")
                if sid not in by_id:
                    continue
                cur = by_id[sid]
                is_human_t = str(cur.get("transcript_source") or "").startswith("human_")
                r_status = str(r.get("status") or "")
                c_status = str(cur.get("status") or "")
                r_final = str(r.get("final_transcript") or "")
                c_final = str(cur.get("final_transcript") or "")
                if (
                    (str(r.get("asr_a") or "") != "" and str(cur.get("asr_a") or "") == "")
                    or (str(r.get("dialect_raw") or "") != "" and str(cur.get("dialect_raw") or "") == "")
                    or (
                        not is_human_t
                        and (
                            (r_status != "" and r_status != c_status)
                            or r_final != c_final
                        )
                    )
                ):
                    return True
        if self.dialect_csv.is_file():
            for r in _read_csv_dicts(self.dialect_csv):
                sid = r.get("seg_id", "")
                if sid in by_id and str(r.get("dialect_cluster", "")) != "" and str(by_id[sid].get("dialect_cluster", "")) == "":
                    return True
        return False

    def sync_from_pipeline_csvs(self, keep_human_edits: bool = True) -> bool:
        """Merge latest Step 4-6 pipeline CSVs into items while preserving human overrides."""
        fresh = self._build_initial_items()
        if keep_human_edits and self.items:
            old_map = {it["item_id"]: it for it in self.items}
            for it in fresh:
                old = old_map.get(it["item_id"])
                if not old:
                    continue
                if it.get("snr_combined_db", "") in ("", None) and old.get("snr_combined_db", "") not in ("", None):
                    for k in _SNR_OWNED_COLS:
                        if old.get(k, "") not in ("", None):
                            it[k] = old[k]
                if not it.get("asr_a") and not it.get("asr_b") and (old.get("asr_a") or old.get("asr_b")):
                    for k in _ASR_OWNED_COLS:
                        if old.get(k, "") not in ("", None):
                            it[k] = old[k]
                if not it.get("dialect") and old.get("dialect"):
                    for k in _DIALECT_OWNED_COLS:
                        if old.get(k, "") not in ("", None):
                            it[k] = old[k]
                if old.get("snr_source") == "human_override":
                    it["snr_label"] = old.get("snr_label", it["snr_label"])
                    it["snr_source"] = "human_override"
                if str(old.get("transcript_source", "")).startswith("human_"):
                    it["final_transcript"] = old.get("final_transcript", "")
                    it["status"] = old.get("status", it["status"])
                    it["transcript_source"] = old.get("transcript_source", "")
                if old.get("edited_by"):
                    it["edited_by"] = old["edited_by"]
                if old.get("edit_notes"):
                    it["edit_notes"] = old["edit_notes"]
        changed = fresh != self.items
        self.items = fresh
        return changed

    def _build_initial_items(self) -> List[dict]:
        segs = _read_csv_dicts(self.segments_csv)
        snr_map = {r["seg_id"]: r for r in _read_csv_dicts(self.snr_csv) if r.get("seg_id")}
        asr_map = {r["seg_id"]: r for r in _read_csv_dicts(self.asr_csv) if r.get("seg_id")}
        d_map = {r["seg_id"]: r for r in _read_csv_dicts(self.dialect_csv) if r.get("seg_id")}

        items: List[dict] = []
        for s in segs:
            sid = s.get("seg_id", "")
            merged = dict(s)
            snr_row = snr_map.get(sid, {})
            for k in _SNR_OWNED_COLS:
                if k in snr_row:
                    merged[k] = snr_row[k]
            asr_row = asr_map.get(sid, {})
            for k in _ASR_OWNED_COLS:
                if k in asr_row:
                    merged[k] = asr_row[k]
            d_row = d_map.get(sid, {})
            if d_row:
                for k in _DIALECT_OWNED_COLS:
                    if k in d_row:
                        merged[k] = d_row[k]
            else:
                for k in _DIALECT_OWNED_COLS:
                    if k in asr_row and asr_row.get(k, "") not in ("", None):
                        merged[k] = asr_row[k]
            merged["item_id"] = sid
            merged["source"] = "segment"
            items.append(self._normalize_item(merged))

        for r in self.regions:
            if r["label"] == "music":
                items.append(
                    self._normalize_item(
                        {
                            "video_id": self.video_id,
                            "item_id": f"{self.video_id}_reg_{r['region_id']:05d}",
                            "start": r["start"],
                            "end": r["end"],
                            "label": "music",
                            "region_id": r["region_id"],
                            "region_confidence": r["confidence"],
                            "source": r["source"],
                            "start_edge": "region",
                            "end_edge": "region",
                            "needs_check": False,
                            "status": "no_asr",
                        }
                    )
                )
        items.sort(key=lambda r: r["start"])
        return items

    def reload_automatic_segments(self, keep_human_edits: bool = True) -> None:
        """Refresh items from pipeline CSVs (e.g. after resegment_region) preserving human edits."""
        self._push_undo("Re-segment region")
        self.sync_from_pipeline_csvs(keep_human_edits=keep_human_edits)
        self.dirty = True

    def _push_undo(self, label: str) -> None:
        self._undo_stack.append((label, copy.deepcopy(self.regions), copy.deepcopy(self.items)))
        if len(self._undo_stack) > self._max_history:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def undo_label(self) -> str:
        return self._undo_stack[-1][0] if self._undo_stack else ""

    def redo_label(self) -> str:
        return self._redo_stack[-1][0] if self._redo_stack else ""

    def _reconcile_segment_wavs(self, prev_items: List[dict]) -> None:
        active_files = {it.get("file", "") for it in self.items if it.get("file")}
        for prev in prev_items:
            pf = prev.get("file", "")
            if pf and pf not in active_files:
                (self.seg_dir / pf).unlink(missing_ok=True)
        if not self.wav_path.is_file():
            return
        for it in self.items:
            fname = it.get("file", "")
            if it.get("source") == "segment" and fname:
                fpath = self.seg_dir / fname
                if not fpath.is_file():
                    slice_wav_pcm16(self.wav_path, it["start"], it["end"], fpath)

    def undo(self) -> Optional[str]:
        if not self._undo_stack:
            return None
        label, prev_regions, prev_items = self._undo_stack.pop()
        self._redo_stack.append((label, copy.deepcopy(self.regions), copy.deepcopy(self.items)))
        old_items = self.items
        self.regions = copy.deepcopy(prev_regions)
        self.items = copy.deepcopy(prev_items)
        self._reconcile_segment_wavs(old_items)
        self._log_change("project", "history", "undo", "state", "", label)
        self.dirty = True
        return label

    def redo(self) -> Optional[str]:
        if not self._redo_stack:
            return None
        label, next_regions, next_items = self._redo_stack.pop()
        self._undo_stack.append((label, copy.deepcopy(self.regions), copy.deepcopy(self.items)))
        old_items = self.items
        self.regions = copy.deepcopy(next_regions)
        self.items = copy.deepcopy(next_items)
        self._reconcile_segment_wavs(old_items)
        self._log_change("project", "history", "redo", "state", "", label)
        self.dirty = True
        return label

    def _log_change(
        self,
        target_type: str,
        target_id: str,
        action: str,
        field: str,
        old_val,
        new_val,
        note: str = "",
    ) -> None:
        entry = {
            "ts": _now_iso(),
            "annotator": self.annotator,
            "target_type": target_type,
            "target_id": str(target_id),
            "action": action,
            "field": field,
            "old": old_val,
            "new": new_val,
        }
        if note:
            entry["note"] = note
        self.video_dir.mkdir(parents=True, exist_ok=True)
        with open(self.audit_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        self.dirty = True

    def read_audit_log(self) -> List[dict]:
        if not self.audit_path.is_file():
            return []
        out = []
        for line in self.audit_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    # ------------------------------------------------------------------
    # Step 3 Region Operations
    # ------------------------------------------------------------------
    def _find_region(self, region_id: int) -> Optional[dict]:
        for r in self.regions:
            if r["region_id"] == region_id:
                return r
        return None

    def adjust_region_border(self, left_id: int, right_id: int, new_boundary_s: float) -> float:
        left = self._find_region(left_id)
        right = self._find_region(right_id)
        if not left or not right:
            raise KeyError("Region border IDs not found")
        min_b = left["start"] + 0.10
        max_b = right["end"] - 0.10
        if min_b >= max_b:
            return left["end"]
        clamped = round(max(min_b, min(max_b, float(new_boundary_s))), 2)
        if abs(left["end"] - clamped) < 1e-6 and abs(right["start"] - clamped) < 1e-6:
            return clamped
        self._push_undo("Adjust region border")
        old_end, old_start = left["end"], right["start"]
        left["end"] = clamped
        left["source"] = "human"
        right["start"] = clamped
        right["source"] = "human"
        self._log_change("region", f"{left_id}|{right_id}", "move_border", "boundary", [old_end, old_start], clamped)
        return clamped

    def set_region_label(self, region_id: int, new_label: str) -> None:
        if new_label not in REGION_LABELS:
            raise ValueError(f"Invalid region label: {new_label}")
        reg = self._find_region(region_id)
        if not reg:
            raise KeyError(f"Region {region_id} not found")
        old = reg["label"]
        if old == new_label:
            return
        self._push_undo("Change region label")
        reg["label"] = new_label
        reg["source"] = "human"
        self._log_change("region", region_id, "relabel", "label", old, new_label)

    def split_region(self, region_id: int, split_s: float) -> int:
        reg = self._find_region(region_id)
        if not reg:
            raise KeyError(f"Region {region_id} not found")
        split_s = round(float(split_s), 2)
        if not (reg["start"] + 0.10 <= split_s <= reg["end"] - 0.10):
            raise ValueError("Split point must stay at least 0.10 s inside the region")
        self._push_undo("Split region")
        new_id = max((r["region_id"] for r in self.regions), default=-1) + 1
        old_end = reg["end"]
        reg["end"] = split_s
        reg["source"] = "human"
        new_reg = {
            "region_id": new_id,
            "start": split_s,
            "end": old_end,
            "label": reg["label"],
            "confidence": reg["confidence"],
            "source": "human",
        }
        self.regions.append(new_reg)
        self.regions.sort(key=lambda r: r["start"])
        self._log_change("region", region_id, "split", "split_s", [reg["start"], old_end], [split_s, new_id])
        return new_id

    def merge_regions(self, id_a: int, id_b: int) -> None:
        ra = self._find_region(id_a)
        rb = self._find_region(id_b)
        if not ra or not rb or id_a == id_b:
            raise ValueError("Two distinct valid region IDs required")
        self._push_undo("Merge regions")
        old_span = [ra["start"], ra["end"], rb["start"], rb["end"]]
        ra["start"] = min(ra["start"], rb["start"])
        ra["end"] = max(ra["end"], rb["end"])
        ra["source"] = "human"
        self.regions = [r for r in self.regions if r["region_id"] != id_b]
        self.regions.sort(key=lambda r: r["start"])
        self._log_change("region", id_a, "merge", "merged_with", old_span, [ra["start"], ra["end"], id_b])

    def delete_region(self, region_id: int) -> None:
        reg = self._find_region(region_id)
        if not reg:
            return
        self._push_undo("Delete region")
        self.regions = [r for r in self.regions if r["region_id"] != region_id]
        self._log_change("region", region_id, "delete", "region", reg, None)

    def add_region(self, start_s: float, end_s: float, label: str = "speech") -> int:
        if label not in REGION_LABELS:
            raise ValueError(f"Invalid region label: {label}")
        s, e = round(float(start_s), 2), round(float(end_s), 2)
        if e <= s + 0.10:
            raise ValueError("Region end must exceed start by > 0.10 s")
        self._push_undo("Add region")
        new_id = max((r["region_id"] for r in self.regions), default=-1) + 1
        reg = {"region_id": new_id, "start": s, "end": e, "label": label, "confidence": 1.0, "source": "human"}
        self.regions.append(reg)
        self.regions.sort(key=lambda r: r["start"])
        self._log_change("region", new_id, "add", "region", None, reg)
        return new_id

    def replace_regions(self, new_regions: List[dict], action_label: str = "Re-classify regions") -> None:
        """Replace Step 3 regions wholesale with full Undo/Redo support and audit logging."""
        old_count = len(self.regions)
        self._push_undo(action_label)
        self.regions = [self._normalize_region(r) for r in new_regions]
        self.regions.sort(key=lambda r: r["start"])
        self._log_change("region", "all", "reclassify", "regions", old_count, len(self.regions))
        self.dirty = True

    # ------------------------------------------------------------------
    # Step 8 Segment Operations
    # ------------------------------------------------------------------
    def find_item(self, item_id: str) -> Optional[dict]:
        for it in self.items:
            if it["item_id"] == item_id:
                return it
        return None

    def extract_preview_clip(self, start_s: float, end_s: float, tag: str = "preview") -> Path:
        """Create a temporary 16 kHz mono WAV slice for UI playback (e.g. around cut points)."""
        if not self.wav_path.is_file():
            raise FileNotFoundError(f"Missing audio file: {self.wav_path}")
        dst = self.tmp_dir / f"{tag}.wav"
        return slice_wav_pcm16(self.wav_path, max(0.0, start_s), max(start_s + 0.05, end_s), dst)

    def _reslice_item_wav(self, item: dict, old_file: str = "") -> None:
        if item["source"] != "segment" or not self.wav_path.is_file():
            return
        new_id = make_seg_id(self.video_id, item["start"], item["end"])
        new_file = f"{new_id}.wav"
        self.seg_dir.mkdir(parents=True, exist_ok=True)
        slice_wav_pcm16(self.wav_path, item["start"], item["end"], self.seg_dir / new_file)
        if old_file and old_file != new_file:
            (self.seg_dir / old_file).unlink(missing_ok=True)
        item["item_id"] = new_id
        item["file"] = new_file

    def move_segment(self, item_id: str, new_start: float, new_end: float) -> str:
        it = self.find_item(item_id)
        if not it:
            raise KeyError(f"Segment {item_id} not found")
        ns, ne = round(float(new_start), 3), round(float(new_end), 3)
        if ne <= ns + 0.5:
            raise ValueError("Segment duration must be > 0.5 s")
        self._push_undo("Move segment")
        old_vals = [it["start"], it["end"], it["item_id"]]
        old_file = it.get("file", "")
        it["start"] = ns
        it["end"] = ne
        it["duration"] = round(ne - ns, 3)
        it["start_edge"] = "human"
        it["end_edge"] = "human"
        it["needs_check"] = False
        it["edited_by"] = self.annotator
        self._reslice_item_wav(it, old_file=old_file)
        self.items.sort(key=lambda r: r["start"])
        self._log_change("segment", item_id, "move", "bounds", old_vals, [ns, ne, it["item_id"]])
        return it["item_id"]

    def split_segment(self, item_id: str, split_s: float) -> Tuple[str, str]:
        it = self.find_item(item_id)
        if not it:
            raise KeyError(f"Segment {item_id} not found")
        sp = round(float(split_s), 3)
        if not (it["start"] + 0.5 <= sp <= it["end"] - 0.5):
            raise ValueError("Split point must leave >= 0.5 s on both sides")
        self._push_undo("Split segment")
        old_end = it["end"]
        old_file = it.get("file", "")

        right = self._normalize_item(dict(it))
        right["start"] = sp
        right["end"] = old_end
        right["duration"] = round(old_end - sp, 3)
        right["start_edge"] = "human"
        right["needs_check"] = False
        right["final_transcript"] = ""
        right["status"] = "no_asr" if right["label"] in ("music", "silence") else "needs_review"
        right["transcript_source"] = ""
        right["edited_by"] = self.annotator

        it["end"] = sp
        it["duration"] = round(sp - it["start"], 3)
        it["end_edge"] = "human"
        it["needs_check"] = False
        it["final_transcript"] = ""
        it["status"] = "no_asr" if it["label"] in ("music", "silence") else "needs_review"
        it["transcript_source"] = ""
        it["edited_by"] = self.annotator

        self._reslice_item_wav(it, old_file="")
        self._reslice_item_wav(right, old_file="")
        if old_file and old_file not in (it.get("file"), right.get("file")):
            (self.seg_dir / old_file).unlink(missing_ok=True)
        self.items.append(right)
        self.items.sort(key=lambda r: r["start"])
        self._log_change("segment", item_id, "split", "split_s", [it["start"], old_end], [it["item_id"], right["item_id"], sp])
        return it["item_id"], right["item_id"]

    def merge_segments(self, id_a: str, id_b: str) -> str:
        ia = self.find_item(id_a)
        ib = self.find_item(id_b)
        if not ia or not ib or id_a == id_b:
            raise ValueError("Two distinct valid segments required")
        self._push_undo("Merge segments")
        if ia["start"] > ib["start"]:
            ia, ib = ib, ia
        old_files = [ia.get("file", ""), ib.get("file", "")]
        old_span = [ia["start"], ia["end"], ib["start"], ib["end"]]

        ia["start"] = min(ia["start"], ib["start"])
        ia["end"] = max(ia["end"], ib["end"])
        ia["duration"] = round(ia["end"] - ia["start"], 3)
        ia["end_edge"] = ib.get("end_edge", "human")
        ia["needs_check"] = bool(ia.get("needs_check") or ib.get("needs_check"))
        ia["asr_a"] = " ".join(x for x in (ia.get("asr_a", ""), ib.get("asr_a", "")) if x).strip()
        ia["asr_b"] = " ".join(x for x in (ia.get("asr_b", ""), ib.get("asr_b", "")) if x).strip()
        ia["final_transcript"] = " ".join(
            x for x in (ia.get("final_transcript", ""), ib.get("final_transcript", "")) if x
        ).strip()
        if ia["label"] not in ("music", "silence"):
            ia["status"] = "needs_review"
            ia["transcript_source"] = ""
        ia["edited_by"] = self.annotator

        self._reslice_item_wav(ia, old_file="")
        for f in old_files:
            if f and f != ia.get("file"):
                (self.seg_dir / f).unlink(missing_ok=True)
        self.items = [it for it in self.items if it["item_id"] != ib["item_id"]]
        self.items.sort(key=lambda r: r["start"])
        self._log_change("segment", id_a, "merge", "merged_with", old_span, [ia["item_id"], id_b])
        return ia["item_id"]

    def delete_segment(self, item_id: str) -> None:
        it = self.find_item(item_id)
        if not it:
            return
        self._push_undo("Delete segment")
        if it.get("source") == "segment" and it.get("file"):
            (self.seg_dir / it["file"]).unlink(missing_ok=True)
            (self.seg_dir / f"{item_id}.txt").unlink(missing_ok=True)
        self.items = [x for x in self.items if x["item_id"] != item_id]
        self._log_change("segment", item_id, "delete", "segment", {"start": it["start"], "end": it["end"], "label": it["label"]}, None)

    def add_segment(self, start_s: float, end_s: float, label: str = "speech") -> str:
        if label not in SEGMENT_LABELS:
            raise ValueError(f"Invalid segment label: {label}")
        ns, ne = round(float(start_s), 3), round(float(end_s), 3)
        if ne <= ns + 0.5:
            raise ValueError("Segment duration must be > 0.5 s")
        is_music = label == "music"
        new_id = make_seg_id(self.video_id, ns, ne)
        if self.find_item(new_id):
            raise ValueError(f"Segment already exists at {ns:.3f}-{ne:.3f} s")
        self._push_undo("Add segment")
        item = self._normalize_item(
            {
                "video_id": self.video_id,
                "item_id": new_id,
                "start": ns,
                "end": ne,
                "label": label,
                "region_id": -1,
                "region_confidence": 1.0,
                "source": "segment" if not is_music else "human",
                "start_edge": "human",
                "end_edge": "human",
                "needs_check": False,
                "file": f"{new_id}.wav" if not is_music else "",
                "status": "no_asr" if is_music else "needs_review",
                "edited_by": self.annotator,
            }
        )
        if not is_music and self.wav_path.is_file():
            self._reslice_item_wav(item)
        self.items.append(item)
        self.items.sort(key=lambda r: r["start"])
        self._log_change("segment", item["item_id"], "add", "segment", None, {"start": ns, "end": ne, "label": label})
        return item["item_id"]

    def set_segment_label(self, item_id: str, new_label: str) -> None:
        if new_label not in SEGMENT_LABELS:
            raise ValueError(f"Invalid segment label: {new_label}")
        it = self.find_item(item_id)
        if not it:
            raise KeyError(f"Segment {item_id} not found")
        old = it["label"]
        if old == new_label:
            return
        self._push_undo("Change segment label")
        it["label"] = new_label
        it["edited_by"] = self.annotator
        if new_label == "music":
            it["status"] = "no_asr"
        elif it["status"] == "no_asr":
            it["status"] = "accepted" if it.get("final_transcript") else "needs_review"
        self._log_change("segment", item_id, "relabel", "label", old, new_label)

    def set_snr_label(self, item_id: str, new_snr_label: str) -> None:
        if new_snr_label not in SNR_LABELS:
            raise ValueError(f"Invalid SNR label: {new_snr_label}")
        it = self.find_item(item_id)
        if not it:
            raise KeyError(f"Segment {item_id} not found")
        old = it.get("snr_label", "")
        if old == new_snr_label:
            return
        self._push_undo("Override SNR")
        it["snr_label"] = new_snr_label
        it["snr_source"] = "human_override"
        it["edited_by"] = self.annotator
        self._log_change("segment", item_id, "override_snr", "snr_label", old, new_snr_label)

    def choose_transcript(self, item_id: str, mode: str, custom_text: str = "") -> None:
        if mode not in ("pick_a", "pick_b", "edit", "difficult"):
            raise ValueError(f"Unknown transcript action: {mode}")
        it = self.find_item(item_id)
        if not it:
            raise KeyError(f"Segment {item_id} not found")
        self._push_undo(f"Transcript ({mode})")
        old_status = it.get("status", "")
        old_text = it.get("final_transcript", "")

        if mode == "pick_a":
            it["final_transcript"] = str(it.get("asr_a", "")).strip()
            it["status"] = "accepted"
            it["transcript_source"] = "human_pick_a"
        elif mode == "pick_b":
            it["final_transcript"] = str(it.get("asr_b", "")).strip()
            it["status"] = "accepted"
            it["transcript_source"] = "human_pick_b"
        elif mode == "edit":
            it["final_transcript"] = str(custom_text).strip()
            it["status"] = "accepted"
            it["transcript_source"] = "human_edit"
        elif mode == "difficult":
            it["final_transcript"] = ""
            it["status"] = "difficult"
            it["transcript_source"] = "human_difficult"

        it["edited_by"] = self.annotator
        self._log_change(
            "segment",
            item_id,
            f"transcript_{mode}",
            "final_transcript",
            {"status": old_status, "text": old_text},
            {"status": it["status"], "text": it["final_transcript"], "source": it["transcript_source"]},
        )

    def set_dialect(self, item_id: str, new_dialect: str) -> None:
        it = self.find_item(item_id)
        if not it:
            raise KeyError(f"Segment {item_id} not found")
        old = it.get("dialect", "")
        clean_d = new_dialect.strip()
        if old == clean_d:
            return
        self._push_undo("Override dialect")
        it["dialect"] = clean_d
        it["edited_by"] = self.annotator
        self._log_change("segment", item_id, "override_dialect", "dialect", old, clean_d)

    def set_cluster_dialect(self, cluster_id: str, new_dialect: str) -> int:
        """Override processed dialect across every segment belonging to speaker cluster_id (keeps dialect_raw)."""
        cid = (cluster_id or "").strip()
        clean_d = (new_dialect or "").strip()
        if not cid:
            raise ValueError("Selected segment does not belong to a speaker cluster.")
        if not clean_d:
            raise ValueError("Dialect code cannot be empty.")
        targets = [it for it in self.items if str(it.get("dialect_cluster") or "").strip() == cid]
        if not targets:
            raise KeyError(f"No segments found in speaker cluster '{cid}'")
        old_counts: Dict[str, int] = {}
        for it in targets:
            od = str(it.get("dialect") or "")
            old_counts[od] = old_counts.get(od, 0) + 1
        self._push_undo(f"Set cluster {cid} dialect")
        for it in targets:
            it["dialect"] = clean_d
            it["edited_by"] = self.annotator
        self._log_change(
            "cluster",
            cid,
            "override_cluster_dialect",
            "dialect",
            old_counts,
            {"dialect": clean_d, "segments": len(targets)},
        )
        self.dirty = True
        return len(targets)

    def set_edit_note(self, item_id: str, note: str) -> None:
        it = self.find_item(item_id)
        if not it:
            raise KeyError(f"Segment {item_id} not found")
        old = str(it.get("edit_notes") or "")
        clean_n = (note or "").strip()
        if old == clean_n:
            return
        self._push_undo("Edit note")
        it["edit_notes"] = clean_n
        it["edited_by"] = self.annotator
        self._log_change("segment", item_id, "edit_note", "edit_notes", old, clean_n)

    def update_segment_metrics(self, item_id: str, metrics: dict) -> None:
        it = self.find_item(item_id)
        if not it:
            return
        self._push_undo("Recalculate segment metrics")
        for k, v in metrics.items():
            if k in it:
                it[k] = v
        self.dirty = True

    def add_review_seconds(self, seconds: float) -> None:
        if seconds > 0:
            self.review_seconds += float(seconds)

    # ------------------------------------------------------------------
    # Save / Resume / Step 7 Stats & Export
    # ------------------------------------------------------------------
    def save(self) -> None:
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.regions.sort(key=lambda r: r["start"])
        self.items.sort(key=lambda r: r["start"])

        _write_csv_dicts(self.regions_csv, self.regions, REGION_COLS)

        seg_rows = []
        for it in self.items:
            if it.get("source") == "segment" or it["label"] in ("speech", "mixed"):
                row = dict(it)
                row["seg_id"] = it["item_id"]
                seg_rows.append(row)
        _write_csv_dicts(self.segments_csv, seg_rows, SEG_COLS)
        _write_csv_dicts(self.corpus_csv, self.items, CORPUS_COLS)

        self.stats_path.write_text(
            json.dumps(
                {
                    "review_seconds": round(self.review_seconds, 1),
                    "last_annotator": self.annotator,
                    "last_saved": _now_iso(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self.dirty = False

    def compute_summary_stats(self) -> dict:
        """Compute exact Step 7 summary table metrics + human override counts."""
        dur_min = self.duration_sec / 60.0 if self.duration_sec > 0 else (
            sum(max(0.0, r["end"] - r["start"]) for r in self.regions) / 60.0
        )
        sp_min = sum(r["end"] - r["start"] for r in self.regions if r["label"] == "speech") / 60.0
        mu_min = sum(r["end"] - r["start"] for r in self.regions if r["label"] == "music") / 60.0
        mx_min = sum(r["end"] - r["start"] for r in self.regions if r["label"] == "mixed") / 60.0
        si_min = sum(r["end"] - r["start"] for r in self.regions if r["label"] == "silence") / 60.0

        sp_items = [it for it in self.items if it["label"] in ("speech", "mixed")]
        n_sp = len(sp_items)
        snrs = [_to_float(it.get("snr_combined_db"), float("nan")) for it in sp_items]
        snrs = [v for v in snrs if not math.isnan(v)]
        mean_snr = round(sum(snrs) / len(snrs), 2) if snrs else 0.0

        auto_acc = sum(
            1 for it in sp_items
            if it["status"] == "accepted" and str(it.get("transcript_source", "")) == "auto_agree"
        )
        hand_acc = sum(
            1 for it in sp_items
            if it["status"] == "accepted" and str(it.get("transcript_source", "")).startswith("human_")
        )
        difficult = sum(1 for it in sp_items if it["status"] == "difficult")
        needs_rev = sum(1 for it in sp_items if it["status"] in ("needs_review", "pending"))

        audit_count = len(self.read_audit_log())
        review_min = self.review_seconds / 60.0
        audio_hours = max(dur_min / 60.0, 1e-6)
        d_counts: Dict[str, int] = {}
        clusters_seen = set()
        for it in sp_items:
            dc = str(it.get("dialect") or "").strip()
            if dc and dc != "UNK":
                d_counts[dc] = d_counts.get(dc, 0) + 1
            cl = str(it.get("dialect_cluster") or "").strip()
            if cl:
                clusters_seen.add(cl)
        sorted_d = sorted(d_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        dialect_counts = dict(sorted_d)
        dialect_breakdown = ", ".join(f"{k}: {v}" for k, v in sorted_d)
        dominant_dialect = sorted_d[0][0] if sorted_d else ""
        return {
            "video_id": self.video_id,
            "title": str(self.meta.get("title") or ""),
            "link": str(self.meta.get("link") or self.meta.get("source_url") or self.meta.get("source_local_path") or ""),
            "channel": str(self.meta.get("channel") or ""),
            "license": str(self.meta.get("license") or ""),
            "duration_min": round(dur_min, 1),
            "speech_min": round(sp_min, 1),
            "music_min": round(mu_min, 1),
            "mixed_min": round(mx_min, 1),
            "silence_min": round(si_min, 1),
            "total_segments": n_sp,
            "mean_snr_db": mean_snr,
            "accepted_auto_count": auto_acc,
            "accepted_auto_pct": round(auto_acc / n_sp * 100.0, 1) if n_sp else 0.0,
            "chosen_by_hand_count": hand_acc,
            "chosen_by_hand_pct": round(hand_acc / n_sp * 100.0, 1) if n_sp else 0.0,
            "difficult_count": difficult,
            "difficult_pct": round(difficult / n_sp * 100.0, 1) if n_sp else 0.0,
            "needs_review_count": needs_rev,
            "human_changes_count": audit_count,
            "review_minutes": round(review_min, 1),
            "review_min_per_hour": round(review_min / audio_hours, 1) if dur_min > 0 else 0.0,
            "dominant_dialect": dominant_dialect,
            "dialect_counts": dialect_counts,
            "dialect_breakdown": dialect_breakdown,
            "distinct_dialects": len(dialect_counts),
            "speaker_clusters": len(clusters_seen),
        }

    def export_combined_transcript(
        self,
        out_path: Optional[Path] = None,
        include_timestamps: bool = False,
        fallback_to_asr_a: bool = False,
    ) -> dict:
        """Write speech/mixed transcripts sequentially into one UTF-8 text file.

        When fallback_to_asr_a=True, all speech/mixed categories (accepted, difficult,
        and needs_review) are included using final_transcript with asr_a -> asr_b fallback.
        """
        self.video_dir.mkdir(parents=True, exist_ok=True)
        if fallback_to_asr_a:
            suffix = "_transcript_full_timestamped.txt" if include_timestamps else "_transcript_full.txt"
        else:
            suffix = "_transcript_timestamped.txt" if include_timestamps else "_transcript.txt"
        dst = Path(out_path) if out_path else (self.video_dir / f"{self.video_id}{suffix}")

        def _fmt_ts(sec: float) -> str:
            tot = max(0, int(round(sec)))
            h, rem = divmod(tot, 3600)
            m, s = divmod(rem, 60)
            return f"{h:d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"

        lines: List[str] = []
        for it in sorted(self.items, key=lambda r: r["start"]):
            if it.get("label") in ("music", "silence"):
                continue
            txt = str(it.get("final_transcript") or "").strip()
            if not txt and fallback_to_asr_a:
                txt = str(it.get("asr_a") or "").strip() or str(it.get("asr_b") or "").strip()
            if not txt:
                continue
            if include_timestamps:
                lines.append(f"[{_fmt_ts(float(it['start']))} - {_fmt_ts(float(it['end']))}] {txt}")
            else:
                lines.append(txt)

        content = ("\n".join(lines) + "\n") if lines else ""
        dst.write_text(content, encoding="utf-8")
        return {"path": str(dst), "segment_count": len(lines), "char_count": len(content)}

    def export_submission_csv(self, out_csv: Optional[Path] = None) -> dict:
        """Export a 16-column UTF-8 BOM submission CSV alongside _corpus_final.csv.

        Empty final_transcript cells for speech/mixed segments fall back to System A (asr_a)
        in the exported CSV without modifying live project state or historical change_log entries.
        """
        dst = Path(out_csv) if out_csv else (self.video_dir / f"{self.video_id}_submission.csv")
        asr_orig_map = {r["seg_id"]: r for r in _read_csv_dicts(self.asr_csv) if r.get("seg_id")}

        seg_events_by_id: Dict[str, List[dict]] = {}
        for ev in self.read_audit_log():
            if ev.get("target_type") != "segment":
                continue
            tid = str(ev.get("target_id") or "")
            if not tid:
                continue
            if ev.get("action") == "move" and isinstance(ev.get("new"), (list, tuple)) and len(ev["new"]) >= 3:
                prior = seg_events_by_id.pop(tid, [])
                prior.append(ev)
                new_id = str(ev["new"][2])
                seg_events_by_id.setdefault(new_id, []).extend(prior)
            else:
                seg_events_by_id.setdefault(tid, []).append(ev)

        seg_items = sorted(
            [it for it in self.items if it.get("source") == "segment"],
            key=lambda x: (_to_float(x.get("start")), _to_float(x.get("end"))),
        )
        core_keys = (
            "status", "review_status", "final_transcript",
            "label", "quality", "snr", "audio_file", "start", "end",
        )
        rows: List[dict] = []
        for it in seg_items:
            sid = str(it.get("item_id") or "")
            start_v = round(_to_float(it.get("start")), 3)
            end_v = round(_to_float(it.get("end")), 3)
            snr_opt = _parse_opt_float(it.get("snr_combined_db"))
            snr_v = round(snr_opt, 2) if snr_opt is not None else ""
            quality_v = str(it.get("snr_label") or "").strip()
            fname = str(it.get("file") or "").strip()
            audio_file = f"data/{self.video_id}/audio_segments/{fname}" if fname else ""

            raw_cur_status = str(it.get("status") or "").strip()
            status_v = _map_submission_status(raw_cur_status)
            review_status_v = _map_review_status(raw_cur_status)

            seg_events = seg_events_by_id.get(sid, [])
            orig_asr = asr_orig_map.get(sid, {})
            if orig_asr.get("status"):
                auto_status = _map_submission_status(orig_asr["status"])
            else:
                auto_status = ""
                for ev in seg_events:
                    if ev.get("field") == "final_transcript" and isinstance(ev.get("old"), dict) and ev["old"].get("status"):
                        auto_status = _map_submission_status(ev["old"]["status"])
                        break
                if not auto_status:
                    tsrc = str(it.get("transcript_source") or "")
                    if tsrc == "agree":
                        auto_status = "accepted"
                    elif tsrc.startswith("human_"):
                        auto_status = "human_choice"
                    else:
                        auto_status = status_v

            rolling_snap = {
                "status": status_v,
                "review_status": review_status_v,
                "final_transcript": str(it.get("final_transcript") or ""),
                "label": str(it.get("label") or ""),
                "quality": quality_v,
                "snr": snr_v,
                "audio_file": audio_file,
                "start": start_v,
                "end": end_v,
            }
            rev_logs: List[dict] = []
            for ev in reversed(seg_events):
                after = dict(rolling_snap)
                before = dict(rolling_snap)
                field = str(ev.get("field") or "")
                old_v = ev.get("old")
                if field == "final_transcript" and isinstance(old_v, dict):
                    old_st = str(old_v.get("status") or "")
                    before["status"] = _map_submission_status(old_st)
                    before["review_status"] = _map_review_status(old_st)
                    before["final_transcript"] = str(old_v.get("text") or "")
                elif field == "label":
                    before["label"] = str(old_v or "")
                elif field == "snr_label":
                    before["quality"] = str(old_v or "")
                elif field == "bounds" and isinstance(old_v, (list, tuple)) and len(old_v) >= 2:
                    before["start"] = round(_to_float(old_v[0]), 3)
                    before["end"] = round(_to_float(old_v[1]), 3)
                elif field:
                    before[field] = old_v
                    after[field] = ev.get("new")
                rev_logs.append(
                    {
                        "changed_at": str(ev.get("ts") or ""),
                        "changed_by": str(ev.get("annotator") or ""),
                        "before": before,
                        "after": after,
                    }
                )
                rolling_snap = {k: before[k] for k in core_keys}

            change_log_list = list(reversed(rev_logs))
            changed_by = (
                str(seg_events[-1].get("annotator") or it.get("edited_by") or "")
                if seg_events
                else str(it.get("edited_by") or "")
            )
            changed_at = str(seg_events[-1].get("ts") or "") if seg_events else ""

            rows.append(
                {
                    "start": start_v,
                    "end": end_v,
                    "label": str(it.get("label") or ""),
                    "snr": snr_v,
                    "quality": quality_v,
                    "model_A_transcript": str(it.get("asr_a") or ""),
                    "model_B_transcript": str(it.get("asr_b") or ""),
                    "final_transcript": _exported_final_transcript(it),
                    "status": status_v,
                    "review_status": review_status_v,
                    "automatic_status": auto_status,
                    "segment_id": sid,
                    "audio_file": audio_file,
                    "changed_by": changed_by,
                    "changed_at": changed_at,
                    "change_log": json.dumps(change_log_list, ensure_ascii=False),
                }
            )

        _write_csv_dicts(dst, rows, SUBMISSION_COLS, encoding="utf-8-sig")
        return {"path": str(dst), "row_count": len(rows)}

    def export_final_deliverables(self, out_csv: Optional[Path] = None) -> dict:
        """Save state, write Step 7 final CSV, 16-col submission CSV, per-segment .txt files, and verified + complete full-video transcript .txt files."""
        self.save()
        csv_path = Path(out_csv) if out_csv else (self.video_dir / f"{self.video_id}_corpus_final.csv")
        export_rows = [
            {**it, "final_transcript": _exported_final_transcript(it)}
            for it in self.items
        ]
        _write_csv_dicts(csv_path, export_rows, CORPUS_COLS)
        sub_res = self.export_submission_csv()

        self.seg_dir.mkdir(parents=True, exist_ok=True)
        txt_written = 0
        for it in self.items:
            if it["status"] == "accepted" and str(it.get("final_transcript", "")).strip():
                txt_path = self.seg_dir / f"{it['item_id']}.txt"
                txt_path.write_text(str(it["final_transcript"]).strip() + "\n", encoding="utf-8")
                txt_written += 1

        plain_res = self.export_combined_transcript(include_timestamps=False, fallback_to_asr_a=False)
        ts_res = self.export_combined_transcript(include_timestamps=True, fallback_to_asr_a=False)
        full_plain_res = self.export_combined_transcript(include_timestamps=False, fallback_to_asr_a=True)
        full_ts_res = self.export_combined_transcript(include_timestamps=True, fallback_to_asr_a=True)

        return {
            "csv_path": str(csv_path),
            "submission_csv_path": sub_res["path"],
            "submission_row_count": sub_res["row_count"],
            "txt_count": txt_written,
            "combined_transcript_path": plain_res["path"],
            "timestamped_transcript_path": ts_res["path"],
            "combined_segment_count": plain_res["segment_count"],
            "full_transcript_path": full_plain_res["path"],
            "full_timestamped_transcript_path": full_ts_res["path"],
            "full_segment_count": full_plain_res["segment_count"],
            "stats": self.compute_summary_stats(),
        }

    def summarize_state(self) -> dict:
        """Return compact counts of video, audio, regions, segments, SNR, and ASR saved on disk."""
        vid = find_video_in_folder(self.video_dir)
        seg_items = [it for it in self.items if it.get("source") == "segment"]
        snr_count = sum(
            1 for it in seg_items
            if str(it.get("snr_combined_db", "")) != "" or str(it.get("snr_label", "")) != ""
        )
        asr_count = sum(
            1 for it in seg_items
            if str(it.get("asr_a", "")).strip() or str(it.get("final_transcript", "")).strip()
        )
        dialect_count = 0
        d_counts: Dict[str, int] = {}
        for it in seg_items:
            dc = str(it.get("dialect", "")).strip()
            if dc:
                dialect_count += 1
                if dc != "UNK":
                    d_counts[dc] = d_counts.get(dc, 0) + 1
        d_sorted = sorted(d_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return {
            "video_file": vid.name if vid else "",
            "title": str(self.meta.get("title") or ""),
            "has_audio": self.wav_path.is_file(),
            "regions_count": len(self.regions),
            "segments_count": len(seg_items),
            "snr_count": snr_count,
            "asr_count": asr_count,
            "dialect_count": dialect_count,
            "distinct_dialects": len(d_sorted),
            "dialect_breakdown": ", ".join(f"{k}:{v}" for k, v in d_sorted),
        }

    def step_completion(self) -> Dict[int, bool]:
        """Return completion status per pipeline step (1..7, with 7=Step 6b Dialect) for this video folder."""
        st = self.summarize_state()
        return {
            1: bool(st["video_file"]),
            2: bool(st["has_audio"]),
            3: st["regions_count"] > 0,
            4: st["segments_count"] > 0,
            5: st["snr_count"] > 0 or self.snr_csv.is_file(),
            6: st["asr_count"] > 0 or self.asr_csv.is_file(),
            7: st["dialect_count"] > 0 or self.dialect_csv.is_file(),
        }


SUMMARY_TABLE_COLS = [
    "video_id", "title", "link", "channel", "license",
    "duration_min", "speech_min", "music_min", "mixed_min", "silence_min",
    "total_segments", "mean_snr_db",
    "accepted_auto_count", "accepted_auto_pct",
    "chosen_by_hand_count", "chosen_by_hand_pct",
    "difficult_count", "difficult_pct",
    "needs_review_count", "human_changes_count",
    "review_minutes", "review_min_per_hour",
    "dominant_dialect",
]


def compute_all_videos_summary(data_root: Path = Path("data")) -> List[dict]:
    """Aggregate Step 7 summary metrics across every video folder under data_root."""
    rows: List[dict] = []
    for vdir in discover_videos(Path(data_root)):
        try:
            proj = CorpusProject(vdir)
            rows.append(proj.compute_summary_stats())
        except Exception:
            continue
    return rows


def export_summary_table_csv(
    data_root: Path = Path("data"),
    out_csv: Optional[Path] = None,
) -> dict:
    """Write the Step 7 multi-video summary table CSV across all processed videos."""
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    dst = Path(out_csv) if out_csv else (root / "corpus_summary_table.csv")
    rows = compute_all_videos_summary(root)
    _write_csv_dicts(dst, rows, SUMMARY_TABLE_COLS)
    return {"csv_path": str(dst), "video_count": len(rows), "rows": rows}
