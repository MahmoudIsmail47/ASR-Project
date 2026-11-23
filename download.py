# download.py -- Step 1: download video and save metadata
import argparse
import json
from pathlib import Path
from typing import Callable, Optional
from yt_dlp import YoutubeDL

import project_state

VIDEO_EXTS = {
    ".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v",
    ".flv", ".ts", ".wmv", ".mpg", ".mpeg", ".3gp",
}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma"}
MEDIA_EXTS = VIDEO_EXTS | AUDIO_EXTS


def _is_media_file(p: Path) -> bool:
    if not p.is_file():
        return False
    low = p.name.lower()
    if low == "audio.wav" or low.endswith(".part") or low.endswith(".ytdl"):
        return False
    return p.suffix.lower() in MEDIA_EXTS


def _resolve_video_path(info: dict, ydl: YoutubeDL, out_dir: Path) -> Path:
    """Locate the downloaded video file on disk without matching sidecar files."""
    for req in info.get("requested_downloads") or []:
        fp = req.get("filepath")
        if fp and _is_media_file(Path(fp)):
            return Path(fp)

    prepared = Path(ydl.prepare_filename(info))
    if _is_media_file(prepared):
        return prepared

    candidates = [p for p in out_dir.glob("video.*") if _is_media_file(p)]
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    any_vid = [p for p in out_dir.iterdir() if _is_media_file(p)]
    if any_vid:
        any_vid.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return any_vid[0]

    raise FileNotFoundError(f"Downloaded video file not found in {out_dir}")


def find_existing_download(url: str, out_root: Path) -> Optional[dict]:
    """Return existing saved metadata if url already has a downloaded video under out_root."""
    return project_state.find_existing_download(url, Path(out_root))


_find_existing_download = find_existing_download


def _default_progress_hook() -> Callable[[dict], None]:
    last_bucket = {"pct": -20}

    def _hook(d: dict) -> None:
        st = d.get("status")
        if st == "downloading":
            tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            if tot > 0:
                pct = int((done / tot) * 100)
                bucket = (pct // 20) * 20
                if bucket > last_bucket["pct"]:
                    last_bucket["pct"] = bucket
                    print(f"Downloading video: {pct}% ({done / (1024 * 1024):.1f} MB)", flush=True)
        elif st == "finished":
            print("Download complete, finalizing video file...", flush=True)

    return _hook


def download(
    url: str,
    out_root: str = "data",
    progress_hook: Optional[Callable[[dict], None]] = None,
    force: bool = False,
    custom_name: Optional[str] = None,
) -> dict:
    """Download a video (<=360p preferred with universal fallback) and write meta.json."""
    root = Path(out_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not force:
        existing = find_existing_download(url, root)
        if existing is not None:
            if custom_name and custom_name.strip():
                target_name = project_state.validate_video_name(custom_name)
                cur_dir = Path(existing["out_dir"])
                if cur_dir.name != target_name:
                    new_dir = project_state.rename_video_project(cur_dir, target_name)
                    existing = json.loads((new_dir / "meta.json").read_text(encoding="utf-8"))
            project_state.save_last_project(Path(existing["out_dir"]), root.parent)
            print(
                f"Already downloaded: {existing['video_path']} (reusing existing folder {existing['out_dir']})",
                flush=True,
            )
            return existing

    out_tmpl = str(root / "%(id)s" / "video.%(ext)s")
    opts = {
        "noplaylist": True,
        "format": "bv*[height<=360]+ba/b[height<=360]/bv*+ba/b",
        "outtmpl": out_tmpl,
        "writeinfojson": True,
        "overwrites": force,
        "quiet": True,
        "retries": 5,
        "progress_hooks": [progress_hook if progress_hook is not None else _default_progress_hook()],
    }

    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        vid = info["id"]
        out_dir = (root / vid).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        video_path = _resolve_video_path(info, ydl, out_dir).resolve()

    duration_sec = info.get("duration")
    if duration_sec is not None and duration_sec < 3600:
        print(
            f"[WARN] {vid}: duration is {duration_sec / 60:.1f} min "
            "(< 60 min required for Step 7 full-video evaluation)"
        )

    meta = {
        "link": info.get("webpage_url", url),
        "source_url": url,
        "source_type": "url",
        "title": info.get("title"),
        "channel": info.get("channel") or info.get("uploader"),
        "duration_sec": duration_sec,
        "license": info.get("license") or "Unspecified",
        "video_id": vid,
        "video_path": str(video_path),
        "out_dir": str(out_dir),
    }
    meta_path = out_dir / "meta.json"
    tmp_meta = out_dir / "meta.json.tmp"
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_meta.replace(meta_path)

    if custom_name and custom_name.strip():
        target_name = project_state.validate_video_name(custom_name)
        if out_dir.name != target_name:
            out_dir = project_state.rename_video_project(out_dir, target_name)
            meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))

    project_state.save_last_project(Path(meta["out_dir"]), root.parent)
    print(f"Saved video: {meta['video_path']}", flush=True)
    print(f"Saved metadata: {Path(meta['out_dir']) / 'meta.json'}", flush=True)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download video and metadata (Step 1)")
    ap.add_argument("url", help="Video URL")
    ap.add_argument("--out-root", default="data", help="Output root directory")
    ap.add_argument("--name", default=None, help="Optional custom folder and video name")
    ap.add_argument("--force", action="store_true", help="Re-download existing files")
    args = ap.parse_args()
    print(download(args.url, out_root=args.out_root, force=args.force, custom_name=args.name))
