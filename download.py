# download.py -- Step 1: download video and save metadata
import argparse
import json
from pathlib import Path
from typing import Callable, Optional
from yt_dlp import YoutubeDL

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi", ".m4v", ".flv", ".ts", ".wmv"}


def _resolve_video_path(info: dict, ydl: YoutubeDL, out_dir: Path) -> Path:
    """Locate the downloaded video file on disk without matching sidecar files."""
    for req in info.get("requested_downloads") or []:
        fp = req.get("filepath")
        if fp and Path(fp).is_file():
            return Path(fp)

    prepared = Path(ydl.prepare_filename(info))
    if prepared.is_file() and prepared.suffix.lower() in VIDEO_EXTS:
        return prepared

    candidates = [
        p for p in out_dir.glob("video.*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    ]
    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]

    raise FileNotFoundError(f"Downloaded video file not found in {out_dir}")


def download(
    url: str,
    out_root: str = "data",
    progress_hook: Optional[Callable[[dict], None]] = None,
    force: bool = False,
) -> dict:
    """Download a video (<=360p preferred with universal fallback) and write meta.json."""
    out_tmpl = str(Path(out_root) / "%(id)s" / "video.%(ext)s")
    opts = {
        "noplaylist": True,
        "format": "bv*[height<=360]+ba/b[height<=360]/bv*+ba/b",
        "outtmpl": out_tmpl,
        "writeinfojson": True,
        "overwrites": force,
        "quiet": True,
        "retries": 5,
    }
    if progress_hook is not None:
        opts["progress_hooks"] = [progress_hook]

    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        vid = info["id"]
        out_dir = Path(out_root) / vid
        out_dir.mkdir(parents=True, exist_ok=True)
        video_path = _resolve_video_path(info, ydl, out_dir)

    duration_sec = info.get("duration")
    if duration_sec is not None and duration_sec < 3600:
        print(
            f"[WARN] {vid}: duration is {duration_sec / 60:.1f} min "
            "(< 60 min required for Step 7 full-video evaluation)"
        )

    meta = {
        "link": info.get("webpage_url", url),
        "title": info.get("title"),
        "channel": info.get("channel") or info.get("uploader"),
        "duration_sec": duration_sec,
        "license": info.get("license") or "Unspecified",
        "video_id": vid,
        "video_path": str(video_path),
        "out_dir": str(out_dir),
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Download video and metadata (Step 1)")
    ap.add_argument("url", help="Video URL")
    ap.add_argument("--out-root", default="data", help="Output root directory")
    ap.add_argument("--force", action="store_true", help="Re-download existing files")
    args = ap.parse_args()
    print(download(args.url, out_root=args.out_root, force=args.force))
