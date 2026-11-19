# download.py
import json
from pathlib import Path
from yt_dlp import YoutubeDL

def download(url: str, out_root: str = "data") -> dict:
    # 1) get metadata without downloading
    with YoutubeDL({"quiet": True, "noplaylist": True}) as ydl:
        info = ydl.extract_info(url, download=False)

    vid = info["id"]
    out_dir = Path(out_root) / vid
    out_dir.mkdir(parents=True, exist_ok=True)

    # 2) download
    opts = {
        "noplaylist": True,
        "format": "bv*[height<=360]+ba/b[height<=360]",
        "outtmpl": str(out_dir / "video.%(ext)s"),
        "writeinfojson": True,
        "quiet": True,
        "retries": 5,
    }
    with YoutubeDL(opts) as ydl:
        ydl.download([url])

    # 3) save only the fields the project asks for
    meta = {
        "link": info.get("webpage_url", url),
        "title": info.get("title"),
        "channel": info.get("channel") or info.get("uploader"),
        "duration_sec": info.get("duration"),
        "license": info.get("license"),
        "video_id": vid,
    }
    (out_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return meta

if __name__ == "__main__":
    import sys
    print(download(sys.argv[1]))