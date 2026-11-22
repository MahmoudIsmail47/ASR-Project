# ASR-Project

Pipeline for building a labelled Arabic speech corpus from online videos.

## Setup

1. Install system `ffmpeg` (must be on `PATH`):
   ```bash
   # Ubuntu/Debian
   sudo apt-get update && sudo apt-get install -y ffmpeg
   ```
2. Install Python dependencies (Python 3.10–3.12 recommended for `panns-inference`):
   ```bash
   pip install -r requirements.txt
   ```
   > **Note:** On first run, `panns_inference` downloads its SoundEventDetection CNN checkpoint (~327 MB) via `wget` if not already cached in `~/panns_data/`.

## Steps 1–4 Pipeline CLI

```bash
# Step 1: Download video (<=360p preferred with fallback) + save meta.json
python download.py "https://youtu.be/VIDEO_URL"

# Step 2: Extract 16 kHz, mono, 16-bit PCM WAV + verify audio
python audio.py data/VIDEO_ID
python verify_audio.py data/VIDEO_ID

# Step 3: Label speech / music / silence / mixed regions (auto-uses CUDA if available)
python regions.py data/VIDEO_ID/audio.wav
# Optional visual inspection:
python overview.py data/VIDEO_ID/audio.wav
python plot_check.py data/VIDEO_ID/audio.wav 0 120

# Step 4: Cut speech and mixed regions into 5-15 s segments at real pauses
python segment.py data/VIDEO_ID/audio.wav
# Optional verification & cut-point audio export (start and end cuts):
python check_segments.py data/VIDEO_ID/audio.wav --export 20
python plot_segments.py data/VIDEO_ID/audio.wav 120 60

# Step 5: Compute segment SNR (VAD-Energy + WADA-SNR + torchaudio SQUIM)
python snr.py data/VIDEO_ID/audio.wav --threshold 20.0
# Export 20 borderline / method-disagreement segments for threshold tuning:
python snr.py data/VIDEO_ID/audio.wav --threshold 20.0 --export-border 20
```

## Outputs & Steps 5–8 Handoff Contract

Each processed video writes to `data/<VIDEO_ID>/`:

- `meta.json` — Video metadata (`link`, `title`, `channel`, `duration_sec`, `license`, `video_id`, `video_path`, `out_dir`).
- `audio.wav` — 16 kHz, mono, `PCM_16` WAV.
- `audio_scores.npz` — Frame-level 100 FPS arrays: `sp` (`Speech`), `mu` (`Music`), `sg` (`Singing`), `db` (RMS dBFS), and optional `vad` (Silero speech mask).
- `audio_regions.csv` — Region table with columns: `region_id, start, end, label, confidence, source`.
- `audio_segments.csv` — 5–15 s `speech` and `mixed` segments with deterministic `seg_id` (`<VIDEO_ID>_<start_ms>_<end_ms>`), `region_id`, `region_confidence`, `start_edge`, `end_edge`, `needs_check`, and `file`.
- `audio_segments/<seg_id>.wav` — Extracted 16 kHz mono `PCM_16` segment WAVs.
- `audio_segments_skipped.csv` — Spans dropped because they were `< 1 s`, had no VAD speech, or fell `< 5 s`.
- `audio_snr.csv` — Step 5 segment SNR results (`snr_energy_db`, `snr_energy_source`, `snr_wada_db`, `snr_squim_db`, `squim_stoi`, `squim_pesq`, `snr_combined_db`, `snr_label`, `snr_disagree`, `snr_source`).
- `audio_snr_hist.png` — Step 5 `speech` vs. `mixed` SNR distribution histograms across all 3 methods + combined SNR.
- Helper APIs in `segment.py` for Steps 5–8:
  - `resegment_region(wav, region_id)` updates one edited region without renumbering untouched segments.
  - `build_corpus_skeleton(wav, include_silence=False)` merges `speech`/`mixed` segments (automatically joining `audio_snr.csv` if present) with `music` regions into a unified DataFrame ready for ASR (Step 6) and human annotation (Step 8).
