# ASR-Project

Pipeline for building a labelled Arabic speech corpus from online videos.

## Desktop GUI & Standalone Release (Step 8)

Launch the unified PySide6 desktop app with a minimal bootstrap environment (`PySide6` only):

```bash
pip install -r requirements-gui.txt
python app.py
```

Inside the **Setup & Dependencies** tab, the app dynamically discovers your GPU and VRAM (or CPU fallback), lets you choose between **GPU (CUDA)** and **CPU Only** execution with a live **VRAM requirement check & warning**, downloads the matching CUDA (`cu124`/`cu121`/`cu118`) or CPU PyTorch wheels into `.venv`, links `ffmpeg` via `imageio-ffmpeg` if missing on `PATH`, installs every dependency group (`PyTorch`, `Core`, `PANNs/VAD`, `ASR/bitsandbytes`, `Dialect`), and pre-downloads open model weights (no Hugging Face token required for defaults).

To package a clean standalone release folder (`dist/ASRCorpusStudio/`) that bootstraps `.venv` on first run:

```bash
pip install pyinstaller
python build_release.py
```

## Setup (Manual CLI Alternative)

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
   >
   > **4 GB+ VRAM Defaults:** Step 6 defaults to `NAMAA-Space/cohere-transcribe-arabic-07-2026-int4` (4-bit NF4), `audarai/Audar-ASR-V1-Flash` (0.78B FP16 via native `transformers>=5.13.0`, `batch_size=1`), and `NAMAA-Space/nadi26-adi20-ecapa-tdnn` run sequentially with GPU memory unloaded between passes (< 3 GB peak VRAM). No `qwen-asr` package or Hugging Face token is required for the default open-access models.
   >
   > **Optional Larger GPU / Gated Models:** To run the full 2B checkpoints instead (`CohereLabs/cohere-transcribe-arabic-07-2026`, gated, + `audarai/Audar-ASR-V1-Turbo`), set `HF_TOKEN` / log in via `huggingface-cli login` and pass `--model-a` / `--model-b` (and optionally `--load-in-4bit` / `--batch-size 8`).

## Steps 1–6 Pipeline CLI

```bash
# Step 1: Download video (<=360p preferred with fallback) + save meta.json
python download.py "https://youtu.be/VIDEO_URL"

# Step 2: Extract 16 kHz, mono, 16-bit PCM WAV + verify audio
python audio.py data/VIDEO_ID
python verify_audio.py data/VIDEO_ID

# Step 3: Label speech / music / silence / mixed regions (auto-uses CUDA if available)
python regions.py data/VIDEO_ID/audio.wav

# Step 4: Cut speech and mixed regions into 5-15 s segments at real pauses
python segment.py data/VIDEO_ID/audio.wav

# Step 5: Compute segment SNR (VAD-Energy + WADA-SNR + torchaudio SQUIM)
python snr.py data/VIDEO_ID/audio.wav --threshold 20.0
# Export 20 borderline / method-disagreement segments for threshold tuning:
python snr.py data/VIDEO_ID/audio.wav --threshold 20.0 --export-border 20

# Step 6: Run Dual ASR (Cohere INT4 + Audar-ASR-V1-Flash) + ADI-20 Dialect Tagging
python asr.py data/VIDEO_ID/audio.wav --export-txt
# Optional standalone dialect tagging pass:
python dialect.py data/VIDEO_ID/audio.wav
```

## Outputs & Steps 7–8 Handoff Contract

Each processed video writes to `data/<VIDEO_ID>/`:

- `meta.json` — Video metadata (`link`, `title`, `channel`, `duration_sec`, `license`, `video_id`, `video_path`, `out_dir`).
- `audio.wav` — 16 kHz, mono, `PCM_16` WAV.
- `audio_scores.npz` — Frame-level 100 FPS arrays: `sp` (`Speech`), `mu` (`Music`), `sg` (`Singing`), `db` (RMS dBFS), and optional `vad` (Silero speech mask).
- `audio_regions.csv` — Region table with columns: `region_id, start, end, label, confidence, source`.
- `audio_segments.csv` — 5–15 s `speech` and `mixed` segments with deterministic `seg_id` (`<VIDEO_ID>_<start_ms>_<end_ms>`), `region_id`, `region_confidence`, `start_edge`, `end_edge`, `needs_check`, and `file`.
- `audio_segments/<seg_id>.wav` — Extracted 16 kHz mono `PCM_16` segment WAVs (plus `<seg_id>.txt` when `--export-txt` is enabled).
- `audio_segments_skipped.csv` — Spans dropped because they were `< 1 s`, had no VAD speech, or fell `< 5 s`.
- `audio_snr.csv` — Step 5 segment SNR results (`snr_energy_db`, `snr_energy_source`, `snr_wada_db`, `snr_squim_db`, `squim_stoi`, `squim_pesq`, `snr_combined_db`, `snr_label`, `snr_disagree`, `snr_source`).
- `audio_snr_hist.png` — Step 5 `speech` vs. `mixed` SNR distribution histograms across all 3 methods + combined SNR.
- `audio_asr.csv` — Step 6a/6b transcripts & dialect tags (`asr_a`, `asr_b`, normalized forms, `wer`, `cer`, `word_diff`, `final_transcript`, `status`, `transcript_source`, `asr_model_a`, `asr_model_b`, `dialect`, `dialect_conf`, `dialect_top2`, `dialect_raw`, `dialect_raw_conf`, `dialect_cluster`).
- `audio_asr_cache.json` / `audio_dialect_cache.json` — Per-`seg_id` resumable inference caches.
- `corpus.csv` / `<VIDEO_ID>_corpus_final.csv` — Unified Step 7/8 corpus CSV combining reviewed `speech`/`mixed` segments and `music` regions.
- `<VIDEO_ID>_submission.csv` — 16-column Excel-safe (`utf-8-sig`) submission CSV exported alongside `<VIDEO_ID>_corpus_final.csv`, containing `snr`, `quality`, `model_A_transcript`, `model_B_transcript`, `final_transcript`, `status`, `review_status`, `automatic_status`, `segment_id`, relative `audio_file`, `changed_by`, `changed_at`, and inline JSON `change_log`.
- `<VIDEO_ID>_transcript.txt` & `<VIDEO_ID>_transcript_timestamped.txt` — Combined full-video transcripts exported sequentially in a single UTF-8 file.
- `data/corpus_summary_table.csv` — Step 7 multi-video summary table across all processed videos (exportable from the Summary dialog).
- `audit_log.jsonl` & `session_stats.json` — Append-only human override history (`who`, `when`, `old`, `new`) and review timer minutes for the IEEE report.
- Helper APIs in `segment.py` for Steps 7–8:
  - `resegment_region(wav, region_id)` updates one edited region without renumbering untouched segments.
  - `build_corpus_skeleton(wav, include_silence=False)` merges `speech`/`mixed` segments (automatically joining `audio_snr.csv`, `audio_asr.csv`, and `audio_dialect.csv`) with `music` regions into a unified DataFrame for Step 8 annotation and final Step 7 CSV export.
