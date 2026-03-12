# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Benchmarking 7 VLMs on ~99 test videos using an LLM-as-a-judge evaluation pipeline. Videos are categorized as `indoor_charades` or `outdoor_dashcam`. All models output the same structured JSON schema (domain, audio/visual modalities, searchable_text) for fair comparison.

**Infrastructure:** Self-hosted models run on Georgia Tech PACE clusters (SLURM). Hosted models (Qwen, Nemotron) via OpenRouter API. Judge model is Gemini 2.0 Flash via OpenRouter.

## Models

| Model | Size | Quantization | GPU | VRAM | Script |
|---|---|---|---|---|---|
| InternVL3.5-38B | 38B | 4-bit NF4 | RTX 6000 | ~20GB | `Intern_VL_Inference.py` |
| InternVL3.5-8B | 8B | Full | RTX 6000 | ~16GB | `Intern_VL_Inference_8B.py` |
| LLaVA-NeXT-Video 7B | 7B | Full | RTX 6000 | ~15GB | `LLaVa_inference.py` |
| LLaVA-NeXT-Video 34B | 34B | 4-bit NF4 | RTX 6000 | ~17GB | `LLaVa_34B_Inference.py` |
| Qwen 3.5 Flash | — | API | OpenRouter | — | `Qwen_Inference.py` (batch) |
| Qwen 35B A3B (MoE) | 35B/3B | API | OpenRouter | — | `Qwen_Inference.py` (batch) |
| Nemotron Nano 12B V2 | 12B | API | OpenRouter | — | `Nemotron_Inference.py` (batch) |

## Architecture

Two-phase pipeline:

1. **Inference phase** — Each VLM script loads 16 uniformly-sampled frames (InternVL/LLaVA use decord; Qwen uses OpenCV), runs inference, outputs `results/{model_name}/{video_name}.json`. Output schema:
   - `inference_output`: Parsed JSON object (if `json_valid=true`) or raw string response
   - `json_valid`: Boolean flag indicating if output is valid JSON
   - `metrics`: Timing, VRAM (for local models), API model (for API models)

2. **Evaluation phase** (`evaluation/`) — LLM-as-a-judge via Gemini 3.0 Flash (OpenRouter):
   - **Rubric scoring** (`rubric_judge.py`): Video-aware (6 dimensions, needs frames) on 30-video subset; text-only (4 dimensions) on all 99.
   - **Pairwise comparison** (`pairwise_judge.py`): Head-to-head with randomized A/B order to avoid position bias.
   - **Orchestration** (`run_evaluation.py`): CLI that discovers model outputs, runs both evaluation types, generates CSV summaries.
   - **Data structures** (`schema.py`): `RubricEvaluation`, `PairwiseResult`, `BenchmarkSummary`.

## Commands

### Cluster Pre-Setup (Run Once Before Job Array)
```bash
# Pre-cache all models to avoid "thundering herd" corruption
python preload_models.py  # Avoids simultaneous cache downloads from all jobs
```

### Single-Video Inference (requires CUDA GPU)
```bash
python Intern_VL_Inference.py --video vids/some_video.mp4 --output result.json
python LLaVa_inference.py --video vids/some_video.mp4 --output result.json
python LLaVa_34B_Inference.py --video vids/some_video.mp4 --output result.json
```

### Batch Inference
```bash
# Qwen (batch mode on all videos)
python Qwen_Inference.py --videos-dir vids/ --api-key $OPENROUTER_API_KEY

# Qwen single-video (backward compatible)
python Qwen_Inference.py --video vids/some_video.mp4 --output result.json \
  --model qwen-3.5-flash --api-key $OPENROUTER_API_KEY

# Nemotron (batch mode on all videos)
python Nemotron_Inference.py --videos-dir vids/ --api-key $OPENROUTER_API_KEY

# Nemotron single-video
python Nemotron_Inference.py --video vids/some_video.mp4 --output result.json \
  --model nemotron-nano-12b-v2-vl --api-key $OPENROUTER_API_KEY
```

### Evaluation Pipeline
```bash
# Rubric evaluation (video-aware on 20-video subset + text-only on all 99)
python evaluation/run_evaluation.py \
  --results-dir results/ --videos-dir vids/ \
  --api-key $OPENROUTER_API_KEY

# With pairwise comparisons (higher cost/time, for future use)
python evaluation/run_evaluation.py \
  --results-dir results/ --videos-dir vids/ \
  --mode both --api-key $OPENROUTER_API_KEY

# Tests (mocked API, no GPU needed)
python evaluation/test_pipeline.py
```

## Dependencies

Inference: `torch` (CUDA), `transformers`, `decord`, `Pillow`, `numpy`, `opencv-python`
Evaluation: `requests`, `Pillow`

## Cluster Best Practices

### "Thundering Herd" Cache Corruption
**Problem:** Submitting 100+ simultaneous SLURM tasks causes all to download the same 15GB+ model from Hugging Face at once, corrupting the local cache.

**Solution:**
1. Run `python preload_models.py` ONCE (on login node or interactive session) before submitting job arrays
2. All inference scripts use `local_files_only=True` after initial download
3. Subsequent jobs pull from local cache without network calls

### Design Decision: Download-Only Strategy
**Why `snapshot_download()` instead of `from_pretrained()`?**

| Approach | RAM Used | Execution | Best For |
|----------|----------|-----------|----------|
| `from_pretrained()` (loading) | 100+ GB | ~1 hour | Loading models for inference |
| `snapshot_download()` (files only) | <1 GB | ~30 min | Pre-caching on clusters |

**Initial Implementation** (my approach):
- Used `from_pretrained()` with `device_map="cpu"`
- Loaded full model architecture into RAM
- Required 100+ GB memory buffer
- Slower, higher resource cost

**Optimized Implementation** (current):
- Uses `snapshot_download()` from `huggingface_hub`
- Only downloads `.safetensors` files (not loaded)
- Minimal RAM usage (<1 GB)
- Can safely run on login node
- Resume support if network drops

**Key Implementation:**
- `preload_models.py`: Uses `snapshot_download()` for all local models (~151GB total, <1GB RAM)
- Inference scripts: First attempt with `local_files_only=True`; fallback to download if not cached
- Error message guides users to run preload if cache miss occurs
- API models (Qwen, Nemotron) require only OpenRouter API key; no pre-caching needed

## Key Design Decisions

- All VLMs receive the same prompt and 16 uniformly-sampled frames for fair comparison (LLaVA uses 8 frames with its own processor).
- **JSON parsing during inference**: Models wrap JSON in markdown code blocks. Scripts now extract and parse JSON to object (if valid) or keep raw string. Use `json_valid` and `schema_valid` flags to distinguish.
- Inference outputs include GPU metrics (duration, VRAM, GPU model) for hardware benchmarking.
- Frame extraction: InternVL/LLaVA use `decord` for speed; LLaVA has OpenCV fallback for problematic codecs; API models (Qwen, Nemotron) use OpenCV for broad compatibility.
- API models support batch mode (`--videos-dir`) to process all videos; resume support skips existing outputs.
- GPU allocation optimized for PACE availability: InternVL 26B and LLaVA 34B on H100 (80GB); smaller models on RTX 6000 (48GB).
- **Precision Strategy**: Smaller models (≤8B) in full precision for quality. Larger models (34B, 38B) use 4-bit NF4 quantization to fit RTX 6000 (48GB). Trade-off: ~5-10% quality loss for 3-4x faster inference & resource availability.
- Model Loading: Primary variants only, no fallback alternatives. Simplifies caching and reduces download footprint.
- Evaluation uses seeded random selection (seed=42) for the video-aware subset to ensure reproducibility.
- Pairwise judge strips model identifiers (InternVL, LLaVA, Qwen, Nemotron, etc.) from outputs before comparison.
- API calls use exponential backoff with 5 retries.

## Data

- `vids/` — ~99 test videos (indoor_charades + outdoor_dashcam).
- `results/{model_name}/{video_name}.json` — Inference outputs per model.
- `evaluation/results/` — Judge outputs: `rubric/`, `pairwise/`, `summary_rubric.csv`, `summary_pairwise.csv`.

## VRAM Reference

| Model | Precision | VRAM | GPU | Status |
|---|---|---|---|---|
| InternVL 8B | bfloat16 | ~16 GB | RTX 6000 | ✅ Fits |
| LLaVA 7B | float16 | ~15 GB | RTX 6000 | ✅ Fits |
| InternVL 38B | 4-bit (NF4) | ~20 GB | RTX 6000 | ✅ Fits |
| LLaVA 34B | 4-bit (NF4) | ~17 GB | RTX 6000 | ✅ Fits |

**Quantization Impact:**
- **Full precision** (bfloat16/float16): Better quality, slower inference
- **4-bit (NF4)**: ~5-10% quality loss, 3-4x faster, 75-80% VRAM savings

**Note:** +2-4 GB overhead for frames/KV cache on RTX 6000 (48GB).
