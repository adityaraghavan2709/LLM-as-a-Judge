# VLM Benchmark: Video Understanding Evaluation

A benchmarking pipeline for evaluating 7 Vision-Language Models (VLMs) on structured video understanding tasks, using an LLM-as-a-judge evaluation framework.

## Overview

This project benchmarks VLMs on ~99 test videos across two categories:
- `indoor_charades` — indoor activity recognition
- `outdoor_dashcam` — dashcam driving footage

All models are given the same prompt and 16 uniformly-sampled frames, and must output a structured JSON schema describing the video's domain, audio/visual modalities, and searchable text. Results are evaluated by Gemini 2.0 Flash (via OpenRouter) using rubric scoring and pairwise comparison.

**Infrastructure:** Self-hosted models run on Georgia Tech PACE clusters (SLURM). API models (Qwen, Nemotron) via OpenRouter.

---

## Models

| Model | Size | Quantization | VRAM | Script |
|---|---|---|---|---|
| InternVL3.5-38B | 38B | 4-bit NF4 | ~20 GB | `Intern_VL_Inference.py` |
| InternVL3.5-8B | 8B | Full (bfloat16) | ~16 GB | `Intern_VL_Inference_8B.py` |
| LLaVA-NeXT-Video 34B | 34B | 4-bit NF4 | ~17 GB | `LLaVa_34B_Inference.py` |
| LLaVA-NeXT-Video 7B | 7B | Full (float16) | ~15 GB | `LLaVa_inference.py` |
| Qwen 3.5 Flash | — | API | — | `Qwen_Inference.py` |
| Qwen 35B A3B (MoE) | 35B/3B | API | — | `Qwen_Inference.py` |
| Nemotron Nano 12B V2 | 12B | API | — | `Nemotron_Inference.py` |

All local models run on RTX 6000 (48 GB). Larger models use 4-bit NF4 quantization (~5-10% quality loss, 3-4x faster inference).

---

## Pipeline Architecture

```
vids/ (99 videos)
    │
    ├── Inference Scripts (per model)
    │       ↓
    │   results/{model_name}/{video_name}.json
    │
    └── evaluation/
            ├── rubric_judge.py     → Rubric scoring (4–6 dimensions)
            ├── pairwise_judge.py   → Head-to-head comparisons
            ├── run_evaluation.py   → Orchestration CLI
            └── results/
                    ├── rubric/
                    ├── pairwise/
                    ├── summary_rubric.csv
                    └── summary_pairwise.csv
```

### Output Schema (per video, per model)

```json
{
  "inference_output": { ... },
  "json_valid": true,
  "schema_valid": true,
  "metrics": {
    "duration_seconds": 12.4,
    "vram_gb": 15.8,
    "gpu_model": "NVIDIA RTX 6000"
  }
}
```

- `json_valid` — whether the model returned valid JSON
- `schema_valid` — whether the JSON exactly matches the expected schema
- `inference_output` — parsed JSON object (if valid) or raw string

---

## Setup

### Dependencies

```bash
# Inference (requires CUDA GPU)
pip install torch transformers decord Pillow numpy opencv-python

# Evaluation (no GPU needed)
pip install requests Pillow
```

### Environment

```bash
export OPENROUTER_API_KEY="your-key-here"
```

---

## Usage

### 1. Pre-cache Models (SLURM clusters — run once)

```bash
python preload_models.py
```

Downloads all local models (~151 GB) using `snapshot_download()` — uses <1 GB RAM and is safe to run on a login node. Must be done before submitting SLURM job arrays to avoid cache corruption from simultaneous downloads.

### 2. Run Inference

**Local models (single video):**
```bash
python Intern_VL_Inference.py --video vids/some_video.mp4 --output result.json
python Intern_VL_Inference_8B.py --video vids/some_video.mp4 --output result.json
python LLaVa_inference.py --video vids/some_video.mp4 --output result.json
python LLaVa_34B_Inference.py --video vids/some_video.mp4 --output result.json
```

**API models (batch over all videos):**
```bash
python Qwen_Inference.py --videos-dir vids/ --api-key $OPENROUTER_API_KEY
python Nemotron_Inference.py --videos-dir vids/ --api-key $OPENROUTER_API_KEY
```

**API models (single video):**
```bash
python Qwen_Inference.py --video vids/some_video.mp4 --output result.json \
  --model qwen-3.5-flash --api-key $OPENROUTER_API_KEY

python Nemotron_Inference.py --video vids/some_video.mp4 --output result.json \
  --model nemotron-nano-12b-v2-vl --api-key $OPENROUTER_API_KEY
```

### 3. Run Evaluation

```bash
# Rubric scoring only (default)
python evaluation/run_evaluation.py \
  --results-dir results/ --videos-dir vids/ \
  --api-key $OPENROUTER_API_KEY

# Rubric + pairwise comparisons
python evaluation/run_evaluation.py \
  --results-dir results/ --videos-dir vids/ \
  --mode both --api-key $OPENROUTER_API_KEY
```

**Rubric scoring** runs in two passes:
- Video-aware (6 dimensions, uses frames) on a 30-video subset
- Text-only (4 dimensions) on all 99 videos

**Pairwise comparison** randomizes A/B order to avoid position bias and strips model identifiers before judging.

### 4. Run Tests (no GPU needed)

```bash
python evaluation/test_pipeline.py
```

---

## Repository Structure

```
.
├── Intern_VL_Inference.py        # InternVL 38B inference
├── Intern_VL_Inference_8B.py     # InternVL 8B inference
├── LLaVa_inference.py            # LLaVA 7B inference
├── LLaVa_34B_Inference.py        # LLaVA 34B inference
├── Qwen_Inference.py             # Qwen API inference (batch + single)
├── Nemotron_Inference.py         # Nemotron API inference (batch + single)
├── preload_models.py             # Pre-cache all local models for SLURM
├── evaluation/
│   ├── run_evaluation.py         # Orchestration CLI
│   ├── rubric_judge.py           # Rubric scoring judge
│   ├── pairwise_judge.py         # Pairwise comparison judge
│   ├── schema.py                 # Data structures
│   └── test_pipeline.py         # Mocked tests
├── slurm/                        # SLURM job scripts
├── results/                      # Inference outputs (per model)
└── vids/                         # Test videos (not tracked in git)
```

---

## VRAM Reference

| Model | Precision | VRAM | GPU |
|---|---|---|---|
| InternVL 8B | bfloat16 | ~16 GB | RTX 6000 (48 GB) |
| LLaVA 7B | float16 | ~15 GB | RTX 6000 (48 GB) |
| InternVL 38B | 4-bit NF4 | ~20 GB | RTX 6000 (48 GB) |
| LLaVA 34B | 4-bit NF4 | ~17 GB | RTX 6000 (48 GB) |

Add 2-4 GB overhead for frames and KV cache.

---

## Key Design Decisions

- **Uniform sampling:** All models receive 16 frames sampled at equal intervals (LLaVA uses 8 via its own processor) for a fair comparison baseline.
- **Quantization strategy:** Models ≤8B run in full precision; models ≥34B use 4-bit NF4 to fit within 48 GB VRAM with acceptable quality tradeoff.
- **Pre-caching:** `snapshot_download()` is used instead of `from_pretrained()` for cluster pre-caching — downloads files only (<1 GB RAM vs 100+ GB).
- **Reproducibility:** Video-aware evaluation subset selected with `seed=42`.
- **Blind judging:** Pairwise judge strips model name identifiers before comparison.
- **Resilience:** API calls use exponential backoff with 5 retries; batch scripts skip already-completed outputs on resume.
