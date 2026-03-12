# Implementation Notes

## Overview

This project benchmarks 6 Vision-Language Models (VLMs) on ~99 test videos using a two-phase pipeline: inference (run each model) then evaluation (LLM-as-a-judge scoring). This document describes the current state of each inference script and the design decisions behind them.

## Standard Output Format

Every inference script produces a JSON file with this structure:

```json
{
  "video_filename": "video_name.mp4",
  "inference_output": "<raw model response string>",
  "metrics": {
    "duration_seconds": 12.5,
    "gpu_model": "NVIDIA RTX 6000",
    "max_vram_gb": 4.2
  }
}
```

- `inference_output` always contains the raw string response from the model.
- LLaVA scripts add a `json_valid` boolean indicating whether the response contained parseable JSON.
- The Qwen API script uses `api_model` instead of `gpu_model`/`max_vram_gb` since it runs via OpenRouter.

This consistent format is what the evaluation pipeline (`evaluation/run_evaluation.py`) expects.

## Inference Scripts

### InternVL 2B — `Intern_VL_Inference.py`

- **Model:** `OpenGVLab/InternVL3_5-2B`
- **Status:** Functional (the first working script).
- **Frame sampling:** 16 uniformly-sampled frames via `decord`, converted to PIL Images.
- **Inference:** Uses the model's built-in `.chat()` method with `AutoModel` + `AutoTokenizer` (requires `trust_remote_code=True`).
- **Key change:** Added `torch.cuda.reset_peak_memory_stats()` before the `.chat()` call so that `max_vram_gb` reflects per-video inference cost rather than cumulative peak since process start.

### InternVL 8B — `Intern_VL_Inference_8B.py`

- **Model:** `OpenGVLab/InternVL3_5-8B`
- **Status:** New script, created by adapting the 2B version.
- **Differences from 2B:** Only the `model_path` changed. Everything else (frame loading, prompt, output format) is identical for fair comparison.
- **Hardware:** Fits on a single RTX 6000 (48 GB) in bf16. Corresponding SLURM script is `slurm/internvl_8b.sbatch`.

### LLaVA-NeXT-Video 7B — `LLaVa_inference.py`

- **Model:** `llava-hf/LLaVA-NeXT-Video-7B-hf`
- **Status:** Functional (pre-existing, now fixed).
- **Frame sampling:** 8 frames (LLaVA's processor expects fewer frames than InternVL). Uses `decord` with an OpenCV fallback for problematic codecs (`.webm`, broken metadata).
- **Inference:** Uses HuggingFace's `LlavaNextVideoForConditionalGeneration` with `LlavaNextVideoProcessor`. Applies the chat template before generation.
- **Fixes applied:**
  1. Removed duplicate `import json`.
  2. Added GPU metrics (`duration_seconds`, `gpu_model`, `max_vram_gb`) — previously missing.
  3. Always saves as `.json` with the standard format. The old behavior saved `.txt` on JSON parse failure; now the raw response always goes in `inference_output` with a `json_valid` flag.
  4. Added `torch.cuda.reset_peak_memory_stats()` before generation.

### LLaVA-NeXT-Video 34B — `LLaVa_34B_Inference.py`

- **Model:** `llava-hf/LLaVA-NeXT-Video-34B-hf`
- **Status:** New script (file was previously empty).
- **Based on:** The 7B LLaVA script with these changes:
  - Model ID points to the 34B variant.
  - Uses `torch.bfloat16` instead of `float16` (better numerical stability at this scale).
  - Includes the same Decord→OpenCV fallback and `json_valid` field.
- **Hardware:** Requires ~68 GB VRAM in bf16; needs an H100 or multi-GPU setup.

### Qwen VL (API) — `Qwen_Inference.py`

- **Models:** `qwen-2.5-vl-3b` and `qwen-2.5-vl-32b` (selected via `--model` CLI arg).
- **Status:** New script.
- **Design:** Unlike the local GPU scripts, this calls the OpenRouter API.
  - Extracts 16 frames via `decord`, JPEG-encodes each, and sends them as base64 `image_url` entries in the chat message.
  - Uses exponential backoff with 5 retries on rate limits and transient errors (same pattern as `evaluation/rubric_judge.py`).
- **Metrics:** Reports `duration_seconds` and `api_model` (the OpenRouter model ID). No GPU fields since inference is remote.
- **Usage:** `python Qwen_Inference.py --video vids/test.mp4 --output result.json --model qwen-2.5-vl-3b --api-key $OPENROUTER_API_KEY`

## SLURM Scripts (`slurm/`)

| File | Model | Partition | GPU | Memory |
|------|-------|-----------|-----|--------|
| `internvl_2b.sbatch` | InternVL 2B | — | — | — |
| `internvl_8b.sbatch` | InternVL 8B | `gpu-rtx6000` | 1x RTX 6000 | 32 GB |
| `llava_7b.sbatch` | LLaVA 7B | — | — | — |
| `llava_34b.sbatch` | LLaVA 34B | — | — | — |

- `internvl_26b.sbatch` was removed and replaced by `internvl_8b.sbatch` since the 26B model was swapped for the 8B.
- All SLURM scripts loop over `vids/*.mp4`, skip existing outputs, and save to `results/{model_name}/`.
- Qwen models don't need SLURM (they run via API).

## Shared Prompt

All six models receive the same prompt instructing them to:
1. Classify the video as `indoor_charades` or `outdoor_dashcam`.
2. Produce structured JSON with `domain`, `modalities.audio`, `modalities.visual`, and `searchable_text`.
3. Output only valid JSON.

The prompt text is defined inline in each script's `__main__` block to keep scripts self-contained.

## What Remains

- Run each new script on the PACE cluster to validate end-to-end.
- Execute the evaluation pipeline once all model outputs are collected.
- Fill in any missing SLURM partition/GPU details for the 2B and 7B sbatch files.
