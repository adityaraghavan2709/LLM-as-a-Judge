# Session Notes — 2026-02-26

## Project Context
- Goal: Benchmark various VLMs' video analysis quality across ~99 test videos, evaluated via LLM-as-a-judge
- Videos fall into two domains: `indoor_charades` and `outdoor_dashcam`
- Output is structured JSON with domain classification, visual/audio modalities, objects, actions, and searchable text
- **Infrastructure:** Georgia Tech PACE clusters (self-hosted models) + OpenRouter API (hosted models)

## Current State
- **Intern_VL_Inference.py** is the only working script (InternVL3.5-2B)
- LLaVA scripts exist but are empty placeholders
- No GPU info confirmed yet — need to determine available hardware

## Decisions Made
1. **Structured JSON schema** already defined in the prompt — all models should output the same schema for fair comparison
2. **16 uniformly-sampled frames** used for InternVL — need to decide if this stays consistent across models

## Open Questions
- What GPU(s) does the user have access to? (determines feasible model sizes)
- Should all models use the same number of frames (16) for fair comparison?
- Should quantized models be included or only full-precision?
- How will outputs be compared? (manual review, automated metrics, embedding similarity?)

## Final VLM Selection

### PACE Clusters (self-hosted)
| Model | Size | Infra |
|---|---|---|
| InternVL (<10B) | e.g. 2B or 8B | PACE GPU |
| InternVL (>10B) | e.g. 26B or 40B | PACE GPU |
| LLaVA 7B | 7B | PACE GPU |
| LLaVA 34B | 34B | PACE GPU |

### OpenRouter API
| Model | Notes |
|---|---|
| Qwen 3.5 Flash | Lightweight, fast |
| Qwen 35B A3B | MoE, 35B total / 3B active |

### Judge Model
- **Gemini 3.0 Flash** via API (not benchmarked)
- Video-aware judging on a **smaller subset** of videos (cost control)
- Text-only judging on all 99 videos

## GPU VRAM Requirements (bf16 inference)
- 2-3B: ~6 GB (int4: ~2-3 GB)
- 7-8B: ~16 GB (int4: ~5-6 GB)
- 13-14B: ~28 GB (int4: ~8-10 GB)
- 34B: ~68 GB (int4: ~20 GB)
- 72B: ~144 GB (int4: ~40 GB)
- Additional 2-8 GB overhead for video frames + KV cache

## Techniques & Notes
- InternVL uses `decord` for frame extraction with uniform sampling via `torch.linspace`
- Script tracks GPU metrics (VRAM, timing) per inference — useful for benchmarking
- `trust_remote_code=True` required for InternVL's custom architecture
- Consider int4 quantization (AWQ/GPTQ) to fit larger models on smaller GPUs

## Issues Faced
- (None yet — scripts not yet run in this session)
