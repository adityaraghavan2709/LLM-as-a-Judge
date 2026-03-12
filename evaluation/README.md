# VLM Benchmark Evaluation Framework

Two-phase LLM-as-a-judge evaluation pipeline for comparing 7 vision language models on ~99 test videos.

## Overview

The evaluation framework uses Gemini 2.0 Flash (via OpenRouter) as a judge to score model outputs via two complementary evaluation types:

1. **Rubric Scoring** — Quantitative dimension-based scoring (1-5 scale)
2. **Pairwise Comparison** — Head-to-head matchups with randomized presentation order

## Models Evaluated

| Model | Type | Script | Output Dir |
|---|---|---|---|
| InternVL3.5-38B | Local | `Intern_VL_Inference.py` | `results/Intern_VL3_5-38B/` |
| InternVL3.5-8B | Local | `Intern_VL_Inference_8B.py` | `results/Intern_VL3_5-8B/` |
| LLaVA-NeXT-Video 7B | Local | `LLaVa_inference.py` | `results/LLaVA_7B/` |
| LLaVA-NeXT-Video 34B | Local | `LLaVa_34B_Inference.py` | `results/LLaVA_34B/` |
| Qwen 3.5 Flash | API | `Qwen_Inference.py` | `results/Qwen_3.5_Flash/` |
| Qwen 35B A3B (MoE) | API | `Qwen_Inference.py` | `results/Qwen_35B_A3B/` |
| Nemotron Nano 12B V2 | API | `Nemotron_Inference.py` | `results/Nemotron_Nano_12B_V2/` |

## Rubric Evaluation

### Video-Aware Scoring (30-video subset)
Judges have access to video frames and outputs. Scored on **6 dimensions**:

1. **Domain Accuracy** (1-5) — Is domain classification (indoor_charades vs outdoor_dashcam) correct? Does scene_type match?
2. **Visual Accuracy** (1-5) — Do described objects, actions, and visual details match actual frames?
3. **Completeness** (1-5) — Are all major objects, actions, and events captured? Are audio cues reasonable?
4. **Temporal Granularity** (1-5) — Are actions described with timestamps? Is temporal ordering plausible?
5. **Schema Compliance** (1-5) — Does output follow JSON schema exactly?
6. **Searchable Text Quality** (1-5) — Is searchable_text comprehensive, descriptive, useful for embedding-based retrieval?

### Text-Only Scoring (all 99 videos)
Judges have no video access. Scored on **4 dimensions**:

1. **Schema Compliance** (1-5) — Does output follow JSON schema exactly? Required fields check.
2. **Searchable Text Quality** (1-5) — Is searchable_text comprehensive, descriptive, useful for retrieval?
3. **Internal Consistency** (1-5) — Are fields consistent? (domain matches scene_type, objects appear in actions, searchable_text reflects visual summary)
4. **Domain Plausibility** (1-5) — Given stated domain, are objects/actions/scene details plausible and specific (not generic)?

**Output:** `evaluation/results/rubric/{video_name}_{model_name}_{judge_mode}.json`

### Rubric Summary CSV
- **File:** `evaluation/results/summary_rubric.csv`
- **Format:** Rows=models, Columns=dimensions, Cells=average scores
- **Includes:** Overall average score per model

## Pairwise Evaluation

Head-to-head comparison of all model pairs on common videos. Returns winner (A/B/tie) with reasoning and confidence score.

**Evaluation criteria:**
- Accuracy (do outputs match video content?)
- Completeness (coverage of objects/actions/events)
- Temporal detail (timestamps, temporal ordering)
- Schema compliance (follows required structure)
- Searchable text quality (usefulness for retrieval)

**Position bias mitigation:**
- Randomized presentation order (A/B order randomized per comparison)
- Model identifiers stripped before comparison (InternVL → [MODEL])
- Seeded random selection for reproducibility (seed=42 by default)

**Output:** `evaluation/results/pairwise/{video_name}_{model_a}_vs_{model_b}_{judge_mode}.json`

### Pairwise Summary CSV
- **File:** `evaluation/results/summary_pairwise.csv`
- **Format:** Rows=models, Columns=opponent models, Cells=win/loss/tie counts
- **Includes:** Total win rate across all comparisons

## Validation Adherence Report

**File:** `evaluation/results/summary_json_adherence.csv`

Tracks both JSON validity and schema compliance:

| Column | Meaning |
|---|---|
| `json_valid` | Count of outputs that are valid JSON |
| `json_invalid` | Count of invalid JSON (unparseable) |
| `json_missing` | Count where json_valid flag is absent |
| `json_adherence_rate` | Percentage of valid JSON outputs |
| `schema_valid` | Count of outputs matching schema exactly |
| `schema_invalid` | Count with valid JSON but schema violations |
| `schema_missing` | Count where schema_valid flag is absent |
| `schema_adherence_rate` | Percentage of schema-compliant outputs |

**Note:** All outputs are evaluated by judges regardless of validity flags — these metrics are for tracking/analysis only.

## Running Evaluation

### Prerequisites
```bash
pip install requests pillow decord torch
export OPENROUTER_API_KEY="your-key"
```

### Rubric Evaluation Only (Recommended - Lower Cost)
**Default: Video-aware on 20-video subset + text-only on all 99 videos**
```bash
python evaluation/run_evaluation.py \
  --results-dir results/ \
  --videos-dir vids/ \
  --api-key $OPENROUTER_API_KEY
```

**With custom video-aware subset size:**
```bash
python evaluation/run_evaluation.py \
  --results-dir results/ \
  --videos-dir vids/ \
  --video-aware-subset 15 \
  --api-key $OPENROUTER_API_KEY
```

### Including Pairwise (Higher Cost/Time - Future Use)
```bash
python evaluation/run_evaluation.py \
  --results-dir results/ \
  --videos-dir vids/ \
  --mode both \
  --api-key $OPENROUTER_API_KEY
```

### Options
- `--results-dir` — Directory with inference outputs (auto-discovers model folders)
- `--videos-dir` — Directory with video files (default: `vids`)
- `--mode` — Evaluation type: `rubric` (default), `pairwise`, or `both`
- `--video-aware-subset` — Number of videos for video-aware evaluation (default: 20)
- `--seed` — Random seed for reproducibility (default: 42)
- `--output-dir` — Output directory for results (default: `evaluation/results`)

## Output Structure

```
evaluation/results/
├── summary_json_adherence.csv      # Validation metrics per model
├── summary_rubric.csv               # Average scores per dimension per model
├── summary_pairwise.csv             # Win/loss/tie matrix
├── rubric/
│   ├── video1_Model1_video_aware.json
│   ├── video1_Model1_text_only.json
│   └── ...
└── pairwise/
    ├── video1_Model1_vs_Model2_video_aware.json
    ├── video1_Model1_vs_Model2_text_only.json
    └── ...
```

## Key Implementation Details

- **Judge Model:** Gemini 2.0 Flash via OpenRouter API
- **Video Sampling:** 8 uniformly-sampled frames per video (out of 16 available)
- **Timeout:** 120-second API calls with exponential backoff (5 retries)
- **Video-Aware Subset:** Seeded random selection (seed=42) from all videos
- **Text-Only:** All 99 videos evaluated
- **Pairwise Sampling:** All unique pairs of models on common videos
- **Reproducibility:** Seeded random selection ensures same subset/order across runs

## Development & Testing

Run unit tests (no GPU/API needed):
```bash
python evaluation/test_pipeline.py
```

## Data Structures

See `evaluation/schema.py` for:
- `RubricScore` — Individual dimension score
- `RubricEvaluation` — Collection of scores for one model on one video
- `PairwiseResult` — Winner, reasoning, confidence
- `BenchmarkSummary` — Aggregate results across all evaluations
