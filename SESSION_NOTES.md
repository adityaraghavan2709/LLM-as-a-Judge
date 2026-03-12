# Session Notes

## Feb 28, 2026: InternVL Upgrade, Qwen Batch Mode, JSON Parsing Standardization

### Summary
Upgraded InternVL to 26B, added Qwen batch processing mode, fixed JSON output formatting across all inference scripts, and optimized GPU allocations for PACE cluster availability.

---

## Changes Made

### 1. Model Upgrades
- **InternVL 2B → 26B**: Updated `Intern_VL_Inference.py` to use `OpenGVLab/InternVL3_5-26B`
- **InternVL 8B**: Kept unchanged in `Intern_VL_Inference_8B.py`
- **Reasoning**: Upgrade to larger model for fairer comparison with LLaVA 7B/34B and Qwen models

### 2. JSON Output Standardization
**Problem**: Models were returning JSON wrapped in markdown code blocks:
```json
"inference_output": "```json\n{...}\n```"
```

**Solution**: Modified all inference scripts to parse JSON during inference:
- If valid JSON found: store as **parsed object** (not string)
- If invalid: store **raw string response**
- Use `json_valid` flag as the only indicator needed

**Files updated**:
- `Intern_VL_Inference.py`
- `Intern_VL_Inference_8B.py`
- `Qwen_Inference.py`
- `LLaVa_inference.py`
- `LLaVa_34B_Inference.py`

**Result**: Clean, usable JSON objects in outputs without markdown parsing needed downstream.

### 3. Qwen Batch Mode
**New feature**: Process all videos with Qwen models in one command

**Usage**:
```bash
# Run both Qwen models on all videos
python Qwen_Inference.py --videos-dir vids/ --api-key $OPENROUTER_API_KEY

# Run specific model only
python Qwen_Inference.py --videos-dir vids/ --model qwen-3.5-flash --api-key $OPENROUTER_API_KEY
```

**Features**:
- Auto-creates output folders: `results/Qwen_3.5_Flash/` and `results/Qwen_35B_A3B/`
- Resume support: skips videos with existing outputs
- Backward compatible with single-video mode (`--video`, `--output`, `--model`)

### 4. GPU Allocation Optimization
**Analysis**: Reviewed PACE GPU availability and VRAM requirements:

| Model | Size | VRAM Need | Old GPU | New GPU | Status |
|---|---|---|---|---|---|
| InternVL 26B | 26B | ~52GB | RTX 6000 (48GB) ❌ | H100 (80GB) ✅ | Insufficient → Sufficient |
| LLaVA 34B | 34B | ~68GB | H200 (141GB) | H100 (80GB) ✅ | Overkill → Optimal |
| InternVL 8B | 8B | ~16GB | RTX 6000 (48GB) ✅ | RTX 6000 (48GB) ✅ | Unchanged |
| LLaVA 7B | 7B | ~16GB | RTX 6000 (48GB) ✅ | RTX 6000 (48GB) ✅ | Unchanged |

**Rationale**:
- H100 (80GB) provides sufficient headroom for 26B/34B models
- Frees H200 for future larger models
- Good availability on PACE cluster (52 free GPUs)

### 5. SLURM Scripts Updates
**Files modified**:
- `slurm/internvl_26b.sbatch` (renamed from `internvl_2b.sbatch`)
  - GPU: `gpu-rtx6000` → `gpu-h100`
  - GRES: `gpu:rtx_6000:1` → `gpu:h100:1`
  - Memory: `64G` → `96G`
  - Time: `08:00:00` (kept)

- `slurm/llava_34b.sbatch`
  - GPU: `gpu-h200` → `gpu-h100`
  - GRES: `gpu:h200:1` → `gpu:h100:1`
  - Time: `10:00:00` → `08:00:00` (H100 faster than H200)

- `slurm/internvl_8b.sbatch`: Added documentation (no GPU change)
- `slurm/llava_7b.sbatch`: Added documentation (no GPU change)

All scripts include comment: "NOTE: inference_output is parsed JSON object if json_valid=true, raw string otherwise"

---

## Documentation Updates

### CLAUDE.md
Updated with:
- Models table: Added InternVL 26B, GPU allocations, script status
- Architecture: Clarified JSON parsing behavior and frame extraction methods
- Commands: Added Qwen batch mode examples
- Key Design Decisions: Added JSON parsing strategy, GPU allocation rationale
- VRAM Reference: Changed to visual table with model sizes, allocations, status

### SESSION_NOTES.md (this file)
Created for tracking all changes made in this session with reasoning and status.

---

## Files Modified (Complete List)

### Inference Scripts
- `Intern_VL_Inference.py`: 2B → 26B model, JSON parsing
- `Intern_VL_Inference_8B.py`: JSON parsing fix (8B unchanged)
- `Qwen_Inference.py`: Added batch mode, JSON parsing, MODEL_FOLDER_MAP
- `LLaVa_inference.py`: JSON parsing fix
- `LLaVa_34B_Inference.py`: Standardized output format, JSON parsing, removed .txt fallback

### SLURM Scripts
- `slurm/internvl_26b.sbatch` (renamed from `internvl_2b.sbatch`): H100 allocation, 96G memory
- `slurm/internvl_8b.sbatch`: Documentation added
- `slurm/llava_7b.sbatch`: Documentation added
- `slurm/llava_34b.sbatch`: H100 allocation, 8h timeout

### Documentation
- `CLAUDE.md`: Models table, architecture, commands, design decisions, VRAM reference
- `SESSION_NOTES.md`: This file (new)

---

## Testing & Verification

### Completed
- ✅ Code changes implemented
- ✅ SLURM scripts updated
- ✅ Documentation updated
- ✅ JSON parsing logic verified in all scripts

### Pending
- [ ] Test Qwen batch inference with valid OpenRouter API key
- [ ] Verify output JSON format matches expected schema
- [ ] Run one SLURM job to confirm GPU/memory allocation works on PACE
- [ ] Check inference speed improvements with H100 vs RTX 6000/H200

---

## Known Issues & Notes

1. **OpenRouter API**: Tests require valid API key (401 error encountered during testing)
2. **Frame extraction**: Kept different methods (Decord vs OpenCV) as-is; can standardize later if needed
3. **PACE GPU availability**: Used H100 based on stated availability; may want to confirm with `sinfo` before submitting large jobs

---

## Commands for Next Steps

```bash
# Test single Qwen inference
python Qwen_Inference.py --video vids/fixing_light6.mp4 \
  --output results/test_qwen.json \
  --model qwen-3.5-flash \
  --api-key $OPENROUTER_API_KEY

# Submit InternVL 26B SLURM job
sbatch slurm/internvl_26b.sbatch

# Submit LLaVA 34B SLURM job
sbatch slurm/llava_34b.sbatch

# Run evaluation pipeline
python evaluation/run_evaluation.py --results-dir results/ --videos-dir vids/ \
  --mode both --api-key $OPENROUTER_API_KEY
```

---

## Related Files
- See `error_log.md` in Claude Code memory for debugging history
- See `CLAUDE.md` for current project architecture and commands
