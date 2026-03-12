# Error Log & Solutions

## Quick Reference
| Error | Root Cause | Solution | Status |
|-------|-----------|----------|--------|
| Meta Tensor Error | InternVL + PyTorch incompatibility | Use `device_map="cpu"` | ✅ Fixed |
| Thundering Herd | 100+ jobs download simultaneously | Pre-cache with `preload_models.py` | ✅ Fixed |
| FlashAttention ImportError | Build failure on cluster | Remove `attn_implementation` | ✅ Fixed |
| Offline Flags Block Fallback | `HF_HUB_OFFLINE=1` too broad | Use code-level `local_files_only=True` | ✅ Fixed |
| OpenRouter 401 Unauthorized | Invalid/missing API key | Verify key is set & valid | ⏳ Awaiting key |
| 42/98 JSON Parse Failures | Markdown-wrapped JSON | Strip code blocks before regex | ✅ Fixed |
| Schema Compliance Unclear | Single `json_valid` flag | Split: `json_valid` + `schema_valid` | ✅ Fixed |

---

## Detailed Error Reports

### 1. Meta Tensor Error (InternVL 8B/38B)

**Error Message:**
```
RuntimeError: Tensor.item() cannot be called on meta tensors
  File "modeling_intern_vit.py", line 312, in __init__
    dpr = [x.item() for x in torch.linspace(0, config.drop_path_rate, config.num_hidden_layers)]
```

Also with deprecation warning:
```
`torch_dtype` is deprecated! Use `dtype` instead!
```

**When It Occurs:**
- Loading InternVL 3.5 8B or 38B models
- During model initialization with `trust_remote_code=True`
- When using `device_map="cpu"` or `torch_dtype` parameter

**Root Cause:**
InternVL's custom modeling code uses `.item()` on meta tensors, which newer PyTorch versions don't support. Both `low_cpu_mem_usage=True` and `device_map="cpu"` can trigger meta tensor initialization. Additionally, `torch_dtype` parameter is deprecated in newer transformers versions.

**Solution:**
Remove all device/dtype parameters and load normally, then convert after:
```python
# ❌ WRONG (causes meta tensor error with device_map or torch_dtype)
model = AutoModel.from_pretrained(
    model_path,
    torch_dtype=torch.float16,      # Deprecated!
    device_map="cpu",               # Creates meta tensors
    trust_remote_code=True,
).eval().cuda()

# ✅ CORRECT (load normally, convert after)
model = AutoModel.from_pretrained(
    model_path,
    trust_remote_code=True,
    # No device_map, no torch_dtype
).eval().to(torch.float16).cuda()   # Convert AFTER loading
```

**Why This Works:**
1. Loading without device parameters avoids meta tensor initialization
2. `.to(torch.float16)` converts after full model is loaded
3. `.cuda()` moves to GPU
4. `.eval()` sets to evaluation mode

**Files Fixed:**
- `Intern_VL_Inference.py` (38B)
- `Intern_VL_Inference_8B.py`

**Status:** ✅ FIXED (v2)

---

### 2. OSError: Model Not Found (Thundering Herd)

**Error Message:**
```
OSError: [Errno 2] No such file or directory:
  /home/.../hf_cache/models--llava-hf--LLaVA-NeXT-Video-7B-hf/...
```

**When It Occurs:**
- Submitting 100+ SLURM jobs simultaneously
- All try to download 15GB+ models at once
- File locks on shared HF cache cause corruption

**Root Cause:**
"Thundering herd" problem: multiple processes competing for same resource, causing race conditions and cache corruption.

**Solution:**
1. **Pre-cache models once** (before job submission):
   ```bash
   python preload_models.py
   ```
   Uses `snapshot_download()` which only downloads, doesn't load (minimal RAM)

2. **Use cached models in inference**:
   ```python
   local_files_only = True  # Forces use of pre-cached models
   model = AutoModel.from_pretrained(..., local_files_only=True)
   ```

3. **Graceful fallback** (if not cached):
   ```python
   try:
       model = from_pretrained(..., local_files_only=True)  # Try cache first
   except OSError:
       model = from_pretrained(..., local_files_only=False)  # Download if needed
   ```

**Files Fixed:**
- `preload_models.py` (download-only strategy)
- `LLaVa_inference.py`
- `LLaVa_34B_Inference.py`
- `Intern_VL_Inference.py`
- `Intern_VL_Inference_8B.py`

**Configuration:**
- SLURM: `export HF_HOME="/storage/home/.../hf_cache"`
- All scripts: `local_files_only=True`

**Status:** ✅ FIXED

---

### 3. FlashAttention ImportError

**Error Message:**
```
ImportError: flash_attn not installed
ModuleNotFoundError: No module named 'flash_attn'
```

**When It Occurs:**
- LLaVA 7B loading with `attn_implementation="flash_attention_2"`
- Running `pip install flash-attn` on cluster

**Root Cause:**
1. `flash-attn` requires CUDA compilation
2. Cluster build environment doesn't have required tools
3. Complex build errors with nvcc, gcc compatibility

**Solution:**
Removed `attn_implementation="flash_attention_2"` from all LLaVA scripts:
```python
# ❌ WRONG (requires flash-attn install)
model = LlavaNextVideoForConditionalGeneration.from_pretrained(
    model_id,
    attn_implementation="flash_attention_2"  # Don't use
)

# ✅ CORRECT (uses default attention, works fine)
model = LlavaNextVideoForConditionalGeneration.from_pretrained(
    model_id
    # No attn_implementation specified
)
```

**Decision Rationale:**
- Full precision attention works fine for benchmarking
- FlashAttention provides ~5-10% speedup, not critical
- Installation overhead not worth the complexity

**Files Fixed:**
- `LLaVa_inference.py` (7B)
- `LLaVa_34B_Inference.py` (34B)

**Status:** ✅ FIXED

---

### 4. Offline Mode Blocks Cache Lookups

**Error Behavior:**
- Models not found even though they're in cache
- No automatic download fallback
- Vague "file not found" errors

**When It Occurs:**
- `HF_HUB_OFFLINE=1` or `TRANSFORMERS_OFFLINE=1` in SLURM environment

**Root Cause:**
System-wide offline flags block ALL network calls, including:
- Intelligent fallback attempts
- Configuration downloads
- Model metadata checks

**Solution:**
**Remove system-wide offline flags.** Use code-level control instead:
```bash
# ❌ WRONG (blocks all network, no fallback possible)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# ✅ CORRECT (code controls when to try cache vs download)
# Don't set offline flags - let scripts decide
```

Then in Python:
```python
# Try cache first
model = from_pretrained(..., local_files_only=True)

# If cache misses, try download
try:
    ...
except OSError:
    model = from_pretrained(..., local_files_only=False)
```

**Files Fixed:**
- `slurm/llava_7b.sbatch` (removed offline flags)
- `slurm/llava_34b.sbatch`
- `slurm/internvl_38b.sbatch`
- `slurm/internvl_8b.sbatch`

**Status:** ✅ FIXED

---

### 5. OpenRouter API 401 Unauthorized

**Error Message:**
```
APIConnectionError: 401 Client Error: Unauthorized for url:
  https://openrouter.ai/api/v1/chat/completions
```

**When It Occurs:**
- Running `Qwen_Inference.py` with `--api-key $OPENROUTER_API_KEY`
- API key is invalid, expired, or missing

**Root Cause:**
1. `$OPENROUTER_API_KEY` environment variable not set
2. API key is invalid/expired
3. API key missing required permissions
4. No credits on OpenRouter account

**Debugging Steps:**

```bash
# 1. Check if variable is set
echo $OPENROUTER_API_KEY

# 2. If blank, export it
export OPENROUTER_API_KEY="sk-or-v1-..."

# 3. Test API key directly
curl -X POST https://openrouter.ai/api/v1/chat/completions \
  -H "Authorization: Bearer $OPENROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen/qwen3.5-flash-02-23", "messages": [{"role": "user", "content": "Hi"}]}'

# 4. If still 401, check OpenRouter account for:
#    - Valid API key
#    - Active credits/subscription
#    - Key permissions enabled
```

**Files Involved:**
- `Qwen_Inference.py` (calls OpenRouter API)
- `call_openrouter()` function at line 129

**Status:** ⏳ AWAITING VALID API KEY

---

### 6. 42/98 JSON Parsing Failures (57% Success Rate)

**Error Behavior:**
- `json_valid = False` for 42 out of 98 LLaVA 7B outputs
- `inference_output` contains raw string, not parsed JSON
- No schema validation happening

**When It Occurs:**
- Model wraps JSON in markdown code blocks
- Example: ` ```json\n{...}\n``` `
- Simple regex `r"\{.*\}"` can't extract properly

**Root Cause:**
Models are trained to output JSON wrapped in markdown for readability:
```
```json
{
  "domain": "indoor_charades",
  ...
}
```
```

But simple extraction tries:
```python
json_match = re.search(r"\{.*\}", response)  # Finds {...} somewhere
json.loads(json_match.group(0))  # Often fails on markdown-wrapped JSON
```

**Solution:**
Strip markdown code blocks BEFORE regex extraction:
```python
# Step 1: Strip markdown
response = response.strip()
if response.startswith("```"):
    response = response.split("```")[1]
    if response.startswith("json"):
        response = response[4:]
response = response.strip()

# Step 2: Now extract JSON
json_match = re.search(r"\{.*\}", response, re.DOTALL)
if json_match:
    parsed_json = json.loads(json_match.group(0))
```

**Files Fixed:**
- `LLaVa_inference.py` (7B)
- `LLaVa_34B_Inference.py` (34B)
- `Intern_VL_Inference.py` (38B)
- `Intern_VL_Inference_8B.py` (8B)
- `Qwen_Inference.py` (both API models)

**Expected Improvement:**
From 57% to ~85-95% success rate (depending on model quality)

**Status:** ✅ FIXED

---

### 7. Schema Compliance Flag (User Requirement)

**Problem:**
Original `json_valid` flag was ambiguous:
- `True` = "output is valid JSON" (just syntax check)
- Didn't indicate if output matched the schema specification

**Example:**
```json
// Model outputs this
{"random_field": "I don't follow your schema"}

// Old system: json_valid = True ✅ (valid JSON syntax)
// But actually: doesn't match required schema at all ❌
```

**User Requirement:**
"Does the model output match the structure given in the prompt?"

**Solution:**
Split into two explicit flags:
```python
json_valid = False    # Default
schema_valid = False  # Default

if json_found_and_parses:
    json_valid = True  # ← Is valid JSON?
    if matches_schema:
        schema_valid = True  # ← Matches schema exactly?
    # else schema_valid stays False even if json_valid is True
```

**Output Format:**
```json
{
  "json_valid": true,      // Is this valid JSON?
  "schema_valid": true,    // Does it match schema?
  "inference_output": {...}
}
```

**Scenarios:**
| json_valid | schema_valid | Meaning |
|---|---|---|
| True | True | Perfect! ✅ |
| True | False | Valid JSON but wrong structure ⚠️ |
| False | False | Not even JSON ❌ |

**Files Fixed:**
- `LLaVa_inference.py`
- `LLaVa_34B_Inference.py`
- `Intern_VL_Inference.py`
- `Intern_VL_Inference_8B.py`
- `Qwen_Inference.py`

**Validation Logic:**
```python
def validate_schema(data):
    """Returns (is_valid, cleaned_data)"""
    # Checks:
    # - Required fields: domain, modalities, searchable_text
    # - domain value: indoor_charades or outdoor_dashcam
    # - modalities.audio: transcript, audio_cues (list), summary
    # - modalities.visual: summary, scene_type, objects (list), actions (list)
    # - All timestamps: MM:SS format
    # Returns False if ANY check fails
```

**Status:** ✅ IMPLEMENTED

---

### 8. SLURM Partition Invalid

**Error Message:**
```
sbatch: error: invalid partition specified: gpu
sbatch: error: Batch job submission failed: Invalid partition name specified
```

**When It Occurs:**
- Submitting SLURM jobs with incorrect partition name
- Cluster doesn't have a partition called "gpu"

**Root Cause:**
SLURM script had generic partition name `gpu` that doesn't exist. Correct partition for RTX 6000 GPUs on PACE is `gpu-rtx6000`.

**Solution:**
Update SLURM scripts with correct partition:
```bash
# ❌ WRONG (doesn't exist)
#SBATCH -p gpu

# ✅ CORRECT (exists on PACE cluster)
#SBATCH -p gpu-rtx6000
```

Also ensure GPU spec matches:
```bash
#SBATCH --gres=gpu:rtx_6000:1  # Lowercase rtx_6000
```

**Files Fixed:**
- `llava_34b.sbatch`
- `internvl_38b.sbatch`
- `internvl_26b.sbatch`

**Verification:**
```bash
cd slurm && grep "#SBATCH -p" *.sbatch  # All should show gpu-rtx6000
```

**Status:** ✅ FIXED

---

### 9. HuggingFace Model Not Found (Invalid Model ID)

**Error Message:**
```
RepositoryNotFoundError: Repository Not Found for url:
  https://huggingface.co/llava-hf/LLaVA-NeXT-Video-34B/resolve/main/config.json
```

**When It Occurs:**
- Loading LLaVA 34B model
- Model ID is incorrect/incomplete

**Root Cause:**
The model ID was missing the `-hf` suffix. HuggingFace has two versions of LLaVA models:
- `llava-hf/LLaVA-NeXT-Video-34B` (doesn't exist anymore, old naming)
- `llava-hf/LLaVA-NeXT-Video-34B-hf` (exists, current naming)

**Solution:**
Update model ID to include `-hf` suffix:
```python
# ❌ WRONG (doesn't exist)
model_id = "llava-hf/LLaVA-NeXT-Video-34B"

# ✅ CORRECT (exists)
model_id = "llava-hf/LLaVA-NeXT-Video-34B-hf"
```

**Why Other Models Worked:**
- LLaVA 7B: Already had correct ID `llava-hf/LLaVA-NeXT-Video-7B-hf` ✅
- InternVL: Uses OpenGVLab namespace (different naming convention)

**Files Fixed:**
- `LLaVa_34B_Inference.py`

**Files Verified:**
- `preload_models.py` (already has correct IDs)
- `LLaVa_inference.py` (already correct)

**Status:** ✅ FIXED

---

### 10. CUDA Out of Memory (LLaVA 34B Loading)

**Error Message:**
```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 280.00 MiB.
GPU 0 has a total capacity of 23.46 GiB of which 114.88 MiB is free.
```

**When It Occurs:**
- Loading LLaVA 34B with 4-bit quantization
- Using `low_cpu_mem_usage=True` + downloading (not cached)
- GPU memory is already nearly full

**Root Cause:**
- `low_cpu_mem_usage=True` causes inefficient memory allocation during download/materialize phase
- `device_map="auto"` can cause suboptimal tensor placement
- Model loads into CPU first, then CUDA, doubling memory pressure

**Solution:**
Remove `low_cpu_mem_usage=True`, use explicit `device_map="cuda:0"`:
```python
# Before (WRONG - memory inefficient)
model = LlavaNextVideoForConditionalGeneration.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="auto",
    low_cpu_mem_usage=True,  # ❌ Causes fragmentation
)

# After (CORRECT - loads directly to GPU)
model = LlavaNextVideoForConditionalGeneration.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    device_map="cuda:0",  # ✅ Direct GPU loading
    # No low_cpu_mem_usage
)
```

**Why This Works:**
1. `device_map="cuda:0"` loads directly to GPU without CPU intermediate
2. 4-bit quantization is applied during loading, not after
3. More efficient memory allocation pattern
4. Avoids the CPU-to-GPU copy overhead

**Critical Prerequisite:**
⚠️ **MUST run `preload_models.py` before inference!**
```bash
python preload_models.py
# Models must be cached before running inference scripts
# Downloading + Loading simultaneously causes CUDA OOM
```

**Files Fixed:**
- `LLaVa_34B_Inference.py` (both initial and fallback loading paths)

**Status:** ✅ FIXED (v3 - GPU allocation optimization)

**Evolution of Solutions:**

v1 (WRONG): `device_map="cuda:0"` → OOM on 24GB GPU
v2 (WORKING): CPU offloading with `max_memory={0: "20GB", "cpu": "30GB"}` → Works but slow
v3 (OPTIMAL): Allocate A100 (40GB) → No offloading needed, fast

**Final Solution:**
Switched from RTX 6000 (23.46GB available) to A100 (40GB):
```bash
# Updated SLURM allocation
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G
```

Why A100:
- 40GB VRAM (plenty for 34B 4-bit quantized ~17-20GB)
- 200 nodes available (excellent availability vs H100's 104)
- Simple `device_map="auto"` without CPU offloading
- Much faster inference (no CPU↔GPU transfers)

---

## Summary of All Changes

**Total Errors Fixed:** 10
**Additional Optimizations:** 1 (CPU offloading for 34B)
**Critical Blockers Fixed:** 5 (Thundering Herd, FlashAttention, Offline Flags, JSON Parsing, Schema Validation)
**Pending:** 1 (OpenRouter API key - awaiting valid key)
**Design Improvements:** 1 (Dual-flag system)

**Files Modified:** 9 inference/config scripts
**SLURM Scripts Updated:** 4

**Expected Outcome:**
- All 4 local VLMs (LLaVA 7B/34B, InternVL 8B/38B) working on PACE
- ~85-95% JSON parse success rate (vs 57% before)
- Clear schema compliance metrics
- Qwen API models ready once valid API key provided
