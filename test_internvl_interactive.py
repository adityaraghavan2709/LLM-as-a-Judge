#!/usr/bin/env python3
"""
Interactive test script for InternVL 38B inference.
Run directly in interactive PACE session: python test_internvl_interactive.py
"""

import torch
import json
import re
import time
import os
from pathlib import Path
from PIL import Image
from transformers import AutoModel, AutoTokenizer
from decord import VideoReader, cpu

# --- CONFIGURATION ---
VIDEO_PATH = "vids/charades_001.mp4"  # ← Change this to your test video
OUTPUT_DIR = "results/test_internvl"
MODEL_PATH = "OpenGVLab/InternVL3_5-38B"
NUM_FRAMES = 16

# Create output dir
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- PROMPT ---
PROMPT = """
Analyze this video and return the JSON index following the schema.

You are an expert multimodal AI system. Analyze video content to create a comprehensive JSON index.

**Instructions:**
1. Identify if the video is 'indoor_charades' or 'outdoor_dashcam'.
2. For Charades: Focus on human-object interaction (e.g., 'holding a cup', 'opening a box'). Focus on sequential events that happen one after the other. Also focus on possible audio cues present in the video.
3. For Dashcam: Focus on traffic actors, lighting, and weather.
4. Output ONLY valid JSON.

**Schema:**
{
"domain": "indoor_charades | outdoor_dashcam",
"modalities": {
    "audio": {
    "transcript": "string or 'None'",
    "audio_cues": ["list of environmental sounds"],
    "summary": "string"
    },
    "visual": {
    "summary": "High-level 1-2 sentence overview",
    "scene_type": "Specific location (e.g., 'kitchen', 'highway at night')",
    "objects": [
        {
        "name": "object_name",
        "attributes": ["attribute1", "attribute2"]
        }
    ],
    "actions": [
        {
        "timestamp": "MM:SS",
        "description": "Granular action description"
        }
    ]
    }
},
"searchable_text": "A comprehensive, prose-style description optimized for embedding models."
}
""".strip()

# ============================================================================
# MAIN EXECUTION
# ============================================================================

print("=" * 70)
print("INTERNVL 38B INTERACTIVE TEST")
print("=" * 70)
print(f"Video: {VIDEO_PATH}")
print(f"Model: {MODEL_PATH}")
print(f"Output: {OUTPUT_DIR}/")
print("-" * 70)
print()

# --- 1. CHECK VIDEO EXISTS ---
print("[1/5] Checking video file...", end=" ", flush=True)
if not os.path.exists(VIDEO_PATH):
    print(f"✗ NOT FOUND")
    print(f"\nError: {VIDEO_PATH} does not exist")
    print(f"\nAvailable videos in vids/:")
    if os.path.exists("vids"):
        for f in sorted(os.listdir("vids"))[:10]:
            print(f"  - {f}")
    exit(1)
print("✓")

# --- 2. LOAD VIDEO ---
print("[2/5] Extracting frames...", end=" ", flush=True)
try:
    vr = VideoReader(VIDEO_PATH, ctx=cpu(0))
    total_frames = len(vr)
    indices = torch.linspace(0, total_frames - 1, NUM_FRAMES).long().tolist()
    frames = [Image.fromarray(vr[i].asnumpy()).convert('RGB') for i in indices]
    print(f"✓ ({total_frames} frames → {NUM_FRAMES} sampled)")
except Exception as e:
    print(f"✗")
    print(f"Error loading video: {e}")
    exit(1)

# --- 3. LOAD MODEL ---
print("[3/5] Loading InternVL 38B...", end=" ", flush=True)
try:
    model = AutoModel.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        local_files_only=True,  # Use cached model
    ).eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        local_files_only=True,
    )
    print("✓")
except OSError as e:
    print(f"✗ (Not in cache)")
    print(f"\nDownloading model (first-time only)...")
    try:
        model = AutoModel.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            local_files_only=False,
        ).eval().cuda()
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        print("✓ Downloaded & cached")
    except Exception as download_err:
        print(f"✗ Download failed: {download_err}")
        exit(1)
except Exception as e:
    print(f"✗")
    print(f"Error: {e}")
    exit(1)

# --- 4. RUN INFERENCE ---
print("[4/5] Running inference...", end=" ", flush=True)
torch.cuda.reset_peak_memory_stats()
inference_start = time.time()

try:
    response, _ = model.chat(tokenizer, frames, PROMPT, dict(max_new_tokens=1024))
    inference_time = time.time() - inference_start
    print(f"✓ ({inference_time:.1f}s)")
except Exception as e:
    print(f"✗")
    print(f"Error during inference: {e}")
    exit(1)

# --- 5. PARSE & SAVE ---
print("[5/5] Parsing output...", end=" ", flush=True)

# Strip chat template
if "ASSISTANT:" in response:
    response = response.split("ASSISTANT:")[-1].strip()

# Extract JSON
json_valid = False
inference_output = response
json_match = re.search(r"\{.*\}", response, re.DOTALL)
if json_match:
    try:
        inference_output = json.loads(json_match.group(0))
        json_valid = True
    except json.JSONDecodeError:
        pass

# Save results
output_file = f"{OUTPUT_DIR}/test_result.json"
result_data = {
    "video_filename": os.path.basename(VIDEO_PATH),
    "inference_output": inference_output,
    "json_valid": json_valid,
    "metrics": {
        "duration_seconds": round(inference_time, 2),
        "gpu_model": torch.cuda.get_device_name(0),
        "max_vram_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    }
}

with open(output_file, 'w') as f:
    json.dump(result_data, f, indent=4)

print(f"✓ (json_valid={json_valid})")

# --- RESULTS ---
print()
print("=" * 70)
print("✅ SUCCESS!")
print("=" * 70)
print(f"Output saved to: {output_file}")
print()
print("Results Summary:")
print(f"  Video: {os.path.basename(VIDEO_PATH)}")
print(f"  Duration: {inference_time:.1f}s")
print(f"  VRAM: {result_data['metrics']['max_vram_gb']} GB")
print(f"  GPU: {result_data['metrics']['gpu_model']}")
print(f"  JSON Valid: {json_valid}")
print()

# Show sample output
if json_valid:
    print("Output (JSON):")
    print(json.dumps(inference_output, indent=2)[:500] + "...")
else:
    print("Output (Raw):")
    print(response[:500] + "...")

print()
print("=" * 70)
