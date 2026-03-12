#!/usr/bin/env python3
import os
import time
from huggingface_hub import snapshot_download
from huggingface_hub.utils import LocalEntryNotFoundError

# --- CONFIGURATION ---
MY_SCRATCH_PATH = "/storage/home/hcoda1/2/araghavan68/scratch/hf_cache"
os.environ["HF_HOME"] = MY_SCRATCH_PATH
os.makedirs(MY_SCRATCH_PATH, exist_ok=True)

print("=" * 70)
print("PRE-DOWNLOADING ALL MODELS FOR CLUSTER INFERENCE")
print("=" * 70)
print(f"Target Directory: {MY_SCRATCH_PATH}")
print("Mode: Check Cache → Download Only")
print("-" * 70)

# All models to pre-download
models = [
    ("OpenGVLab/InternVL3_5-38B", "InternVL 38B"),
    ("llava-hf/LLaVA-NeXT-Video-7B-hf", "LLaVA 7B"),
    ("llava-hf/LLaVA-NeXT-Video-34B-hf", "LLaVA 34B"),
]

successful = []
failed = []
skipped = []

for repo_id, label in models:
    try:
        # STEP 1: Check if model exists in cache
        print(f"Checking cache for {label}...", end=" ", flush=True)
        try:
            # local_files_only=True returns the path if found, else raises error
            path = snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                cache_dir=MY_SCRATCH_PATH,
                local_files_only=True
            )
            print(f"✓ ALREADY CACHED")
            skipped.append(label)
            continue
        except (LocalEntryNotFoundError, Exception):
            print("Not found. Starting download...")

        # STEP 2: Actual Download (if step 1 failed)
        path = snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            cache_dir=MY_SCRATCH_PATH,
            resume_download=True,
            max_workers=8  # Faster parallel download
        )

        print(f"✓ SUCCESS! {label} saved to cache.")
        successful.append(label)

    except Exception as e:
        print(f"✗ FAILED {label}")
        print(f"Error: {str(e)}")
        failed.append(label)

# --- FINAL SUMMARY ---
print("\n" + "=" * 70)
print(f"SUMMARY: {len(skipped)} skipped, {len(successful)} downloaded, {len(failed)} failed")
print("=" * 70)

if skipped:
    print(f"Already in Cache: {', '.join(skipped)}")
if successful:
    print(f"Newly Downloaded: {', '.join(successful)}")
if failed:
    print(f"Failed to Cache: {', '.join(failed)}")

# Show disk usage
import subprocess
result = subprocess.run(["du", "-sh", MY_SCRATCH_PATH], capture_output=True, text=True)
print(f"\nTotal Cache Size: {result.stdout.strip()}")
print("=" * 70)
