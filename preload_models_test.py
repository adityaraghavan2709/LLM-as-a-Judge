import os
import torch
from huggingface_hub import snapshot_download

# --- CONFIGURATION ---
# Change this to your scratch or project directory!
MY_SCRATCH_PATH = "/storage/home/hcoda1/2/araghavan68/scratch/hf_cache"
os.environ["HF_HOME"] = MY_SCRATCH_PATH
os.makedirs(MY_SCRATCH_PATH, exist_ok=True)

print("=" * 70)
print("SAFE PRE-DOWNLOAD: InternVL 8B")
print("=" * 70)
print(f"Target Directory: {MY_SCRATCH_PATH}")
print("Mode: Download Only (No RAM usage)")
print("-" * 70)

model_id = "OpenGVLab/InternVL3_5-8B"

try:
    print(f"Downloading {model_id}...")
    # This only downloads the files. It does NOT load them into memory.
    # It is safe to run on a Login Node.
    path = snapshot_download(
        repo_id=model_id,
        repo_type="model",
        cache_dir=MY_SCRATCH_PATH,
        resume_download=True  # Helpful if the connection drops
    )
    
    print(f"\n✓ SUCCESS! Model files saved to: {path}")
    print("=" * 70)

    # Show disk usage
    import subprocess
    result = subprocess.run(["du", "-sh", path], capture_output=True, text=True)
    print(f"Total Size on Disk: {result.stdout.strip()}")

except Exception as e:
    print(f"\n✗ FAILED")
    print(f"Error: {str(e)}")
