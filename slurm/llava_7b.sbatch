#!/bin/bash
# LLaVA-NeXT-Video 7B SLURM Script
# Output includes: json_valid (is JSON?), schema_valid (matches schema?)
# inference_output is parsed JSON object if json_valid=true, raw string otherwise
#SBATCH -J llava-7b
#SBATCH -A gts-fromero7
#SBATCH -p gpu-rtx6000
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --mem=48G
#SBATCH -t 06:00:00
#SBATCH --array=0-98
#SBATCH -o logs/llava-7b_%a.out
#SBATCH -e logs/llava-7b_%a.err

# --- 1. Environment Setup ---
module load anaconda3
conda activate vastra_env

# CRITICAL: Point to your scratch cache
# NOTE: local_files_only=True in scripts prevents thundering herd
export HF_HOME="/storage/home/hcoda1/2/araghavan68/scratch/hf_cache"

# --- 2. Path Configuration ---
VIDEO_DIR="/storage/home/hcoda1/2/araghavan68/scratch/Test Videos"
OUTPUT_DIR="/storage/home/hcoda1/2/araghavan68/scratch/results/LLaVA-NeXT-Video-7B"
SCRIPT_PATH="/storage/home/hcoda1/2/araghavan68/scratch/LLaVa_inference.py"

mkdir -p "$OUTPUT_DIR" logs

# --- 3. Create the Master List ---
shopt -s nullglob
VIDEOS=("$VIDEO_DIR"/*.mp4 "$VIDEO_DIR"/*.mkv "$VIDEO_DIR"/*.webm)

# --- 4. Mapping for Slurm Array ---
CURRENT_VIDEO="${VIDEOS[$SLURM_ARRAY_TASK_ID]}"

if [ -z "$CURRENT_VIDEO" ]; then
    echo "Task $SLURM_ARRAY_TASK_ID: No video found. Ending job."
    exit 0
fi

VIDEO_BASE=$(basename "$CURRENT_VIDEO" | sed 's/\.[^.]*$//')
OUT_FILE="$OUTPUT_DIR/${VIDEO_BASE}.json"

if [ -f "$OUT_FILE" ]; then
    echo "Task $SLURM_ARRAY_TASK_ID: $VIDEO_BASE already exists. Skipping."
    exit 0
fi

# --- 5. Execution ---
echo "Processing Task $SLURM_ARRAY_TASK_ID: $CURRENT_VIDEO"

# Hardware Health Check
echo "Initial GPU State:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

# Run the inference
python "$SCRIPT_PATH" --video "$CURRENT_VIDEO" --output "$OUT_FILE"

echo "Task $SLURM_ARRAY_TASK_ID completed."
