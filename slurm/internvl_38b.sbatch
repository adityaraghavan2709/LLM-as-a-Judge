#!/bin/bash
# InternVL 38B SLURM Script (4-bit quantized on A100)
# Output includes: json_valid (is JSON?), schema_valid (matches schema?)
# inference_output is parsed JSON object if json_valid=true, raw string otherwise
#SBATCH -J internvl-38b
#SBATCH -A gts-fromero7
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G
#SBATCH -t 08:00:00
#SBATCH --array=0-98
#SBATCH -o logs/internvl-38b_%a.out
#SBATCH -e logs/internvl-38b_%a.err

# --- 1. Environment Setup ---
module load anaconda3
conda activate vastra_env

export HF_HOME="/storage/home/hcoda1/2/araghavan68/scratch/hf_cache"
export HF_TOKEN="$HF_TOKEN"

# --- 2. Path Configuration ---
VIDEO_DIR="/storage/home/hcoda1/2/araghavan68/scratch/Test Videos"
OUTPUT_DIR="/storage/home/hcoda1/2/araghavan68/scratch/results/InternVL3_5-38B"
SCRIPT_PATH="/storage/home/hcoda1/2/araghavan68/scratch/Intern_VL_Inference.py"

mkdir -p "$OUTPUT_DIR" logs

# --- 3. Create the Master List (MP4, MKV, and WEBM) ---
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
python "$SCRIPT_PATH" --video "$CURRENT_VIDEO" --output "$OUT_FILE"
