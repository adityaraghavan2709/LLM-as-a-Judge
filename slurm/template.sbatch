#SBATCH -J LLaVA_100_Batch
#SBATCH -A gts-fromero7
#SBATCH -p gpu-rtx6000
#SBATCH --gres=gpu:rtx_6000:1
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH --array=0-99
#SBATCH -o logs/vlm_%a.out
#SBATCH -e logs/vlm_%a.err

# --- 1. Environment Setup ---
module load anaconda3
conda activate vastra_env

# Critical for Blackwell nodes or high-concurrency downloads
export HF_TOKEN="your-huggingface-token-here"

# --- 2. Path Configuration ---
VIDEO_DIR="/storage/home/hcoda1/2/araghavan68/r-fromero7-0/Test Videos"
OUTPUT_DIR="/storage/home/hcoda1/2/araghavan68/r-fromero7-0/llava_7B_outputs"
SCRIPT_PATH="/storage/home/hcoda1/2/araghavan68/r-fromero7-0/LLaVa_Video_inference.py"

mkdir -p "$OUTPUT_DIR" logs

VIDEO_DIR="/storage/home/hcoda1/2/araghavan68/r-fromero7-0/Test Videos"
OUTPUT_DIR="/storage/home/hcoda1/2/araghavan68/r-fromero7-0/llava_7B_outputs"

# --- 2. Create the Master List (MP4, MKV, and WEBM) ---
shopt -s nullglob
# This array now includes all 3 formats
VIDEOS=("$VIDEO_DIR"/*.mp4 "$VIDEO_DIR"/*.mkv "$VIDEO_DIR"/*.webm)

# --- 3. Mapping for Slurm Array ---
CURRENT_VIDEO="${VIDEOS[$SLURM_ARRAY_TASK_ID]}"

# Safety check: Exit if the array index is empty
if [ -z "$CURRENT_VIDEO" ]; then
    echo "Task $SLURM_ARRAY_TASK_ID: No video found. Ending job."
    exit 0
fi

# Robust name stripping: handles .mp4, .mkv, and .webm
VIDEO_BASE=$(basename "$CURRENT_VIDEO" | sed 's/\.[^.]*$//')
OUT_FILE="$OUTPUT_DIR/${VIDEO_BASE}_results.json"

# --- 4. Execution ---
echo "Processing Task $SLURM_ARRAY_TASK_ID: $CURRENT_VIDEO"
python "$SCRIPT_PATH" --video "$CURRENT_VIDEO" --output "$OUT_FILE"