#!/bin/bash
# Submit all inference jobs to PACE cluster
# Usage: bash slurm/run_all.sh

mkdir -p slurm/logs

echo "Submitting InternVL 2B (RTX 6000)..."
JOB1=$(sbatch --parsable slurm/internvl_2b.sbatch)
echo "  Job ID: $JOB1"

echo "Submitting LLaVA 7B (RTX 6000)..."
JOB2=$(sbatch --parsable slurm/llava_7b.sbatch)
echo "  Job ID: $JOB2"

echo "Submitting InternVL 26B (H100)..."
JOB3=$(sbatch --parsable slurm/internvl_26b.sbatch)
echo "  Job ID: $JOB3"

echo "Submitting LLaVA 34B (H200)..."
JOB4=$(sbatch --parsable slurm/llava_34b.sbatch)
echo "  Job ID: $JOB4"

echo ""
echo "All jobs submitted. Monitor with: squeue -u \$USER"
echo "After all jobs complete, run the Qwen models via OpenRouter, then evaluation."
