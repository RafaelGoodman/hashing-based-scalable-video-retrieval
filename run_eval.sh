#!/bin/bash
#SBATCH --job-name=eval_job
#SBATCH --output=logs/eval/output_eval_%j.txt
#SBATCH --error=logs/eval/error_eval_%j.txt
#SBATCH --time=01:00:00
#SBATCH --partition=k2-gpu-a100mig
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH --mem=128G
#SBATCH --cpus-per-task=2

# Load required modules
module load apps/anaconda3/2024.06
module load libs/nvidia-cuda/11.8.0/bin

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate torch38cuda

# Navigate to project directory
cd "$SLURM_SUBMIT_DIR"

# Run script
python eval.py
