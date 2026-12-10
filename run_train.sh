#!/bin/bash
#SBATCH --job-name=train_job
#SBATCH --output=logs/train/output_train_%j.txt
#SBATCH --error=logs/train/error_train_%j.txt
#SBATCH --time=05:00:00
#SBATCH --partition=k2-gpu-a100mig
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH --mem=64G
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
python train.py

