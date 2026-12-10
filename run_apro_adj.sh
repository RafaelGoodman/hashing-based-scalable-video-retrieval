#!/bin/bash
#SBATCH --job-name=apro_adj_job
#SBATCH --output=logs/apro_adj/output_apro_adj_%j.txt
#SBATCH --error=logs/apro_adj/error_apro_adj_%j.txt
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G

# Load necessary modules (if needed)
module load apps/anaconda3/2024.06
module load libs/nvidia-cuda/11.8.0/bin

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate torch38cuda

# Navigate to the directory containing the script and its dependencies
cd "$SLURM_SUBMIT_DIR"

# Run script
python utils/apro_adj.py
