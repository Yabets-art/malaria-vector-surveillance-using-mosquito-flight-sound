#!/bin/bash
#SBATCH --job-name=mosquito-cnn
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=Malaria-vector/result/deep_learning/logs/slurm-%j.out
#SBATCH --error=Malaria-vector/result/deep_learning/logs/slurm-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

/home/yabets/.conda/envs/mosquito-cnn/bin/python -u Malaria-vector/Script/05_deep_learning.py
