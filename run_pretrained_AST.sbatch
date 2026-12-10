#!/bin/bash
#SBATCH --job-name=pretrained-ast
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=Malaria-vector/result/Pretrained_ast_Slurm/slurm-%j.out
#SBATCH --error=Malaria-vector/result/Pretrained_ast_Slurm/slurm-%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export AST_RESULT_NAME="Pretrained_ast_Slurm"

exec /home/yabets/.conda/envs/mosquito-cnn/bin/python -u \
    Malaria-vector/Script/06_pretrained_AST.py
