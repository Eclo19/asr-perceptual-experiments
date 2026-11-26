#!/bin/bash
# =============================================================================
# Inference speed (RTFx, latency) as a Slurm job: runs Evaluations/latency/rtfx.py with the settings in its file.
#
#   GPU run (one fixed GPU type, so the numbers are comparable):
#     sbatch Evaluations/latency/rtfx.sbatch
#   CPU run (everything on the CPU, JAX included), same script:
#     srun -A p53312 -p short -t 04:00:00 --mem=32G --cpus-per-task=8 --chdir="$PWD" \
#       --export=ALL,ASRLIB_ROOT="$PWD",RTFX_DEVICE=cpu $PY Evaluations/latency/rtfx.py
#
# Submit from the repo root. Nothing else should run on the node: ask for whole cores and one GPU.
# =============================================================================
#SBATCH --account=p53312                  # Your allocation
#SBATCH --partition=gengpu
#SBATCH --gres=gpu:a100:1                 # One fixed GPU type (all front ends timed on the same hardware)
#SBATCH --time=04:00:00                   # 3 models × 2 batch sizes on test-clean (5.4 h) ≈ well under 1 h
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8                 # Matches CPU_THREADS in rtfx.py
#SBATCH --mem=32G
#SBATCH --job-name=rtfx
#SBATCH --output=logs/%x_%j.out           # %x = job name, %j = job ID; stderr goes here too

# Stop at the first failing command, and on unset variables
set -euo pipefail

# Start clean: no modules inherited from the shell you submitted from
module purge all

# ---- Paths: edit if your setup differs
REPO=/projects/p53312/Thesis_Workspace/asr-perceptual-experiments
PY=/home/ozi0609/.conda/envs/asr1/bin/python

cd "$REPO"
export ASRLIB_ROOT="$REPO"
export HF_HOME=/projects/p53312/hf_home      # Hugging Face downloads in the project, not the 80 GB home
export XLA_PYTHON_CLIENT_PREALLOCATE=false   # JAX (CARFAC) takes GPU memory only as needed

echo "Job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PY" Evaluations/latency/rtfx.py

echo "Finished at $(date)"
