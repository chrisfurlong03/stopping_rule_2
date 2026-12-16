#!/bin/bash
#SBATCH --job-name=onset-exp
#SBATCH --partition=general
#SBATCH --cpus-per-task=25
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --array=0-5
#SBATCH --output=outputs/logs/%x-%A_%a.out
# Training-window experiments: wet-spell days 1..N after the true onset are added
# to the training sample. Each task runs leave-one-year-out CV and scores every
# declaration rule (pss, cost{lambda}, cost{lambda}_decay) into
# outputs/experiments/post{N}/. Compare with:
#   uv run stopping-rule-2 compare outputs/experiments/post*
# Run from the repo root:  sbatch scripts/run_experiments.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
POST=(0 7 14 21 30 200)
N=${POST[$SLURM_ARRAY_TASK_ID]}
export SR2_OUTPUT_DIR=outputs/experiments/post${N}
uv run stopping-rule-2 train --post-days "$N"
uv run stopping-rule-2 evaluate --no-plots
