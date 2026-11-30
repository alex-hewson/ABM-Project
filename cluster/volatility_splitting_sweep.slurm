#!/bin/bash
# Slurm job array for the trial of volatility providers with splitting takers
# (experiments/volatility_splitting_sweep.py, D46): one job per provider setup and lambda_0, numbered
# 0 to 19 (`python -m experiments.volatility_splitting_sweep list`). Submit from the project folder,
# with the Python environment switched on (sbatch passes it on to the jobs):
#
#     sbatch cluster/volatility_splitting_sweep.slurm
#
# Check on it with `squeue -u $USER`. Each job's output goes to logs/volatility_splitting_sweep_<number>.out.
# When the jobs are done, copy results/volatility_splitting_sweep/ back to the laptop and run
#     python -m experiments.volatility_splitting_sweep collect
#
# Each job is 4 runs of 120,000 steps at N_A = 500, one CPU each.
# No time limit and no limit on jobs at once: on this cluster's first come, first served queue they
# do not help the jobs start sooner.

#SBATCH --job-name=volatility_splitting_sweep
#SBATCH --partition=cpu
#SBATCH --array=0-19
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=2G
#SBATCH --output=logs/volatility_splitting_sweep_%a.out

# Which Python the job is using, so the log shows it.
echo "node: $(hostname)   python: $(command -v python)   $(python --version 2>&1)"
python -u -m experiments.volatility_splitting_sweep run --index "$SLURM_ARRAY_TASK_ID" --workers "$SLURM_CPUS_PER_TASK" ${SWEEP_ARGS:-}
