#!/bin/bash
# Slurm job array for the queue dynamics (experiments/queue_dynamics.py, D50): one job per model setup,
# numbered 0 to 1 (`python -m experiments.queue_dynamics list`). Submit
# from the project folder, with the Python environment switched on (sbatch passes it on to the jobs):
#
#     sbatch cluster/queue_dynamics.slurm
#
# Check on it with `squeue -u $USER`. Each job's output goes to logs/queue_dynamics_<number>.out.
# When the jobs are done, copy results/queue_dynamics/ back to the laptop and run
#     python -m experiments.queue_dynamics collect
#
# Each job is 4 runs of 120,000 steps at N_A = 500, one CPU each.
# No time limit and no limit on jobs at once: on this cluster's first come, first served queue they
# do not help the jobs start sooner.

#SBATCH --job-name=queue_dynamics
#SBATCH --partition=cpu
#SBATCH --array=0-1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=2G
#SBATCH --output=logs/queue_dynamics_%a.out

# Which Python the job is using, so the log shows it.
echo "node: $(hostname)   python: $(command -v python)   $(python --version 2>&1)"
python -u -m experiments.queue_dynamics run --index "$SLURM_ARRAY_TASK_ID" --workers "$SLURM_CPUS_PER_TASK" ${SWEEP_ARGS:-}
