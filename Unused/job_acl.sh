#!/bin/bash

#SBATCH -D /cbica/home/zadeha/Workspace

#SBATCH -J main_job # LSF job name
#SBATCH -o /cbica/home/zadeha/Workspace/logs/main_outputs/ouputs.%J.out # Set to leaderboard_outputs or main_outputs
#SBATCH -e /cbica/home/zadeha/Workspace/logs/main_errors/error.%J.err   # Set to leaderboard_errors or main_errors
#SBATCH --nodes=1
#SBATCH --ntasks=1
# #SBATCH --exclusive
#SBATCH --cpus-per-task=2
#SBATCH --time=4:00:00
# Uncomment the next line if your site requires an explicit CPU partition:
# #SBATCH --partition=cpu
echo "NODELIST="${SLURM_NODELIST}
echo "NODELIST="${SLURM_CPUS_ON_NODE}
echo "Starting job on: $(hostname)"


set -euo pipefail

export PYTHONUNBUFFERED=1

PY="/cbica/home/zadeha/.conda/envs/myproject/bin/python"
$PY -c "import sys; print('PYTHON=', sys.executable)"
$PY -c "import sklearn; print('sklearn OK:', sklearn.__version__)"
$PY -c "import imblearn; print('imblearn OK:', imblearn.__version__)"


python -m pip list | grep imbalanced-learn

srun $PY -u /cbica/home/zadeha/Workspace/main.py    #leaderboard.py or main.py

####################################################################################################
# HOW TO USE THIS SCRIPT
#
# This is a SLURM batch script for running either main.py or leaderboard.py on the CBICA cluster.
# It is currently set up for **CPU-only** runs (no GPU requested).
#
# SUBMITTING THE JOB:
#   sbatch job_acl.sh

# USAGE & SWITCHING BETWEEN main.py AND leaderboard.py
#
# 1. By default this script runs main.py:
#       srun python -u /cbica/home/zadeha/Workspace/main.py
#
# 2. To run leaderboard.py instead:
#       Change the last line to:
#           srun python -u /cbica/home/zadeha/Workspace/leaderboard.py
#
# 3. Output & Error Logs:
#       - Output log: /cbica/home/zadeha/Workspace/logs/main_outputs/main_output.%J.out
#       - Error log:  /cbica/home/zadeha/Workspace/logs/main_errors/main_error.%J.err
#     If running leaderboard.py, you can optionally rename these in the #SBATCH
#     lines at the top to leaderboard_output and leaderboard_error so logs don’t
#     overwrite each other.

#
# OUTPUT LOGS:
#   - Stdout (normal messages) goes to:  /cbica/home/zadeha/Workspace/logs/main_output.<jobid>.out
#   - Stderr (errors/warnings) goes to:  /cbica/home/zadeha/Workspace/logs/main_error.<jobid>.err
#   For leaderboard runs, just replace "main" in the filenames with "leaderboard".
#
# CHECKING JOB STATUS:
#   squeue -u zadeha           → See your jobs in the queue
#   tail -f logs/main_output.<jobid>.out
#       → Stream the output log for a running job
#   scancel <jobid>            → Cancel a job
#
# SWITCHING BETWEEN CPU AND GPU:
#   CPU (current):
#       - Leave GPU-related SBATCH lines commented out
#       - Uses only CPU cores, avoids long GPU queues
#
#   GPU:
#       - Uncomment these lines and adjust as needed:
#           #SBATCH --gpus-per-node=a40:1
#           #SBATCH --gpus=a40:1
#           #SBATCH --mem-per-gpu=24G
#           #SBATCH --partition=ai
#           module load cuda/11.8
#           module load cudnn/8.2.1
#       - Also uncomment: echo "GPUs allocated: $CUDA_VISIBLE_DEVICES"
#       - Only do this if your code actually benefits from GPU acceleration
#
# TIPS:
#   - Adjust `--cpus-per-task` to match `n_jobs` in your config.py
#   - Adjust `--mem` and `--time` if you hit memory or time limits
#   - Keep `export OMP_NUM_THREADS=1`, etc., to avoid oversubscription
#   - Always test with a small param grid to estimate runtime before full sweeps
####################################################################################################
