#!/bin/bash
#SBATCH --job-name=p10_bytask
#SBATCH --partition=short_cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/home/3295540/slurm_util/point10/bytask-%j.out
ulimit -t unlimited
cd /home/3295540/slurm_util/point10
python3 by_task.py /home/3295540/F1-VLA/eval/bridge/SimplerEnv/results f1_bytask.json
echo ====MIMIC
python3 by_task.py /home/3295540/mimic-video/eval/bridge/SimplerEnv/results mimic_bytask.json
echo ====STATS
python3 per_task_stats.py f1 > f1_per_task_stats.md; python3 per_task_stats.py mimic > mimic_per_task_stats.md
echo EXIT=$?
