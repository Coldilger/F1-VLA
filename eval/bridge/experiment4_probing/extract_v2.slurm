#!/bin/bash
#SBATCH --job-name=f1_probe_v2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --exclude=gnode07,gnode14,gnode15
#SBATCH --output=/home/3295540/F1-VLA/eval/bridge/experiment4_probing/extract_v2-%j.out
# Experiment 4 (F1-VLA), second extraction (extract_features_v2.py):
# generation expert without the random projection, and the action expert
# (positive control), on the same 40 x 10 Bridge frames.
set -u
ulimit -t unlimited
export HF_HOME=/mnt/beegfsnew/scratch/3295540/hf_cache
cd /home/3295540/F1-VLA/eval/bridge/experiment4_probing
/home/3295540/.conda/envs/f1_vla_eval/bin/python extract_features_v2.py
echo "EXTRACT_V2_EXIT=$?"
