#!/bin/bash
#SBATCH --job-name=f1_probe_fix
#SBATCH --partition=medium_gpunew
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --exclude=gnode07,gnode14,gnode15
#SBATCH --output=/home/3295540/F1-VLA/eval/bridge/experiment4_probing/probe_fixed-%j.out
# Re-extracts the two recorded F1 feature sets (lost in the October scratch
# purge) with the original settings, recovers current pose, and runs the
# original probe next to the fixed ones (probe_fixed.py) on the same data:
#   40 episodes x 10 samples (recorded: current -254.2%, future -19.3%)
#   1000 episodes x 1 sample  (recorded: current -144.0%, future +0.2%)
set -u
ulimit -t unlimited
export HF_HOME=/mnt/beegfsnew/scratch/3295540/hf_cache
DIR=/home/3295540/F1-VLA/eval/bridge/experiment4_probing
PY=/home/3295540/.conda/envs/f1_vla_eval/bin/python
cd "$DIR"
for cfg in "40 10 features_finetuned current_pose" "1000 1 features_finetuned_more current_pose_more"; do
  set -- $cfg
  "$PY" extract_features.py --variant finetuned --out "$3.npz" --n-episodes "$1" --samples-per-episode "$2" || exit 1
  "$PY" recover_current_pose.py --features "$3.npz" --out "$4.npz" --n-episodes "$1" --samples-per-episode "$2" || exit 1
  echo; echo "############ $1 episodes x $2 ############"
  "$PY" compare_targets.py --features "$3.npz" --current-pose "$4.npz"
  "$PY" probe_fixed.py --features "$3.npz" --current-pose "$4.npz" --json-out "probe_fixed_$1x$2.json"
done
echo "PROBE_FIX_EXIT=$?"
