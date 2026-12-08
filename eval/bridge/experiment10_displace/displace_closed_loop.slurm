#!/bin/bash
#SBATCH --job-name=f1_exp10
#SBATCH --partition=medium_gpuh200
#SBATCH --gres=gpu:H200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --exclude=gnode07,gnode14,gnode15
#SBATCH --output=/home/3295540/F1-VLA/eval/bridge/experiment10_displace/cl-%j.out

# Experiment 10 (F1-VLA): object displacement in the closed loop
# (main_inference_displace.py, displace.py). Required env vars: TASK, SEED,
# POLICY (deployed | control | stale), DISPLACE_STEP, DISPLACE_DIST (metres).
# Optional: F1_CKPT (default deployed finetune), STALE_N (2), EP_START (0),
# EP_END (24), TAG_SUFFIX. Save tag:
# exp10_<policy>_t<step>_d<cm>_seed<S><TAG_SUFFIX>; the evaluator skips
# episodes already done under the same tag.

set -u
: "${TASK:?set TASK}"
: "${SEED:?set SEED}"
: "${POLICY:?set POLICY}"
: "${DISPLACE_STEP:?set DISPLACE_STEP}"
: "${DISPLACE_DIST:?set DISPLACE_DIST}"
EP_START="${EP_START:-0}"
EP_END="${EP_END:-24}"
CM=$(python3 -c "print(round(100*float('$DISPLACE_DIST')))")
TAG="exp10_${POLICY}_t${DISPLACE_STEP}_d${CM}_seed${SEED}${TAG_SUFFIX:-}"
F1_CKPT="${F1_CKPT:-/home/3295540/F1-VLA/outputs/bridge_finetune}"
HERE=/home/3295540/F1-VLA/eval/bridge/experiment10_displace
mkdir -p "$HERE/logs" "$HERE/records/${TAG}"
export POLICY TASK DISPLACE_STEP DISPLACE_DIST STALE_N="${STALE_N:-2}"
export DISPLACE_LOG="$HERE/logs/${TAG}_${TASK}_ep${EP_START}-${EP_END}.jsonl"
export SWAP_OUT="$HERE/records/${TAG}/${TASK}"
# RLIMIT_CPU (~600 CPU-seconds) kills sim evals mid-run without this
ulimit -t unlimited

export MS2_REAL2SIM_ASSET_DIR=/home/3295540/F1-VLA/eval/bridge/SimplerEnv/ManiSkill2_real2sim/data
export DISPLAY=""
export HF_HOME=/mnt/beegfsnew/scratch/3295540/hf_cache

cd /home/3295540/F1-VLA/eval/bridge/SimplerEnv

case "$TASK" in
  PutCarrotOnPlateInScene-v0|PutSpoonOnTableClothInScene-v0|StackGreenCubeOnYellowCubeBakedTexInScene-v0)
    ROBOT=widowx
    SCENE=bridge_table_1_v1
    OVERLAY=ManiSkill2_real2sim/data/real_inpainting/bridge_real_eval_1.png
    INIT_X=0.147; INIT_Y=0.028; MAX_STEPS=60
    ;;
  PutEggplantInBasketScene-v0)
    ROBOT=widowx_sink_camera_setup
    SCENE=bridge_table_1_v2
    OVERLAY=ManiSkill2_real2sim/data/real_inpainting/bridge_sink.png
    INIT_X=0.127; INIT_Y=0.06; MAX_STEPS=120
    ;;
  *)
    echo "unknown TASK: $TASK" >&2; exit 2
    ;;
esac

echo "TAG=$TAG F1_CKPT=$F1_CKPT"
/home/3295540/.conda/envs/f1_vla_eval/bin/python \
  "$HERE/main_inference_displace.py" \
  --f1-checkpoint-path "$F1_CKPT" \
  --f1-stats-path "$F1_CKPT/bridge_orig_stats.json" \
  --f1-seed "$SEED" \
  --ckpt-path "$F1_CKPT" \
  --robot "$ROBOT" --policy-setup widowx_bridge \
  --control-freq 5 --sim-freq 500 --max-episode-steps "$MAX_STEPS" \
  --env-name "$TASK" --scene-name "$SCENE" \
  --rgb-overlay-path "$OVERLAY" \
  --robot-init-x $INIT_X $INIT_X 1 --robot-init-y $INIT_Y $INIT_Y 1 \
  --obj-variation-mode episode --obj-episode-range "$EP_START" "$EP_END" \
  --additional-env-save-tags "$TAG" \
  --robot-init-rot-quat-center 0 0 0 1 --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1 \
  --vam-experiment-name unused --vam-video-model-path unused --vam-action-model-path unused \
  --vam-dataset-statistics-path unused --vam-img-horizon 0 --vam-lowdim-horizon 0 \
  --vam-stop-video-denoising-step 0 --vam-num-execute-actions 0

echo "EVAL_EXIT=$? TASK=$TASK SEED=$SEED POLICY=$POLICY TAG=$TAG"
