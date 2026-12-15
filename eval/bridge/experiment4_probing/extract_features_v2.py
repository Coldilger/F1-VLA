#!/usr/bin/env python3
"""
Experiment 4 (F1-VLA), second extraction (2026-12-16): more of the model than
extract_features.py's projected gen_out.

extract_features.py keeps the generation expert's 30 forecast tokens but
compresses each from 1024 to 32 channels with a fixed random projection
(960 features), which may discard pose information. This script replays the
SAME 40 episodes x 10 frames (same dataset, rng seed and draw order; the
episode order is checked against features_finetuned.npz) and saves three
feature sets, each with the future pose change and the current pose:

  features_v2_gen_full.npz  generation expert, final layer, all 30 forecast
                            tokens, full 1024 channels (30720 features)
  features_v2_act_first.npz action expert, final layer, the action positions
                            at the FIRST flow-matching step (input = noise)
  features_v2_act_last.npz  action expert, final layer, the action positions
                            at the LAST flow-matching step

Read with care: the action expert receives the robot state as an input token
(modeling_f1.py, embed_suffix: state_proj), so its current pose is readable
by construction, and its output is the action plan, i.e. the next movement.
The action-expert sets are a positive control for the probe on F1-VLA (can
it find information that is certainly there?), not evidence of foresight.
"""

import argparse
import time

import numpy as np
import torch

from extract_features import (VARIANTS, F1VLAInference, LeRobotDataset, LeRobotDatasetMetadata,
                              _fast_path_is_file, pose_from_bridge_state, pose_vector, to_uint8_hwc)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="finetuned")
    ap.add_argument("--n-episodes", type=int, default=40)
    ap.add_argument("--samples-per-episode", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset-root", default="/mnt/beegfsnew/scratch/3295540/data/bridge_orig_lerobot")
    ap.add_argument("--camera-key", default="observation.images.image_0")
    ap.add_argument("--check-against", default="features_finetuned.npz")
    ap.add_argument("--prefix", default="features_v2")
    args = ap.parse_args()

    cfg = VARIANTS[args.variant]
    model = F1VLAInference(checkpoint_path=cfg["checkpoint_path"], stats_path=cfg["stats_path"], seed=args.seed)
    chunk = model.policy.model.config.chunk_size

    gen_calls, act_calls = [], []
    pge = model.policy.model.paligemma_with_expert
    original_forward = pge.forward

    def capturing_forward(*a, **kw):
        out = original_forward(*a, **kw)
        outs = out[0]
        gen_out, act_out = outs[1], outs[-1]
        if gen_out is not None:
            gen_calls.append(gen_out.detach())
        elif act_out is not None:
            act_calls.append(act_out[:, -chunk:].detach().float().reshape(-1).cpu())
        return out

    pge.forward = capturing_forward

    rng = np.random.default_rng(args.seed)
    with _fast_path_is_file():
        meta = LeRobotDatasetMetadata(repo_id="bridge_orig_lerobot", root=args.dataset_root)
        episode_ids = rng.choice(meta.total_episodes, size=args.n_episodes, replace=False).tolist()
        ds = LeRobotDataset(repo_id="bridge_orig_lerobot", root=args.dataset_root,
                            episodes=episode_ids, video_backend="pyav")

    gen_f, act_first, act_last, targets, cur, eps = [], [], [], [], [], []
    n_steps_seen = set()
    for pos, ep_id in enumerate(episode_ids):
        ep_from = int(ds.episode_data_index["from"][pos])
        ep_to = int(ds.episode_data_index["to"][pos])
        if ep_to - ep_from < args.horizon + 2:
            continue
        task = ds[ep_from]["task"]
        ts = rng.choice(np.arange(ep_from, ep_to - args.horizon),
                        size=min(args.samples_per_episode, ep_to - args.horizon - ep_from), replace=False)
        for t in ts:
            t0 = time.time()
            t = int(t)
            fr = ds[t]
            s_t = fr["observation.state"].numpy()
            s_f = ds[t + args.horizon]["observation.state"].numpy()
            gen_calls.clear()
            act_calls.clear()
            model.reset(task)
            model.step(to_uint8_hwc(fr[args.camera_key]), task, pose_from_bridge_state(s_t), float(s_t[7]))
            assert len(gen_calls) == 4, f"expected 4 generation calls, got {len(gen_calls)}"
            tok = torch.cat([gen_calls[0][:, -1:], *gen_calls[1:]], dim=1).squeeze(0)  # (30, 1024)
            gen_f.append(tok.float().reshape(-1).cpu().numpy().astype(np.float16))
            n_steps_seen.add(len(act_calls))
            act_first.append(act_calls[0].numpy())
            act_last.append(act_calls[-1].numpy())
            targets.append(pose_vector(s_f) - pose_vector(s_t))
            cur.append(pose_vector(s_t))
            eps.append(ep_id)
            print(f"sample {len(eps)} (ep {ep_id}, t {t}): {time.time() - t0:.1f}s, "
                  f"denoise calls {len(act_calls)}", flush=True)

    eps = np.array(eps)
    ref = np.load(args.check_against, allow_pickle=True)["episode_ids"]
    if not np.array_equal(eps, ref):
        raise SystemExit("REPLAY_MISMATCH with " + args.check_against)
    print("denoising calls per sample:", sorted(n_steps_seen), flush=True)
    common = dict(targets=np.stack(targets).astype(np.float32), current_pose=np.stack(cur).astype(np.float32),
                  episode_ids=eps, horizon=args.horizon, variant=args.variant)
    for name, f in [("gen_full", gen_f), ("act_first", act_first), ("act_last", act_last)]:
        X = np.stack(f)
        np.savez_compressed(f"{args.prefix}_{name}.npz", features=X, **common)
        print(f"saved {args.prefix}_{name}.npz: features {X.shape}", flush=True)


if __name__ == "__main__":
    main()
