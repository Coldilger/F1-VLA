"""Experiment 2, same protocol for the three models (2026-12-01); F1-VLA part.
Replaces the live oracle probe of main_inference_live_oracle.py (one task,
successful episodes only, oracle model with a one-frame history and its own
noise stream).

The robot is driven by the unchanged deployed policy (own RNG, as in
Experiment 1's baseline). At every decision, on the same observation and with
the SAME action start noise, the action is also decoded with other forecasts
(through `oracle_indices`, the path of Experiments 6-7):
    own         the model's own sampled forecast (the reference)
    own2        own forecast with another sampling seed: forecast floor
    noise2      own forecast, another action start noise: noise floor
    oracle      the real frame 3 control steps ahead (the trained horizon)
    real0       the current frame (no future): control for "oracle"
    oracle_oth  the real +3 frame of the previous episode at the same decision
Frames ahead are known only later, so `oracle` is evaluated when frame t+3 has
been seen, on the stored inputs of the decision. All extra calls run inside
torch.random.fork_rng with their own generators. The executed chunk is the
deployed one. Saved: normalised action chunks (chunk x 7) per decision.
"""
from __future__ import annotations

import os
import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment6_7_swap"))
from f1_swap_inference import F1VLAInference, F1VLASwapInference  # noqa: E402

HORIZON = 3


class F1VLAExp2Inference(F1VLASwapInference):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, swap="control", **kwargs)
        self._pending, self._dec_frames, self._prev_dec_frames = [], [], []

    @torch.no_grad()
    def _extras(self, pend, which):
        with torch.random.fork_rng(devices=[torch.device(self.device).index or 0] if str(self.device).startswith("cuda") else []):
            for name in which:
                if name in pend["rec"]:
                    continue
                if name == "own":
                    pend["rec"]["own"], _, _ = self._call(pend["batch"], pend["noise"], wm_seed=pend["wm_seed"])
                elif name == "own2":
                    pend["rec"]["own2"], _, _ = self._call(pend["batch"], pend["noise"], wm_seed=pend["wm_seed"] + 1)
                elif name == "noise2":
                    pend["rec"]["noise2"], _, _ = self._call(pend["batch"], pend["noise_b"], wm_seed=pend["wm_seed"])
                else:
                    frame = pend["frames"].get(name)
                    if frame is not None:
                        pend["rec"][name], _, _ = self._call(pend["batch"], pend["noise"], tokens=self._frame_tokens(frame))

    def _predict_new_chunk(self, image, task_description):
        # driver: deployed policy, untouched (called exactly as F1VLAInference does)
        batch = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in self._batch(image, task_description).items()}
        out = F1VLAInference._predict_new_chunk(self, image, task_description)
        m = self.policy.model
        shape = (1, m.config.chunk_size, m.config.max_action_dim)
        pend = {"k": len(self._dec_frames), "t": len(self._all_frames) - 1, "batch": batch, "frames": {},
                "noise": torch.randn(shape, generator=self._noise_gen, device=self.device),
                "noise_b": torch.randn(shape, generator=self._noise_gen, device=self.device),
                "wm_seed": int(torch.randint(0, 2**31 - 1, (1,), generator=self._seed_gen)),
                "rec": {}}
        pend["rec"]["k"], pend["rec"]["t"] = pend["k"], pend["t"]
        pend["frames"]["real0"] = image
        if pend["k"] < len(self._prev_dec_frames):
            pend["frames"]["oracle_oth"] = self._prev_dec_frames[pend["k"]]
        self._extras(pend, ("own", "own2", "noise2", "real0", "oracle_oth"))
        self._pending.append(pend)
        self._records.append(pend["rec"])
        self._dec_frames.append(None)
        return out

    def step(self, image, task_description, ee_pose_proprio, gripper_proprio):
        idx = len(self._all_frames)  # the frame about to be pushed is idx (base class step appends it)
        for p in self._pending:
            if p["t"] + HORIZON == idx:
                p["frames"]["oracle"] = image
                self._dec_frames[p["k"]] = image
                self._extras(p, ("oracle",))
        self._pending = [p for p in self._pending if p["t"] + HORIZON > idx]
        return super().step(image, task_description, ee_pose_proprio, gripper_proprio)

    def reset(self, task_description):
        prev = [f for f in getattr(self, "_dec_frames", [])]
        super().reset(task_description)
        self._prev_dec_frames, self._dec_frames, self._pending = prev, [], []

    def _flush(self):
        if self._episode >= 0 and self._records:
            e = self._episode_id if self._episode_id is not None else self._episode
            np.savez_compressed(self._out / f"episode_{e:03d}.npz", records=np.array(self._records, dtype=object))
            print(f"[exp2] episode {e} decisions={len(self._records)} "
                  f"oracle={sum('oracle' in r for r in self._records)}", flush=True)
            self._records = []
