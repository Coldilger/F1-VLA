"""Closed-loop entry point for Experiment 10 (F1-VLA): object displacement
(displace.py) under one of these policies (POLICY):

  deployed   the normal policy (../f1_vla_policy.py), as in Experiment 1's
             baseline; with F1_CKPT pointing at the action-only finetune this
             is Experiment 11's model
  control    Experiment 6/7's control: the decision's own forecast fed back
             through oracle_indices (reference for `stale`)
  stale      as control, but for the STALE_N decisions (default 2) from the
             displacement step on, the forecast is the one of the last
             decision before it (made before the object moved); afterwards
             fresh again. With DISPLACE_DIST=0 the same decisions get the
             same stale forecast without a displacement (interaction control)

The forecast-route policies record per decision the action with the own
and with the used forecast from the same action noise (as in Experiments
6-7), under SWAP_OUT.
"""

import argparse
import os
import sys

import numpy as np

SIMPLER_ENV_ROOT = "/home/3295540/F1-VLA/eval/bridge/SimplerEnv"
sys.path.insert(0, SIMPLER_ENV_ROOT)
sys.path.insert(0, "/home/3295540/F1-VLA")
sys.path.insert(0, "/home/3295540/F1-VLA/eval/bridge")
sys.path.insert(0, "/home/3295540/F1-VLA/eval/bridge/experiment6_7_swap")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import simpler_env.evaluation.maniskill2_evaluator as ev  # noqa: E402
from simpler_env.evaluation.argparse import get_args  # noqa: E402

from displace import DisplaceTap  # noqa: E402


def parse_f1_args(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--f1-checkpoint-path", type=str, required=True)
    parser.add_argument("--f1-stats-path", type=str, required=True)
    parser.add_argument("--f1-device", type=str, default="cuda")
    parser.add_argument("--f1-execute-steps", type=int, default=None)
    parser.add_argument("--f1-seed", type=int, default=None)
    known, remaining = parser.parse_known_args(argv)
    return known, remaining


def stale_class():
    from f1_swap_inference import F1VLASwapInference

    class F1VLAStale(F1VLASwapInference):
        """`control` everywhere except the stale window after T_D."""

        def __init__(self, *a, step_at: int, n_stale: int, **kw):
            super().__init__(*a, swap="control", **kw)
            self._t_d, self._n_stale = step_at, n_stale
            self._decision_steps = []

        def _predict_new_chunk(self, image, task_description):
            if self._lookahead:
                return super()._predict_new_chunk(image, task_description)
            s = len(self._all_frames) - 1  # control step of this decision
            steps = self._decision_steps
            before = [i for i, g in enumerate(steps) if g < self._t_d]
            after = [g for g in steps if g >= self._t_d]
            stale = s >= self._t_d and len(after) < self._n_stale and before
            steps.append(s)
            if stale:
                k = len(self._records)
                self._kind, self._shift = "own", before[-1] - k
            try:
                out = super()._predict_new_chunk(image, task_description)
            finally:
                self._kind, self._shift = "control", 0
            self._records[-1]["stale"] = bool(stale)
            return out

        def reset(self, task_description):
            super().reset(task_description)
            self._decision_steps = []

    return F1VLAStale


if __name__ == "__main__":
    f1_args, remaining_argv = parse_f1_args(sys.argv[1:])
    sys.argv = [sys.argv[0]] + remaining_argv
    args = get_args()
    os.environ["DISPLAY"] = ""
    policy = os.environ["POLICY"]

    disp = DisplaceTap()
    common = dict(checkpoint_path=f1_args.f1_checkpoint_path, stats_path=f1_args.f1_stats_path,
                  device=f1_args.f1_device, seed=f1_args.f1_seed, execute_steps=f1_args.f1_execute_steps)
    if policy == "deployed":
        from f1_vla_policy import F1VLAInference

        ev.build_maniskill2_env = disp.wrap_builder(ev.build_maniskill2_env)
        model = F1VLAInference(**common)
    elif policy in ("control", "stale"):
        from f1_swap_inference import EnvTap, F1VLASwapInference

        tap = EnvTap()
        ev.build_maniskill2_env = disp.wrap_builder(tap.wrap_builder(ev.build_maniskill2_env))
        if policy == "control":
            model = F1VLASwapInference(**common, swap="control", task=os.environ["TASK"], tap=tap,
                                       out_dir=os.environ["SWAP_OUT"])
        else:
            model = stale_class()(**common, task=os.environ["TASK"], tap=tap, out_dir=os.environ["SWAP_OUT"],
                                  step_at=disp.step_at, n_stale=int(os.environ.get("STALE_N", "2")))
    else:
        raise SystemExit(f"unknown POLICY: {policy}")
    print(f"[exp10] POLICY={policy} DISPLACE_STEP={disp.step_at} DISPLACE_DIST={disp.dist}", flush=True)
    success_arr = ev.maniskill2_evaluator(model, args)
    if hasattr(model, "close"):
        model.close()
    disp.close()
    print(args)
    print(" " * 10, "Average success", np.mean(success_arr))
