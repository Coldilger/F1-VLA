"""Experiment 10 (advisor's point 8): unexpected object displacement in
SimplerEnv-Bridge, shared by F1-VLA (and copied for mimic-video).

Mid-episode perturbation of the manipulated object, as in the robustness
tests of Diffusion Policy (Chi et al., 2023), here combined with the paired
protocol of Experiment 1 and the forecast conditions of Experiments 7 and 11.

DisplaceTap wraps SimplerEnv's environment builder. After the executed
action number T_D (DISPLACE_STEP, i.e. once T_D control steps have run), the
source object (carrot, spoon, green cube, eggplant) is moved by D metres
(DISPLACE_DIST) in the table plane, perpendicular to the line from it to the
target, to the left for even episode ids and to the right for odd ones (same
for every condition, so episodes stay paired). Height and orientation are
kept, velocities are zeroed, and the observation returned for that step is
re-rendered, so the policy's next input already shows the moved object.
The environment's own "moved the correct object" check measures movement
from the settled start position; it is reset to the new position so that
the displacement itself does not count as movement by the robot.

If the object is already grasped at T_D it is not moved (moving it would
pull it out of the gripper); such episodes are recorded as not displaced.
DISPLACE_DIST=0 runs the same bookkeeping without moving anything.

Per episode a JSON line goes to DISPLACE_LOG: task, episode id, whether it
was displaced, grasped before T_D, first grasp step, the object's old and
new xy, the target's xy, and the tool position (world frame) at every step,
so the direction the arm takes after the displacement (to the old or the new
position) can be measured.
"""

from __future__ import annotations

import json
import os

import numpy as np
import sapien.core as sapien

CTRL = "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos"


def tool_xyz(u) -> list[float]:
    ee = u.agent.controllers[CTRL].controllers["arm"].ee_pose_at_base
    return [float(x) for x in (u.agent.robot.pose * ee).p]


class DisplaceTap:
    def __init__(self, step: int | None = None, dist: float | None = None, log: str | None = None):
        self.step_at = int(os.environ.get("DISPLACE_STEP", "8") if step is None else step)
        self.dist = float(os.environ.get("DISPLACE_DIST", "0.05") if dist is None else dist)
        self.log = log or os.environ["DISPLACE_LOG"]
        self.env = None
        self.rec = None
        self.n = 0
        self.task = None

    # ------------------------------------------------------------- builder
    def wrap_builder(self, builder):
        def build(env_name, **kwargs):
            env = builder(env_name, **kwargs)
            self.env, self.task = env, env_name
            orig_reset, orig_step = env.reset, env.step

            def reset(*a, **kw):
                self._flush()
                obs, info = orig_reset(*a, **kw)
                opts = kw.get("options") or {}
                ep = (opts.get("obj_init_options") or {}).get("episode_id")
                self.n = 0
                self.rec = dict(task=env_name, episode_id=ep, step_at=self.step_at, dist=self.dist,
                                displaced=False, grasped_before=False, first_grasp_step=None,
                                tool=[tool_xyz(env.unwrapped)])
                return obs, info

            def step(action):
                obs, rew, done, trunc, info = orig_step(action)
                self.n += 1
                u = env.unwrapped
                if self.n == 1:  # the re-render path must give exactly what step gives
                    again = self._obs_through_wrappers(u.get_obs())
                    cam = next(iter(obs["image"]))
                    ok = all(np.array_equal(obs["image"][c][k], again["image"][c][k])
                             for c in obs["image"] for k in obs["image"][c])
                    self.rec["rerender_check"] = bool(ok)
                    print(f"[exp10] re-render check (step 1, camera {cam}): {ok}", flush=True)
                if info.get("is_src_obj_grasped") and self.rec["first_grasp_step"] is None:
                    self.rec["first_grasp_step"] = self.n
                if self.n == self.step_at:
                    obs = self._displace(u, obs, info)
                self.rec["tool"].append(tool_xyz(u))
                return obs, rew, done, trunc, info

            env.reset, env.step = reset, step
            return env
        return build

    # ---------------------------------------------------------- displacement
    def _displace(self, u, obs, info):
        obj, tgt = u.episode_source_obj, u.episode_target_obj
        p, q = np.array(obj.pose.p, dtype=np.float64), obj.pose.q
        t = np.array(tgt.pose.p, dtype=np.float64)
        d = t[:2] - p[:2]
        perp = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        sign = 1.0 if (self.rec["episode_id"] or 0) % 2 == 0 else -1.0
        new = p.copy()
        new[:2] += sign * self.dist * perp
        grasped = bool(info.get("is_src_obj_grasped")) or self.rec["first_grasp_step"] is not None
        self.rec.update(old_xy=p[:2].tolist(), target_xy=t[:2].tolist(), grasped_before=grasped,
                        new_xy=(p[:2] if grasped else new[:2]).tolist())
        if grasped or self.dist == 0:
            return obs
        obj.set_pose(sapien.Pose(new, q))
        obj.set_velocity(np.zeros(3))
        obj.set_angular_velocity(np.zeros(3))
        u.episode_source_obj_xyz_after_settle = new.copy()
        self.rec["displaced"] = True
        new_obs = self._obs_through_wrappers(u.get_obs())
        if set(new_obs) != set(obs):  # the evaluator must see the same structure
            raise RuntimeError(f"re-rendered obs keys differ: {sorted(new_obs)} vs {sorted(obs)}")
        return new_obs

    def _obs_through_wrappers(self, raw):
        """The unwrapped env's observation, converted by every observation
        wrapper of the chain (innermost first), as env.step would return it."""
        import gymnasium as gym

        chain, e = [], self.env
        while hasattr(e, "env"):
            chain.append(e)
            e = e.env
        for w in reversed(chain):
            if isinstance(w, gym.ObservationWrapper):
                raw = w.observation(raw)
        return raw

    def _flush(self):
        if self.rec is not None:
            with open(self.log, "a") as f:
                f.write(json.dumps(self.rec) + "\n")
            self.rec = None

    def close(self):
        self._flush()
