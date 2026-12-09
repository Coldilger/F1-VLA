# Experiment 10 — mid-episode object displacement (F1-VLA)

Design: `~/thesis/notes/exp10_design.md` (thesis repo). Prior work: the
mid-episode perturbation test of Diffusion Policy (Chi et al., 2023).

Code:
- [`displace.py`](displace.py) — `DisplaceTap`: after step `DISPLACE_STEP`
  moves the source object `DISPLACE_DIST` m sideways (perpendicular to the
  source→target line, sign alternating by episode id), skips the episode if the
  object is already grasped, resets the success reference position, re-renders
  the observation through the wrapper chain, and logs one JSON line per episode.
- [`main_inference_displace.py`](main_inference_displace.py) — `POLICY=deployed`
  (normal F1), `control` (Exp 6/7 own-forecast route) or `stale` (forecast of
  the last decision before the displacement reused for `STALE_N`=2 decisions).
- [`displace_closed_loop.slurm`](displace_closed_loop.slurm) — save tag
  `exp10_<policy>_t<step>_d<cm>_seed<S><suffix>`.

## Smoke check (2026-12-09, Carrot, seed 0, episodes 0–3, T_D = 8)

| check | result |
|---|---|
| D = 0 reproduces `exp1_baseline_seed0` episode by episode | 4/4 identical (S F S F) |
| re-rendered observation equals the step observation (step 1) | True in all 12 episodes |
| displacement applied (D = 5 cm) | 8/8 episodes, none grasped before step 8 |
| stale condition replaces the forecast on the right decisions | decisions 2 and 3 (steps 8, 12) only |

Jobs: `jobs_smoke.txt` (814184–814186 crashed on two code bugs, fixed;
815318–815320 passed). Success counts in the smoke (4 episodes) are not results.

## Pilot (submitted 2026-12-09)

Deployed F1, seed 0, 4 tasks × 24 episodes, T_D ∈ {8, 16} × D ∈ {3, 6} cm,
plus D = 0 at T_D = 8 (no-op check on all 96 episodes and first-grasp timing).
Jobs: `jobs_pilot.txt`. Purpose: choose T_D and D before the main runs.
