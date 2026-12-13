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

## Pilot (2026-12-09)

Deployed F1, seed 0, 4 tasks × 24 episodes, paired with Exp 1's seed-0
baseline (49/96). Jobs: `jobs_pilot.txt`; summary: `python3 analyze_pilot.py`.

| T_D (step) | D | success | diff vs baseline [95% CI] | McNemar p | lost / gained | displaced | skipped (grasped before T_D) |
|---|---|---|---|---|---|---|---|
| 8 | 0 | 49/96 | 0.0 (all 96 outcomes identical) | 1.0 | 0 / 0 | 0 | 0 |
| 8 | 3 cm | 38/96 | −11.5 pp [−22.9, 0.0] | 0.080 | 22 / 11 | 96/96 | 0 |
| 8 | 6 cm | 24/96 | −26.0 pp [−36.5, −15.6] | <0.0001 | 29 / 4 | 96/96 | 0 |
| 16 | 3 cm | 45/96 | −4.2 pp [−11.5, +3.1] | 0.42 | 9 / 5 | 53/96 | 43 |
| 16 | 6 cm | 39/96 | −10.4 pp [−17.7, −3.1] | 0.013 | 12 / 2 | 53/96 | 43 |

Per task at T_D = 8, 6 cm (of 24, baseline in brackets): Carrot 7 (10),
Eggplant 4 (15), Spoon 10 (15), Stack 3 (9).

First grasp of the source object without displacement (D = 0 run): never
before step 9 (earliest 9–12 per task); median step 19 / 14 / 18 / 16
(Carrot / Eggplant / Spoon / Stack); by step 16, 43 of the 73 grasping
episodes have already grasped.

Reading: at T_D = 16 almost half the episodes are already past the grasp,
so the displacement is skipped there; T_D = 8 displaces every episode
before any grasp. 3 cm is mostly absorbed (−11.5 pp, interval touches 0);
6 cm costs a clear −26 pp and leaves room above the floor (24/96).

## Main runs (submitted 2026-12-13)

T_D = 8, D = 6 cm (chosen from the pilot: every episode displaced before any
grasp, a clear effect with room above zero). 4 tasks × 24 episodes × seeds 0–2
= 288 episodes per condition, submitted through `~/slurm_util/feeder.sh`
(labels `f1e10_*` in `~/slurm_util/queue.txt`, job ids in `queue_done.txt`).

| condition | displaced run (tag) | undisplaced reference |
|---|---|---|
| deployed F1 | `exp10_deployed_t8_d6_seedS` | `exp1_baseline_seedS` |
| action-only finetune (Exp 11) | `exp10_deployed_t8_d6_seedS_nogenloss` | `exp1_baseline_seedS_nogenloss` |
| own forecast through the swap hook | `exp10_control_t8_d6_seedS` | `exp67_control_seedS` |
| stale forecast (2 decisions from T_D) | `exp10_stale_t8_d6_seedS` | `exp10_stale_t8_d0_seedS` |

Tests: (deployed − action-only) with displacement vs without; (stale −
control) with displacement vs without; paired by task, seed and episode.
