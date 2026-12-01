# Experiment 2 — Oracle injection (F1-VLA)

**Status: recomputed 2026-12-01 with the protocol shared by the three models.**
It extends the oracle study of mimic-video (arXiv:2512.15692, Sec. III / Fig. 2):
the action is decoded with a predicted or a real future. Here the output is a
distance between actions in identical states, not a success rate.

## Protocol
The unchanged deployed policy drives the robot. At every decision, on the same
observation and the same action start noise, the action is also decoded with
other forecasts (`f1_exp2_inference.py`; the tokens go in through
`oracle_indices`). Reference: the action decoded from the model's own forecast.
`rel = |a - own| / |own|` over the normalised chunk (4 x 7).

288 episodes (4 tasks x 24 initial states x 3 seeds), 5400 decisions (5175 for
`oracle_oth`); intervals: bootstrap over the 96 scenes. Run `exp2_f1.slurm`,
analysis `analyze_exp2.py`, output `analyze_exp2.out`.

| decoded with | mean [95% CI] | median | p99 | max |
|---|---|---|---|---|
| own forecast, other action noise (`noise2`) | 79.0% [76.5, 81.4] | 76.4% | 224% | 473% |
| own forecast, other forecast seed (`own2`) | 0.3% [0.2, 0.3] | 0.2% | 1.0% | 39% |
| real frame +3, the trained horizon (`oracle`) | 0.3% [0.2, 0.3] | 0.2% | 1.2% | 44% |
| current frame, no future (`real0`) | 0.3% [0.2, 0.3] | 0.2% | 0.9% | 44% |
| real +3 frame of another episode (`oracle_oth`) | 0.3% [0.2, 0.3] | 0.2% | 1.1% | 44% |

Paired: oracle − own2 −0.01 pp [−0.03, +0.01]; oracle − real0 −0.01 pp
[−0.03, +0.01]; oracle − oracle_oth +0.00 pp [−0.01, +0.01]. All four tasks
give the same picture. Without the gripper dimension: 0.5% for every
replacement.

## Reading
The real future changes the action as much as another sample of the model's own
forecast, the current frame or another episode's frame do. In a typical decision
the content of the forecast positions does not change the action; another
action start noise changes it by 79%.

Not shown: that the replaced tokens are *unused* in every decision (the tail
reaches 39–44%), and anything about success (nothing here is executed).
The replacement was real: the result is identical to `own` in only 16 (own2),
50 (oracle), 61 (real0) and 0 (other episode) decisions. A repeat of the
identical call was not run, so the share of numerical noise in the 0.2–0.3% is
unknown.

## Superseded
The live probe of `ORACLE_EXPERIMENT.md` (0.014–0.020 against an action size of
0.11) used one task, successful episodes, a second model with a one-frame
history and its own noise stream: it mixed the forecast with the action noise.
Offline probes are not cited (`OFFLINE_PROBE_BACKLOG.md`: no held-out split).
The oracle hook is `oracle_indices` of `sample_actions_with_world_model` in
`f1_vla/src/models/modeling_f1.py`.
