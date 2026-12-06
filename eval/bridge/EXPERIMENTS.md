# Experiments — index

## Central research question

Does the world-model computation performed at inference time carry causal
weight for action selection — or is the benefit entirely a training-time
representational effect?

Each experiment below attacks this question from a different angle, across
all three models under comparison (F1-VLA, mimic-video, LDA-1B). This repo
is F1-VLA's fork; the same five experiments also live in the mimic-video and
LDA-1B forks, each with a model-specific implementation.

## Experiments

- [`experiment1_ablation/`](experiment1_ablation/) — **Ablation of the
  world-model signal.** One hypothesis, two opposite interventions:
  suppress the foresight signal where the model normally uses it (F1,
  mimic-video), or turn it on where the model normally doesn't (LDA-1B).
- [`experiment2_oracle/`](experiment2_oracle/) — **Oracle injection.**
  Replace the predicted future with the ground-truth future, encoded
  through each model's own pipeline, and compare actions at identical
  states (same observation, same action noise). **Recomputed 2026-12-01**
  (288 episodes, 5400 decisions): the real frame 3 steps ahead changes the
  action by 0.3% of its norm, exactly like another sample of the model's
  own forecast, the current frame or another episode's frame; another
  action noise draw changes it by 79%. Earlier offline and live probes are
  superseded (offline ones retired to `OFFLINE_PROBE_BACKLOG.md`: no
  held-out split, not citable). Closed-loop with the oracle driving the
  robot: Experiment 7 (`experiment6_7_swap/`, real frame t+3: −0.3 pp).
- [`experiment3_cost/`](experiment3_cost/) — **Cost per decision.**
  Characterizes how much inference-time compute each model actually spends
  on its world-model computation, and at what latency/success-rate
  trade-off. Context for interpreting Experiments 1 and 2: an expensive
  computation that turns out not to matter (per E1/E2) is a stronger result
  than a cheap one. **Done** — all three models' rows measured
  2026-08-19, see `experiment3_cost/README.md`.
- [`experiment4_probing/`](experiment4_probing/) — **Representation
  probing.** Freezes each model's backbone and trains a small probe head to
  predict future end-effector pose from a single frozen hidden state. Tests
  the "training-time representational effect" side of the research question
  directly: does the representation already encode useful future
  information, independent of what the model's own inference-time
  computation does with it? Run for F1 and mimic-video; both fail the same
  way (current pose worse than a constant predictor, confirmed under both
  linear and nonlinear probes — see `experiment4_probing/README.md`). LDA-1B
  differs: its MLP recovers pose where ridge fails, though Experiment 5's
  follow-up narrowed that to "a linear direction ridge's own regularization
  missed" rather than a genuinely nonlinear encoding — see LDA-1B's own copy.
- [`experiment5_erasure/`](experiment5_erasure/) — **Concept erasure
  (LEACE).** Follow-up to Experiment 4's decisive control: surgically erase
  the scene/episode-identity direction from the extracted features and check
  whether pose becomes recoverable in what's left. Tests whether Experiment
  4's failure was pose information being masked by a stronger, irrelevant
  signal, or something else. **Level A run and decisive for F1 and
  mimic-video** — masking is refuted; pose recoverability doesn't improve
  after erasure. Level B (causal downstream re-injection) not started,
  scoped pending a extraction change that makes pose linearly recoverable at
  all. See `experiment5_erasure/README.md`.

## Follow-up experiments (advisor's list) — status 2026-12-06

Same paired protocol (288 episodes, Wilson / bootstrap 95% CIs, exact
McNemar). Thesis chapter 6.

- [`experiment6_7_swap/`](experiment6_7_swap/) — **Experiments 6–7,
  forecast replacement and horizon shift** (points 1 and 6). Done: no
  replacement — another episode, task or scene, own forecast ±1–2
  decisions, real frame t−4 … t+16 including the trained horizon t+3 —
  moves success by more than ±2.4 pp from the control (124/288).
- [`experiment8_conflict/`](experiment8_conflict/) — **Experiment 8,
  instruction–foresight conflict** (point 7). Done: the action follows the
  instruction the action expert reads; a forecast made for the mirrored
  instruction changes nothing (+1.0 pp [−7.3, +9.4]).
- [`experiment9_scales/`](experiment9_scales/) — **Experiment 9, compute
  vs. performance** (point 4). Done for forecast scales (1/2/4/6: flat,
  143/136/140/143 of 288). Replanning frequency (1 / 2 / 4 of 4 planned
  actions executed): 95 / 150 / 140 of 288; every step −15.6 pp
  [−22.2, −9.0], p < 0.0001; every second step +3.5 pp [−3.1, +10.1].
- [`experiment11_nogenloss/`](experiment11_nogenloss/) — **Experiment 11,
  finetune without the forecasting loss** (point 5). Done: 139/288 vs.
  140/288.
- [`experiment12_eval/`](experiment12_eval/) — **Experiment 12, pipeline
  audit** (point 9). Done: exact rotation state 154/288 (+4.9 pp
  [−1.0, +10.4]), training history spacing 141/288; neither significant.
- [`point10_by_task/`](point10_by_task/) — **Results by task** (point 10).
  Done: no effect differs significantly between the four tasks (p ≥ 0.12).
- Experiment 10 (perturbed starts, point 8): not started.
