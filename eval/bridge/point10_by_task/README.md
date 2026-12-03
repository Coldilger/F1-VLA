# Advisor's point 10 on SimplerEnv-Bridge: results per task (2026-12-03)

The four Bridge tasks (Carrot, Spoon, Stack, Eggplant) are one task type,
short single-stage pick-and-place (thesis Section 4.5), so results are split
by task, not by type. The question is whether an effect is carried by one
task rather than spread over all four.

- `by_task.py` reads every closed-loop run under `SimplerEnv/results`
  (outcome from the evaluator's video names) and writes per-task counts
  (`f1_bytask.json`) and per-episode outcomes (`f1_bytask_episodes.json`).
- `per_task_stats.py f1` pairs each key condition with its reference on
  (task, seed, episode): per-task paired difference (bootstrap stratified by
  seed), exact McNemar, and a heterogeneity test across tasks (exact
  permutation test on the discordant pairs: is the share of
  condition-gained among discordant pairs the same in every task?).
  Output: [`f1_per_task_stats.md`](f1_per_task_stats.md), `f1_per_task_stats.json`.
- Run as `by_task.slurm` (short_cpu).

The heterogeneity test checks the *direction* of changes only; when a
condition fails in every episode of every task (all discordant pairs lost)
it returns p = 1 even though the size of the drop follows each task's
baseline.

## Result

No condition's effect differs significantly between tasks (heterogeneity
p ≥ 0.12 over 11 conditions). Zeroing the forecast (Exp 1) costs most on
Stack (29 → 10 of 72, −26.4 pp [−38.9, −13.9], McNemar p = 3e-4), against
−6.9 to −13.9 pp on the other three; the difference between tasks is not
significant (p = 0.24). The action-only finetune (Exp 11) goes both ways
(Carrot +9.7 pp, Stack −12.5 pp; p = 0.12). Mean, shuffle, every swap of
Exp 6-7, the forecast of the other instruction (Exp 8) and the forecast
scales with matched positions (Exp 9) stay within ±8.3 pp of their reference on every task, with no per-task McNemar p below 0.1.
