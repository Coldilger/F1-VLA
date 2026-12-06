# Experiment 12 (advisor's point 9), F1-VLA: closed-loop check of the two departures from training

The pipeline audit (`LDA-1B/eval/bridge/experiment12_audit/README.md`, thesis
§6.7) found two places where F1-VLA's evaluation differs from its training:
the rotation part of the state is approximate (28° median error), and the
history frames are fed at consecutive steps (0.2 s) although training spaced
them 0.6 s apart. Both are tested here in closed loop on the 288 paired
episodes of Experiment 1 (4 tasks × 24 placements × 3 seeds), against the
deployed setting (140/288).

| condition | success | paired diff [95% CI] | lost / gained | exact McNemar p |
|---|---|---|---|---|
| deployed (Experiment 1) | 140/288 = 48.6% | — | — | — |
| exact rotation state (`F1_STATE_FRAME=bridge`) | 154/288 = 53.5% | +4.9 pp [−1.0, +10.4] | 29 / 43 | 0.13 |
| training history spacing, 0.6 s (`F1_HISTORY_SPACING=3`) | 141/288 = 49.0% | +0.3 pp [−3.8, +4.5] | 18 / 19 | 1.00 |

Neither departure changes success significantly; the deployed setting is
kept for all other experiments.

`analyze_exp12.py` prints the table and writes `exp12_summary.json`.
