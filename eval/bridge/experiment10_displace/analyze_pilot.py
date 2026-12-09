"""Exp 10 pilot summary: per condition, successes paired with Exp 1's
seed-0 baseline, how many episodes were actually displaced, and (from the
D = 0 run) when F1 first grasps the source object."""
import glob, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from paired_stats import load_outcomes, paired_report

ROOT = pathlib.Path("/home/3295540/F1-VLA/eval/bridge/SimplerEnv/results/bridge_finetune")
HERE = pathlib.Path(__file__).resolve().parent
base = {k: v for k, v in load_outcomes(ROOT, "_exp1_baseline_seed0/").items()}
tags = sys.argv[1:] or ["exp10_deployed_t8_d0_seed0_pilot", "exp10_deployed_t8_d3_seed0_pilot",
                        "exp10_deployed_t8_d6_seed0_pilot", "exp10_deployed_t16_d3_seed0_pilot",
                        "exp10_deployed_t16_d6_seed0_pilot"]
for tag in tags:
    cond = load_outcomes(ROOT, "_" + tag + "/")
    if not cond:
        print(tag, "no results"); continue
    b = {k: base[k] for k in cond}
    r = paired_report(b, cond)
    same = sum(b[k] == cond[k] for k in cond)
    recs = [json.loads(l) for f in sorted(glob.glob(str(HERE / "logs" / f"{tag}_*.jsonl"))) for l in open(f)]
    disp = sum(x["displaced"] for x in recs)
    pre = sum(x["grasped_before"] for x in recs)
    print(f"{tag}: {r['cond_successes']}/{r['n']} vs {r['base_successes']}  diff {100*r['diff']:+.1f} pp "
          f"[{100*r['diff_ci95'][0]:+.1f}, {100*r['diff_ci95'][1]:+.1f}]  p={r['mcnemar_p']:.3g}  "
          f"lost/gained {r['discordant_base_only']}/{r['discordant_cond_only']}  identical {same}  "
          f"displaced {disp}/{len(recs)}  grasped_before {pre}")
    per = {}
    for (t, s, e), v in cond.items():
        per.setdefault(t.split("_")[0][:10], [0, 0]); per[t.split("_")[0][:10]][0] += v; per[t.split("_")[0][:10]][1] += b[(t, s, e)]
    print("   per task cond/base:", {k: f"{v[0]}/{v[1]}" for k, v in sorted(per.items())})
    if "_d0_" in tag:
        by = {}
        for x in recs:
            by.setdefault(x["task"][:10], []).append(x["first_grasp_step"])
        for t, g in sorted(by.items()):
            gs = sorted(v for v in g if v is not None)
            print(f"   first grasp {t}: grasped {len(gs)}/{len(g)}  min {gs[0] if gs else None}  "
                  f"quartiles {np.percentile(gs,[25,50,75]).round(0).tolist() if gs else None}  "
                  f"<=8: {sum(v<=8 for v in gs)}  <=16: {sum(v<=16 for v in gs)}")
