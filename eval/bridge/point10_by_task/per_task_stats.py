"""Point 10 for F1-VLA and mimic-video (SimplerEnv-Bridge): per-task paired
statistics of the key closed-loop conditions, and a test of whether a
condition's effect differs between the four tasks.

All four Bridge tasks are one type (short single-stage pick-and-place,
thesis Section 4.5), so the question here is only whether an effect is
carried by one task rather than spread over all four.

Pairs: (task, seed, episode) — same scene, same evaluator seed, only the
condition differs. Per task: success counts, paired difference with a
bootstrap over pairs (stratified by seed), exact McNemar. Heterogeneity:
conditional on each task's discordant pairs (b_t condition-lost, c_t
condition-gained), under "same effect in every task" the share c_t/(b_t+c_t)
is the same across tasks; the chi-square statistic of the 4x2 table
(b_t, c_t) is compared with 20000 permutations of the discordant labels
across tasks (exact conditional test, no large-sample assumption).

    python per_task_stats.py MODEL   (MODEL = f1 | mimic)
"""
import json
import math
import sys

import numpy as np

TASKS = ("PutCarrotOnPlateInScene", "PutSpoonOnTableClothInScene",
         "StackGreenCubeOnYellowCubeBakedTexInScene", "PutEggplantInBasketScene")
SHORT = dict(zip(TASKS, ("Carrot", "Spoon", "Stack", "Eggplant")))

F1S = ("seed0", "seed1", "seed2")
# (label, experiment, condition tag template, reference tag template, seeds)
CONDS = {
    "f1": [
        ("zero", "Exp 1", "exp1_zero_{s}", "exp1_baseline_{s}", F1S),
        ("mean", "Exp 1", "exp1_mean_{s}", "exp1_baseline_{s}", F1S),
        ("shuffle", "Exp 1", "exp1_shuffle_{s}", "exp1_baseline_{s}", F1S),
        ("real future (+0)", "Exp 6-7", "exp67_real_0_{s}", "exp67_control_{s}", F1S),
        ("own forecast, -1 decision", "Exp 6-7", "exp67_own_m1_{s}", "exp67_control_{s}", F1S),
        ("same task, other episode", "Exp 6-7", "exp67_bank_same_task_{s}", "exp67_control_{s}", F1S),
        ("other scene", "Exp 6-7", "exp67_bank_other_scene_{s}", "exp67_control_{s}", F1S),
        ("instruction A, forecast B", "Exp 8", "exp8_cl_undA_genB_mirror_{s}", "exp8_cl_undA_genA_mirror_{s}", ("seed0",)),
        ("1 scale, positions matched", "Exp 9", "exp9_scales1_pos1_{s}", "exp1_baseline_{s}", F1S),
        ("6 scales, positions matched", "Exp 9", "exp9_scales6_pos1_{s}", "exp1_baseline_{s}", F1S),
        ("action-only finetune", "Exp 11", "exp1_baseline_{s}_nogenloss", "exp1_baseline_{s}", F1S),
    ],
    "mimic": [
        ("zero", "Exp 1", "exp1_zero_stop1_{s}", "exp1_baseline_stop1_{s}", ("seed0",)),
        ("mean", "Exp 1", "exp1_mean_stop1_{s}", "exp1_baseline_stop1_{s}", ("seed0",)),
        ("shuffle per step", "Exp 1", "exp1_shuffle_perstep_stop1_{s}", "exp1_baseline_stop1_{s}", ("seed0",)),
        ("coherent other clip", "Exp 1", "exp1_coherent_stop1_{s}", "exp1_baseline_stop1_{s}", ("seed0",)),
        ("stale first forecast", "Exp 1", "exp1_stale_stop1_{s}", "exp1_baseline_stop1_{s}", ("seed0",)),
        ("real future (+0)", "Exp 6-7", "mimic_swap_real_0_{s}", "mimic_swap_control_{s}", ("seed0",)),
        ("own forecast, -1 decision", "Exp 6-7", "mimic_swap_own_m1_{s}", "mimic_swap_control_{s}", ("seed0",)),
        ("own forecast, +1 decision", "Exp 6-7", "mimic_swap_own_p1_{s}", "mimic_swap_control_{s}", ("seed0",)),
        ("same task, other episode", "Exp 6-7", "mimic_swap_bank_same_task_{s}", "mimic_swap_control_{s}", ("seed0",)),
        ("other scene", "Exp 6-7", "mimic_swap_bank_other_scene_{s}", "mimic_swap_control_{s}", ("seed0",)),
        ("static future", "Exp 6-7", "mimic_swap_real_static_{s}", "mimic_swap_control_{s}", ("seed0",)),
        ("observed A, future B", "Exp 8", "exp8_cl_obsA_futB_mirror_stop1_{s}", "exp1_baseline_stop1_{s}", ("seed0",)),
        ("observed B, future A", "Exp 8", "exp8_cl_obsB_futA_mirror_stop1_{s}", "exp1_baseline_stop1_{s}", ("seed0",)),
        ("depth k=0", "Exp 9", "exp9_stop0_{s}", "exp1_baseline_stop1_{s}", ("seed0",)),
        ("depth k=16", "Exp 9", "exp9_stop16_{s}", "exp1_baseline_stop1_{s}", ("seed0",)),
        ("replan every step", "Exp 9", "exp9_exec1_stop1_{s}", "exp1_baseline_stop1_{s}", ("seed0",)),
        ("video model without Bridge finetune", "Exp 11", "exp1_baseline_pretrainedbackbone_stop1_{s}", "exp1_baseline_stop1_{s}", ("seed0",)),
    ],
}


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def chi2(bc):
    bc = np.asarray(bc, float)
    rows = bc.sum(1)
    keep = rows > 0
    bc, rows = bc[keep], rows[keep]
    cols = bc.sum(0)
    if len(bc) < 2 or (cols == 0).any():
        return 0.0
    e = np.outer(rows, cols) / rows.sum()
    return float(((bc - e) ** 2 / e).sum())


def hetero_p(bc, rng, n=20000):
    obs = chi2(bc)
    labels = np.concatenate([[0] * b + [1] * c for b, c in bc]).astype(int)
    sizes = [b + c for b, c in bc]
    if labels.size == 0 or labels.min() == labels.max():
        return 1.0
    cut = np.cumsum(sizes)[:-1]
    hits = 0
    for _ in range(n):
        rng.shuffle(labels)
        parts = np.split(labels, cut)
        hits += chi2([[int((p == 0).sum()), int((p == 1).sum())] for p in parts]) >= obs - 1e-12
    return (hits + 1) / (n + 1)


def main():
    model = sys.argv[1]
    eps = json.load(open(f"{model}_bytask_episodes.json"))
    rng = np.random.default_rng(0)
    out = []
    print(f"# {model}: per-task paired statistics (pairs = task x seed x episode)\n")
    print("| condition | exp | task | n | reference | condition | diff pp [95% CI] | lost / gained | McNemar p |")
    print("|---|---|---|---|---|---|---|---|---|")
    for label, exp, ct, rt, seeds in CONDS[model]:
        pairs = {t: [] for t in TASKS}
        missing = []
        for s in seeds:
            c, r = eps.get(ct.format(s=s)), eps.get(rt.format(s=s))
            if c is None or r is None:
                missing.append(ct.format(s=s) if c is None else rt.format(s=s))
                continue
            cd = {(t, e): ok for t, e, ok in c}
            for t, e, ok in r:
                if (t, e) in cd:
                    pairs[t].append((s, ok, cd[(t, e)]))
        if missing:
            print(f"| {label} | {exp} | MISSING {missing} | | | | | | |")
            continue
        bc, row = [], dict(condition=label, experiment=exp, tasks={})
        for t in TASKS:
            if not pairs[t]:
                continue
            s_ = np.array([p[0] for p in pairs[t]])
            x = np.array([p[1] for p in pairs[t]], float)
            y = np.array([p[2] for p in pairs[t]], float)
            groups = [np.flatnonzero(s_ == g) for g in np.unique(s_)]
            d = np.array([y[i].mean() - x[i].mean() for i in
                          (np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(5000))])
            b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
            bc.append((b, c))
            r = dict(n=len(x), ref=int(x.sum()), cond=int(y.sum()), diff_pp=100 * (y.mean() - x.mean()),
                     ci_pp=[100 * np.percentile(d, 2.5), 100 * np.percentile(d, 97.5)], lost=b, gained=c,
                     p=mcnemar_exact(b, c))
            row["tasks"][SHORT[t]] = r
            print(f"| {label} | {exp} | {SHORT[t]} | {r['n']} | {r['ref']} | {r['cond']} | {r['diff_pp']:+.1f} "
                  f"[{r['ci_pp'][0]:+.1f}, {r['ci_pp'][1]:+.1f}] | {b} / {c} | {r['p']:.3g} |")
        row["heterogeneity_p"] = hetero_p(bc, rng)
        print(f"| {label} | {exp} | **heterogeneity across tasks** | | | | | | p = {row['heterogeneity_p']:.3g} |")
        out.append(row)
    json.dump(out, open(f"{model}_per_task_stats.json", "w"), indent=1)


if __name__ == "__main__":
    main()
