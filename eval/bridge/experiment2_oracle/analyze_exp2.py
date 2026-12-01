"""Exp 2 for F1-VLA (f1_exp2_inference.py): distance of every condition's
normalised action chunk to the chunk decoded from the model's OWN forecast, on
the same observation and the same action start noise.

    python analyze_exp2.py        # markdown; writes exp2_oracle_summary.json

rel = |a - own|_F / |own|_F per decision (own2 = other forecast seed: forecast
floor; noise2 = other action start noise: noise floor). "no gripper" leaves the
7th dim out. Intervals: bootstrap over SCENES (task x initial state, stratified
by task): the 3 seeds of a scene and the decisions of an episode are
correlated. `oracle` is missing where frame t+3 was never seen; `oracle_oth`
is missing in each job's first episode and where the previous episode was
shorter. Cosine = direction agreement with own."""
import json, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
REC = HERE / "records_exp2"
CONDS = ("noise2", "own2", "oracle", "real0", "oracle_oth")
eps = []
for s in (0, 1, 2):
    for d in sorted((REC / f"exp2_seed{s}").iterdir()):
        for f in sorted(d.glob("episode_*.npz")):
            eps.append(((d.name, int(f.stem.split("_")[1])), s, list(np.load(f, allow_pickle=True)["records"])))
allr = [r for *_, rr in eps for r in rr]
print(f"episodes {len(eps)}, scenes {len({e[0] for e in eps})}, decisions {len(allr)}, chunk shape {np.asarray(allr[0]['own']).shape}")
print("available:", {c: sum(c in r for r in allr) for c in ("own",) + CONDS})
print("non-finite:", {c: sum(not np.isfinite(np.asarray(r[c], float)).all() for r in allr if c in r) for c in ("own",) + CONDS})
A = lambda r, c: np.asarray(r[c], float).reshape(-1, np.asarray(r[c]).shape[-1])
def rel(a, b, ng=False):
    if ng:
        a, b = a[:, :6], b[:, :6]
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-8))
def stat(get, sel=lambda r: True):
    g = {}
    for key, _, rr in eps:
        v = [get(r) for r in rr if sel(r)]
        v = [x for x in v if x is not None]
        if v:
            g.setdefault(key, []).extend(v)
    keys = sorted(g); rng = np.random.default_rng(0)
    strata = [[k for k in keys if k[0] == t] for t in sorted({k[0] for k in keys})]
    bs = []
    S = {k: (np.sum(g[k]), len(g[k])) for k in keys}
    for _ in range(2000):
        p = [S[st[i]] for st in strata for i in rng.integers(0, len(st), len(st))]
        bs.append(sum(x for x, _ in p) / sum(n for _, n in p))
    v = np.concatenate([np.asarray(g[k], float) for k in keys])
    return v, float(v.mean()), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
print("exactly identical to own:", {c: sum(np.array_equal(A(r, c), A(r, "own")) for r in allr if c in r) for c in CONDS})
out = {}
print("\n| condition | n | rel: mean [95% CI] | median | p90 | p99 | max | no gripper: mean | median | cosine median |\n|---|---|---|---|---|---|---|---|---|---|")
for c in CONDS:
    v, m, ci = stat(lambda r: rel(A(r, c), A(r, "own")) if c in r and "own" in r else None)
    w = np.array([rel(A(r, c), A(r, "own"), True) for r in allr if c in r and "own" in r])
    cs = np.array([np.dot(A(r, c).ravel(), A(r, "own").ravel()) / (np.linalg.norm(A(r, c)) * np.linalg.norm(A(r, "own")) + 1e-8) for r in allr if c in r and "own" in r])
    out[c] = dict(n=len(v), mean=m, ci=ci, median=float(np.median(v)), p90=float(np.percentile(v, 90)), p99=float(np.percentile(v, 99)), max=float(v.max()),
                  nogrip_mean=float(w.mean()), nogrip_median=float(np.median(w)), cos_median=float(np.median(cs)))
    o = out[c]
    print(f"| {c} | {o['n']} | {100*m:.1f}% [{100*ci[0]:.1f}, {100*ci[1]:.1f}] | {100*o['median']:.1f}% | {100*o['p90']:.1f}% | {100*o['p99']:.1f}% | {100*o['max']:.0f}% | {100*o['nogrip_mean']:.1f}% | {100*o['nogrip_median']:.1f}% | {o['cos_median']:.3f} |")
print("\npaired by decision, rel(oracle) - rel(X) (positive = oracle farther from own):")
for x in ("own2", "noise2", "real0", "oracle_oth"):
    d = stat(lambda r: rel(A(r, "oracle"), A(r, "own")) - rel(A(r, x), A(r, "own")) if "oracle" in r and x in r else None)
    n = stat(lambda r: rel(A(r, "oracle"), A(r, "own"), True) - rel(A(r, x), A(r, "own"), True) if "oracle" in r and x in r else None)
    med = np.median(d[0]); out[f"oracle-{x}"] = dict(mean=d[1], ci=d[2], n=len(d[0]), nogrip_mean=n[1], nogrip_ci=n[2])
    print(f"  oracle - {x}: {100*d[1]:+.2f} pp [{100*d[2][0]:+.2f}, {100*d[2][1]:+.2f}], median {100*med:+.2f}, n={len(d[0])}; no gripper {100*n[1]:+.2f} [{100*n[2][0]:+.2f}, {100*n[2][1]:+.2f}]")
print("\nby task (rel mean / median, %):")
for t in sorted({e[0][0] for e in eps}):
    print(f"  {t}:", "; ".join(f"{c} {100*np.mean(v):.1f}/{100*np.median(v):.1f}" for c in CONDS
          for v in [[rel(A(r, c), A(r, 'own')) for k, _, rr in eps if k[0] == t for r in rr if c in r]]))
print("\nby decision index (rel mean, %):", " ".join(CONDS))
for lo, hi in ((0, 1), (1, 5), (5, 10), (10, 20), (20, 40)):
    print(f"  {lo}-{hi-1}:", " ".join(f"{100*np.mean([rel(A(r, c), A(r, 'own')) for r in allr if lo <= r['k'] < hi and c in r] or [np.nan]):.1f}" for c in CONDS))
(HERE / "exp2_oracle_summary.json").write_text(json.dumps(out, indent=1))
