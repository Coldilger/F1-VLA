"""Point 10: per-task success of every closed-loop run under a SimplerEnv results
root. A run is the save-tag directory '<Task>-v0_<tag>' (or any directory whose
name starts with a known task); outcomes come from the evaluator's video names.
Prints tag -> per task k/n, total. Used for F1-VLA and mimic-video.

    python by_task.py RESULTS_ROOT OUT.json
"""
import json, re, sys, pathlib
from collections import defaultdict
NAME = re.compile(r"^(success|failure)_obj_episode_(\d+)(_.*)?\.mp4$")
TASKS = ("PutCarrotOnPlateInScene", "PutSpoonOnTableClothInScene", "StackGreenCubeOnYellowCubeBakedTexInScene", "PutEggplantInBasketScene")
root = pathlib.Path(sys.argv[1])
res = defaultdict(dict)
for mp4 in root.rglob("*.mp4"):
    m = NAME.match(mp4.name)
    if not m:
        continue
    for p in mp4.parents:
        t = next((t for t in TASKS if p.name.startswith(t)), None)
        if t and p.name != t and "_" in p.name:
            tag = p.name[len(t):].lstrip("-v0").lstrip("_")
            res[tag][(t, int(m.group(2)))] = m.group(1) == "success"
            break
out = {}
for tag in sorted(res):
    d = res[tag]; row = {}
    for t in TASKS:
        v = [s for (tt, _), s in d.items() if tt == t]
        row[t] = [sum(v), len(v)]
    out[tag] = row
    print(f"{tag:60s} " + " ".join(f"{k:3d}/{n:<3d}" for k, n in row.values()) + f"  | {sum(r[0] for r in row.values())}/{sum(r[1] for r in row.values())}")
json.dump(out, open(sys.argv[2], "w"), indent=0)
# per-episode outcomes for paired per-task statistics (per_task_stats.py)
json.dump({tag: [[t, ep, int(ok)] for (t, ep), ok in sorted(d.items())] for tag, d in res.items()},
          open(sys.argv[2].replace(".json", "_episodes.json"), "w"))
