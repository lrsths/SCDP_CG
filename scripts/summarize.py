"""Summarize a deploy.sh run: iterations and CG seconds relative to plain CG, on the
instances where naive and every arm certify the same LP value.
    python3 scripts/summarize.py results/stock"""
import glob, json, os, sys
import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "results/stock"
arms = {}
for d in sorted(glob.glob(os.path.join(root, "*", "shards"))):
    arm = os.path.basename(os.path.dirname(d))
    for f in glob.glob(os.path.join(d, "*.json")):
        j = json.load(open(f))
        for _m, r in j["methods"].items():
            arms.setdefault(arm, {})[j["instance"]] = r
if "naive" not in arms:
    sys.exit(f"no naive arm under {root}")
nv = arms["naive"]
same = lambda a, b: a["cert"] and b["cert"] and abs(a["lp"] - b["lp"]) <= 1e-6 * max(1, abs(b["lp"]))
I = sorted(i for i in nv if all(i in A and same(A[i], nv[i]) for A in arms.values()))
t = lambda r: max(float(r.get("cg_secs", 0.0)), 1e-3)
geo = lambda x: float(np.exp(np.mean(np.log(x))))
print(f"{root}: {len(I)} instances certified at the same LP by every arm "
      f"(naive: {sum(nv[i]['iters'] for i in I)} iterations, {sum(t(nv[i]) for i in I):.1f} CG s)")
print(f"{'arm':8s} {'it sum':>8s} {'it geo':>8s} {'CG s sum':>9s} {'CG s geo':>9s}  faster than naive")
for arm, A in arms.items():
    it = [A[i]["iters"] / nv[i]["iters"] for i in I]
    ts = [t(A[i]) / t(nv[i]) for i in I]
    print(f"{arm:8s} {sum(A[i]['iters'] for i in I) / sum(nv[i]['iters'] for i in I):8.3f} {geo(it):8.3f} "
          f"{sum(t(A[i]) for i in I) / sum(t(nv[i]) for i in I):9.3f} {geo(ts):9.3f}  "
          f"{sum(x < 1 for x in ts)}/{len(I)}")
