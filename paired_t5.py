"""Paired test for the Table V ablation gap.

Table V reports FRD trajectory-return R2 = 0.9912 against a state-only model with
the hit feature at 0.9865.  The gap is 0.0047 and the reported sds are training-set
sds on a shared fixed test set, so they do not license a significance statement.
Since all three models are fitted on the *same* dataset at each seed, the correct
test is paired.  Writes per-seed values to JSONL so the run is resumable; the
shell is killed at ~45 s.
"""
import json, os, sys, time
import numpy as np
from nfgym.config import Config
from nfgym.dynamics import build_kernel
from nfgym.env import collect_trajectories
from nfgym.frd import ReturnDecomposer, return_r2

OUT = "t5_paired.jsonl"
SEEDS = tuple(range(1, 12))
N = 1600
BUDGET = float(sys.argv[1]) if len(sys.argv) > 1 else 35.0

done = set()
if os.path.exists(OUT):
    for line in open(OUT):
        r = json.loads(line)
        done.add(r["seed"])

cfg = Config()
P = build_kernel(cfg)
t0 = time.time()
for s in SEEDS:
    if s in done:
        continue
    if time.time() - t0 > BUDGET:
        print(f"PARTIAL {len(done)}/{len(SEEDS)}")
        sys.exit(0)
    tr = collect_trajectories(cfg, n_episodes=N, seed=s, P=P)
    te = collect_trajectories(cfg, n_episodes=200, seed=9999, P=P)
    rec = {"seed": s}
    m = ReturnDecomposer(cfg, factored=True).fit(tr, seed=s)
    rec["frd"] = return_r2(m, te)
    for key, oh in (("state_only_no_h", False), ("state_only_h", True)):
        mm = ReturnDecomposer(cfg, factored=True, action_aware=False,
                              observe_hit=oh).fit(tr, seed=s)
        rec[key] = return_r2(mm, te)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    done.add(s)
print(f"COMPLETE {len(done)}/{len(SEEDS)}")
