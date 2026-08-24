"""Re-run of Tables IV and V: 11-seed factor credit and the identifiability control."""
import numpy as np
from nfgym.config import Config
from nfgym.dynamics import build_kernel
from nfgym.env import collect_trajectories
from nfgym.frd import ReturnDecomposer, return_r2, evaluate_recovery

cfg = Config(); P = build_kernel(cfg)
SEEDS = range(1, 12); N = 1600
FACTORS = ["region", "band", "direction", "intensity"]
cred = {f: [] for f in FACTORS}
r2 = {"state_only_no_h": [], "state_only_h": [], "frd_no_h": []}
per_step = []
for s in SEEDS:
    tr = collect_trajectories(cfg, n_episodes=N, seed=s, P=P)
    te = collect_trajectories(cfg, n_episodes=200, seed=9999, P=P)
    m = ReturnDecomposer(cfg, factored=True).fit(tr, seed=s)
    st = tr["states"].reshape(-1, tr["states"].shape[-1])
    for f in FACTORS:
        cred[f].append(np.asarray(m.factor_credit(st, f)))
    r2["frd_no_h"].append(return_r2(m, te))
    per_step.append(evaluate_recovery(cfg, m, te, P)["r2"])
    for key, oh in (("state_only_no_h", False), ("state_only_h", True)):
        mm = ReturnDecomposer(cfg, factored=True, action_aware=False, observe_hit=oh).fit(tr, seed=s)
        r2[key].append(return_r2(mm, te))

print("TABLE IV  (mean over 11 seeds, sd in parens)")
for f in FACTORS:
    A = np.stack(cred[f]); mu, sd = A.mean(0), A.std(0)
    print(f"  {f:<10}" + "  ".join(f"{a:+.4f}({b:.4f})" for a, b in zip(mu, sd)) + f"   peak={int(mu.argmax())}")
print("TABLE V")
for k in ("state_only_no_h", "state_only_h", "frd_no_h"):
    v = np.array(r2[k]); print(f"  {k:<18}{v.mean():.4f} ({v.std():.4f})")
print(f"  per-step recovery R2  {np.mean(per_step):.4f}")
