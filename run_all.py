"""Run the full NF-Gym experiment suite.

    python run_all.py            # all three experiments, CSV into ./results
    python run_all.py --quick    # smaller sweeps, for a first smoke test
"""

from __future__ import annotations

import argparse
import time

from nfgym.config import Config
from nfgym.experiments import exp_bandit_gap, exp_frd, exp_proxy_drift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = Config(seed=args.seed)
    if args.horizon:
        cfg = cfg.replace(horizon=args.horizon)

    t0 = time.time()
    if args.quick:
        exp_proxy_drift(cfg, sessions=range(0, 21, 5))
        exp_bandit_gap(cfg, etas=(0.0, 0.4, 0.8, 0.95))
        exp_frd(cfg, sizes=(100, 400), seed=args.seed)
    else:
        exp_proxy_drift(cfg)
        exp_bandit_gap(cfg)
        exp_frd(cfg, seed=args.seed)
    print(f"\ntotal wall clock: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
