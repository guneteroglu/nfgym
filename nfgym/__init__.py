"""NF-Gym: an offline reinforcement learning benchmark for EEG neurofeedback.

Public surface:

    from nfgym import Config, NeurofeedbackEnv, run_all
"""

from .config import ActionSpec, Config, StateSpec, decode_state, encode_state
from .env import NeurofeedbackEnv, collect_trajectories
from .experiments import exp_bandit_gap, exp_frd, exp_proxy_drift, run_all
from .frd import ReturnDecomposer, evaluate_recovery
from .solvers import backward_induction, myopic_policy, regret_table, solve, true_return

__version__ = "0.1.0"

__all__ = [
    "ActionSpec",
    "Config",
    "StateSpec",
    "NeurofeedbackEnv",
    "ReturnDecomposer",
    "backward_induction",
    "collect_trajectories",
    "decode_state",
    "encode_state",
    "evaluate_recovery",
    "exp_bandit_gap",
    "exp_frd",
    "exp_proxy_drift",
    "myopic_policy",
    "regret_table",
    "run_all",
    "solve",
    "true_return",
]
