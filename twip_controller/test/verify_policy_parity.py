"""Checks twip_controller.policy.TwipPolicy (torch only) against the skrl-based original,
scripts/isaacsim/include/policy.py, on random observations (including out-of-range values that
exercise the scaler's +-5 clamp).

Run with the Isaac Lab python (has torch + skrl):
    ~/IsaacLab/env_isaaclab/bin/python test/verify_policy_parity.py [checkpoint.pt]

The checkpoint defaults to policy/best_agent.pt in this package's source tree.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.expanduser("~/Projects/Twip/scripts/isaacsim/include"))

from policy import TwipPolicy as SkrlPolicy  # noqa: E402  (the original)
from twip_controller.policy import TwipPolicy  # noqa: E402

REPO = os.path.expanduser("~/Projects/Twip")
checkpoint = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(HERE), "policy", "best_agent.pt")

mine = TwipPolicy(checkpoint)
ref = SkrlPolicy(
    agent_cfg_path=os.path.join(REPO, "source/Twip/Twip/tasks/manager_based/twip/agents/skrl_ppo_cfg.yaml"),
    checkpoint=checkpoint,
    logs_root=os.path.join(REPO, "logs/skrl/twip"),
    obs_dim=mine.obs_dim,
)

rng = np.random.default_rng(0)
worst = 0.0
for i in range(500):
    scale = 1.0 if i < 250 else 50.0  # second half: far outside the training distribution
    obs = (rng.normal(0, 1, mine.obs_dim) * scale).astype(np.float32)
    a_ref = ref.act(torch.tensor(obs)[None])[0].numpy()
    a_mine = mine.act(obs)
    worst = max(worst, float(np.abs(a_ref - a_mine).max()))

print(f"obs_dim={mine.obs_dim} action_dim={mine.action_dim}  max|action diff| over 500 obs = {worst:.2e}")
sys.exit(0 if worst < 1e-5 else 1)
