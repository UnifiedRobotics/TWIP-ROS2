"""Runs the trained Twip skrl PPO policy from its checkpoint using plain torch (no skrl).

Mirrors ~/Projects/Twip/scripts/isaacsim/include/policy.py's `TwipPolicy`, but rebuilds the
network directly from the checkpoint's state dict instead of through skrl's model
instantiators:

    obs -> RunningStandardScaler (clip((x - mean) / (sqrt(var) + eps), +-5))
        -> [Linear -> ELU] x N (sizes read from `net_container.<i>.weight`)
        -> policy_layer (Linear)  ->  mean action (deterministic)

Layer activations are ELU, as in agents/skrl_ppo_cfg.yaml. test/verify_policy_parity.py checks
this against the skrl-based original.
"""

from __future__ import annotations

import re

import numpy as np
import torch
from torch import nn

_SCALER_EPSILON = 1e-8
_SCALER_CLIP = 5.0


class TwipPolicy:
    def __init__(self, checkpoint: str, device: str = "cpu"):
        # weights_only=True: the checkpoint holds only tensors/dicts, so no pickled skrl
        # classes (and no skrl install) are needed.
        ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
        state = ckpt["policy"]
        scaler = ckpt["observation_preprocessor"]

        layer_idx = sorted(
            int(m.group(1)) for k in state if (m := re.fullmatch(r"net_container\.(\d+)\.weight", k))
        )
        if not layer_idx:
            raise ValueError(f"No net_container.<i>.weight entries in policy state dict of {checkpoint}")

        modules: list[nn.Module] = []
        for i in layer_idx:
            w = state[f"net_container.{i}.weight"]
            layer = nn.Linear(w.shape[1], w.shape[0])
            layer.weight.data.copy_(w)
            layer.bias.data.copy_(state[f"net_container.{i}.bias"])
            modules += [layer, nn.ELU()]
        head_w = state["policy_layer.weight"]
        head = nn.Linear(head_w.shape[1], head_w.shape[0])
        head.weight.data.copy_(head_w)
        head.bias.data.copy_(state["policy_layer.bias"])
        modules.append(head)

        self._net = nn.Sequential(*modules).to(device).eval()
        self._mean = scaler["running_mean"].to(device).float()
        self._std = torch.sqrt(scaler["running_variance"].to(device).float())
        self._device = device

        self.obs_dim = int(self._mean.shape[0])
        self.action_dim = int(head_w.shape[0])
        if int(state["net_container.0.weight"].shape[1]) != self.obs_dim:
            raise ValueError("Observation scaler size does not match the first layer's input size")

    @torch.inference_mode()
    def act(self, obs: np.ndarray) -> np.ndarray:
        """obs: raw (un-normalised) observation, shape (obs_dim,). Returns the deterministic
        (mean) action, shape (action_dim,)."""
        x = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self._device).unsqueeze(0)
        x = torch.clamp((x - self._mean) / (self._std + _SCALER_EPSILON), -_SCALER_CLIP, _SCALER_CLIP)
        return self._net(x)[0].cpu().numpy()
