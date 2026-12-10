"""Deterministic inference for the released EXP-022 chest-push Actor."""

from pathlib import Path

import torch
from torch import nn


class Exp022Actor(nn.Module):
    """Use the original checkpoint's Actor MLP and observation statistics."""

    def __init__(self, checkpoint=None):
        super().__init__()
        path = Path(checkpoint) if checkpoint is not None else Path(__file__).with_name("policy.pt")
        state = torch.load(path, map_location="cpu", weights_only=True)["actor_state_dict"]
        self.register_buffer("obs_mean", state["obs_normalizer._mean"])
        self.register_buffer("obs_std", state["obs_normalizer._std"])
        self.mlp = nn.Sequential(
            nn.Linear(128, 512),
            nn.ELU(),
            nn.Linear(512, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, 29),
        )
        self.mlp.load_state_dict(
            {key.removeprefix("mlp."): value for key, value in state.items() if key.startswith("mlp.")},
            strict=True,
        )
        self.eval().requires_grad_(False)

    def forward(self, obs):
        if obs.ndim != 2 or obs.shape[-1] != 128:
            raise ValueError("EXP-022 expects Actor observations with shape [B,128]")
        # Match rsl_rl's saved EmpiricalNormalization and deterministic Gaussian output.
        return self.mlp((obs - self.obs_mean) / (self.obs_std + 1e-2))
