"""EXP-069 teacher and causal head for the original contact packet."""
import torch
from torch import nn
import torch.nn.functional as F


class T1(nn.Module):
    def __init__(self, weight_n):
        super().__init__()
        self.register_buffer('scale', torch.tensor([1., .5 / weight_n, 1., 1., 1., .2, .2, .2]))
        self.linear = nn.Linear(8, 16)
        self.net = nn.Sequential(nn.Linear(8, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 16))

    def forward(self, packet):
        x = packet / self.scale
        return self.linear(x) + self.net(x)


class ForceHead(nn.Module):
    def __init__(self, weight_n, clip):
        super().__init__()
        self.weight_n = weight_n
        self.clip = clip
        self.linear = nn.Linear(16, 10)
        self.net = nn.Sequential(nn.Linear(16, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 10))
        self.history = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 10))
        nn.init.zeros_(self.history[-1].weight)
        nn.init.zeros_(self.history[-1].bias)

    def raw(self, latent):
        windows = F.pad(latent, (0, 0, 3, 0)).unfold(1, 4, 1).transpose(-1, -2)
        past = self.history(windows.reshape(*latent.shape[:2], 64))
        if self.training:
            past = past * (torch.rand((len(latent), 1, 1), device=latent.device) > .15)
        return self.linear(latent) + self.net(latent) + .2 * past

    @staticmethod
    def gate(logit, straight_through):
        binary = (logit > 0).to(logit.dtype)
        probability = logit.sigmoid()
        return binary + (probability - probability.detach()) if straight_through else binary

    def amplitude_n(self, raw):
        return F.softplus(raw) * .5

    def decode(self, raw, straight_through=False):
        active = self.gate(raw[..., 0], straight_through)
        geometry_valid = self.gate(raw[..., 8], straight_through)
        carrying_load = self.gate(raw[..., 9], straight_through)
        normal = (self.amplitude_n(raw[..., 1]) / self.weight_n).clamp_max(self.clip)
        direction = F.normalize(raw[..., 2:5], dim=-1, eps=1e-7)
        geometry = torch.cat((direction, raw[..., 5:8] * .2), dim=-1)
        return torch.cat((active[..., None], (normal * active * carrying_load)[..., None],
                         geometry * (active * geometry_valid)[..., None]), dim=-1)

    def forward(self, latent):
        return self.decode(self.raw(latent))

    def step(self, latent, state, reset=None):
        if reset is not None:
            state = state * ~reset[:, None, None]
        history = torch.cat((state, latent[:, None]), dim=1)
        y, state = self(history)[:, -1], history[:, 1:]
        if reset is not None:
            y, state = y * ~reset[:, None], state * ~reset[:, None, None]
        return y, state
