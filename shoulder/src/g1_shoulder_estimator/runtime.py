"""Streaming EXP-079 shoulder estimation and Actor observation assembly."""
from pathlib import Path

import torch

from .heads import BallForceHead, RouteHead, CLIP, WEIGHT_N
from .tcn import load_ball_tcn16

ACTOR_SHA256 = 'a0e10956789a90fa293d3f998868f242d5388cd03d655b544b0c0bd7be8f164e'
ESTIMATOR_SHA256 = 'ba1be9bbbfc23582cfa1db0dbb4de9be8717b0abc3b475e43734dce15b549bf8'


class ShoulderEstimator:
    """Call step after each group of four completed, chronological 5 ms samples."""

    def __init__(self, checkpoint: Path | str, batch_size: int = 1, device='cpu'):
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.tcn, meta = load_ball_tcn16(checkpoint, device)
        fields = ('actor_sha256','speeds_m_s','sphere_mass_kg','clock_s',
                  'latent_width','weight_N','clip','history_control_ticks')
        if tuple(meta[key] for key in fields) != (
                ACTOR_SHA256, [.12,.15], 1., [.005,.02], 16, WEIGHT_N, CLIP, 12):
            raise ValueError('Incompatible EXP-079 estimator checkpoint')
        self.head = BallForceHead(WEIGHT_N, CLIP).to(device).eval().requires_grad_(False)
        self.route_head = RouteHead().to(device).eval().requires_grad_(False)
        self.head.load_state_dict(meta['head_state'], strict=True)
        self.route_head.load_state_dict(meta['route_head_state'], strict=True)
        self.sensor = torch.zeros(batch_size, 48, 139, device=device)
        self.latent_memory = self.sensor.new_zeros(batch_size, 3, 16)
        self.force_history = self.sensor.new_zeros(batch_size, 4, 8)
        self.route = self.sensor.new_zeros(batch_size, 2)

    def _mask(self, mask):
        mask = torch.as_tensor(mask, device=self.sensor.device)
        if mask.shape != (len(self.sensor),) or mask.dtype != torch.bool:
            raise ValueError('Expected a bool mask of shape [B]')
        return mask

    @torch.inference_mode()
    def reset(self, mask=None):
        """Clear event history for all samples, or only masked lanes."""
        if mask is None:
            for x in (self.sensor,self.latent_memory,self.force_history,self.route):
                x.zero_()
        else:
            mask = self._mask(mask)
            for x in (self.sensor,self.latent_memory,self.force_history,self.route):
                x[mask] = 0.

    @torch.inference_mode()
    def step(self, body_5ms, terminal=None):
        """Return [B,10] = native force [B,8] and mirror route [B,2]."""
        x = torch.as_tensor(body_5ms, device=self.sensor.device, dtype=self.sensor.dtype)
        b = len(self.sensor)
        if x.shape != (b,4,139):
            raise ValueError('Expected chronological [B,4,139] body features')
        if terminal is None:
            terminal = torch.zeros(b, dtype=torch.bool, device=x.device)
        terminal = self._mask(terminal)
        self.sensor = torch.cat((self.sensor[:,4:], x), dim=1)
        self.sensor.masked_fill_(terminal[:,None,None],0.)
        latent = self.tcn(self.sensor)
        force, self.latent_memory = self.head.step(latent, self.latent_memory, reset=terminal)
        bits = self.route_head.decode(self.route_head(latent)).masked_fill(terminal[:,None],0.)
        self.force_history = torch.cat((self.force_history[:,1:], force[:,None,:]), dim=1)
        self.force_history[terminal] = 0.
        self.route = bits
        return torch.cat((force,bits), dim=-1)

    @torch.inference_mode()
    def actor_input(self, actor_body96):
        """Join unnormalized original-policy body observation, force history and route."""
        body = torch.as_tensor(actor_body96, device=self.sensor.device, dtype=self.sensor.dtype)
        if body.shape != (len(self.sensor),96):
            raise ValueError('Expected original EXP-079 Actor body observation [B,96]')
        return torch.cat((body,self.force_history.flatten(1),self.route), dim=-1)
