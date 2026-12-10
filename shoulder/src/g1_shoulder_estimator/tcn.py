"""Causal 5 ms proprioception to ball-push T1 latent."""
import torch
from torch import nn
import torch.nn.functional as F

from .preprocessing import Block, pre


class BallTCN16(nn.Module):
    def __init__(self, ticks, core_center, core_scale, ext_center, ext_scale, target_center, target_scale):
        super().__init__()
        self.ticks = ticks
        for k, v in (('core_center', core_center), ('core_scale', core_scale),
                     ('ext_center', ext_center), ('ext_scale', ext_scale),
                     ('target_center', target_center), ('target_scale', target_scale)):
            self.register_buffer(k, v.clone())
        self.project = nn.Conv1d(210, 64, 1)
        self.blocks = nn.Sequential(*(Block(64, dilation) for dilation in (1, 2, 4, 8, 16)))
        self.readout = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 16))
        nn.init.zeros_(self.readout[-1].bias)

    def assemble(self, window):
        if window.ndim != 3 or window.shape[1:] != (self.ticks*4, 139):
            raise ValueError(f'Expected [batch, {self.ticks*4}, 139] chronological samples')
        v, c, e, gap, dg = pre(window)
        keep = v[..., None]
        pos = torch.asinh((c-self.core_center)/self.core_scale).clamp(-6., 6.)*keep
        ext = torch.asinh((e-self.ext_center)/self.ext_scale).clamp(-6., 6.)*keep
        pos[:, 0, 64:128] = 0.
        return torch.cat((pos, keep, ext, torch.tanh(gap/.03)*keep, torch.tanh(dg/.008)), -1)

    def temporal(self, inputs):
        point = F.silu(self.project(inputs.transpose(1, 2).contiguous()))
        return point, self.blocks(point)

    def forward(self, window):
        point, history = self.temporal(self.assemble(window))
        # Keep current-20-ms proprioceptive evidence available alongside TCN history.
        short = point[:, :, -4:].mean(-1)
        prediction = self.readout(torch.cat((history[:, :, -1], short), dim=-1))
        return self.target_center + self.target_scale*prediction


def load_ball_tcn16(path, device='cpu'):
    weights = torch.load(path, map_location=device, weights_only=True)
    state = weights['tcn_state']
    names = ('core_center', 'core_scale', 'ext_center', 'ext_scale', 'target_center', 'target_scale')
    model = BallTCN16(weights['history_control_ticks'], *(state[k] for k in names)).to(device)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False), weights
