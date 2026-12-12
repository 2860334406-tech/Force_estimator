"""V2-F with the adapted continuous readout and a single shared backbone."""
from hashlib import file_digest
from pathlib import Path

import torch

from g1_shoulder_estimator.heads import BallForceHead, RouteHead, CLIP, WEIGHT_N
from g1_shoulder_estimator.tcn import load_ball_tcn16

CHECKPOINT_SHA256 = "750e0eb84087c15ff11042fa48b2a16a46cce96df7b2f70adfae904b414111c0"


class FusedEstimator:
    """One stateful stream per batch lane. Supply completed 5 ms substeps in time order."""

    weight_N = WEIGHT_N

    def __init__(self, checkpoint: Path | str, batch_size: int = 1, device="cpu"):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        with Path(checkpoint).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
                raise ValueError("Expected the released V2-F-head.pt checkpoint")
        self.tcn, state = load_ball_tcn16(checkpoint, device)
        self.head = BallForceHead(WEIGHT_N, CLIP).to(device).eval().requires_grad_(False)
        self.route_head = RouteHead().to(device).eval().requires_grad_(False)
        self.head.load_state_dict(state["head_state"], strict=True)
        self.route_head.load_state_dict(state["route_head_state"], strict=True)
        self.sensor = torch.zeros(batch_size, 48, 139, device=device, dtype=torch.float32)
        self.latent_memory = self.sensor.new_zeros(batch_size, 3, 16)
        self.force_history = self.sensor.new_zeros(batch_size, 4, 8)
        self.route = self.sensor.new_zeros(batch_size, 2)

    def _mask(self, mask):
        mask = torch.as_tensor(mask, device=self.sensor.device)
        if mask.shape != (len(self.sensor),) or mask.dtype != torch.bool:
            raise ValueError("Expected a boolean mask of shape [B]")
        return mask

    @torch.inference_mode()
    def reset(self, mask=None):
        """Clear history for the selected lanes, or for the whole batch."""
        lanes = slice(None) if mask is None else self._mask(mask)
        for state in (self.sensor, self.latent_memory, self.force_history, self.route):
            state[lanes] = 0

    @torch.inference_mode()
    def step(self, packet, terminal=None):
        """Consume [B,4,139], return [B,10]. Terminal lanes are cleared and return zeros."""
        packet = torch.as_tensor(packet, device=self.sensor.device, dtype=self.sensor.dtype)
        if packet.shape != (len(self.sensor), 4, 139):
            raise ValueError("Expected [B,4,139] body features")
        if terminal is not None:
            terminal = self._mask(terminal)
        self.sensor = torch.cat((self.sensor[:, 4:], packet), dim=1)
        latent = self.tcn(self.sensor)
        force, self.latent_memory = self.head.step(latent, self.latent_memory)
        self.route = self.route_head.decode(self.route_head(latent))
        self.force_history = torch.cat((self.force_history[:, 1:], force[:, None]), dim=1)
        if terminal is not None:
            self.reset(terminal)
        return torch.cat((self.force_history[:, -1], self.route), dim=1)

    @torch.inference_mode()
    def actor_input(self, body96, *, with_route=False):
        """Construct EXP-022 [B,128] or EXP-079 [B,130] before policy normalization."""
        body = torch.as_tensor(body96, device=self.sensor.device, dtype=self.sensor.dtype)
        if body.shape != (len(self.sensor), 96):
            raise ValueError("Expected the original Actor body observation [B,96]")
        parts = [body, self.force_history.flatten(1)]
        if with_route:
            parts.append(self.route)
        return torch.cat(parts, dim=1)
