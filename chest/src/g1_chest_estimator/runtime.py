"""Online state for the G1 chest estimator. Only packet history is stateful."""
from hashlib import file_digest
from pathlib import Path

import torch

from .model import DirectTCN
from .native8_model import ForceHead

CHECKPOINT_SHA256 = "9d2b07c451876d6cfc62a1b69df540f6415543fd9606fc796722d998c359cfad"


class ChestEstimator:
    """Append four completed 5 ms features, return the newest 20 ms native 8D."""

    def __init__(self, checkpoint, batch_size=1, device="cpu"):
        checkpoint = Path(checkpoint)
        with checkpoint.open("rb") as inp:
            if file_digest(inp, "sha256").hexdigest() != CHECKPOINT_SHA256:
                raise ValueError("Checkpoint is not the released chest native-8D checkpoint")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        self.device = torch.device(device)
        m = torch.load(checkpoint, map_location=self.device, weights_only=True)
        cfg, s = m["conf"], m["tcn_state"]
        self.weight_N = float(cfg["weight_N"])
        self.tcn = DirectTCN(
            *(s[k] for k in ("core_mean", "core_scale", "ext_mean", "ext_scale"))
        ).eval().to(self.device).requires_grad_(False)
        self.tcn.load_state_dict(s, strict=True)
        self.head = ForceHead(
            cfg["force_gate_N"] / self.weight_N, cfg["clip"]
        ).eval().to(self.device).requires_grad_(False)
        self.head.load_state_dict(m["head_state"], strict=True)
        self.history = torch.zeros((batch_size, 20, 139), dtype=torch.float32, device=self.device)
        self.head_state = self.history.new_zeros((batch_size, 3, 16))
        self.actor_history = self.history.new_zeros((batch_size, 4, 8))

    def _mask(self, lanes):
        mask = torch.as_tensor(lanes, dtype=torch.bool, device=self.device)
        if tuple(mask.shape) != (self.batch_size,):
            raise ValueError(f"Lane mask must have shape [{self.batch_size}]")
        return mask

    @torch.inference_mode()
    def reset(self, lanes=None):
        """Clear all lanes, or clear an explicit boolean mask of reset lanes."""
        lanes = (
            torch.ones(self.batch_size, dtype=torch.bool, device=self.device)
            if lanes is None else self._mask(lanes)
        )
        self.history[lanes] = 0
        self.head_state[lanes] = 0
        self.actor_history[lanes] = 0

    @torch.inference_mode()
    def step(self, packet, terminal=None):
        """packet [B,4,139], chronological. terminal [B] skips/reset those lanes."""
        x = torch.as_tensor(packet, dtype=torch.float32, device=self.device)
        if tuple(x.shape) != (self.batch_size, 4, 139):
            raise ValueError(f"packet must have shape [{self.batch_size},4,139]")
        done = self._mask(terminal) if terminal is not None else x.new_zeros(
            (self.batch_size,), dtype=torch.bool
        )
        live = ~done
        if not torch.isfinite(x[live]).all():
            raise ValueError("Non-finite feature packet")
        if not (x[live, :, 138] == 1.0).all():
            raise ValueError("Each live tick requires four valid completed 5 ms samples")
        x = torch.where(done[:, None, None], torch.zeros_like(x), x)
        self.history = torch.cat((self.history[:, 4:], x), dim=1)
        self.history[done] = 0
        z = self.tcn(self.history)
        y, self.head_state = self.head.step(z, self.head_state, reset=done)
        self.actor_history = torch.cat((self.actor_history[:, 1:], y[:, None, :]), dim=1)
        self.actor_history[done] = 0
        return y

    @torch.inference_mode()
    def actor_input(self, body_observation):
        """Append four 8D slots, oldest to newest, to the unmodified 96D observation."""
        x = torch.as_tensor(body_observation, dtype=torch.float32, device=self.device)
        if tuple(x.shape) != (self.batch_size, 96):
            raise ValueError(f"Actor body observation must have shape [{self.batch_size},96]")
        return torch.cat((x, self.actor_history.flatten(1)), dim=-1)
