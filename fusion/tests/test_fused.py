import unittest
from pathlib import Path

import numpy as np
import torch

from g1_fused_estimator import FusedEstimator

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights/V2-F-head.pt"


class FusedRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        with np.load(ROOT / "fixtures/chest_shoulders.npz") as fixture:
            cls.packets = torch.from_numpy(fixture["body_5ms"])
            cls.expected = torch.from_numpy(fixture["expected10"])

    def test_reference_and_actor_layout(self):
        model = FusedEstimator(WEIGHTS, batch_size=3)
        y = torch.stack([model.step(x) for x in self.packets.unbind(1)], dim=1)
        torch.testing.assert_close(y[:, 14:], self.expected, atol=2e-5, rtol=1e-4)
        self.assertTrue(torch.equal(y[:, 14:, [0, 8, 9]], self.expected[..., [0, 8, 9]]))
        body = torch.arange(288, dtype=torch.float32).reshape(3, 96)
        chest = model.actor_input(body)
        shoulder = model.actor_input(body, with_route=True)
        self.assertEqual(chest.shape, (3, 128))
        self.assertEqual(shoulder.shape, (3, 130))
        self.assertTrue(torch.equal(shoulder[:, :128], chest))
        self.assertTrue(torch.equal(chest[:, :96], body))
        self.assertTrue(torch.equal(chest[:, 96:], y[:, -4:, :8].flatten(1)))
        self.assertTrue(torch.equal(shoulder[:, 128:], y[:, -1, 8:]))

    def test_independent_reset(self):
        model = FusedEstimator(WEIGHTS, batch_size=3)
        for packet in self.packets[:, :30].unbind(1):
            model.step(packet)
        out = model.step(self.packets[:, 30], terminal=[True, False, False])
        self.assertFalse(out[0].any())
        torch.testing.assert_close(out[1:], self.expected[1:, 16], atol=2e-5, rtol=1e-4)
        cold = FusedEstimator(WEIGHTS)
        for packet in self.packets[:, 31:47].unbind(1):
            torch.testing.assert_close(model.step(packet)[:1], cold.step(packet[:1]), atol=2e-5, rtol=1e-4)
        model.reset()
        self.assertFalse(model.actor_input(torch.zeros(3, 96), with_route=True).any())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            FusedEstimator(ROOT / "pyproject.toml")
        model = FusedEstimator(WEIGHTS)
        with self.assertRaises(ValueError):
            model.step(self.packets[:, 0])
        with self.assertRaises(ValueError):
            model.step(self.packets[:1, 0], terminal=[1])
        self.assertFalse(model.sensor.any())
        with self.assertRaises(ValueError):
            model.actor_input(torch.zeros(1, 128))
