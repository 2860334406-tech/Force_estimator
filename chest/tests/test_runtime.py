import json
import unittest
from pathlib import Path

import numpy as np
import torch
from g1_chest_estimator import ChestEstimator

C = Path(__file__).resolve().parents[1]
WEIGHT = C / "weights/g1_chest_native8_20261204.pt"
FIX = C / "fixtures/c_chest_push.npz"


class ChestRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        with np.load(FIX, allow_pickle=False) as data:
            cls.x = torch.from_numpy(data["packets_5ms"])
            cls.ref = torch.from_numpy(data["estimated_8d"])
        cls.offset = json.loads(FIX.with_suffix(".json").read_text())["comparison_begin_index"]

    def test_real_trajectory_parity(self):
        net = ChestEstimator(WEIGHT)
        self.assertFalse(net.tcn.training or net.head.training)
        self.assertFalse(any(p.requires_grad for p in list(net.tcn.parameters()) + list(net.head.parameters())))
        self.assertTrue(torch.equal(net.actor_input(torch.zeros(1, 96)), torch.zeros(1, 128)))
        y = torch.stack([net.step(pkt[None])[0] for pkt in self.x])
        archive = self.ref[self.offset:]
        predict = y[self.offset:]
        self.assertGreater(int(archive[:, 0].sum()), 0)
        self.assertTrue(torch.equal(archive[:, 0], predict[:, 0]))
        torch.testing.assert_close(predict, archive, rtol=1e-4, atol=1e-5)
        obs = torch.linspace(-1, 1, 96)[None]
        seq = net.actor_input(obs)
        self.assertEqual(tuple(seq.shape), (1, 128))
        torch.testing.assert_close(seq[:, :96], obs, atol=0, rtol=0)
        torch.testing.assert_close(seq[0, 96:].reshape(4, 8), y[-4:], atol=0, rtol=0)

    def test_partial_reset(self):
        batch = ChestEstimator(WEIGHT, batch_size=2)
        one = ChestEstimator(WEIGHT)
        for packet in self.x[:25]:
            x = packet[None].expand(2, -1, -1)
            out = batch.step(x)
            reference = one.step(packet[None])
            torch.testing.assert_close(out[0], reference[0], atol=1e-5, rtol=1e-4)
        packet = self.x[25]
        p = batch.step(packet[None].expand(2, -1, -1), [True, False])
        self.assertFalse(p[0].any())
        self.assertFalse(batch.history[0].any())
        self.assertFalse(batch.head_state[0].any())
        self.assertFalse(batch.actor_history[0].any())
        torch.testing.assert_close(p[1], one.step(packet[None])[0], atol=1e-5, rtol=1e-4)

    def test_wrong_proprioception_shape(self):
        net = ChestEstimator(WEIGHT)
        with self.assertRaises(ValueError):
            net.step(torch.zeros(1, 20, 139))
        with self.assertRaises(ValueError):
            net.step(torch.zeros(1, 4, 139))


if __name__ == "__main__":
    unittest.main()
