from pathlib import Path
import unittest

import numpy as np
import torch

from g1_shoulder_estimator import ShoulderEstimator

ROOT=Path(__file__).resolve().parents[1]
WEIGHT=ROOT/'weights'/'g1_shoulder_exp079.pt'
torch.set_num_threads(2)


class RuntimeTest(unittest.TestCase):
    def test_recorded_gpu_fixture_on_cpu(self):
        est=ShoulderEstimator(WEIGHT)
        with np.load(ROOT/'fixtures'/'shoulder_ball_015.npz',allow_pickle=False) as z:
            sample, gpu = z['body_5ms'],z['expected10']
        pred=np.stack([est.step(x[None]).numpy()[0] for x in sample])
        np.testing.assert_array_equal(pred[:,[0,8,9]],gpu[:,[0,8,9]])
        np.testing.assert_allclose(pred[:,1:8],gpu[:,1:8],rtol=1e-4,atol=4e-5)
        self.assertGreater(float(pred[:,0].sum()),0.)
        self.assertGreater(float(pred[:,8:].sum()),0.)

    def test_actor_history_and_independent_reset(self):
        est=ShoulderEstimator(WEIGHT,batch_size=2)
        with np.load(ROOT/'fixtures'/'shoulder_ball_015.npz',allow_pickle=False) as z:
            sample=z['body_5ms']
            first=int(z['first_target_tick'])
        recent=[]
        for x in sample[:first+5]:
            recent.append(est.step(np.stack((x,x))))
        x=est.actor_input(torch.zeros(2,96))
        self.assertEqual(x.shape,(2,130))
        torch.testing.assert_close(x[:,96:128],torch.stack(recent[-4:],1)[:,:,:8].flatten(1))
        torch.testing.assert_close(x[:,128:],recent[-1][:,8:])
        est.reset(torch.tensor([True,False]))
        got=est.actor_input(torch.zeros(2,96))
        self.assertEqual(got[0].count_nonzero().item(),0)
        torch.testing.assert_close(got[1],x[1])
        pred=est.step(np.zeros((2,4,139),np.float32),terminal=torch.tensor([False,True]))
        self.assertEqual(pred[1].count_nonzero().item(),0)
        self.assertEqual(est.actor_input(torch.zeros(2,96))[1].count_nonzero().item(),0)

    def test_future_not_used_at_stream_boundary(self):
        est=ShoulderEstimator(WEIGHT)
        with np.load(ROOT/'fixtures'/'shoulder_ball_015.npz',allow_pickle=False) as z:
            sample=z['body_5ms']
        self.assertEqual(est.actor_input(torch.zeros(1,96)).count_nonzero().item(),0)
        with self.assertRaises(ValueError):
            est.step(torch.zeros(1,139,4))


if __name__=='__main__':
    unittest.main()
