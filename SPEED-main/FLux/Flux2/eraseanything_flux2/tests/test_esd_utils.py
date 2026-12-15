import unittest

import torch

from utils.esd_utils import add_flow_noise
from utils.esd_utils import make_flow_target
from scheduler_process import set_train_timesteps


class FakeScheduler:
    timesteps = None
    _step_index = None


class EsdUtilsTest(unittest.TestCase):
    def test_flow_noise_formula(self):
        latents = torch.zeros(1, 2)
        noise = torch.ones(1, 2)
        noisy = add_flow_noise(latents, noise, torch.tensor([0.25]))
        self.assertTrue(torch.allclose(noisy, torch.full((1, 2), 0.25)))

    def test_flow_target_formula(self):
        latents = torch.zeros(1, 2)
        noise = torch.ones(1, 2)
        target = make_flow_target(latents, noise)
        self.assertTrue(torch.allclose(target, torch.ones(1, 2)))

    def test_train_timesteps_are_descending(self):
        scheduler = FakeScheduler()
        scheduler._step_index = 3
        timesteps = set_train_timesteps(scheduler, 8, torch.device("cpu"))
        self.assertEqual(timesteps.shape, (8,))
        self.assertTrue(torch.all(timesteps[:-1] >= timesteps[1:]))
        self.assertIsNone(scheduler._step_index)


if __name__ == "__main__":
    unittest.main()
