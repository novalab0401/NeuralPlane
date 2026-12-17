"""CPU regression for the two Blue learner rows and per-fight auto-reset."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'envs'))
from bvr_team_env import BVRTeamEnv


class LearnerMappingTest(unittest.TestCase):
    def test_scripted_partial_reset(self):
        env = BVRTeamEnv(2, 'bvr_team', random_seed=31, device='cpu',
                         overrides=dict(opponent='scripted', obs_noise_std=0.0))
        blue = [0, 1, 4, 5]
        red = [2, 3, 6, 7]
        self.assertEqual(env.learner.tolist(), blue)
        self.assertEqual(env.num_agents, 2)
        self.assertEqual(len(env.action_space.nvec), 5)
        initial = env.reset()
        self.assertEqual(tuple(initial.shape), (4, 65))
        torch.testing.assert_close(initial, env._obs()[blue])
        actions = torch.tensor([[i, 0, 1, 0, i % 2] for i in range(4)])
        interval = env.config.decision_repeat * env.ctrl_steps * env.dt
        for step in range(3):
            if step == 1:
                env.t[0] = env.config.max_time - interval / 2
            expected_red = env.scripted_action()[red].clone()
            obs, reward, done, *_ = env.step(actions)
            self.assertEqual(done.tolist(), [step == 1] * 2 + [False] * 2)
            self.assertEqual(env.outcome.tolist(), [4 if step == 1 else 0, 0])
            torch.testing.assert_close(env.action[blue], actions)
            torch.testing.assert_close(env.action[red], expected_red)
            torch.testing.assert_close(obs, env._obs()[blue])
            self.assertTrue(torch.isfinite(obs).all())
            expected = env._rew[blue].reshape(2, 2).mean(1).repeat_interleave(2)
            torch.testing.assert_close(reward, expected)
            if step == 1:
                self.assertNotEqual(reward[0].item(), reward[2].item())
            self.assertAlmostEqual(env.t[0].item(), (step + 1) % 2 * interval)
            self.assertAlmostEqual(env.t[1].item(), (step + 1) * interval)
        stats = env.pop_stats()
        self.assertEqual(stats['bvr/fights'], 1)
        self.assertEqual(stats['bvr/draw, time ran out'], 1)
        self.assertEqual(env.pop_stats(), {})


if __name__ == '__main__':
    unittest.main()
