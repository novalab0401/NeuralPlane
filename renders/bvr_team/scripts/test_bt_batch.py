"""Independent CPU checks of scripted BT integration and per-fight isolation."""
import sys
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'envs'))
from bvr_team_env import BVRTeamEnv


def make_env(**condition):
    env = BVRTeamEnv(2, 'bvr_team', random_seed=31, device='cpu',
                     overrides=dict(opponent='scripted', scripted_pilot='bt', **condition))
    env.reset()
    return env


class BTBatchTest(unittest.TestCase):
    def test_tree_does_not_keep_environment_alive(self):
        env = make_env()
        tree = env.bt
        owner = weakref.ref(env)
        self.assertEqual(tree.env.A, env.A)
        del env
        self.assertIsNone(owner(), "retaining a BT must not retain its environment")

    def test_blue_condition_does_not_change_initial_red_inputs(self):
        ref = make_env(enemy_info='tracks', link_loss=0.)
        red = [2, 3, 6, 7]
        for info, loss in [('full', 0.), ('tracks', 1.), ('tracks', .5)]:
            with self.subTest(info=info, loss=loss):
                env = make_env(enemy_info=info, link_loss=loss)
                env._sample_link()
                env._update_sensors(env._pos_si())
                self.assertTrue(env.link[red].all())
                self.assertTrue(env.tracks_row[red].all())
                torch.testing.assert_close(env._obs()[red], ref._obs()[red], rtol=0, atol=0)

    def test_partial_timeout_against_uninterrupted_batch(self):
        env, control = make_env(), make_env()
        self.assertEqual(env.bt.lead_of.tolist(), [2] * 4 + [6] * 4)
        self.assertEqual(env.learner.tolist(), [0, 1, 4, 5])
        a = torch.tensor([[i, 0, 1, 0, i % 2] for i in range(4)])
        with patch.object(env.bt, 'act', wraps=env.bt.act) as act:
            for step in range(3):
                if step == 1:
                    env.t[0] = env.config.max_time - .5
                obs, rew, done, *_ = env.step(a)
                expected, reward, *_ = control.step(a)
                self.assertEqual(act.call_count, step + 1)
                self.assertEqual(done.tolist(), [step == 1] * 2 + [False] * 2)
                torch.testing.assert_close(env.action[env.learner], a)
                torch.testing.assert_close(env.action[4:], control.action[4:])
                torch.testing.assert_close(obs[2:], expected[2:])
                torch.testing.assert_close(rew[2:], reward[2:])
                torch.testing.assert_close(env.model.s[4:], control.model.s[4:])
                for name in ('node', 'target', 'sorted', 'sort_kind', 'cold'):
                    torch.testing.assert_close(getattr(env.bt, name)[6:], getattr(control.bt, name)[6:])
        self.assertEqual(env.pop_stats()['bvr/fights'], 1)


if __name__ == '__main__':
    unittest.main()
