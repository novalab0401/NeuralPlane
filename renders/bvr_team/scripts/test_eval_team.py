"""Regression tests for first-episode sampling, uncertainty and repeated execution."""
from pathlib import Path
import json
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch

import eval_team as ev
from config import get_config


class FakeBatch:
    """Slots 0 and 1 complete extra episodes before 2 and 3 finish together."""
    num_envs, num_agents, ctrl_steps, dt, device = 4, 2, 1, .5, 'cpu'
    config = SimpleNamespace(decision_repeat=2, max_time=4)

    def reset(self):
        self.events = iter([[1, 0, 0, 0], [2, 2, 0, 0], [0, 1, 0, 0], [4, 4, 3, 4]])
        return None

    def step(self, action):
        self.outcome = torch.tensor(next(self.events))
        return None, None, (self.outcome != 0).repeat_interleave(2)


class FixedEvaluation(unittest.TestCase):
    def test_no_length_bias_or_overshoot(self):
        rows = ev.first_episodes(FakeBatch(), lambda _: None)
        self.assertEqual([r['decisions'] for r in rows], [1, 2, 4, 4])
        self.assertEqual([r['outcome'] for r in rows], list(ev.LABELS))
        self.assertEqual(ev.summarize(rows)['draw_including_both_lost']['count'], 2)
        with self.assertRaises(ValueError):
            ev.summarize([rows[0], rows[0]])

    def test_incomplete_cohort(self):
        env = FakeBatch()
        env.config = SimpleNamespace(decision_repeat=2, max_time=1)
        with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
            ev.first_episodes(env, lambda _: None)

    def test_intervals(self):
        self.assertAlmostEqual(ev.proportion(0, 10)['ci95'][1], .2775328, places=6)
        self.assertAlmostEqual(ev.proportion(10, 10)['ci95'][0], .7224672, places=6)
        self.assertAlmostEqual(ev.proportion(5, 10)['ci95'][0], .2365931, places=6)

    def test_conditions(self):
        configs = [ev.condition(i, .3 if i == 3 else None) for i in range(4)]
        self.assertEqual([c['link_loss'] for c in configs], [0., 1., 0., .3])
        self.assertEqual([c['enemy_info'] for c in configs], ['full'] + ['tracks']*3)
        self.assertTrue(all(c['red_link_loss'] == 0. and c['ally_state'] for c in configs))
        for exp, loss in [(3, None), (3, 1.1), (1, .5)]:
            with self.assertRaises(ValueError):
                ev.condition(exp, loss)

    def test_cli_and_reloaded_actor(self):
        def tiny_env(*args, **kwargs):
            kwargs['overrides']['max_time'] = 2.
            return original(*args, **kwargs)

        original = ev.BVRTeamEnv
        with tempfile.TemporaryDirectory() as tmp, patch.object(ev, 'BVRTeamEnv', tiny_env):
            root = Path(tmp)
            env = original(2, 'bvr_team', random_seed=21, device='cpu', overrides=ev.condition(2, None))
            args = get_config().parse_known_args([])[0]
            net = ev.PPOActor(args, env.observation_space, env.action_space)
            path = root / 'episode_0' / 'actor_latest.pt'
            path.parent.mkdir()
            torch.save(net.state_dict(), path)
            info = root / 'run_info.json'
            info.write_text(json.dumps(dict(args=vars(args)), default=str))
            obs = env.reset()
            a, b = (ev.load_actor(env, path, info) for _ in range(2))
            for _ in range(3):
                torch.testing.assert_close(a(obs), b(obs))
            for mode in ['actor', 'tree', 'rule', 'random']:
                dest = root / mode
                blue = ['--actor', str(path)] if mode == 'actor' else ['--baseline', mode]
                cmd = ['eval_team', '--out', str(dest), '--device', 'cpu', '--fights', '2', *blue]
                with patch.object(ev.sys, 'argv', cmd), patch('builtins.print'):
                    ev.main()
                summary = json.loads((dest / 'summary.json').read_text())
                self.assertEqual(summary['outcomes']['draw']['count'], 2)
                self.assertEqual(len((dest / 'fights.csv').read_text().splitlines()), 3)


if __name__ == '__main__':
    unittest.main()
