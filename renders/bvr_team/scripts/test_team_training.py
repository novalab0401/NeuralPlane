"""CPU checks of the 2v2 MAPPO training path (runner/team_F16sim_runner.py, algorithms/mappo, SharedReplayBuffer).

  - the shared buffer samples every agent's data, keeps one log-probability per decision and stores bad_masks
  - decisions of a downed aircraft change nothing in the policy loss and its gradient
  - a short run (rule opponent): rollout, update, save, reload into a new runner, same deterministic actions;
    run_info.json records the opponent and the seeds actually used

python -m unittest discover -s renders/bvr_team/scripts -p 'test_team_training.py' -v
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'envs'))
from config import get_config  # noqa: E402
from algorithms.utils.buffer import SharedReplayBuffer  # noqa: E402
from algorithms.mappo.ppo_policy import PPOPolicy  # noqa: E402
from algorithms.mappo.ppo_trainer import PPOTrainer  # noqa: E402
import gym  # noqa: E402

ARGS = ['--env-name', 'BVRTeam', '--algorithm-name', 'mappo', '--scenario-name', 'bvr_team', '--seed', '3',
        '--device', 'cpu', '--n-rollout-threads', '4', '--buffer-size', '16', '--data-chunk-length', '8',
        '--num-mini-batch', '2', '--ppo-epoch', '2', '--num-env-steps', '128', '--log-interval', '1',
        '--save-interval', '1', '--hidden-size', '32 32', '--act-hidden-size', '32', '--recurrent-hidden-size', '32',
        '--use-eval', '--n-eval-rollout-threads', '2', '--eval-interval', '1', '--eval-episodes', '1']


def args(extra=()):
    parser = get_config()
    parser.add_argument('--env-name', type=str)
    parser.add_argument('--scenario-name', type=str)
    parser.add_argument('--model-name', type=str, default='F16')
    parser.add_argument('--env-overrides', type=str, default='')
    return parser.parse_known_args(list(ARGS) + list(extra))[0]


SPACE = lambda d: gym.spaces.Box(low=-np.inf, high=np.inf, shape=(d,))
ACT = gym.spaces.MultiDiscrete([10, 5, 3, 2, 2])


class BufferTest(unittest.TestCase):
    def test_every_agent_is_sampled(self):
        a = args()
        buf = SharedReplayBuffer(a, 2, SPACE(3), SPACE(6), ACT)
        self.assertEqual(buf.action_log_probs.shape[-1], 1)
        # tag each (thread, agent) sequence in the observation and see which ones the chunks cover
        for n in range(a.n_rollout_threads):
            for m in range(2):
                buf.obs[:, n, m, 0] = n * 2 + m
        buf.returns[:] = np.random.rand(*buf.returns.shape)
        seen, rows = set(), 0
        for sample in buf.recurrent_generator(buf.advantages, a.num_mini_batch, a.data_chunk_length):
            seen |= set(sample[0][:, 0].astype(int).tolist())
            rows += len(sample[0])
        self.assertEqual(seen, set(range(a.n_rollout_threads * 2)))
        self.assertEqual(rows, a.n_rollout_threads * 2 * a.buffer_size)

    def test_bad_masks_are_stored(self):
        buf = SharedReplayBuffer(args(), 2, SPACE(3), SPACE(6), ACT)
        z = lambda *s: np.zeros(s, dtype=np.float32)
        bad = np.ones((4, 2, 1), dtype=np.float32)
        bad[1] = 0
        buf.insert(z(4, 2, 3), z(4, 2, 6), z(4, 2, 5), z(4, 2, 1), np.ones((4, 2, 1), np.float32), z(4, 2, 1),
                   z(4, 2, 1), z(4, 2, 1, 32), z(4, 2, 1, 32), bad, np.ones((4, 2, 1), np.float32))
        self.assertTrue((buf.bad_masks[1, 1] == 0).all() and (buf.bad_masks[1, 0] == 1).all())


class ActiveMaskTest(unittest.TestCase):
    def test_dead_rows_do_not_move_the_policy(self):
        a = args()
        torch.manual_seed(0)
        policy = PPOPolicy(a, SPACE(5), SPACE(10), ACT, torch.device('cpu'))
        trainer = PPOTrainer(a, torch.device('cpu'))
        L, N = 8, 4
        B = L * N
        rng = np.random.default_rng(0)
        obs, share = rng.normal(size=(B, 5)).astype(np.float32), rng.normal(size=(B, 10)).astype(np.float32)
        act = np.stack([rng.integers(0, k, B) for k in ACT.nvec], -1).astype(np.float32)
        masks = np.ones((B, 1), np.float32)
        active = np.ones((B, 1), np.float32)
        active[::3] = 0.0
        with torch.no_grad():
            _, logp, _ = policy.evaluate_actions(share, obs, np.zeros((N, 1, 32), np.float32), np.zeros((N, 1, 32), np.float32),
                                                 act, masks)
        adv = rng.normal(size=(B, 1)).astype(np.float32)

        def grads(adv_):
            p = PPOPolicy(a, SPACE(5), SPACE(10), ACT, torch.device('cpu'))
            p.actor.load_state_dict(policy.actor.state_dict())
            p.critic.load_state_dict(policy.critic.state_dict())
            p.optimizer = torch.optim.SGD(list(p.actor.parameters()) + list(p.critic.parameters()), lr=0.0)
            sample = (obs, share, act, masks, active, logp.numpy(), adv_, np.zeros((B, 1), np.float32),
                      np.zeros((B, 1), np.float32), np.zeros((N, 1, 32), np.float32), np.zeros((N, 1, 32), np.float32))
            pl, *_ = trainer.ppo_update(p, sample)
            g = torch.cat([q.grad.flatten() for q in p.actor.parameters() if q.grad is not None])
            return pl.item(), g

        changed = adv.copy()
        changed[active[:, 0] == 0] += 100.0            # huge advantages on the dead rows only
        pl1, g1 = grads(adv)
        pl2, g2 = grads(changed)
        self.assertAlmostEqual(pl1, pl2, places=5)
        self.assertTrue(torch.allclose(g1, g2, atol=1e-6))


class OverrideTest(unittest.TestCase):
    def test_env_overrides_reach_both_envs(self):
        sys.path.insert(0, str(ROOT / 'scripts' / 'train'))
        import train_F16sim as T
        a = args(['--env-overrides', '{"scripted_pilot": "bt", "link_loss": 0.5}'])
        for make in (T.make_train_env, T.make_eval_env):
            info = make(a).gpu_vec_env.run_info()
            self.assertEqual((info['scripted_pilot'], info['link_loss'], info['red_link_loss']), ('bt', 0.5, 0.0))
            self.assertIn('bt', info['seeds'])


class RunnerTest(unittest.TestCase):
    def test_train_save_reload(self):
        sys.path.insert(0, str(ROOT / 'scripts' / 'train'))
        import train_F16sim as T
        from runner.team_F16sim_runner import TeamF16SimRunner

        class Writer:
            def add_scalar(self, *a, **k):
                pass

        with tempfile.TemporaryDirectory() as d:
            a = args()
            a.cuda = False
            cfg = dict(all_args=a, envs=T.make_train_env(a), eval_envs=T.make_eval_env(a), device=torch.device('cpu'),
                       run_dir=Path(d))
            runner = TeamF16SimRunner(cfg, Writer())
            runner.run()                                 # 128 steps / (16 x 4) = 2 updates; one evaluation after the 2nd
            with open(os.path.join(d, 'run_info.json')) as fh:
                info = json.load(fh)
            self.assertEqual(info['train']['scripted_pilot'], 'rule')
            self.assertEqual(info['train']['seeds']['start'], 3)
            self.assertEqual(info['eval']['seeds']['start'], 3 * 50000 + 1)
            last = sorted(Path(d).glob('episode_*'), key=lambda p: int(p.name.split('_')[1]))[-1]
            self.assertTrue((last / 'actor_latest.pt').exists() and (last / 'critic_latest.pt').exists())

            obs = runner.buffer.obs[0].reshape(-1, runner.obs_space.shape[0])
            rnn = np.zeros((len(obs), 1, 32), np.float32)
            m = np.ones((len(obs), 1), np.float32)
            act1, _ = runner.policy.act(obs, rnn, m, deterministic=True)

            b = args(['--model-dir', str(last)])
            b.cuda = False
            cfg2 = dict(all_args=b, envs=T.make_train_env(b), eval_envs=None, device=torch.device('cpu'),
                        run_dir=Path(d) / 'reload')
            os.makedirs(cfg2['run_dir'])
            runner2 = TeamF16SimRunner(cfg2, Writer())
            act2, _ = runner2.policy.act(obs, rnn, m, deterministic=True)
            self.assertTrue(torch.equal(act1, act2))
            self.assertTrue(np.isfinite(runner.buffer.rewards).all() and np.isfinite(runner.buffer.returns).all())


if __name__ == '__main__':
    unittest.main()
