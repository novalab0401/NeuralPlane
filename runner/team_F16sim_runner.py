"""
MAPPO runner for BVRTeamEnv (2026-12-17, dev_2v2; research plan 5.2 step 7, WORK_PLAN week 2 step 3).

What differs from F16SimRunner (1v1, algorithms/ppo):
- one shared actor for every learning aircraft (blue lead and wingman), each with its own recurrent state;
- a centralised critic on cent_obs = the flight's own observations side by side in a fixed order (lead, wingman),
  the same vector for both aircraft: with the team reward (team_reward_share 1) both earn the same return, so one
  flight value is what the critic should predict, and it needs no aircraft id;
- two masks: masks = the fight goes on (zero once it ended, resets the recurrent states), active_masks = the aircraft
  was alive in that observation (its own alive flag, observation index 10). Decisions of a downed aircraft are left
  out of the policy loss (algorithms/mappo/ppo_trainer.py); the fight itself goes on for its wingman.
- the env's run_info() (opponent type, information conditions, seeds actually used) is written to run_info.json and
  the log at the start, for train and eval envs.
"""
import os
import sys
import json
import time
import torch
import logging
import numpy as np
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
from F16sim_runner import F16SimRunner, _t2n
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
from algorithms.mappo.ppo_trainer import PPOTrainer as Trainer
from algorithms.mappo.ppo_policy import PPOPolicy as Policy
from algorithms.utils.buffer import SharedReplayBuffer
import gym

ALIVE = 10          # BVRTeamEnv observation: the aircraft's own alive flag (self block)


class TeamF16SimRunner(F16SimRunner):

    def load(self):
        self.obs_space = self.envs.observation_space
        self.act_space = self.envs.action_space
        self.num_agents = self.envs.agents
        d = self.obs_space.shape[0]
        self.cent_obs_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(d * self.num_agents,))

        self.policy = Policy(self.all_args, self.obs_space, self.cent_obs_space, self.act_space, device=self.device)
        self.trainer = Trainer(self.all_args, device=self.device)
        self.buffer = SharedReplayBuffer(self.all_args, self.num_agents, self.obs_space, self.cent_obs_space, self.act_space)
        if self.model_dir is not None:
            self.restore()
        self.sl_memory = None
        self._write_run_info()

    def _write_run_info(self):
        info = {'train': self.envs.gpu_vec_env.run_info()}
        if self.eval_envs is not None:
            info['eval'] = self.eval_envs.gpu_vec_env.run_info()
        info['args'] = {k: v for k, v in vars(self.all_args).items() if isinstance(v, (int, float, str, bool, type(None)))}
        with open(os.path.join(str(self.run_dir), 'run_info.json'), 'w') as fh:
            json.dump(info, fh, indent=1, default=str)
        logging.info('run info: ' + json.dumps(info['train'], default=str))

    # ------------------------------------------------------------------ helpers
    def cent_obs(self, obs):
        """(threads, agents, d) -> (threads, agents, agents * d): the flight's observations, same for every member."""
        flat = obs.reshape(obs.shape[0], 1, -1)
        return np.repeat(flat, self.num_agents, axis=1)

    @staticmethod
    def active(obs):
        return (obs[..., ALIVE:ALIVE + 1] > 0.5).astype(np.float32)

    # ------------------------------------------------------------------ rollout
    def warmup(self):
        obs = self.envs.reset()
        self.buffer.step = 0
        self.buffer.obs[0] = obs.copy()
        self.buffer.share_obs[0] = self.cent_obs(obs)
        self.buffer.active_masks[0] = self.active(obs)

    @torch.no_grad()
    def collect(self, step):
        self.policy.prep_rollout()
        b = self.buffer
        values, actions, action_log_probs, rnn_states_actor, rnn_states_critic = self.policy.get_actions(
            np.concatenate(b.share_obs[step]), np.concatenate(b.obs[step]),
            np.concatenate(b.rnn_states_actor[step]), np.concatenate(b.rnn_states_critic[step]),
            np.concatenate(b.masks[step]))
        split = lambda x: np.array(np.split(_t2n(x), self.n_rollout_threads))
        return split(values), split(actions), split(action_log_probs), split(rnn_states_actor), split(rnn_states_critic)

    def insert(self, data):
        obs, actions, rewards, dones, bad_dones, exceed_time_limits, action_log_probs, values, rnn_states_actor, \
            rnn_states_critic = data
        # a fight ends for both aircraft at once (BVRTeamEnv.step), so any member's done is the fight's
        dones_env = np.any(dones.squeeze(axis=-1), axis=-1)
        bad_dones_env = np.any(bad_dones.squeeze(axis=-1), axis=-1)
        reset_env = np.any((dones + bad_dones + exceed_time_limits).squeeze(axis=-1), axis=-1)
        rnn_states_actor[reset_env] = 0.0
        rnn_states_critic[reset_env] = 0.0
        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones_env] = 0.0
        bad_masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        bad_masks[bad_dones_env] = 0.0
        # obs is already the next fight's first observation where a fight ended (alive again): active there
        self.buffer.insert(obs, self.cent_obs(obs), actions, rewards, masks, action_log_probs, values,
                           rnn_states_actor, rnn_states_critic, bad_masks, self.active(obs))

    @torch.no_grad()
    def compute(self):
        self.policy.prep_rollout()
        b = self.buffer
        next_values = self.policy.get_values(np.concatenate(b.share_obs[-1]), np.concatenate(b.rnn_states_critic[-1]),
                                             np.concatenate(b.masks[-1]))
        b.compute_returns(np.array(np.split(_t2n(next_values), b.n_rollout_threads)))

    def train(self):
        self.policy.prep_training()
        info = self.trainer.train(self.policy, self.buffer)
        self.buffer.after_update()
        return info

    # ------------------------------------------------------------------ evaluation: a fixed number of fights
    @torch.no_grad()
    def eval(self, total_num_steps):
        """Deterministic actor against the eval env until eval_episodes fights have ended; the env's own outcome
        counts (pop_stats) are logged with an eval/ prefix. (The fixed-seed evaluation tool is separate, week 2 step 4.)"""
        logging.info("\nStart evaluation...")
        env = self.eval_envs.gpu_vec_env
        env.pop_stats()
        obs = self.eval_envs.reset()
        n = self.n_eval_rollout_threads
        masks = np.ones((n, self.num_agents, 1), dtype=np.float32)
        rnn = np.zeros((n, self.num_agents, *self.buffer.rnn_states_actor.shape[3:]), dtype=np.float32)
        ended = 0
        while ended < self.eval_episodes:
            self.policy.prep_rollout()
            actions, rnn = self.policy.act(np.concatenate(obs), np.concatenate(rnn), np.concatenate(masks), deterministic=True)
            actions = np.array(np.split(_t2n(actions), n))
            rnn = np.array(np.split(_t2n(rnn), n))
            obs, _, dones, bad_dones, exceed, _ = self.eval_envs.step(actions)
            reset_env = np.any((dones + bad_dones + exceed).squeeze(axis=-1), axis=-1)
            ended += int(reset_env.sum())
            masks = np.ones_like(masks)
            masks[reset_env] = 0.0
            rnn[reset_env] = 0.0
        stats = {f'eval/{k.split("/")[-1]}': v for k, v in env.pop_stats().items()}
        logging.info(" eval: " + " | ".join(f"{k.split('/')[-1]} {v:.3f}" for k, v in stats.items()))
        self.log_info(stats, total_num_steps)
        logging.info("...End evaluation")
