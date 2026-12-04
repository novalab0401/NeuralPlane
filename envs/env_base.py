import os
import sys
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
import numpy as np
import torch
import gym
import random
from models.model_base import BaseModel
from tasks.task_base import BaseTask
from utils.utils import parse_config, enu_to_geodetic, _t2n


class BaseEnv(gym.Env):

    def __init__(self,
                 num_envs=10,
                 config='heading',
                 model='F16',
                 random_seed=None,
                 device="cuda:0"):
        super().__init__()
        self.config = parse_config(config)
        self.num_envs = num_envs
        self.num_agents = getattr(self.config, 'num_agents', 100)
        self.n = self.num_agents * self.num_envs
        self.device = torch.device(device)

        self.load(random_seed, config, model)

        self.step_count = torch.zeros(self.n, dtype=torch.int64, device=self.device)
        self.is_done = torch.ones(self.n, dtype=torch.bool, device=self.device)
        self.bad_done = torch.ones(self.n, dtype=torch.bool, device=self.device)
        self.exceed_time_limit = torch.ones(self.n, dtype=torch.bool, device=self.device)
        self.create_records = False

    def seed(self, random_seed):
        torch.manual_seed(random_seed)
        torch.cuda.manual_seed_all(random_seed)
        np.random.seed(random_seed)
        random.seed(random_seed)

    def load(self, random_seed, config, model):
        if random_seed is not None:
            self.seed(random_seed)
        self.model = BaseModel(self.config, self.n, self.device, random_seed)
        self.task = BaseTask(self.config, self.n, self.device, random_seed)
    
    @property
    def observation_space(self):
        return self.task.observation_space

    @property
    def action_space(self):
        return self.task.action_space
    
    @property
    def num_observation(self):
        return self.task.num_observation
    
    @property
    def num_actions(self):
        return self.task.num_actions

    def obs(self):
        return self.task.get_obs(self)

    def reward(self):
        return self.task.get_reward(self)

    def done(self, info):
        done, bad_done, exceed_time_limit, info = self.task.get_termination(self, info)
        self.is_done = self.is_done + done
        self.bad_done = self.bad_done + bad_done
        self.exceed_time_limit = self.exceed_time_limit + exceed_time_limit
        return self.is_done, self.bad_done, self.exceed_time_limit, info
    
    def info(self):
        return {}

    def get_number_of_agents(self):
        return self.n

    def reset(self):
        done = self.is_done.bool()
        bad_done = self.bad_done.bool()
        exceed_time_limit = self.exceed_time_limit.bool()
        reset = (done | bad_done) | exceed_time_limit

        self.model.reset(self)
        self.task.reset(self)

        self.step_count[reset] = 0
        self.is_done[:] = 0
        self.bad_done[:] = 0
        self.exceed_time_limit[:] = 0
        obs = self.obs()
        return obs

    def step(self, action, render=False, count=0):
        if getattr(self.config, 'action_repeat', 1) > 1:
            return self._repeat_step(action, render, count)
        self.reset()
        self.model.update(action)
        self.step_count += 1
        obs = self.obs()
        info = self.info()
        done, bad_done, exceed_time_limit, info = self.done(info)
        reward = self.reward()
        if render:
            self.render(count=count)
        return obs, reward, done, bad_done, exceed_time_limit, info

    def _repeat_step(self, action, render=False, count=0):
        """
        Hold one action for `action_repeat` simulation steps (like LAG's agent_interaction_steps),
        so the policy decides every action_repeat * dt seconds. Termination and reward are still
        evaluated every simulation step, and step_count still counts simulation steps, so the task
        (targets, time limits) is unchanged. The returned reward is the sum over the held steps.
        An episode that ends partway stops collecting reward and keeps the observation from the step
        it ended on; its aircraft is reset at the start of the next call, as in step().
        """
        restarting = (self.is_done | self.bad_done | self.exceed_time_limit).bool()
        self.reset()
        lowpass = getattr(self.config, 'command_lowpass', 1.0)
        if lowpass < 1.0:
            # first-order filter on the surface commands (elevator, aileron, rudder; not throttle), once per decision,
            # like a fly-by-wire command prefilter: command = previous + lowpass * (policy command - previous).
            # A new episode starts from the policy's own command.
            action = torch.clamp(action, -1, 1)
            if getattr(self, '_filtered_action', None) is not None:
                filtered = action.clone()
                prev = self._filtered_action[:, 1:4]
                filtered[:, 1:4] = prev + lowpass * (action[:, 1:4] - prev)
                action = torch.where(restarting[:, None], action, filtered)
            self._filtered_action = action
        info = self.info()
        active = torch.ones(self.n, dtype=torch.bool, device=self.device)
        total_reward = torch.zeros(self.n, device=self.device)
        final_obs = None
        for _ in range(self.config.action_repeat):
            self.model.update(action)
            self.step_count += active.long()
            done, bad_done, exceed_time_limit, info = self.task.get_termination(self, info)
            self.is_done = self.is_done | (done.bool() & active)
            self.bad_done = self.bad_done | (bad_done.bool() & active)
            self.exceed_time_limit = self.exceed_time_limit | (exceed_time_limit.bool() & active)
            reward = self.reward()
            total_reward += torch.where(active, reward, torch.zeros_like(reward))
            if render:
                self.render(count=count)
            finished = active & (self.is_done | self.bad_done | self.exceed_time_limit)
            if finished.any():
                obs = self.obs()
                final_obs = obs.clone() if final_obs is None else torch.where(finished[:, None], obs, final_obs)
            active = active & ~finished
            if not active.any():
                break
        obs = self.obs()
        if final_obs is not None:
            ended = self.is_done | self.bad_done | self.exceed_time_limit
            obs = torch.where(ended[:, None], final_obs, obs)
        return obs, total_reward, self.is_done, self.bad_done, self.exceed_time_limit, info

    def render(self, count, filename='./tracks/F16SimRecording-'):
        """Renders the environment.
        The set of supported modes varies per environment. (And some
        environments do not support rendering at all.) By convention,
        Note:
            Make sure that your class's metadata 'render.modes' key includes
              the list of supported modes. It's recommended to call super()
              in implementations to use the functionality of this method.
        :param mode: str, the mode to render with
        """
        if count == 0:
            self.create_records = False
            self.filename = filename + str(count) + '.txt.acmi'
        if not self.create_records:
            with open(self.filename, mode='w', encoding='utf-8') as f:
                f.write("FileType=text/acmi/tacview\n")
                f.write("FileVersion=2.0\n")
                f.write("0,ReferenceTime=2023-04-01T00:00:00Z\n")
            self.create_records = True
        with open(self.filename, mode='a', encoding='utf-8') as f:
            timestamp = self.step_count[0] * self.model.dt
            f.write(f"#{timestamp:.2f}\n")
            for i in range(self.n):
                npos, epos, alt = self.model.get_position()
                roll, pitch, yaw = self.model.get_posture()
                npos = _t2n(npos) * 0.3048
                epos = _t2n(epos) * 0.3048
                alt = _t2n(alt) * 0.3048
                roll = _t2n(roll)[0] * 180 / np.pi
                pitch = _t2n(pitch)[0] * 180 / np.pi
                yaw = _t2n(yaw)[0] * 180 / np.pi
                lat, lon, alt = enu_to_geodetic(epos, npos, alt, 0, 0, 0)
                log_msg = f"{100 + i},T={lon}|{lat}|{alt}|{roll}|{pitch}|{yaw},"
                log_msg += f"Name=F16,"
                log_msg += f"Color=Red"
                if log_msg is not None:
                    f.write(log_msg + "\n")
        reset = torch.any(self.bad_done + self.is_done + self.exceed_time_limit)
        if reset:
            self.create_records = False
            self.filename = filename + str(count) + '.txt.acmi'
