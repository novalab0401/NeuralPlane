import os
import sys
import torch
sys.path.append(os.path.dirname(os.path.realpath(__file__)))
from reward_function_base import BaseRewardFunction


class EnvelopeReward(BaseRewardFunction):
    """
    Penalize flying in ways a real F-16 should not be flown. Each term is zero (or near zero) in normal flight:
    - AoA above the F-16 flight control computer's limiter (~25 deg). Data from the realistic_v1 policy shows
      lift barely grows past ~27 deg while drag does, so higher AoA only bleeds energy.
    - Load factor outside the airframe limit load (+9 / -3 g). It still applies to an unmanned aircraft.
    - Sideslip (uncoordinated flight), which adds drag.
    - Fast control-surface movement (actuator chatter), as in the control-rate term of an LQR/MPC cost.
    """
    def __init__(self, config):
        super().__init__(config)
        self.aoa_limit = getattr(config, 'aoa_limit_deg', 25.0)
        self.aoa_scale = getattr(config, 'aoa_scale_deg', 10.0)
        self.aoa_weight = getattr(config, 'aoa_penalty_weight', 1.0)
        self.nz_max = getattr(config, 'nz_max', 9.0)
        self.nz_min = getattr(config, 'nz_min', -3.0)
        self.g_weight = getattr(config, 'g_penalty_weight', 1.0)
        self.beta_scale = getattr(config, 'beta_scale_deg', 10.0)
        self.beta_weight = getattr(config, 'beta_penalty_weight', 0.1)
        self.smooth_weight = getattr(config, 'smooth_penalty_weight', 0.01)

    def get_terms(self, env):
        """Each penalty term separately (all <= 0), for evaluation and logging."""
        model = env.model
        alpha = torch.rad2deg(model.get_AOA())
        beta = torch.rad2deg(model.get_AOS())
        _, _, nz = model.get_accels()
        aoa = -self.aoa_weight * (torch.clamp(alpha - self.aoa_limit, min=0) / self.aoa_scale) ** 2
        g = -self.g_weight * (torch.clamp(nz - self.nz_max, min=0) ** 2 + torch.clamp(self.nz_min - nz, min=0) ** 2)
        sideslip = -self.beta_weight * (beta / self.beta_scale) ** 2
        # surface movement this step as a fraction of what the actuator can move in one step (elevator, aileron, rudder)
        max_step = model.u_rate[1:4] * model.dt
        du = (model.u[:, 1:4] - model.recent_u[:, 1:4]) / max_step
        smooth = -self.smooth_weight * (du ** 2).sum(dim=1)
        return dict(aoa=aoa, g=g, sideslip=sideslip, smooth=smooth)

    def get_reward(self, task, env):
        return sum(self.get_terms(env).values())
