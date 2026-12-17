"""
MAPPO trainer (2026-12-17, dev_2v2, for BVRTeamEnv).

The PPO update of algorithms/ppo/ppo_trainer.py with two changes:
- the critic is evaluated on the centralised observation (share_obs) of the flight;
- active_masks: a decision made by an aircraft that was already down (its actions change nothing) is left out of the
  policy loss and the entropy. The value loss keeps every row: with a team reward the critic predicts the flight's
  value, which still means something while the surviving wingman fights on.

Smoothness losses (CAPS) and the supervised fire head (--sl-fire) of the 1v1 trainer are not wired for the team env
yet; the trainer refuses them instead of silently ignoring them.
"""
import torch
import torch.nn as nn
from ..ppo.ppo_trainer import PPOTrainer as SingleTrainer
from ..utils.buffer import SharedReplayBuffer
from ..utils.utils import check, get_gard_norm
from .ppo_policy import PPOPolicy


class PPOTrainer(SingleTrainer):
    def __init__(self, args, device=torch.device("cpu")):
        super().__init__(args, device)
        assert not self.use_caps, 'CAPS losses are not wired for the MAPPO trainer'
        assert not self.sl_fire, '--sl-fire is not wired for the MAPPO trainer (BVRTeamEnv has no launch records yet)'

    def ppo_update(self, policy: PPOPolicy, sample):
        obs_batch, share_obs_batch, actions_batch, masks_batch, active_masks_batch, old_action_log_probs_batch, \
            advantages_batch, returns_batch, value_preds_batch, rnn_states_actor_batch, rnn_states_critic_batch = sample

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        advantages_batch = check(advantages_batch).to(**self.tpdv)
        returns_batch = check(returns_batch).to(**self.tpdv)
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        active = check(active_masks_batch).to(**self.tpdv)

        values, action_log_probs, dist_entropy = policy.evaluate_actions(share_obs_batch, obs_batch,
                                                                         rnn_states_actor_batch,
                                                                         rnn_states_critic_batch,
                                                                         actions_batch, masks_batch, active)

        ratio = torch.exp(action_log_probs - old_action_log_probs_batch)
        surr1 = ratio * advantages_batch
        surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * advantages_batch
        surr = torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True)
        policy_loss = -(surr * active).sum() / active.sum().clamp(min=1.0)       # live aircraft only

        if self.use_clipped_value_loss:
            value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(-self.clip_param, self.clip_param)
            value_losses = (values - returns_batch).pow(2)
            value_losses_clipped = (value_pred_clipped - returns_batch).pow(2)
            value_loss = 0.5 * torch.max(value_losses, value_losses_clipped)
        else:
            value_loss = 0.5 * (returns_batch - values).pow(2)
        value_loss = value_loss.mean()

        # (the actor already weights the entropy by active_masks and divides by their sum, as the 1v1 path divides
        # by the batch size; the mean below then matches the 1v1 scaling of entropy_coef)
        policy_entropy_loss = -dist_entropy.mean()

        loss = policy_loss + value_loss * self.value_loss_coef + policy_entropy_loss * self.entropy_coef

        policy.optimizer.zero_grad()
        loss.backward()
        if self.use_max_grad_norm:
            actor_grad_norm = nn.utils.clip_grad_norm_(policy.actor.parameters(), self.max_grad_norm).item()
            critic_grad_norm = nn.utils.clip_grad_norm_(policy.critic.parameters(), self.max_grad_norm).item()
        else:
            actor_grad_norm = get_gard_norm(policy.actor.parameters())
            critic_grad_norm = get_gard_norm(policy.critic.parameters())
        policy.optimizer.step()

        return policy_loss, value_loss, policy_entropy_loss, ratio, actor_grad_norm, critic_grad_norm, \
            dict(active_share=active.mean().item())

    def train(self, policy: PPOPolicy, buffer: SharedReplayBuffer):
        info = dict(value_loss=0.0, policy_loss=0.0, policy_entropy_loss=0.0, actor_grad_norm=0.0,
                    critic_grad_norm=0.0, ratio=0.0, active_share=0.0)
        assert self.use_recurrent_policy, 'the MAPPO trainer samples recurrent chunks only'
        updates = 0
        for _ in range(self.ppo_epoch):
            for sample in buffer.recurrent_generator(buffer.advantages, self.num_mini_batch, self.data_chunk_length):
                policy_loss, value_loss, entropy_loss, ratio, a_norm, c_norm, extra = self.ppo_update(policy, sample)
                info['value_loss'] += value_loss.item()
                info['policy_loss'] += policy_loss.item()
                info['policy_entropy_loss'] += entropy_loss.item()
                info['actor_grad_norm'] += a_norm
                info['critic_grad_norm'] += c_norm
                info['ratio'] += ratio.mean().item()
                info['active_share'] += extra['active_share']
                updates += 1
        return {k: v / max(updates, 1) for k, v in info.items()}
