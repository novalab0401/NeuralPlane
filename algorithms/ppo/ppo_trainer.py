import torch
import torch.nn as nn
from typing import Union, List
from .ppo_policy import PPOPolicy
from ..utils.buffer import ReplayBuffer
from ..utils.utils import check, get_gard_norm


class PPOTrainer():
    def __init__(self, args, device=torch.device("cpu")):

        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)
        # ppo config
        self.ppo_epoch = args.ppo_epoch
        self.clip_param = args.clip_param
        self.use_clipped_value_loss = args.use_clipped_value_loss
        self.num_mini_batch = args.num_mini_batch
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coef = args.entropy_coef
        self.use_max_grad_norm = args.use_max_grad_norm
        self.max_grad_norm = args.max_grad_norm
        # rnn configs
        self.use_recurrent_policy = args.use_recurrent_policy
        self.data_chunk_length = args.data_chunk_length
        # CAPS-style smoothness regularization (off unless a coefficient is > 0)
        self.caps_temporal_coef = getattr(args, 'caps_temporal_coef', 0.0)
        self.caps_spatial_coef = getattr(args, 'caps_spatial_coef', 0.0)
        self.caps_sigma = getattr(args, 'caps_sigma', 0.05)
        self.use_caps = self.caps_temporal_coef > 0 or self.caps_spatial_coef > 0
        self._log_caps_grad = False
        # supervised fire head (algorithms/utils/sl_memory.py); the runner sets sl_memory
        self.sl_fire = getattr(args, 'sl_fire', False)
        self.sl_fire_coef = getattr(args, 'sl_fire_coef', 1.0)
        self.sl_fire_batch = getattr(args, 'sl_fire_batch', 1024)
        self.sl_memory = None

    def caps_losses(self, policy: PPOPolicy, obs_batch, rnn_states_actor_batch, masks_batch):
        """
        Smoothness losses on the action mean (Mysore et al., ICRA 2021), squared-distance form.
        The minibatch holds N chunks of L consecutive decisions, flattened time-major: index = t * N + n.
        - temporal: |mu(s_t) - mu(s_t+1)|^2 for consecutive decisions in the same episode
          (masks[t+1] == 0 marks a new episode; the runner only zeroes masks on successful episode ends,
          so the rare pairs across a failed episode's end are still included)
        - spatial: |mu(s) - mu(s + N(0, sigma))|^2, every step of the chunk perturbed
        """
        mu = policy.actor.action_mean(obs_batch, rnn_states_actor_batch, masks_batch)
        n = rnn_states_actor_batch.shape[0]
        zero = torch.zeros((), **self.tpdv)
        temporal = spatial = zero
        if self.caps_temporal_coef > 0:
            seq = mu.view(-1, n, mu.shape[-1])
            same_episode = check(masks_batch).to(**self.tpdv).view(-1, n)[1:]
            diff = (seq[1:] - seq[:-1]).pow(2).sum(-1)
            temporal = (diff * same_episode).sum() / same_episode.sum().clamp(min=1)
        if self.caps_spatial_coef > 0:
            obs = check(obs_batch).to(**self.tpdv)
            mu_noisy = policy.actor.action_mean(obs + torch.randn_like(obs) * self.caps_sigma,
                                                rnn_states_actor_batch, masks_batch)
            spatial = (mu_noisy - mu).pow(2).sum(-1).mean()
        return temporal, spatial

    def ppo_update(self, policy: PPOPolicy, sample):

        obs_batch, actions_batch, masks_batch, old_action_log_probs_batch, advantages_batch, \
            returns_batch, value_preds_batch, rnn_states_actor_batch, rnn_states_critic_batch = sample

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        advantages_batch = check(advantages_batch).to(**self.tpdv)
        returns_batch = check(returns_batch).to(**self.tpdv)
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)

        # Reshape to do in a single forward pass for all steps
        values, action_log_probs, dist_entropy = policy.evaluate_actions(obs_batch,
                                                                         rnn_states_actor_batch,
                                                                         rnn_states_critic_batch,
                                                                         actions_batch,
                                                                         masks_batch)

        # Obtain the loss function
        ratio = torch.exp(action_log_probs - old_action_log_probs_batch)
        surr1 = ratio * advantages_batch
        surr2 = torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param) * advantages_batch
        policy_loss = torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True)
        policy_loss = -policy_loss.mean()

        if self.use_clipped_value_loss:
            value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(-self.clip_param, self.clip_param)
            value_losses = (values - returns_batch).pow(2)
            value_losses_clipped = (value_pred_clipped - returns_batch).pow(2)
            value_loss = 0.5 * torch.max(value_losses, value_losses_clipped)
        else:
            value_loss = 0.5 * (returns_batch - values).pow(2)
        value_loss = value_loss.mean()

        policy_entropy_loss = -dist_entropy.mean()

        loss = policy_loss + value_loss * self.value_loss_coef + policy_entropy_loss * self.entropy_coef

        caps_info = {}
        if self.use_caps:
            caps_temporal, caps_spatial = self.caps_losses(policy, obs_batch, rnn_states_actor_batch, masks_batch)
            caps_loss = self.caps_temporal_coef * caps_temporal + self.caps_spatial_coef * caps_spatial
            caps_info = dict(caps_temporal=caps_temporal.item(), caps_spatial=caps_spatial.item())
            if self._log_caps_grad:
                # how hard the smoothness loss pulls on the actor, compared with the PPO policy loss
                params = [p for p in policy.actor.parameters() if p.requires_grad]
                g_caps = torch.autograd.grad(caps_loss, params, retain_graph=True, allow_unused=True)
                g_ppo = torch.autograd.grad(policy_loss + policy_entropy_loss * self.entropy_coef, params,
                                            retain_graph=True, allow_unused=True)
                norm = lambda gs: torch.sqrt(sum((g ** 2).sum() for g in gs if g is not None)).item()
                caps_info.update(caps_grad_norm=norm(g_caps), ppo_actor_grad_norm=norm(g_ppo))
            loss = loss + caps_loss

        if self.sl_fire and self.sl_memory is not None and self.sl_memory.size > 0:
            # L = L_RL + lambda * L_SL (paper eq. 16): BCE of the fire head on (launch state, hit) pairs
            s_obs, s_rnn, s_y = self.sl_memory.sample(self.sl_fire_batch)
            logits = policy.actor.fire_logits(s_obs, s_rnn, torch.ones((len(s_y), 1), **self.tpdv))
            sl_loss = nn.functional.cross_entropy(logits, s_y.long())        # 2-class softmax = sigmoid BCE
            loss = loss + self.sl_fire_coef * sl_loss
            with torch.no_grad():
                p = torch.softmax(logits, -1)[:, 1]
                caps_info.update(sl_fire_loss=sl_loss.item(), sl_fire_acc=((p >= 0.5).float() == s_y).float().mean().item(),
                                 sl_fire_p_mean=p.mean().item())

        # Optimize the loss function
        policy.optimizer.zero_grad()
        loss.backward()
        if self.use_max_grad_norm:
            actor_grad_norm = nn.utils.clip_grad_norm_(policy.actor.parameters(), self.max_grad_norm).item()
            critic_grad_norm = nn.utils.clip_grad_norm_(policy.critic.parameters(), self.max_grad_norm).item()
        else:
            actor_grad_norm = get_gard_norm(policy.actor.parameters())
            critic_grad_norm = get_gard_norm(policy.critic.parameters())
        policy.optimizer.step()

        return policy_loss, value_loss, policy_entropy_loss, ratio, actor_grad_norm, critic_grad_norm, caps_info

    def train(self, policy: PPOPolicy, buffer: Union[ReplayBuffer, List[ReplayBuffer]]):
        train_info = {}
        train_info['value_loss'] = 0
        train_info['policy_loss'] = 0
        train_info['policy_entropy_loss'] = 0
        train_info['actor_grad_norm'] = 0
        train_info['critic_grad_norm'] = 0
        train_info['ratio'] = 0
        caps_sums, caps_counts = {}, {}

        for epoch in range(self.ppo_epoch):
            if self.use_recurrent_policy:
                data_generator = ReplayBuffer.recurrent_generator(buffer, self.num_mini_batch, self.data_chunk_length)
            else:
                raise NotImplementedError

            for i, sample in enumerate(data_generator):
                self._log_caps_grad = self.use_caps and i == 0   # gradient norms on one minibatch per epoch

                policy_loss, value_loss, policy_entropy_loss, ratio, \
                    actor_grad_norm, critic_grad_norm, caps_info = self.ppo_update(policy, sample)
                for k, v in caps_info.items():
                    caps_sums[k] = caps_sums.get(k, 0.0) + v
                    caps_counts[k] = caps_counts.get(k, 0) + 1

                train_info['value_loss'] += value_loss.item()
                train_info['policy_loss'] += policy_loss.item()
                train_info['policy_entropy_loss'] += policy_entropy_loss.item()
                train_info['actor_grad_norm'] += actor_grad_norm
                train_info['critic_grad_norm'] += critic_grad_norm
                train_info['ratio'] += ratio.mean().item()

        num_updates = self.ppo_epoch * self.num_mini_batch

        for k in train_info.keys():
            train_info[k] /= num_updates
        for k in caps_sums:
            train_info[k] = caps_sums[k] / caps_counts[k]

        return train_info
