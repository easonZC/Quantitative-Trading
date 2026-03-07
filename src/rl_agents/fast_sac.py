from __future__ import annotations

import time

import numpy as np
import torch as th
from torch.nn import functional as F

from stable_baselines3 import SAC
from stable_baselines3.common.utils import polyak_update


def _forward_q_networks(
    q_networks: list[th.nn.Module],
    *,
    features: th.Tensor,
    actions: th.Tensor,
) -> tuple[th.Tensor, ...]:
    qvalue_input = th.cat([features, actions], dim=1)
    return tuple(q_net(qvalue_input) for q_net in q_networks)


class FeatureCachedSAC(SAC):
    """SAC variant that reuses critic features in shared-extractor mode."""

    def learn(self, *args, **kwargs):  # type: ignore[override]
        self._timing_train_sec = 0.0
        self._timing_train_calls = 0
        started_at = time.perf_counter()
        result = super().learn(*args, **kwargs)
        self._timing_learn_sec = float(time.perf_counter() - started_at)
        self._timing_rollout_sec_est = float(max(0.0, self._timing_learn_sec - float(self._timing_train_sec)))
        return result

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        train_started_at = time.perf_counter()
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []

        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)  # type: ignore[union-attr]
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                assert isinstance(self.target_entropy, float)
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor
            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_q_values = th.cat(self.critic_target(replay_data.next_observations, next_actions), dim=1)
                next_q_values, _ = th.min(next_q_values, dim=1, keepdim=True)
                next_q_values = next_q_values - ent_coef * next_log_prob.reshape(-1, 1)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            if self.critic.share_features_extractor:
                with th.no_grad():
                    obs_features = self.critic.extract_features(
                        replay_data.observations,
                        self.critic.features_extractor,
                    )
                current_q_values = _forward_q_networks(
                    self.critic.q_networks,
                    features=obs_features,
                    actions=replay_data.actions,
                )
            else:
                obs_features = None
                current_q_values = self.critic(replay_data.observations, replay_data.actions)

            critic_loss = 0.5 * sum(F.mse_loss(current_q, target_q_values) for current_q in current_q_values)
            assert isinstance(critic_loss, th.Tensor)
            critic_losses.append(critic_loss.item())

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            if obs_features is not None:
                q_values_pi = th.cat(
                    _forward_q_networks(
                        self.critic.q_networks,
                        features=obs_features,
                        actions=actions_pi,
                    ),
                    dim=1,
                )
            else:
                q_values_pi = th.cat(self.critic(replay_data.observations, actions_pi), dim=1)
            min_qf_pi, _ = th.min(q_values_pi, dim=1, keepdim=True)
            actor_loss = (ent_coef * log_prob - min_qf_pi).mean()
            actor_losses.append(actor_loss.item())

            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", np.mean(ent_coefs))
        self.logger.record("train/actor_loss", np.mean(actor_losses))
        self.logger.record("train/critic_loss", np.mean(critic_losses))
        if len(ent_coef_losses) > 0:
            self.logger.record("train/ent_coef_loss", np.mean(ent_coef_losses))
        self._timing_train_sec = float(getattr(self, "_timing_train_sec", 0.0)) + float(
            time.perf_counter() - train_started_at,
        )
        self._timing_train_calls = int(getattr(self, "_timing_train_calls", 0)) + 1
        # Heartbeat for long matrix runs: proves learner is alive even when rollout
        # progress callbacks are sparse due expensive update steps.
        now = time.perf_counter()
        hb_last = float(getattr(self, "_timing_hb_last_sec", 0.0))
        if hb_last <= 0.0:
            self._timing_hb_last_sec = now
        elif (now - hb_last) >= 30.0:
            train_calls = int(getattr(self, "_timing_train_calls", 0))
            train_total = float(getattr(self, "_timing_train_sec", 0.0))
            avg_ms = 1000.0 * (train_total / max(1, train_calls))
            print(
                "MATRIX_LEARN_HEARTBEAT "
                f"num_timesteps={int(getattr(self, 'num_timesteps', 0))} "
                f"train_calls={train_calls} "
                f"train_sec_total={train_total:.2f} "
                f"avg_train_call_ms={avg_ms:.2f}",
                flush=True,
            )
            self._timing_hb_last_sec = now
