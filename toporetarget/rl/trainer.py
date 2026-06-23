"""PPO training loop for reference tracking."""

import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional
from collections import deque

from .tracking_controller import (
    ActorCritic, RLConfig, ReferenceBuffer,
    compute_tracking_reward, DomainRandomizer,
)


class PPOTrainer:
    """PPO trainer for reference tracking policy.
    
    This is a framework that interfaces with a gym-like environment.
    The actual physics simulation (Isaac Gym / MuJoCo / dm_control) 
    provides the step() and reset() interface.
    """
    
    def __init__(
        self,
        policy: ActorCritic,
        config: RLConfig = None,
        device: torch.device = None
    ):
        self.policy = policy.to(device)
        self.config = config or RLConfig()
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.optimizer = torch.optim.Adam(
            self.policy.parameters(), lr=self.config.lr, eps=1e-5
        )
        self.randomizer = DomainRandomizer(self.config)
    
    def compute_gae(
        self,
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_values: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute GAE advantages."""
        cfg = self.config
        advantages = torch.zeros_like(rewards)
        last_gae = 0
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_val = next_values
            else:
                next_val = values[t + 1]
            next_non_terminal = 1.0 - dones[t].float()
            delta = rewards[t] + cfg.gamma * next_val * next_non_terminal - values[t]
            advantages[t] = last_gae = delta + cfg.gamma * cfg.gae_lambda * next_non_terminal * last_gae
        
        returns = advantages + values
        return advantages, returns
    
    def update(
        self,
        rollout_buffer: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """PPO update step."""
        cfg = self.config
        
        obs = rollout_buffer['obs']
        actions = rollout_buffer['actions']
        old_logprobs = rollout_buffer['logprobs']
        advantages = rollout_buffer['advantages']
        returns = rollout_buffer['returns']
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Optimize for n_epochs
        total_loss = 0
        policy_loss = 0
        value_loss = 0
        entropy_loss = 0
        
        for _ in range(cfg.n_epochs):
            # Random minibatch
            perm = torch.randperm(len(obs))
            for start in range(0, len(obs), len(obs) // cfg.n_minibatches):
                end = start + len(obs) // cfg.n_minibatches
                mb_idx = perm[start:end]
                
                mb_obs = obs[mb_idx]
                mb_actions = actions[mb_idx]
                mb_old_logprobs = old_logprobs[mb_idx]
                mb_advantages = advantages[mb_idx]
                mb_returns = returns[mb_idx]
                
                # Forward pass
                action_mean, action_logstd, value = self.policy(mb_obs)
                dist = torch.distributions.Normal(action_mean, torch.exp(action_logstd))
                new_logprobs = dist.log_prob(mb_actions).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()
                
                # Policy loss (clipped surrogate)
                ratio = torch.exp(new_logprobs - mb_old_logprobs)
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * mb_advantages
                p_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                v_loss = 0.5 * F.mse_loss(value.squeeze(), mb_returns)
                
                # Total loss
                loss = p_loss + cfg.value_coef * v_loss - cfg.entropy_coef * entropy
                
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), cfg.max_grad_norm)
                self.optimizer.step()
                
                total_loss += loss.item()
                policy_loss += p_loss.item()
                value_loss += v_loss.item()
                entropy_loss += entropy.item()
        
        n_updates = cfg.n_epochs * cfg.n_minibatches
        return {
            'loss': total_loss / n_updates,
            'policy_loss': policy_loss / n_updates,
            'value_loss': value_loss / n_updates,
            'entropy': entropy_loss / n_updates,
        }
    
    def collect_rollouts(
        self,
        env,  # gym-like environment
        reference_buffer: ReferenceBuffer,
    ) -> Dict[str, torch.Tensor]:
        """Collect rollout data from environments."""
        cfg = self.config
        
        obs = env.reset()
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs).float().to(self.device)
        
        # Storage
        rollout_obs = []
        rollout_actions = []
        rollout_logprobs = []
        rollout_rewards = []
        rollout_values = []
        rollout_dones = []
        
        for step in range(cfg.n_steps):
            # Policy forward
            with torch.no_grad():
                action_mean, action_logstd, value = self.policy(obs)
                dist = torch.distributions.Normal(action_mean, torch.exp(action_logstd))
                action = dist.sample()
                logprob = dist.log_prob(action).sum(dim=-1)
            
            # Environment step
            next_obs, reward, done, info = env.step(action)
            if not isinstance(next_obs, torch.Tensor):
                next_obs = torch.from_numpy(next_obs).float().to(self.device)
            if not isinstance(reward, torch.Tensor):
                reward = torch.from_numpy(reward).float().to(self.device)
            
            # Store
            rollout_obs.append(obs)
            rollout_actions.append(action)
            rollout_logprobs.append(logprob)
            rollout_rewards.append(reward)
            rollout_values.append(value.squeeze())
            rollout_dones.append(done)
            
            obs = next_obs
        
        # Compute GAE
        with torch.no_grad():
            _, _, next_value = self.policy(obs)
        
        rollout_obs = torch.stack(rollout_obs)
        rollout_actions = torch.stack(rollout_actions)
        rollout_logprobs = torch.stack(rollout_logprobs)
        rollout_rewards = torch.stack(rollout_rewards)
        rollout_values = torch.stack(rollout_values)
        rollout_dones = torch.stack(rollout_dones)
        
        advantages, returns = self.compute_gae(
            rollout_rewards, rollout_values, rollout_dones, next_value.squeeze()
        )
        
        return {
            'obs': rollout_obs,
            'actions': rollout_actions,
            'logprobs': rollout_logprobs,
            'advantages': advantages,
            'returns': returns,
        }
    
    def train(
        self,
        env,
        reference_buffer: ReferenceBuffer,
        total_timesteps: int = None,
        eval_interval: int = 10000,
        save_interval: int = 50000,
        save_path: str = "checkpoints"
    ):
        """Main training loop."""
        total_timesteps = total_timesteps or self.config.total_timesteps
        timestep = 0
        episode_rewards = deque(maxlen=100)
        
        while timestep < total_timesteps:
            # Collect rollouts
            rollout = self.collect_rollouts(env, reference_buffer)
            
            # Update policy
            metrics = self.update(rollout)
            
            timestep += self.config.n_steps * self.config.n_envs
            
            # Logging
            episode_rewards.extend(rollout['rewards'].flatten().tolist()[:self.config.n_envs])
            
            if timestep % eval_interval == 0:
                mean_reward = np.mean(episode_rewards) if episode_rewards else 0
                print(f"Step {timestep}/{total_timesteps} | "
                      f"Mean reward: {mean_reward:.3f} | "
                      f"Loss: {metrics['loss']:.4f} | "
                      f"Entropy: {metrics['entropy']:.4f}")
            
            if timestep % save_interval == 0:
                self.save(save_path, timestep)
    
    def save(self, path: str, timestep: int):
        """Save model checkpoint."""
        import os
        os.makedirs(path, exist_ok=True)
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'timestep': timestep,
        }, f"{path}/checkpoint_{timestep}.pt")
        print(f"Saved checkpoint at step {timestep}")
    
    def load(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"Loaded checkpoint from step {checkpoint['timestep']}")


# Need F import for PPO update
import torch.nn.functional as F
