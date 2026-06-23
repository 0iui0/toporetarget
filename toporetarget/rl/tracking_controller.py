"""
PPO RL Tracking Controller for TopoRetarget.

Minimal reference-tracking RL setup as described in Sec. 4 of the paper.
Uses PPO to train a policy that tracks retargeted trajectories via residual actions.

Action: q_target = q_ref(t) + a_t
Observation: [joint_state, prev_action, object_info, reference_lookahead]
Reward: w_obj * r_obj + w_link * r_link + w_joint * r_joint + w_smooth * r_smooth

Supports both Isaac Gym and Gymnasium/MuJoCo backends.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple, List
from dataclasses import dataclass, field


@dataclass
class RLConfig:
    """RL training configuration (Appendix A.5 parameters)."""
    # Reward weights
    w_obj: float = 3.0
    w_link: float = 2.0
    w_joint: float = 1.0
    w_smooth: float = 0.5
    
    # Reference tracking
    ref_lookahead: int = 10  # L in paper: lookahead reference frames
    
    # PPO hyperparameters
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 1.0
    n_epochs: int = 4
    n_minibatches: int = 4
    
    # Training
    n_envs: int = 4096
    n_steps: int = 16  # rollout steps per update
    total_timesteps: int = 10_000_000
    episode_length: int = 200  # finite horizon
    
    # Domain randomization
    obj_mass_range: Tuple[float, float] = (0.03, 0.1)
    obj_com_range: float = 0.01
    contact_stiffness_range: Tuple[float, float] = (0.5, 2.0)
    actuator_gain_range: Tuple[float, float] = (0.8, 1.2)
    joint_damping_range: Tuple[float, float] = (0.5, 1.5)
    link_inertia_range: Tuple[float, float] = (0.8, 1.2)
    obj_perturbation_std: float = 0.01
    
    # Network
    hidden_dim: int = 256
    n_layers: int = 3


class ActorCritic(nn.Module):
    """MLP Actor-Critic network for reference tracking policy."""
    
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        n_layers: int = 3
    ):
        super().__init__()
        
        # Shared torso
        layers = []
        in_dim = obs_dim
        for _ in range(n_layers):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
            ])
            in_dim = hidden_dim
        self.torso = nn.Sequential(*layers)
        
        # Policy head (Gaussian)
        self.policy_mean = nn.Linear(hidden_dim, action_dim)
        self.policy_logstd = nn.Parameter(torch.zeros(action_dim))
        
        # Value head
        self.value = nn.Linear(hidden_dim, 1)
        
        # Initialize
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy_mean.weight, gain=0.01)
        nn.init.orthogonal_(self.value.weight, gain=1.0)
    
    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (action_mean, action_logstd, value)."""
        features = self.torso(obs)
        action_mean = self.policy_mean(features)
        action_logstd = self.policy_logstd.expand_as(action_mean)
        value = self.value(features)
        return action_mean, action_logstd, value


class ReferenceBuffer:
    """Manages reference trajectories for RL training.
    
    Stores retargeted trajectories and provides frame sampling at reset.
    """
    
    def __init__(
        self,
        robot_joints: np.ndarray,      # (N, n_joints)
        robot_base_poses: np.ndarray,   # (N, 7)
        obj_poses: np.ndarray,          # (N, 7)
        link_positions: np.ndarray,     # (N, L, 3) tracked link positions
        episode_length: int = 200,
        lookahead: int = 10
    ):
        self.robot_joints = torch.from_numpy(robot_joints).float()
        self.robot_base_poses = torch.from_numpy(robot_base_poses).float()
        self.obj_poses = torch.from_numpy(obj_poses).float()
        self.link_positions = torch.from_numpy(link_positions).float()
        self.episode_length = episode_length
        self.lookahead = lookahead
        self.n_frames = len(robot_joints)
    
    def sample_start_frame(self) -> int:
        """Sample a random start frame, ensuring enough room for episode."""
        max_start = max(0, self.n_frames - self.episode_length - self.lookahead)
        return np.random.randint(0, max_start + 1)
    
    def get_reference(
        self,
        start_frame: int,
        step: int,
        device: torch.device = torch.device('cpu')
    ) -> Dict[str, torch.Tensor]:
        """Get reference data for current step.
        
        Returns dict with current and lookahead references.
        """
        frame = start_frame + step
        frame = min(frame, self.n_frames - 1 - self.lookahead)
        
        return {
            'joint_ref': self.robot_joints[frame].to(device),
            'base_ref': self.robot_base_poses[frame, :3].to(device),
            'obj_ref': self.obj_poses[frame, :3].to(device),
            'link_ref': self.link_positions[frame].to(device),
            # Lookahead
            'joint_ref_lk': self.robot_joints[frame + self.lookahead].to(device),
            'base_ref_lk': self.robot_base_poses[frame + self.lookahead, :3].to(device),
            'obj_ref_lk': self.obj_poses[frame + self.lookahead, :3].to(device),
            'link_ref_lk': self.link_positions[frame + self.lookahead].to(device),
        }


def compute_tracking_reward(
    obs_dict: Dict[str, torch.Tensor],
    reward_weights: RLConfig = None
) -> torch.Tensor:
    """Compute tracking reward.
    
    r = w_obj * r_obj + w_link * r_link + w_joint * r_joint + w_smooth * r_smooth
    """
    if reward_weights is None:
        reward_weights = RLConfig()
    
    w = reward_weights
    
    # r_obj: object pose tracking
    obj_pos = obs_dict.get('obj_pos')
    obj_ref = obs_dict.get('obj_ref')
    if obj_pos is not None and obj_ref is not None:
        r_obj = torch.exp(-10.0 * torch.norm(obj_pos - obj_ref, dim=-1))
    else:
        r_obj = torch.zeros(obj_pos.shape[0]) if obj_pos is not None else torch.tensor(0.0)
    
    # r_link: hand link position tracking
    link_pos = obs_dict.get('link_pos')
    link_ref = obs_dict.get('link_ref')
    if link_pos is not None and link_ref is not None:
        r_link = torch.exp(-10.0 * torch.norm(link_pos - link_ref, dim=-1)).mean(dim=-1)
    else:
        r_link = torch.zeros_like(r_obj)
    
    # r_joint: finger joint tracking
    joint_pos = obs_dict.get('joint_pos')
    joint_ref = obs_dict.get('joint_ref')
    if joint_pos is not None and joint_ref is not None:
        r_joint = torch.exp(-5.0 * torch.norm(joint_pos - joint_ref, dim=-1))
    else:
        r_joint = torch.zeros_like(r_obj)
    
    # r_smooth: action smoothness
    prev_action = obs_dict.get('prev_action', None)
    curr_action = obs_dict.get('curr_action', None)
    if prev_action is not None and curr_action is not None:
        r_smooth = -torch.norm(curr_action - prev_action, dim=-1)
    else:
        r_smooth = torch.zeros_like(r_obj)
    
    return w.w_obj * r_obj + w.w_link * r_link + w.w_joint * r_joint + w.w_smooth * r_smooth


class DomainRandomizer:
    """Domain randomization for sim-to-real transfer."""
    
    def __init__(self, config: RLConfig = None):
        self.config = config or RLConfig()
    
    def randomize(self, env_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Generate random domain parameters for given env ids."""
        n = len(env_ids)
        cfg = self.config
        
        return {
            'obj_mass': torch.empty(n).uniform_(*cfg.obj_mass_range),
            'obj_com_offset': torch.empty(n, 3).uniform_(-cfg.obj_com_range, cfg.obj_com_range),
            'contact_stiffness': torch.empty(n).uniform_(*cfg.contact_stiffness_range),
            'actuator_gain': torch.empty(n).uniform_(*cfg.actuator_gain_range),
            'joint_damping': torch.empty(n).uniform_(*cfg.joint_damping_range),
            'link_inertia': torch.empty(n).uniform_(*cfg.link_inertia_range),
        }


def compute_link_positions(
    robot_keypoints: np.ndarray,
    tracked_links: List[int] = None
) -> np.ndarray:
    """Extract tracked link positions from robot keypoints.
    
    Args:
        robot_keypoints: (N, 21, 3) or (21, 3) robot keypoints
        tracked_links: list of keypoint indices to track (default: fingertips)
        
    Returns:
        (N, L, 3) tracked link positions
    """
    if tracked_links is None:
        # Track fingertips by default: indices 4, 8, 12, 16, 20
        tracked_links = [4, 8, 12, 16, 20]
    
    if robot_keypoints.ndim == 2:
        return robot_keypoints[tracked_links]
    return robot_keypoints[:, tracked_links]
