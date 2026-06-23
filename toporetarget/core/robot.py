"""
Robot hand models for TopoRetarget.
"""

import numpy as np
from typing import Optional, Dict, List
from dataclasses import dataclass, field

from .retarget import RobotHand, FingerTopology, MEDIAPIPE_TOPOLOGY, to_wrist_frame


class WujiHand(RobotHand):
    """Wuji Hand model as used in the TopoRetarget paper.

    16-DOF dexterous hand with 5 fingers.
    Based on the Wuji Hand specifications from the paper.
    """

    def __init__(self):
        super().__init__(n_joints=16)

        # Wuji Hand finger joint counts: thumb(4) + index(3) + middle(3) + ring(3) + pinky(3) = 16
        self.finger_joint_counts = [4, 3, 3, 3, 3]
        self.finger_names = ['thumb', 'index', 'middle', 'ring', 'pinky']

        # Approximate dimensions (meters)
        self.palm_size = np.array([0.08, 0.06, 0.02])

        # Finger base positions relative to palm center
        self.finger_bases = np.array([
            [0.035, -0.01, 0.015],   # thumb (lateral, forward, up)
            [0.0, 0.0, 0.025],        # index
            [0.0, 0.0, 0.01],         # middle
            [0.0, 0.0, -0.005],       # ring
            [0.0, 0.0, -0.02],        # pinky
        ])

        # Segment lengths per finger (meters)
        self.segment_lengths = {
            'thumb':  [0.035, 0.025, 0.02, 0.015],
            'index':  [0.04, 0.025, 0.018],
            'middle': [0.045, 0.03, 0.02],
            'ring':   [0.04, 0.025, 0.018],
            'pinky':  [0.03, 0.02, 0.015],
        }

        # Joint limits
        self.joint_limits = np.array([
            # Thumb: abduction, flexion, flexion, flexion
            [-0.3, 1.2], [-0.5, 1.5], [-0.3, 1.8], [-0.2, 1.5],
            # Index: abduction, flexion, flexion
            [-0.2, 0.8], [-0.1, 1.8], [-0.1, 1.5],
            # Middle: abduction, flexion, flexion
            [-0.15, 0.6], [-0.1, 1.8], [-0.1, 1.5],
            # Ring: abduction, flexion, flexion
            [-0.15, 0.6], [-0.1, 1.8], [-0.1, 1.5],
            # Pinky: abduction, flexion, flexion
            [-0.2, 0.8], [-0.1, 1.8], [-0.1, 1.5],
        ])

    def forward_kinematics(self, joints: np.ndarray, base_pos: np.ndarray,
                           base_quat: np.ndarray) -> np.ndarray:
        """Compute 21 keypoints matching MediaPipe layout."""
        from scipy.spatial.transform import Rotation

        keypoints = np.zeros((21, 3))
        keypoints[0] = base_pos

        # Convert quaternion
        quat_scipy = [base_quat[1], base_quat[2], base_quat[3], base_quat[0]]
        palm_rot = Rotation.from_quat(quat_scipy)

        kp_idx = 1
        joint_idx = 0

        for fi, fname in enumerate(self.finger_names):
            base_local = self.finger_bases[fi]
            base_world = base_pos + palm_rot.apply(base_local)
            keypoints[kp_idx] = base_world  # CMC/MCP

            # Initial finger direction
            if fname == 'thumb':
                direction = palm_rot.apply(np.array([0.5, 0.3, 0.8]))
            else:
                direction = palm_rot.apply(np.array([0.85, 0.0, -0.15]))
            direction = direction / np.linalg.norm(direction)

            n_joints = self.finger_joint_counts[fi]
            lengths = self.segment_lengths[fname]

            # Each finger occupies 4 MediaPipe keypoints (kp_idx, kp_idx+1, kp_idx+2, kp_idx+3)
            # kp_idx = MCP, kp_idx+1 = PIP, kp_idx+2 = DIP, kp_idx+3 = TIP
            # n_joints may be 3 or 4, but we only write up to kp_idx+3
            n_write = min(n_joints, 3)  # max 3 segments per finger
            for bi in range(n_write):
                if joint_idx < len(joints):
                    angle = joints[joint_idx]
                    joint_idx += 1
                else:
                    angle = 0.0

                # Apply curl
                axis = palm_rot.apply(np.array([0, 1, 0]))
                curl_rot = Rotation.from_rotvec(angle * axis)
                direction = curl_rot.apply(direction)
                direction = direction / np.linalg.norm(direction)

                seg_len = lengths[bi] if bi < len(lengths) else 0.01
                pos = keypoints[kp_idx + bi] + direction * seg_len
                keypoints[kp_idx + bi + 1] = pos

            # If n_joints > 3 (e.g., thumb with 4 joints), consume remaining joint indices
            # without writing extra keypoints
            for bi in range(n_write, n_joints):
                if joint_idx < len(joints):
                    joint_idx += 1  # just skip

            kp_idx += 4  # 4 keypoints per finger in MediaPipe layout

        return keypoints


class LeapHand(RobotHand):
    """Leap Hand model for retargeting.

    16-DOF dexterous hand similar to anthropomorphic design.
    """

    def __init__(self):
        super().__init__(n_joints=16)

        self.finger_joint_counts = [4, 3, 3, 3, 3]
        self.finger_names = ['thumb', 'index', 'middle', 'ring', 'pinky']

        self.finger_bases = np.array([
            [0.03, -0.005, 0.02],    # thumb
            [0.0, 0.0, 0.022],         # index
            [0.0, 0.0, 0.008],         # middle
            [0.0, 0.0, -0.006],        # ring
            [0.0, 0.0, -0.02],         # pinky
        ])

        self.segment_lengths = {
            'thumb':  [0.032, 0.022, 0.018, 0.012],
            'index':  [0.038, 0.022, 0.016],
            'middle': [0.042, 0.026, 0.018],
            'ring':   [0.038, 0.022, 0.016],
            'pinky':  [0.028, 0.018, 0.013],
        }

        self.joint_limits = np.array([
            [-0.3, 1.0], [-0.5, 1.4], [-0.3, 1.6], [-0.2, 1.4],
            [-0.2, 0.7], [-0.1, 1.7], [-0.1, 1.4],
            [-0.15, 0.5], [-0.1, 1.7], [-0.1, 1.4],
            [-0.15, 0.5], [-0.1, 1.7], [-0.1, 1.4],
            [-0.2, 0.7], [-0.1, 1.7], [-0.1, 1.4],
        ])

    def forward_kinematics(self, joints: np.ndarray, base_pos: np.ndarray,
                           base_quat: np.ndarray) -> np.ndarray:
        """Compute 21 keypoints matching MediaPipe layout."""
        from scipy.spatial.transform import Rotation

        keypoints = np.zeros((21, 3))
        keypoints[0] = base_pos

        quat_scipy = [base_quat[1], base_quat[2], base_quat[3], base_quat[0]]
        palm_rot = Rotation.from_quat(quat_scipy)

        kp_idx = 1
        joint_idx = 0

        for fi, fname in enumerate(self.finger_names):
            base_local = self.finger_bases[fi]
            base_world = base_pos + palm_rot.apply(base_local)
            keypoints[kp_idx] = base_world

            if fname == 'thumb':
                direction = palm_rot.apply(np.array([0.5, 0.2, 0.85]))
            else:
                direction = palm_rot.apply(np.array([0.9, 0.0, -0.1]))
            direction = direction / np.linalg.norm(direction)

            n_joints = self.finger_joint_counts[fi]
            lengths = self.segment_lengths[fname]

            n_write = min(n_joints, 3)  # max 3 segments per finger in MediaPipe
            for bi in range(n_write):
                if joint_idx < len(joints):
                    angle = joints[joint_idx]
                    joint_idx += 1
                else:
                    angle = 0.0

                axis = palm_rot.apply(np.array([0, 1, 0]))
                curl_rot = Rotation.from_rotvec(angle * axis)
                direction = curl_rot.apply(direction)
                direction = direction / np.linalg.norm(direction)

                seg_len = lengths[bi] if bi < len(lengths) else 0.01
                pos = keypoints[kp_idx + bi] + direction * seg_len
                keypoints[kp_idx + bi + 1] = pos

            # Consume remaining joint indices without writing extra keypoints
            for bi in range(n_write, n_joints):
                if joint_idx < len(joints):
                    joint_idx += 1

            kp_idx += 4

        return keypoints


def create_robot_hand(hand_name: str, **kwargs) -> 'RobotHand':
    """Factory function for robot hands."""
    from .revo3 import Revo3Hand
    from .retarget import SimplifiedRobotHand

    hands = {
        'wuji': WujiHand,
        'leap': LeapHand,
        'revo3': Revo3Hand,
        'simplified': SimplifiedRobotHand,
    }

    if hand_name.lower() not in hands:
        raise ValueError(f"Unknown hand: {hand_name}. Available: {list(hands.keys())}")

    return hands[hand_name.lower()](**kwargs)
