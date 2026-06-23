#!/usr/bin/env python3
"""
TopoRetarget Demo: Generate synthetic demo and run retargeting pipeline.

Usage:
    python demo.py [--task pen_spin|cube_reorient] [--hand wuji|leap|simplified] [--frames 100]
"""

import numpy as np
import argparse
import sys

# Add project root to path
sys.path.insert(0, '/home/iouoi/workspace/toporetarget')

from toporetarget import TopoRetargetPipeline, RetargetConfig
from toporetarget.core.robot import WujiHand, LeapHand
from toporetarget.core.retarget import SimplifiedRobotHand
from toporetarget.utils import (
    generate_synthetic_demo,
    create_cylinder_mesh,
    create_cube_mesh,
    save_robot_trajectory,
    visualize_retargeting,
)


def main():
    parser = argparse.ArgumentParser(description='TopoRetarget Demo')
    parser.add_argument('--task', type=str, default='pen_spin', choices=['pen_spin', 'cube_reorient'])
    parser.add_argument('--hand', type=str, default='simplified', choices=['wuji', 'leap', 'simplified'])
    parser.add_argument('--frames', type=int, default=100)
    parser.add_argument('--visualize', action='store_true', help='Show visualization')
    parser.add_argument('--save', type=str, default=None, help='Save output trajectory')
    args = parser.parse_args()
    
    print(f"=== TopoRetarget Demo ===")
    print(f"Task: {args.task}")
    print(f"Hand: {args.hand}")
    print(f"Frames: {args.frames}")
    print()
    
    # Step 1: Generate synthetic demonstration
    print("[1/4] Generating synthetic demonstration...")
    hand_traj, obj_poses, obj_mesh = generate_synthetic_demo(
        n_frames=args.frames,
        task=args.task
    )
    print(f"  Hand trajectory shape: {hand_traj.shape}")
    print(f"  Object poses shape: {obj_poses.shape}")
    print(f"  Mesh vertices: {len(obj_mesh.vertices)}")
    
    # Step 2: Create robot hand
    print(f"\n[2/4] Creating robot hand: {args.hand}")
    if args.hand == 'wuji':
        robot = WujiHand()
    elif args.hand == 'leap':
        robot = LeapHand()
    else:
        robot = SimplifiedRobotHand()
    print(f"  DOF: {robot.n_joints}")
    
    # Step 3: Setup and run retargeting
    print(f"\n[3/4] Running TopoRetarget pipeline...")
    config = RetargetConfig(
        n_obj_samples=30,
        max_iter=100,
    )
    pipeline = TopoRetargetPipeline(robot, config)
    
    robot_joints, robot_base_poses = pipeline.retarget(
        hand_traj, obj_poses, obj_mesh, verbose=True
    )
    print(f"  Output joints shape: {robot_joints.shape}")
    print(f"  Output base poses shape: {robot_base_poses.shape}")
    print(f"  Joint range: [{robot_joints.min():.4f}, {robot_joints.max():.4f}]")
    
    # Step 4: Save / Visualize
    if args.save:
        print(f"\n[4/4] Saving trajectory to {args.save}")
        save_robot_trajectory(robot_joints, robot_base_poses, args.save)
    
    if args.visualize:
        print(f"\n[4/4] Visualizing results...")
        # Show a sample frame
        sample_frame = args.frames // 4
        
        # Get robot keypoints for visualization
        joints = robot_joints[sample_frame]
        bp = robot_base_poses[sample_frame, :3]
        bq = robot_base_poses[sample_frame, 3:]
        robot_kp = robot.forward_kinematics(joints, bp, bq)
        
        source_kp = hand_traj[sample_frame]
        obj_samples = None  # Could extract from pipeline
        
        visualize_retargeting(
            source_kp, robot_kp, obj_samples,
            title=f"TopoRetarget Result (frame {sample_frame}, task={args.task})"
        )
    else:
        print(f"\n[4/4] Done! Use --visualize to see results, --save to export.")
    
    # Quick quality check
    print(f"\n=== Quality Metrics ===")
    # Check temporal smoothness
    joint_diffs = np.diff(robot_joints, axis=0)
    smoothness = np.mean(np.abs(joint_diffs))
    print(f"  Temporal smoothness (mean |Δq|): {smoothness:.6f}")
    
    # Check base pose stability
    base_diffs = np.diff(robot_base_poses[:, :3], axis=0)
    base_smoothness = np.mean(np.linalg.norm(base_diffs, axis=1))
    print(f"  Base motion smoothness: {base_smoothness:.6f} m/frame")


if __name__ == '__main__':
    main()
