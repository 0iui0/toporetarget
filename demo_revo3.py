#!/usr/bin/env python3
"""
Revo3 + TopoRetarget Demo with MuJoCo Visualization.

Requirements:
    pip install mujoco

Usage:
    python demo_revo3.py [--frames 10] [--save result.npy] [--no-viewer]
"""

import numpy as np
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from toporetarget import TopoRetargetPipeline, RetargetConfig
from toporetarget.core.revo3 import Revo3Hand, create_revo3_mjcf_scene
from toporetarget.utils import generate_synthetic_demo


def main():
    parser = argparse.ArgumentParser(description='Revo3 TopoRetarget Demo')
    parser.add_argument('--mjcf', type=str, 
                        default='/tmp/brainco-description/revo3_system/mjcf/revo3_right.xml',
                        help='Path to Revo3 MJCF file')
    parser.add_argument('--frames', type=int, default=10)
    parser.add_argument('--save', type=str, default=None)
    parser.add_argument('--no-viewer', action='store_true')
    args = parser.parse_args()
    
    print("=" * 50)
    print("  Revo3 + TopoRetarget Demo")
    print("=" * 50)
    
    # Step 1: Create Revo3 hand model
    print(f"\n[1/4] Loading Revo3 hand model...")
    robot = Revo3Hand(mjcf_path=args.mjcf)
    print(f"  DOF: {robot.n_joints}")
    print(f"  Joints: {', '.join(robot.joint_names)}")
    
    # Step 2: Generate synthetic demonstration (MediaPipe format)
    print(f"\n[2/4] Generating synthetic demo ({args.frames} frames)...")
    hand_traj, obj_poses, mesh = generate_synthetic_demo(n_frames=args.frames, task='pen_spin')
    print(f"  Source keypoints: {hand_traj.shape}")
    print(f"  Object poses: {obj_poses.shape}")
    print(f"  Mesh: {len(mesh.vertices)} vertices")
    
    # Step 3: Run TopoRetarget
    print(f"\n[3/4] Running TopoRetarget...")
    config = RetargetConfig(
        n_obj_samples=20,
        max_iter=50,
        lambda_warm=10.0,
        lambda_bone=1.0,
        lambda_IM=1.0,
        kappa=5.0,
    )
    pipeline = TopoRetargetPipeline(robot, config)
    robot_joints, robot_base_poses = pipeline.retarget(
        hand_traj, obj_poses, mesh, verbose=True
    )
    
    print(f"\n  Output joints: {robot_joints.shape}")
    print(f"  Joint range: [{robot_joints.min():.4f}, {robot_joints.max():.4f}] rad")
    
    # Check joint limits
    lower, upper = robot.get_joint_limits()
    violations = 0
    for t in range(len(robot_joints)):
        for j in range(robot.n_joints):
            if robot_joints[t, j] < lower[j] - 0.01 or robot_joints[t, j] > upper[j] + 0.01:
                violations += 1
    print(f"  Joint limit violations: {violations}")
    
    # Temporal smoothness
    joint_diffs = np.diff(robot_joints, axis=0)
    smoothness = np.mean(np.abs(joint_diffs))
    print(f"  Temporal smoothness (mean |Δq|): {smoothness:.6f} rad/frame")
    
    # Step 4: MuJoCo visualization
    if not args.no_viewer:
        print(f"\n[4/4] Launching MuJoCo viewer...")
        try:
            import mujoco
            _visualize_mujoco(robot, robot_joints, robot_base_poses, args.mjcf, args.frames)
        except ImportError:
            print("  mujoco not installed, skipping visualization")
            print("  Install with: pip install mujoco")
    else:
        print(f"\n[4/4] Skipping viewer (--no-viewer)")
    
    # Save results
    if args.save:
        np.savez(args.save,
                 robot_joints=robot_joints,
                 robot_base_poses=robot_base_poses,
                 joint_names=robot.joint_names,
                 source_keypoints=hand_traj,
                 obj_poses=obj_poses)
        print(f"\n  Saved to {args.save}")
    
    print(f"\n{'=' * 50}")
    print(f"  Done!")
    print(f"{'=' * 50}")


def _visualize_mujoco(robot, robot_joints, robot_base_poses, mjcf_path, n_frames):
    """Visualize retargeted trajectory in MuJoCo viewer."""
    import mujoco
    
    # Create scene with actuators
    scene_xml = create_revo3_mjcf_scene(mjcf_path)
    
    # Write temp file
    tmp_path = '/tmp/revo3_scene.xml'
    with open(tmp_path, 'w') as f:
        f.write(scene_xml)
    
    # Load model
    model = mujoco.MjModel.from_xml_path(tmp_path)
    data = mujoco.MjData(model)
    
    # Print model info
    print(f"  Model: {model.nq} DOF, {model.nu} actuators")
    print(f"  Joint names in model:")
    for i in range(model.njnt):
        print(f"    [{i}] {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)}")
    
    # Verify joint mapping
    print(f"  Retarget joints: {robot.joint_names}")
    print(f"  Revo3 21 DOF vs Model {model.nu} actuators")
    
    # Launch viewer
    print(f"\n  Launching interactive viewer...")
    print(f"  (Close window to exit)")
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        frame = 0
        while viewer.is_running():
            t = frame % n_frames
            
            # Set joint positions from retarget
            joints = robot_joints[t]
            for i, name in enumerate(robot.joint_names):
                # Find joint in model
                full_name = f"right_{name}_joint"
                joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, full_name)
                if joint_id >= 0:
                    data.qpos[joint_id] = joints[i]
            
            # Set base position
            bp = robot_base_poses[t, :3]
            bq = robot_base_poses[t, 3:]  # [w,x,y,z]
            # Base is a free joint? Usually not for a standalone hand
            # Skip base setting for now
            
            mujoco.mj_step(model, data)
            viewer.sync()
            frame += 1


if __name__ == '__main__':
    main()
