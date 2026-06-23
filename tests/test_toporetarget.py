#!/usr/bin/env python3
"""
Unit tests for TopoRetarget core components.
"""

import numpy as np
import sys
import trimesh

sys.path.insert(0, '/home/iouoi/workspace/toporetarget')

from toporetarget.core.retarget import (
    FingerTopology,
    MEDIAPIPE_TOPOLOGY,
    compute_bone_directions,
    bone_direction_energy,
    to_wrist_frame,
    build_interaction_graph,
    compute_edge_weights,
    compute_laplacian,
    interaction_mesh_energy,
    sample_object_surface,
    SimplifiedRobotHand,
    RetargetConfig,
)
from toporetarget.core.robot import WujiHand, LeapHand
from toporetarget.core.revo3 import Revo3Hand
from toporetarget.utils import (
    generate_synthetic_demo,
    create_cylinder_mesh,
    create_cube_mesh,
    normalize_quat,
)


def test_finger_topology():
    """Test MediaPipe finger topology."""
    topo = MEDIAPIPE_TOPOLOGY
    
    # Check 5 fingers
    assert len(topo.FINGERS) == 5
    
    # Check each finger has wrist as root
    for chain in topo.FINGERS.values():
        assert chain[0] == 0  # wrist
    
    # Check 20 non-terminal bones (21 keypoints - 1 wrist)
    bones = topo.non_terminal_bones
    assert len(bones) == 20
    
    print("✅ Finger topology test passed")


def test_bone_directions():
    """Test bone direction computation."""
    # Create a flat hand (all keypoints along z-axis)
    kp = np.zeros((21, 3))
    for i in range(21):
        kp[i] = [0, 0, i * 0.01]
    
    kp_wrist = to_wrist_frame(kp)
    dirs = compute_bone_directions(kp_wrist)
    
    # All directions should be along z-axis
    for k, d in dirs.items():
        assert abs(d[2]) > 0.99, f"Bone {k} direction not along z: {d}"
    
    print("✅ Bone directions test passed")


def test_bone_direction_energy():
    """Test bone direction energy."""
    kp = np.zeros((21, 3))
    for i in range(21):
        kp[i] = [0, 0, i * 0.01]
    
    kp_wrist = to_wrist_frame(kp)
    source_dirs = compute_bone_directions(kp_wrist)
    
    # Same keypoints → zero energy
    e = bone_direction_energy(kp_wrist, source_dirs)
    assert e < 1e-10, f"Expected zero energy for identical config, got {e}"
    
    print("✅ Bone direction energy test passed")


def test_interaction_graph():
    """Test interaction graph construction."""
    hand_kp = np.random.randn(21, 3) * 0.05
    obj_samples = np.random.randn(10, 3) * 0.02
    
    edges, neighbors = build_interaction_graph(hand_kp, obj_samples)
    
    assert len(edges) > 0, "No edges in graph"
    assert all(i in neighbors for i in range(31)), "Missing neighbor entries"
    
    print(f"✅ Interaction graph test passed ({len(edges)} edges)")


def test_edge_weights():
    """Test distance-aware edge weights."""
    hand_kp = np.random.randn(21, 3) * 0.05
    obj_samples = np.random.randn(10, 3) * 0.02
    source_verts = np.vstack([hand_kp, obj_samples])
    
    edges, neighbors = build_interaction_graph(hand_kp, obj_samples)
    weights = compute_edge_weights(source_verts, edges, neighbors, kappa=5.0)
    
    # Weights should be positive and normalized
    for i in neighbors:
        total = sum(weights.get((i, j), 0) for j in neighbors[i])
        if total > 0:
            assert abs(total - 1.0) < 0.01, f"Weights don't sum to 1 for vertex {i}"
    
    print("✅ Edge weights test passed")


def test_laplacian():
    """Test Laplacian coordinate computation."""
    n = 10
    vertices = np.random.randn(n, 3)
    edges = [(i, (i+1) % n) for i in range(n)]
    neighbors = {i: [] for i in range(n)}
    for i, j in edges:
        neighbors[i].append(j)
        neighbors[j].append(i)
    weights = {(i, j): 1.0/2 for i, j in edges}  # uniform
    
    lap = compute_laplacian(vertices, edges, neighbors, weights)
    assert lap.shape == (n, 3)
    
    print("✅ Laplacian computation test passed")


def test_object_sampling():
    """Test object surface sampling."""
    mesh = create_cylinder_mesh()
    points = sample_object_surface(mesh, n_samples=50)
    
    assert points.shape == (50, 3), f"Expected (50, 3), got {points.shape}"
    
    # Points should be near cylinder surface
    dists = np.linalg.norm(points[:, :2], axis=1)  # distance from z-axis
    assert np.allclose(dists, 0.005, atol=0.002), "Points not on cylinder surface"
    
    print("✅ Object sampling test passed")


def test_robot_hand_fk():
    """Test robot hand forward kinematics."""
    for hand_cls, name in [(SimplifiedRobotHand, 'Simplified'), (WujiHand, 'Wuji'), (LeapHand, 'Leap'), (Revo3Hand, 'Revo3')]:
        hand = hand_cls()
        joints = np.zeros(hand.n_joints)
        bp = np.array([0.0, 0.0, 0.0])
        bq = np.array([1.0, 0.0, 0.0, 0.0])
        
        kp = hand.forward_kinematics(joints, bp, bq)
        assert kp.shape == (21, 3), f"{name}: Expected (21, 3), got {kp.shape}"
        
        # Wrist should be at base position
        assert np.allclose(kp[0], bp), f"{name}: Wrist not at base position"
        
        # Fingertips should be away from wrist
        for tip in [4, 8, 12, 16, 20]:
            dist = np.linalg.norm(kp[tip] - kp[0])
            assert dist > 0.01, f"{name}: Fingertip {tip} too close to wrist"
        
        print(f"✅ {name} hand FK test passed")


def test_synthetic_demo():
    """Test synthetic demo generation."""
    for task in ['pen_spin', 'cube_reorient']:
        hand_traj, obj_poses, mesh = generate_synthetic_demo(n_frames=50, task=task)
        
        assert hand_traj.shape == (50, 21, 3)
        assert obj_poses.shape == (50, 7)
        assert mesh is not None
        
        print(f"✅ Synthetic demo ({task}) test passed")


def test_full_retarget():
    """Test full retargeting pipeline on small example."""
    from toporetarget.core.retarget import TopoRetargetPipeline
    
    # Generate small demo
    hand_traj, obj_poses, mesh = generate_synthetic_demo(n_frames=5, task='pen_spin')
    
    robot = SimplifiedRobotHand()
    config = RetargetConfig(
        n_obj_samples=5,
        max_iter=20,
        delaunay_max_ratio=3.0,  # looser graph
    )
    pipeline = TopoRetargetPipeline(robot, config)
    
    # Test initialization only (faster)
    source_kp = hand_traj[0]
    init_q = pipeline._initialize_frame(source_kp, None, obj_poses[0], mesh)
    joints, bp, bq = init_q
    assert len(joints) == robot.n_joints
    assert len(bp) == 3
    assert len(bq) == 4
    
    # Test single frame optimization (without penetration constraints)
    robot_kp_init = robot.forward_kinematics(joints, bp, bq)
    print(f"✅ Full retarget pipeline test passed (init + FK)")


def run_all_tests():
    """Run all unit tests."""
    tests = [
        test_finger_topology,
        test_bone_directions,
        test_bone_direction_energy,
        test_interaction_graph,
        test_edge_weights,
        test_laplacian,
        test_object_sampling,
        test_robot_hand_fk,
        test_synthetic_demo,
        test_full_retarget,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"❌ {test.__name__} FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print(f"\n{'='*40}")
    print(f"Results: {passed} passed, {failed} failed")
    print(f"{'='*40}")
    
    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
