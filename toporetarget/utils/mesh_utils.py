"""Utility functions for mesh operations, data loading, and visualization."""

import numpy as np
import trimesh
from typing import Optional, Tuple
from pathlib import Path


def load_object_mesh(path: str) -> trimesh.Trimesh:
    """Load object mesh from file. Supports OBJ, STL, GLB, etc."""
    mesh = trimesh.load(path, force='mesh')
    if isinstance(mesh, trimesh.Scene):
        # Extract the main mesh from scene
        meshes = []
        for geom in mesh.geometry.values():
            if isinstance(geom, trimesh.Trimesh):
                meshes.append(geom)
        if meshes:
            # Combine all meshes
            mesh = trimesh.util.concatenate(meshes)
        else:
            raise ValueError(f"No mesh geometry found in {path}")
    return mesh


def create_cylinder_mesh(radius: float = 0.005, height: float = 0.14, 
                         n_segments: int = 16) -> trimesh.Trimesh:
    """Create a pen/cylinder mesh for testing."""
    mesh = trimesh.creation.cylinder(radius=radius, height=height, sections=n_segments)
    return mesh


def create_cube_mesh(size: float = 0.065) -> trimesh.Trimesh:
    """Create a cube mesh for testing."""
    mesh = trimesh.creation.box(extents=[size]*3)
    return mesh


def load_mediapipe_trajectory(path: str) -> np.ndarray:
    """Load MediaPipe hand keypoint trajectory from .npy or .npz.
    
    Returns:
        (N, 21, 3) keypoints
    """
    data = np.load(path)
    if isinstance(data, np.lib.npyio.NpzFile):
        return data['keypoints']
    return data


def load_object_pose_trajectory(path: str) -> np.ndarray:
    """Load object pose trajectory from .npy or .npz.
    
    Returns:
        (N, 7) poses [pos(3) + quat(w,x,y,z)(4)]
    """
    data = np.load(path)
    if isinstance(data, np.lib.npyio.NpzFile):
        return data['poses']
    return data


def save_robot_trajectory(
    joints: np.ndarray,
    base_poses: np.ndarray,
    output_path: str
):
    """Save retargeted robot trajectory.
    
    Args:
        joints: (N, n_joints)
        base_poses: (N, 7)
        output_path: output .npz file
    """
    np.savez_compressed(
        output_path,
        joints=joints,
        base_poses=base_poses
    )


def normalize_quat(quat: np.ndarray) -> np.ndarray:
    """Normalize quaternion(s) to unit length. Input format: [w, x, y, z]."""
    if quat.ndim == 1:
        return quat / np.linalg.norm(quat)
    return quat / np.linalg.norm(quat, axis=-1, keepdims=True)


def quat_to_rotmat(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion [w,x,y,z] to 3x3 rotation matrix."""
    from scipy.spatial.transform import Rotation
    if quat.ndim == 1:
        return Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_matrix()
    return Rotation.from_quat(quat[:, [1,2,3,0]]).as_matrix()


def visualize_retargeting(
    source_kp: np.ndarray,
    robot_kp: np.ndarray,
    obj_samples: np.ndarray = None,
    title: str = "Retargeting Result"
):
    """Visualize source and retargeted hand keypoints using matplotlib.
    
    Args:
        source_kp: (21, 3) source hand keypoints
        robot_kp: (21, 3) retargeted robot keypoints
        obj_samples: (No, 3) optional object surface samples
        title: plot title
    """
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
    except ImportError:
        print("matplotlib not available for visualization")
        return
    
    fig = plt.figure(figsize=(14, 6))
    
    # MediaPipe connections
    connections = [
        (0,1),(1,2),(2,3),(3,4),  # thumb
        (0,5),(5,6),(6,7),(7,8),  # index
        (0,9),(9,10),(10,11),(11,12),  # middle
        (0,13),(13,14),(14,15),(15,16),  # ring
        (0,17),(17,18),(18,19),(19,20),  # pinky
        (5,9),(9,13),(13,17)  # palm
    ]
    
    for plot_idx, (kp, label) in enumerate([(source_kp, 'Source (Human)'), (robot_kp, 'Retargeted (Robot)')]):
        ax = fig.add_subplot(1, 2, plot_idx + 1, projection='3d')
        
        # Draw connections
        for i, j in connections:
            ax.plot([kp[i,0], kp[j,0]], [kp[i,1], kp[j,1]], [kp[i,2], kp[j,2]], 'b-', linewidth=1.5)
        
        # Draw keypoints
        ax.scatter(kp[:,0], kp[:,1], kp[:,2], c='red', s=20, zorder=5)
        
        # Draw object samples if provided
        if obj_samples is not None:
            ax.scatter(obj_samples[:,0], obj_samples[:,1], obj_samples[:,2], c='green', s=5, alpha=0.5)
        
        ax.set_title(f'{label}')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_zlabel('Z (m)')
        
        # Equal aspect
        max_range = np.max(np.ptp(kp, axis=0)) / 2
        mid = np.mean(kp, axis=0)
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def generate_synthetic_demo(
    n_frames: int = 100,
    task: str = 'pen_spin'
) -> Tuple[np.ndarray, np.ndarray, trimesh.Trimesh]:
    """Generate synthetic human hand + object demonstration for testing.
    
    Args:
        n_frames: number of frames
        task: 'pen_spin' or 'cube_reorient'
        
    Returns:
        hand_traj: (N, 21, 3) MediaPipe keypoints
        obj_poses: (N, 7) object poses
        obj_mesh: object mesh
    """
    hand_traj = np.zeros((n_frames, 21, 3))
    obj_poses = np.zeros((n_frames, 7))
    
    for t in range(n_frames):
        progress = t / n_frames * 2 * np.pi
        
        if task == 'pen_spin':
            # Pen rotating in hand
            obj_poses[t, :3] = [0.0, 0.0, 0.05]  # pen center
            obj_poses[t, 3:] = normalize_quat(np.array([
                np.cos(progress * 0.5),
                np.sin(progress * 0.5) * 0.3,
                0.0,
                np.sin(progress * 0.5) * 0.95
            ]))
            
            # Hand keypoints around the pen
            hand_traj[t, 0] = [0.0, 0.0, 0.0]  # wrist
            # Fingers wrapped around pen with varying angles
            for fi in range(5):
                angle = progress + fi * 2 * np.pi / 5
                for ki in range(4):
                    r = 0.015 + ki * 0.003
                    hand_traj[t, fi*4 + ki + 1] = [
                        r * np.cos(angle),
                        r * np.sin(angle),
                        0.05 - 0.02 + ki * 0.01
                    ]
        elif task == 'cube_reorient':
            # Cube being reoriented
            obj_poses[t, :3] = [0.0, 0.0, 0.06]
            roll = progress * 0.3
            obj_poses[t, 3:] = normalize_quat(np.array([
                np.cos(roll), np.sin(roll), 0, 0
            ]))
            
            hand_traj[t, 0] = [0.0, 0.0, 0.0]
            for fi in range(5):
                angle = fi * 2 * np.pi / 5 + 0.2 * np.sin(progress)
                for ki in range(4):
                    r = 0.025 + ki * 0.005
                    hand_traj[t, fi*4 + ki + 1] = [
                        r * np.cos(angle),
                        r * np.sin(angle),
                        0.04 + ki * 0.01
                    ]
    
    if task == 'pen_spin':
        mesh = create_cylinder_mesh(radius=0.005, height=0.14)
    else:
        mesh = create_cube_mesh(size=0.065)
    
    return hand_traj, obj_poses, mesh
