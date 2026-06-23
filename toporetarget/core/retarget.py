"""
TopoRetarget: Interaction-Preserving Hand-Object Retargeting

Core retargeting pipeline implementation based on:
  Wu et al., "TopoRetarget: Interaction-Preserving Retargeting for Dexterous Manipulation", 2026
  arXiv:2606.16272v2
"""

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import Delaunay
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass, field
import trimesh


@dataclass
class RetargetConfig:
    """Fixed parameters for TopoRetarget (Table 3 in paper)."""
    # Bone direction weights
    lambda_warm: float = 10.0    # initialization-stage bone direction weight
    lambda_bone: float = 1.0     # refinement-stage bone direction weight
    lambda_smooth_init: float = 5.0  # temporal smoothness for initialization
    lambda_smooth_refine: float = 2.0  # temporal smoothness for refinement
    lambda_IM: float = 1.0       # interaction mesh energy weight
    
    # Interaction mesh
    kappa: float = 5.0           # spatial decay parameter for edge weights
    n_obj_samples: int = 50     # number of object surface sample points
    
    # Penetration constraints
    tau: float = 0.002           # soft tolerance (2mm)
    b: float = 0.005             # hard bound (5mm)
    w_s: float = 100.0           # slack penalty weight
    
    # Optimization
    max_iter: int = 200
    tol: float = 1e-6
    
    # Delaunay: max edge length ratio to prune long edges
    delaunay_max_ratio: float = 2.0


@dataclass  
class FingerTopology:
    """MediaPipe hand keypoint bone chain topology."""
    # MediaPipe 21 keypoints: 0=WRIST, then 4 fingers x 4 kp + thumb x 4 kp
    # Finger chains: list of (keypoint_idx, child_idx) pairs
    FINGERS: Dict[str, List[int]] = field(default_factory=lambda: {
        'thumb':  [0, 1, 2, 3, 4],
        'index':  [0, 5, 6, 7, 8],
        'middle': [0, 9, 10, 11, 12],
        'ring':   [0, 13, 14, 15, 16],
        'pinky':  [0, 17, 18, 19, 20],
    })
    
    @property
    def adjacent_bone_pairs(self) -> List[Tuple[int, int]]:
        """A_B: pairs of adjacent bone keypoints along each finger.
        Each bone is defined by (keypoint, child_keypoint) along the finger chain.
        Adjacent pairs share a keypoint."""
        pairs = []
        for finger_name, chain in self.FINGERS.items():
            # Each bone: chain[i] -> chain[i+1]
            # Adjacent bones: (chain[i], chain[i+1]) and (chain[i+1], chain[i+2])
            for i in range(len(chain) - 2):
                k_parent = chain[i]
                k_mid = chain[i + 1]
                k_child = chain[i + 2]
                # bone from k_parent to k_mid, and from k_mid to k_child
                # The adjacent pair is (k_mid, k_child) relative to (k_parent, k_mid)
                pairs.append((chain[i], chain[i+1], chain[i+2]))
        return pairs
    
    @property
    def non_terminal_bones(self) -> List[Tuple[int, int]]:
        """Non-terminal bone keypoint pairs (keypoint -> child)."""
        bones = []
        for chain in self.FINGERS.values():
            for i in range(len(chain) - 1):
                bones.append((chain[i], chain[i+1]))
        return bones


# MediaPipe hand keypoint connectivity for finger chains
MEDIAPIPE_TOPOLOGY = FingerTopology()


def compute_bone_directions(keypoints: np.ndarray, finger_topology: FingerTopology = None) -> Dict[int, np.ndarray]:
    """Compute unit bone direction vectors from keypoint to child keypoint.
    
    Args:
        keypoints: (21, 3) hand keypoints in wrist-centered frame
        finger_topology: finger chain definition
        
    Returns:
        Dict mapping keypoint index to unit direction vector
    """
    if finger_topology is None:
        finger_topology = MEDIAPIPE_TOPOLOGY
    
    directions = {}
    for parent, child in finger_topology.non_terminal_bones:
        d = keypoints[child] - keypoints[parent]
        norm = np.linalg.norm(d)
        if norm > 1e-8:
            d = d / norm
        directions[parent] = d
    return directions


def bone_direction_energy(
    robot_keypoints: np.ndarray,
    source_directions: Dict[int, np.ndarray],
    finger_topology: FingerTopology = None
) -> float:
    """E_bone(q): bone direction mismatch energy (Eq. 1).
    
    For each adjacent bone pair (k, l) along a finger:
    || (d_k^r - d_l^r) - (d_k^s - d_l^s) ||^2
    """
    if finger_topology is None:
        finger_topology = MEDIAPIPE_TOPOLOGY
    
    robot_dirs = compute_bone_directions(robot_keypoints, finger_topology)
    
    energy = 0.0
    for parent, mid, child in finger_topology.adjacent_bone_pairs:
        d_mid_s = source_directions.get(mid, np.zeros(3))
        d_child_s = source_directions.get(child, np.zeros(3))
        d_mid_r = robot_dirs.get(mid, np.zeros(3))
        d_child_r = robot_dirs.get(child, np.zeros(3))
        
        diff_s = d_mid_s - d_child_s
        diff_r = d_mid_r - d_child_r
        energy += np.sum((diff_r - diff_s) ** 2)
    
    return energy


def to_wrist_frame(keypoints: np.ndarray) -> np.ndarray:
    """Transform keypoints to wrist-centered frame."""
    return keypoints - keypoints[0]


class RobotHand:
    """Abstract robot hand model for retargeting.
    
    Subclass this for specific hands (Wuji, Leap, Shadow, etc.)
    """
    
    def __init__(self, n_joints: int, finger_topology: FingerTopology = None):
        self.n_joints = n_joints
        self.finger_topology = finger_topology or MEDIAPIPE_TOPOLOGY
        self.joint_limits = None  # (n_joints, 2) lower/upper limits
        
    def forward_kinematics(self, joints: np.ndarray, base_pos: np.ndarray, base_quat: np.ndarray) -> np.ndarray:
        """Compute 21 keypoints from joint angles + base pose.
        
        Args:
            joints: (n_joints,) joint angles
            base_pos: (3,) base position
            base_quat: (4,) base orientation quaternion [w,x,y,z]
            
        Returns:
            (21, 3) keypoint positions
        """
        raise NotImplementedError
    
    def jacobian(self, joints: np.ndarray, base_pos: np.ndarray, base_quat: np.ndarray) -> np.ndarray:
        """Compute Jacobian: d(keypoints)/d(joints, base_pose).
        
        Returns:
            (21*3, n_joints+7) Jacobian matrix
        """
        raise NotImplementedError
    
    def set_joint_limits(self, limits: np.ndarray):
        """Set joint limits (n_joints, 2)."""
        self.joint_limits = limits


class SimplifiedRobotHand(RobotHand):
    """Simplified robot hand for testing.
    
    Uses a scaled and offset version of MediaPipe keypoints parameterized by
    joint angles that control finger curl.
    """
    
    def __init__(
        self, 
        scale: float = 1.0,
        finger_topology: FingerTopology = None,
        joint_per_finger: int = 3
    ):
        self.scale = scale
        self.n_joints_per_finger = joint_per_finger
        n_joints = 5 * joint_per_finger  # 5 fingers
        super().__init__(n_joints=n_joints, finger_topology=finger_topology)
        
        # Finger base positions (relative to wrist) and bone lengths
        self._setup_geometry()
    
    def _setup_geometry(self):
        """Setup hand geometry based on MediaPipe-like proportions."""
        # Approximate finger base positions and lengths (in meters, wrist-centered)
        self.finger_bases = np.array([
            [0.04, 0.0, 0.0],       # thumb
            [0.08, 0.0, -0.01],     # index
            [0.08, 0.0, 0.005],     # middle
            [0.08, 0.0, 0.02],      # ring
            [0.07, 0.0, 0.035],      # pinky
        ]) * self.scale
        
        # Bone lengths per finger (proximal, middle, distal)
        self.bone_lengths = np.array([
            [0.04, 0.03, 0.025],    # thumb
            [0.045, 0.03, 0.02],    # index
            [0.05, 0.035, 0.025],   # middle
            [0.04, 0.03, 0.02],     # ring
            [0.03, 0.02, 0.015],    # pinky
        ]) * self.scale
    
    def forward_kinematics(self, joints: np.ndarray, base_pos: np.ndarray, base_quat: np.ndarray) -> np.ndarray:
        """Compute 21 keypoints from joint angles.
        
        Each finger has 3 joints controlling curl angle.
        Keypoint layout matches MediaPipe: wrist + 5 fingers x 4 keypoints.
        """
        from scipy.spatial.transform import Rotation
        
        keypoints = np.zeros((21, 3))
        keypoints[0] = base_pos  # wrist
        
        quat = np.array([base_quat[1], base_quat[2], base_quat[3], base_quat[0]])  # scipy uses [x,y,z,w]
        rot = Rotation.from_quat(quat)
        
        finger_names = ['thumb', 'index', 'middle', 'ring', 'pinky']
        kp_offset = 1  # 0 is wrist
        
        for fi, fname in enumerate(finger_names):
            base_local = self.finger_bases[fi]
            lengths = self.bone_lengths[fi]
            base_world = base_pos + rot.apply(base_local)
            keypoints[kp_offset] = base_world  # MCP
            
            # Current direction: starts along finger's "up" direction
            # For thumb: different default direction
            if fname == 'thumb':
                direction = rot.apply(np.array([0.6, 0.0, 0.8]))
            else:
                direction = rot.apply(np.array([0.8, 0.0, -0.2]))
            
            direction = direction / np.linalg.norm(direction)
            
            for bi in range(3):
                j_idx = fi * 3 + bi
                if j_idx < len(joints):
                    angle = joints[j_idx]
                else:
                    angle = 0.0
                
                # Rotate direction by curl angle around lateral axis
                curl_rot = Rotation.from_rotvec(angle * np.array([0, 1, 0]))
                direction = curl_rot.apply(direction)
                direction = direction / np.linalg.norm(direction)
                
                pos = keypoints[kp_offset + bi] + direction * lengths[bi]
                keypoints[kp_offset + bi + 1] = pos
            
            kp_offset += 4
        
        return keypoints
    
    def jacobian(self, joints: np.ndarray, base_pos: np.ndarray, base_quat: np.ndarray, eps: float = 1e-5) -> np.ndarray:
        """Numerical Jacobian."""
        n_dof = len(joints) + 7  # joints + base pose (3 pos + 4 quat)
        kp0 = self.forward_kinematics(joints, base_pos, base_quat)
        J = np.zeros((21 * 3, n_dof))
        
        x = np.concatenate([joints, base_pos, base_quat])
        for i in range(n_dof):
            x_plus = x.copy()
            x_plus[i] += eps
            
            j_plus = x_plus[:len(joints)]
            bp_plus = x_plus[len(joints):len(joints)+3]
            bq_plus = x_plus[len(joints)+3:]
            
            kp_plus = self.forward_kinematics(j_plus, bp_plus, bq_plus)
            J[:, i] = (kp_plus.flatten() - kp0.flatten()) / eps
        
        return J


def sample_object_surface(mesh: trimesh.Trimesh, n_samples: int = 50, 
                         object_pose: np.ndarray = None) -> np.ndarray:
    """Sample points uniformly on object mesh surface.
    
    Args:
        mesh: trimesh object
        n_samples: number of surface samples
        object_pose: (7,) [pos(3) + quat(4)] to transform mesh
        
    Returns:
        (n_samples, 3) surface sample points in world frame
    """
    if object_pose is not None:
        pos = object_pose[:3]
        quat = object_pose[3:]  # [w,x,y,z] or [x,y,z,w]
        
        from scipy.spatial.transform import Rotation
        if len(quat) == 4:
            rot = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
        else:
            rot = Rotation.from_quat(quat)
        
        # Transform mesh: build 4x4 homogeneous matrix
        T = np.eye(4)
        T[:3, :3] = rot.as_matrix()
        T[:3, 3] = pos
        transformed = mesh.copy()
        transformed.apply_transform(T)
        mesh = transformed
    
    points, _ = mesh.sample(n_samples, return_index=True)
    return points


def build_interaction_graph(
    hand_keypoints: np.ndarray,  # (21, 3)
    obj_samples: np.ndarray,     # (No, 3)
    max_edge_ratio: float = 2.0
) -> Tuple[List[Tuple[int, int]], Dict[int, np.ndarray]]:
    """Build interaction graph via Delaunay tetrahedralization.
    
    Args:
        hand_keypoints: (21, 3) hand keypoint positions
        obj_samples: (No, 3) object surface samples
        max_edge_ratio: prune edges longer than this * median edge length
        
    Returns:
        edges: list of (i, j) pairs
        neighbors: dict mapping vertex index to list of neighbor indices
    """
    vertices = np.vstack([hand_keypoints, obj_samples])
    n_vertices = len(vertices)
    
    if n_vertices < 4:
        # Not enough for 3D Delaunay, fallback to pairwise
        edges = []
        for i in range(n_vertices):
            for j in range(i+1, n_vertices):
                edges.append((i, j))
        neighbors = {i: [] for i in range(n_vertices)}
        for i, j in edges:
            neighbors[i].append(j)
            neighbors[j].append(i)
        return edges, neighbors
    
    try:
        tri = Delaunay(vertices)
        
        # Extract unique edges from tetrahedra
        edge_set = set()
        for simplex in tri.simplices:
            for i in range(4):
                for j in range(i+1, 4):
                    e = tuple(sorted([simplex[i], simplex[j]]))
                    edge_set.add(e)
        
        # Prune long edges
        edges = list(edge_set)
        if edges:
            edge_lengths = []
            for i, j in edges:
                edge_lengths.append(np.linalg.norm(vertices[i] - vertices[j]))
            median_len = np.median(edge_lengths)
            edges = [(i, j) for (i, j), l in zip(edges, edge_lengths) 
                     if l < max_edge_ratio * median_len]
    except Exception:
        # Fallback: connect each hand kp to nearest N obj samples
        edges = []
        from scipy.spatial import cKDTree
        obj_tree = cKDTree(obj_samples)
        for hi in range(len(hand_keypoints)):
            dists, indices = obj_tree.query(hand_keypoints[hi], k=min(5, len(obj_samples)))
            for idx in (indices if isinstance(indices, np.ndarray) else [indices]):
                edges.append((hi, 21 + idx))
        # Add intra-hand edges
        for i in range(21):
            for j in range(i+1, 21):
                d = np.linalg.norm(hand_keypoints[i] - hand_keypoints[j])
                if d < 0.05:  # 5cm threshold
                    edges.append((i, j))
    
    # Build neighbor dict
    neighbors = {i: [] for i in range(n_vertices)}
    for i, j in edges:
        neighbors[i].append(j)
        neighbors[j].append(i)
    
    return edges, neighbors


def compute_edge_weights(
    source_vertices: np.ndarray,
    edges: List[Tuple[int, int]],
    neighbors: Dict[int, np.ndarray],
    kappa: float = 5.0
) -> Dict[Tuple[int, int], float]:
    """Compute distance-aware edge weights (Eq. 5).
    
    w_tilde_ij = exp(-kappa * ||v_i^s - v_j^s||^2)
    w_ij = w_tilde_ij / sum(w_tilde_ij')
    """
    weights = {}
    for i, j in edges:
        d = np.linalg.norm(source_vertices[i] - source_vertices[j])
        w_tilde = np.exp(-kappa * d * d)
        weights[(i, j)] = w_tilde
    
    # Normalize
    for i in neighbors:
        total = sum(weights.get((i, j), 0) for j in neighbors[i])
        if total > 1e-10:
            for j in neighbors[i]:
                if (i, j) in weights:
                    weights[(i, j)] /= total
    
    return weights


def compute_laplacian(
    vertices: np.ndarray,
    edges: List[Tuple[int, int]],
    neighbors: Dict[int, np.ndarray],
    weights: Dict[Tuple[int, int], float]
) -> np.ndarray:
    """Compute weighted Laplacian coordinates (Eq. 6).
    
    Delta_t(V)_i = sum_j w_ij * (v_i - v_j)
    
    Returns:
        (Nv, 3) Laplacian coordinates
    """
    n_v = len(vertices)
    laplacian = np.zeros((n_v, 3))
    
    for i, j in edges:
        w = weights.get((i, j), 0.0)
        laplacian[i] += w * (vertices[i] - vertices[j])
    
    return laplacian


def interaction_mesh_energy(
    robot_vertices: np.ndarray,
    source_laplacian: np.ndarray
) -> float:
    """E_IM(q): interaction mesh energy (Eq. 7).
    
    E_IM = (1/Nv) * sum_i || Delta_t(V^r)_i - Delta_t(V^s)_i ||^2
    
    Note: We compute robot Laplacian on-the-fly here for efficiency.
    """
    # This is called inside the optimizer, so we compute robot Laplacian
    # from the current robot vertices. The full computation is done in
    # _total_energy below.
    n_v = len(robot_vertices)
    diff = robot_vertices - source_laplacian
    return np.mean(np.sum(diff ** 2, axis=1))


class TopoRetargetPipeline:
    """Main retargeting pipeline.
    
    Converts human hand-object demonstrations into robot hand references.
    """
    
    def __init__(self, robot: RobotHand, config: RetargetConfig = None):
        self.robot = robot
        self.config = config or RetargetConfig()
        self._cached_source_dirs = {}  # frame -> source bone directions
        self._cached_graph = {}       # frame -> (edges, neighbors, weights, source_laplacian)
    
    def _build_graph_for_frame(
        self,
        source_kp: np.ndarray,
        obj_pose: np.ndarray,
        obj_mesh: trimesh.Trimesh,
        robot_kp_init: np.ndarray
    ) -> Tuple:
        """Build interaction graph for a single frame."""
        # Sample object surface
        obj_samples = sample_object_surface(
            obj_mesh, self.config.n_obj_samples, obj_pose
        )
        
        # Source vertices (hand + object)
        source_verts = np.vstack([source_kp, obj_samples])
        
        # Robot vertices (hand + object — same object samples)
        robot_verts = np.vstack([robot_kp_init, obj_samples])
        
        # Build graph on source
        edges, neighbors = build_interaction_graph(
            source_kp, obj_samples, self.config.delaunay_max_ratio
        )
        
        # Compute weights
        weights = compute_edge_weights(
            source_verts, edges, neighbors, self.config.kappa
        )
        
        # Compute source Laplacian
        source_laplacian = compute_laplacian(source_verts, edges, neighbors, weights)
        
        return edges, neighbors, weights, source_laplacian, source_verts, robot_verts, obj_samples
    
    def _initialize_frame(
        self,
        source_kp: np.ndarray,
        prev_q: Optional[np.ndarray],
        obj_pose: np.ndarray,
        obj_mesh: trimesh.Trimesh
    ) -> np.ndarray:
        """Bone direction initialization (Eq. 2).
        
        q_tilde_t = argmin_q lambda_warm * E_bone(q) + lambda_smooth * ||q - q_{t-1}||^2
        """
        # Source bone directions in wrist frame
        source_kp_wrist = to_wrist_frame(source_kp)
        source_dirs = compute_bone_directions(source_kp_wrist)
        
        # Initial guess: copy source keypoints (scaled)
        base_pos_init = source_kp[0].copy()
        base_quat_init = np.array([1.0, 0.0, 0.0, 0.0])  # identity
        
        # Initial joint angles: try to match finger curl
        joints_init = self._estimate_joints_from_keypoints(source_kp)
        
        if prev_q is not None:
            prev_joints, prev_base_pos, prev_base_quat = prev_q
            # Blend with previous for temporal smoothness
            joints_init = 0.7 * joints_init + 0.3 * prev_joints
            base_pos_init = 0.7 * base_pos_init + 0.3 * prev_base_pos
        
        # Refine with bone direction objective
        def init_objective(x):
            joints = x[:self.robot.n_joints]
            bp = x[self.robot.n_joints:self.robot.n_joints+3]
            bq = x[self.robot.n_joints+3:]
            
            robot_kp = self.robot.forward_kinematics(joints, bp, bq)
            robot_kp_wrist = to_wrist_frame(robot_kp)
            
            e_bone = bone_direction_energy(robot_kp_wrist, source_dirs)
            
            if prev_q is not None:
                prev_joints, prev_bp, prev_bq = prev_q
                e_smooth = (np.sum((joints - prev_joints)**2) + 
                           np.sum((bp - prev_bp)**2))
            else:
                e_smooth = 0.0
            
            return (self.config.lambda_warm * e_bone + 
                    self.config.lambda_smooth_init * e_smooth)
        
        x0 = np.concatenate([joints_init, base_pos_init, base_quat_init])
        
        result = minimize(
            init_objective, x0, method='L-BFGS-B',
            options={'maxiter': self.config.max_iter, 'ftol': self.config.tol}
        )
        
        joints = result.x[:self.robot.n_joints]
        base_pos = result.x[self.robot.n_joints:self.robot.n_joints+3]
        base_quat = result.x[self.robot.n_joints+3:]
        
        return np.array([joints, base_pos, base_quat], dtype=object)
    
    def _estimate_joints_from_keypoints(self, keypoints: np.ndarray) -> np.ndarray:
        """Rough joint angle estimation from keypoint positions."""
        joints = np.zeros(self.robot.n_joints)
        finger_names = ['thumb', 'index', 'middle', 'ring', 'pinky']
        
        for fi, fname in enumerate(finger_names):
            chain = MEDIAPIPE_TOPOLOGY.FINGERS[fname]
            # Estimate curl from angle between consecutive bones
            for bi in range(min(3, len(chain) - 2)):
                v1 = keypoints[chain[bi+1]] - keypoints[chain[bi]]
                v2 = keypoints[chain[bi+2]] - keypoints[chain[bi+1]]
                
                v1_norm = np.linalg.norm(v1)
                v2_norm = np.linalg.norm(v2)
                if v1_norm > 1e-6 and v2_norm > 1e-6:
                    v1 = v1 / v1_norm
                    v2 = v2 / v2_norm
                    cos_angle = np.clip(np.dot(v1, v2), -1, 1)
                    angle = np.arccos(cos_angle)
                    joints[fi * 3 + bi] = -angle  # negative = curl
        
        return joints
    
    def _optimize_frame(
        self,
        source_kp: np.ndarray,
        obj_pose: np.ndarray,
        obj_mesh: trimesh.Trimesh,
        init_q: np.ndarray,
        prev_q_opt: Optional[np.ndarray],
        frame_idx: int = 0
    ) -> np.ndarray:
        """Topology-aware Laplacian optimization (Eq. 8).
        
        min_{q,s} lambda_IM * E_IM + lambda_bone * E_bone + E_reg + (w_s/2) * sum(s_i^2)
        s.t. penetration constraints
        """
        joints_init, bp_init, bq_init = init_q
        robot_kp_init = self.robot.forward_kinematics(joints_init, bp_init, bq_init)
        
        # Build interaction graph
        graph_data = self._build_graph_for_frame(
            source_kp, obj_pose, obj_mesh, robot_kp_init
        )
        edges, neighbors, weights, source_laplacian, source_verts, _, obj_samples = graph_data
        
        source_kp_wrist = to_wrist_frame(source_kp)
        source_dirs = compute_bone_directions(source_kp_wrist)
        
        # Identify hand-obj edge pairs for penetration penalty
        hand_obj_pairs = [(i, j) for i, j in edges if i < 21 and j >= 21]
        obj_sample_indices = [j - 21 for _, j in hand_obj_pairs]
        hand_kp_indices = [i for i, _ in hand_obj_pairs]
        
        if len(obj_sample_indices) > 0:
            obj_pts = obj_samples[obj_sample_indices]
        else:
            obj_pts = np.zeros((0, 3))
        
        def total_objective(x):
            joints = x[:self.robot.n_joints]
            bp = x[self.robot.n_joints:self.robot.n_joints+3]
            bq = x[self.robot.n_joints+3:self.robot.n_joints+7]
            
            # Robot keypoints
            robot_kp = self.robot.forward_kinematics(joints, bp, bq)
            robot_kp_wrist = to_wrist_frame(robot_kp)
            robot_verts = np.vstack([robot_kp, obj_samples])
            
            # E_IM: interaction mesh energy
            robot_laplacian = compute_laplacian(robot_verts, edges, neighbors, weights)
            e_im = np.mean(np.sum((robot_laplacian - source_laplacian) ** 2, axis=1))
            
            # E_bone: bone direction energy
            e_bone = bone_direction_energy(robot_kp_wrist, source_dirs)
            
            # E_reg: temporal smoothness
            e_reg = 0.0
            if prev_q_opt is not None:
                prev_j, prev_bp, prev_bq = prev_q_opt
                e_reg = (np.sum((joints - prev_j)**2) + 
                        np.sum((bp - prev_bp)**2))
            
            # Penetration penalty (soft, replaces hard constraints)
            e_pen = 0.0
            if len(obj_pts) > 0:
                hand_pts = robot_kp[hand_kp_indices]
                dists = np.linalg.norm(hand_pts - obj_pts, axis=1)
                # Penalize distances below soft tolerance
                penetrated = dists < self.config.tau
                if np.any(penetrated):
                    e_pen = self.config.w_s * np.sum((self.config.tau - dists[penetrated]) ** 2)
            
            return (self.config.lambda_IM * e_im + 
                    self.config.lambda_bone * e_bone + 
                    self.config.lambda_smooth_refine * e_reg +
                    e_pen)
        
        x0 = np.concatenate([joints_init, bp_init, bq_init])
        
        result = minimize(
            total_objective, x0, method='L-BFGS-B',
            options={'maxiter': self.config.max_iter, 'ftol': self.config.tol}
        )
        
        joints = result.x[:self.robot.n_joints]
        bp = result.x[self.robot.n_joints:self.robot.n_joints+3]
        bq = result.x[self.robot.n_joints+3:self.robot.n_joints+7]
        
        # Normalize quaternion
        bq = bq / np.linalg.norm(bq)
        
        return np.array([joints, bp, bq], dtype=object)
    
    def _signed_distance(self, x, hand_kp_idx, obj_samples, obj_idx):
        """Simplified signed distance for penetration check."""
        joints = x[:self.robot.n_joints]
        bp = x[self.robot.n_joints:self.robot.n_joints+3]
        bq = x[self.robot.n_joints+3:self.robot.n_joints+7]
        robot_kp = self.robot.forward_kinematics(joints, bp, bq)
        return -np.linalg.norm(robot_kp[hand_kp_idx] - obj_samples[obj_idx])
    
    def _signed_distance_simple(self, x, hand_kp_idx, obj_samples, obj_idx):
        return self._signed_distance(x, hand_kp_idx, obj_samples, obj_idx)
    
    def retarget(
        self,
        hand_trajectory: np.ndarray,
        obj_pose_trajectory: np.ndarray,
        obj_mesh: trimesh.Trimesh,
        verbose: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Retarget full trajectory.
        
        Args:
            hand_trajectory: (N, 21, 3) MediaPipe keypoints
            obj_pose_trajectory: (N, 7) object poses [pos(3) + quat(4)]
            obj_mesh: object mesh
            verbose: print progress
            
        Returns:
            robot_joints: (N, n_joints)
            robot_base_poses: (N, 7) [pos(3) + quat(4)]
        """
        N = len(hand_trajectory)
        robot_joints = np.zeros((N, self.robot.n_joints))
        robot_base_poses = np.zeros((N, 7))
        
        prev_q = None
        prev_q_opt = None
        
        for t in range(N):
            if verbose and t % 10 == 0:
                print(f"Retargeting frame {t}/{N}...")
            
            source_kp = hand_trajectory[t]
            obj_pose = obj_pose_trajectory[t]
            
            # Step 1: Bone direction initialization
            init_q = self._initialize_frame(source_kp, prev_q, obj_pose, obj_mesh)
            
            # Step 2: Laplacian optimization
            opt_q = self._optimize_frame(
                source_kp, obj_pose, obj_mesh, init_q, prev_q_opt, t
            )
            
            joints, bp, bq = opt_q
            robot_joints[t] = joints
            robot_base_poses[t, :3] = bp
            robot_base_poses[t, 3:] = bq
            
            prev_q = init_q
            prev_q_opt = opt_q
        
        if verbose:
            print("Retargeting complete!")
        
        return robot_joints, robot_base_poses
