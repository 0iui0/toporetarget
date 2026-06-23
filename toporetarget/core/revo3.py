"""Revo3 Robot Hand Model for TopoRetarget.

Based on BrainCo Revo3 MJCF model.
5-finger dexterous hand with the following kinematic chain:

Thumb (5 DOF):  CMP(z-rot) → CMR(y-rot, with frame rot) → MCP(x-rot) → PIP(x-rot) → DIP(x-rot)
Index (4 DOF):  MPR(abduction) → MCP(flex) → PIP(flex) → DIP(flex)
Middle (4 DOF): MPR(abduction) → MCP(flex) → PIP(flex) → DIP(flex)
Ring (4 DOF):   MPR(abduction) → MCP(flex) → PIP(flex) → DIP(flex)
Little (4 DOF): MPR(abduction) → MCP(flex) → PIP(flex) → DIP(flex)

Total: 21 DOF (5+4+4+4+4)

Joint order: [thumb_CMP, thumb_CMR, thumb_MCP, thumb_PIP, thumb_DIP,
              index_MPR, index_MCP, index_PIP, index_DIP,
              middle_MPR, middle_MCP, middle_PIP, middle_DIP,
              ring_MPR, ring_MCP, ring_PIP, ring_DIP,
              little_MPR, little_MCP, little_PIP, little_DIP]
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, List, Dict
from .retarget import RobotHand


# Joint definitions extracted from MJCF
# Format: (joint_name, parent_link, pos, axis, range_min, range_max)
REVO3_JOINTS = {
    # Thumb chain
    'thumb_CMP': {
        'parent': 'base',
        'pos': np.array([0.002, 0.0195, 0.051993]),
        'axis': np.array([0, 0, -1]),  # z-rotation
        'range': (0.0, 1.9199),
    },
    'thumb_CMR': {
        'parent': 'thumb_CMP',
        'pos': np.array([0, 0.0095, 0]),
        'quat': np.array([0.707388269167, 0, 0.706825181105, 0]),  # [w,x,y,z] - 45° about x
        'axis': np.array([0, -1, 0]),  # y-rotation in local frame
        'range': (0.0, 2.0071),
    },
    'thumb_MCP': {
        'parent': 'thumb_CMR',
        'pos': np.array([0, 0.0125, 0]),
        'axis': np.array([1, 0, 0]),
        'range': (0.0, 0.8727),
    },
    'thumb_PIP': {
        'parent': 'thumb_MCP',
        'pos': np.array([0.0001, 0.042087, -0.0013667]),
        'axis': np.array([1, 0, 0]),
        'range': (0.0, 1.4835),
    },
    'thumb_DIP': {
        'parent': 'thumb_PIP',
        'pos': np.array([0.000125, 0.032, -0.00052077]),
        'axis': np.array([1, 0, 0]),
        'range': (0.0, 1.4835),
    },
    # Index chain
    'index_MPR': {
        'parent': 'base',
        'pos': np.array([-0.005442, 0.036871, 0.097822]),
        'axis': np.array([0.99836, -0.057297, 0]),  # ~abduction
        'range': (-0.2618, 0.2618),
    },
    'index_MCP': {
        'parent': 'index_MPR',
        'pos': np.array([5.6148e-05, 0.00097833, 0.01597]),
        'axis': np.array([0.05719, 0.99648, -0.061246]),
        'range': (0.0, 1.4835),
    },
    'index_PIP': {
        'parent': 'index_MCP',
        'pos': np.array([0.00074566, 0.0028407, 0.046916]),
        'axis': np.array([0.05719, 0.99648, -0.061245]),
        'range': (0.0, 1.4835),
    },
    'index_DIP': {
        'parent': 'index_PIP',
        'pos': np.array([0.0013627, 0.0017313, 0.029441]),
        'axis': np.array([0.05719, 0.99648, -0.061255]),
        'range': (0.0, 1.4835),
    },
    # Middle chain
    'middle_MPR': {
        'parent': 'base',
        'pos': np.array([-0.0060223, 0.012496, 0.10793]),
        'axis': np.array([0.99982, -0.019105, 0]),
        'range': (-0.2618, 0.2618),
    },
    'middle_MCP': {
        'parent': 'middle_MPR',
        'pos': np.array([0, 0.00032687, 0.015997]),
        'axis': np.array([0.019101, 0.99961, -0.020433]),
        'range': (0.0, 1.4835),
    },
    'middle_PIP': {
        'parent': 'middle_MCP',
        'pos': np.array([0.00059991, 0.00094912, 0.046994]),
        'axis': np.array([0.019101, 0.99961, -0.020432]),
        'range': (0.0, 1.4835),
    },
    'middle_DIP': {
        'parent': 'middle_PIP',
        'pos': np.array([0.0012725, 0.00057847, 0.02949]),
        'axis': np.array([0.019101, 0.99961, -0.020443]),
        'range': (0.0, 1.4835),
    },
    # Ring chain
    'ring_MPR': {
        'parent': 'base',
        'pos': np.array([-0.0062466, -0.012415, 0.10384]),
        'axis': np.array([0.99982, 0.019105, 0]),
        'range': (-0.2618, 0.2618),
    },
    'ring_MCP': {
        'parent': 'ring_MPR',
        'pos': np.array([0, -0.00032687, 0.015997]),
        'axis': np.array([-0.019101, 0.99961, 0.020433]),
        'range': (0.0, 1.4835),
    },
    'ring_PIP': {
        'parent': 'ring_MCP',
        'pos': np.array([0.0006499, -0.00094821, 0.046994]),
        'axis': np.array([-0.019101, 0.99961, 0.020434]),
        'range': (0.0, 1.4835),
    },
    'ring_DIP': {
        'parent': 'ring_PIP',
        'pos': np.array([0.0012725, -0.00057823, 0.02949]),
        'axis': np.array([-0.019101, 0.99961, 0.020424]),
        'range': (0.0, 1.4835),
    },
    # Little chain
    'little_MPR': {
        'parent': 'base',
        'pos': np.array([-0.0052697, -0.036412, 0.090532]),
        'axis': np.array([0.99836, 0.057297, 0]),
        'range': (-0.2618, 0.2618),
    },
    'little_MCP': {
        'parent': 'little_MPR',
        'pos': np.array([5.6148e-05, -0.00097833, 0.01597]),
        'axis': np.array([-0.05719, 0.99648, 0.061246]),
        'range': (0.0, 1.4835),
    },
    'little_PIP': {
        'parent': 'little_MCP',
        'pos': np.array([0.00079558, -0.0028379, 0.046916]),
        'axis': np.array([-0.05719, 0.99648, 0.061247]),
        'range': (0.0, 1.4835),
    },
    'little_DIP': {
        'parent': 'little_PIP',
        'pos': np.array([0.0013627, -0.0017313, 0.029441]),
        'axis': np.array([-0.057189, 0.99648, 0.061237]),
        'range': (0.0, 1.4835),
    },
}

# Joint names in order
REVO3_JOINT_NAMES = [
    'thumb_CMP', 'thumb_CMR', 'thumb_MCP', 'thumb_PIP', 'thumb_DIP',
    'index_MPR', 'index_MCP', 'index_PIP', 'index_DIP',
    'middle_MPR', 'middle_MCP', 'middle_PIP', 'middle_DIP',
    'ring_MPR', 'ring_MCP', 'ring_PIP', 'ring_DIP',
    'little_MPR', 'little_MCP', 'little_PIP', 'little_DIP',
]

# MediaPipe keypoint mapping:
# 0=wrist, 1-4=thumb(CMP,MCP,IP,TIP), 5-8=index(MCP,PIP,DIP,TIP),
# 9-12=middle, 13-16=ring, 17-20=pinky
# Revo3 chain → MediaPipe mapping:
# thumb: base_link → CMP → CMR → MCP → PIP → DIP → tip
#        wrist(0)  → 1    → 2     → 3     → 4  (CMR is between CMP and MCP in MP)
# But Revo3 has 5 thumb joints vs MediaPipe 4 keypoints (wrist + 3 segments)
# We map: wrist=0, CMP→1, CMR→2, MCP→3, PIP→4, DIP→tip
# MediaPipe: 0=wrist, 1=CMC, 2=MCP, 3=IP, 4=TIP
# So Revo3: wrist→0, CMP→1, CMR→2, MCP→3, PIP+DIP→4

# For fingers with MPR(abduction): MPR joint is at the base, doesn't change
# the finger keypoint positions much. We map:
# MPR→MCP(5), MCP→PIP(6), PIP→DIP(7), DIP→TIP(8)

# Link positions in MJCF for keypoint extraction:
# We use the body positions + tip positions from the MJCF tree
REVO3_LINK_POSITIONS = {
    # These are body positions relative to parent, used for FK
    'thumb': {
        'base': np.array([0.002, 0.0195, 0.051993]),  # from base_link
        'CMP': np.array([0, 0.0095, 0]),
        'CMR': np.array([0, 0.0125, 0]),
        'MCP': np.array([0.0001, 0.042087, -0.0013667]),
        'PIP': np.array([0.000125, 0.032, -0.00052077]),
        'DIP': np.array([0, 0.01, 0.0098]),  # tip offset
    },
    'index': {
        'base': np.array([-0.005442, 0.036871, 0.097822]),
        'MPR': np.array([5.6148e-05, 0.00097833, 0.01597]),
        'MCP': np.array([0.00074566, 0.0028407, 0.046916]),
        'PIP': np.array([0.0013627, 0.0017313, 0.029441]),
        'DIP': np.array([0.0084, 0.0005, 0.01]),  # tip offset
    },
    'middle': {
        'base': np.array([-0.0060223, 0.012496, 0.10793]),
        'MPR': np.array([0, 0.00032687, 0.015997]),
        'MCP': np.array([0.00059991, 0.00094912, 0.046994]),
        'PIP': np.array([0.0012725, 0.00057847, 0.02949]),
        'DIP': np.array([0.0084, 0, 0.01]),
    },
    'ring': {
        'base': np.array([-0.0062466, -0.012415, 0.10384]),
        'MPR': np.array([0, -0.00032687, 0.015997]),
        'MCP': np.array([0.0006499, -0.00094821, 0.046994]),
        'PIP': np.array([0.0012725, -0.00057823, 0.02949]),
        'DIP': np.array([0.0084, -0.000185, 0.01]),
    },
    'little': {
        'base': np.array([-0.0052697, -0.036412, 0.090532]),
        'MPR': np.array([5.6148e-05, -0.00097833, 0.01597]),
        'MCP': np.array([0.00079558, -0.0028379, 0.046916]),
        'PIP': np.array([0.0013627, -0.0017313, 0.029441]),
        'DIP': np.array([0.0084, -0.0012185, 0.01]),
    },
}

# Palm reference frame in base_link
REVO3_PALM_POS = np.array([0.0155, 0, 0.055])


class Revo3Hand(RobotHand):
    """BrainCo Revo3 dexterous hand.
    
    21-DOF (5 thumb + 4*4 fingers).
    Based on MJCF model from brainco-description repo.
    """
    
    def __init__(self, mjcf_path: str = None):
        self.name = 'revo3'
        self.n_joints = 21
        self.joint_names = REVO3_JOINT_NAMES[:]
        self.joints_def = REVO3_JOINTS
        self.link_positions = REVO3_LINK_POSITIONS
        self.mjcf_path = mjcf_path
        
        # Finger structure: name -> (chain_links, joint_indices, n_joints)
        self.finger_names = ['thumb', 'index', 'middle', 'ring', 'little']
        self.finger_joint_counts = [5, 4, 4, 4, 4]
        
        # Joint ranges for constraints
        self.joint_ranges = np.array([
            REVO3_JOINTS[name]['range'] for name in self.joint_names
        ])
    
    def forward_kinematics(self, joints: np.ndarray, base_pos: np.ndarray,
                           base_quat: np.ndarray) -> np.ndarray:
        """Compute 21 MediaPipe-format keypoints using chain FK.
        
        Uses scipy Rotation for proper FK from MJCF chain structure.
        Maps Revo3 21-DOF to 21 MediaPipe keypoints:
          0: wrist (base_pos)
          1-4: thumb (CMP, CMR, MCP, PIP→TIP combined)
          5-8: index (MPR→MCP, MCP→PIP, PIP→DIP, DIP→TIP)
          9-12: middle
          13-16: ring
          17-20: little
        
        Args:
            joints: (21,) joint angles
            base_pos: (3,) wrist position
            base_quat: (4,) base orientation [w,x,y,z]
            
        Returns:
            (21, 3) keypoints
        """
        from scipy.spatial.transform import Rotation as R
        
        keypoints = np.zeros((21, 3))
        keypoints[0] = base_pos  # wrist
        
        # Base rotation
        bq_scipy = [base_quat[1], base_quat[2], base_quat[3], base_quat[0]]
        base_rot = R.from_quat(bq_scipy)
        
        joint_idx = 0
        kp_idx = 1  # start writing from keypoint 1
        
        for fi, fname in enumerate(self.finger_names):
            links = self.link_positions[fname]
            n_joints = self.finger_joint_counts[fi]
            
            # First link position (finger base on palm)
            base_local = links['base']  # e.g., 'base' key
            pos = base_pos + base_rot.apply(base_local)
            keypoints[kp_idx] = pos
            
            # Build rotation chain
            # Start with base rotation
            chain_rot = R.from_quat(bq_scipy)
            
            if fname == 'thumb':
                # Thumb: CMP, CMR, MCP, PIP, DIP → 5 joints
                # But we only have 4 MediaPipe slots (1,2,3,4)
                # Map: CMP→kp1, CMR→kp2, MCP→kp3, PIP+DIP→kp4
                thumb_joints = joints[joint_idx:joint_idx+5]
                joint_idx += 5
                
                # CMP rotation (z-axis)
                cmp_rot = R.from_rotvec(thumb_joints[0] * base_rot.apply(np.array([0, 0, -1])))
                chain_rot = cmp_rot * chain_rot
                pos = pos + chain_rot.apply(links['CMP'])
                keypoints[kp_idx + 1] = pos
                
                # CMR rotation (y-axis in local frame, with 45° x offset)
                cmr_rot = R.from_quat([0.707388269167, 0, 0.706825181105, 0])  # local frame rot
                cmr_axis = cmr_rot.apply(np.array([0, -1, 0]))
                cmr_rot_j = R.from_rotvec(thumb_joints[1] * cmr_axis)
                chain_rot = cmr_rot_j * cmr_rot * chain_rot
                pos = pos + chain_rot.apply(links['CMR'])
                keypoints[kp_idx + 2] = pos
                
                # MCP rotation (x-axis)
                mcp_rot = R.from_rotvec(thumb_joints[2] * chain_rot.apply(np.array([1, 0, 0])))
                chain_rot = mcp_rot * chain_rot
                pos = pos + chain_rot.apply(links['MCP'])
                keypoints[kp_idx + 3] = pos
                
                # PIP rotation (x-axis) + DIP combined → fingertip
                pip_rot = R.from_rotvec(thumb_joints[3] * chain_rot.apply(np.array([1, 0, 0])))
                chain_rot = pip_rot * chain_rot
                pos = pos + chain_rot.apply(links['PIP'])
                # DIP
                dip_rot = R.from_rotvec(thumb_joints[4] * chain_rot.apply(np.array([1, 0, 0])))
                chain_rot = dip_rot * chain_rot
                pos = pos + chain_rot.apply(links['DIP'])
                keypoints[kp_idx + 3] = pos  # overwrite: fingertip includes both PIP+DIP
                
                kp_idx += 4
                
            else:
                # Four-finger: MPR(abduction), MCP, PIP, DIP → 4 joints
                # MediaPipe: kp_base(=kp_idx), MCP(=kp_idx+1), PIP(=kp_idx+2), TIP(=kp_idx+3)
                # MPR doesn't move the keypoint much laterally
                finger_joints = joints[joint_idx:joint_idx+4]
                joint_idx += 4
                
                joint_def_base = self.joints_def[f'{fname}_MPR']
                
                # MPR: abduction (mostly lateral, minor effect on keypoint)
                mpr_axis = joint_def_base['axis']
                mpr_rot = R.from_rotvec(finger_joints[0] * base_rot.apply(mpr_axis))
                chain_rot = mpr_rot * chain_rot
                pos = pos + chain_rot.apply(np.array([links['MPR'][0], links['MPR'][1], links['MPR'][2]]))
                keypoints[kp_idx + 1] = pos  # MCP position
                
                # MCP: flex
                mcp_def = self.joints_def[f'{fname}_MCP']
                mcp_axis = mcp_def['axis']
                mcp_rot = R.from_rotvec(finger_joints[1] * chain_rot.apply(mcp_axis))
                chain_rot = mcp_rot * chain_rot
                pos = pos + chain_rot.apply(np.array([links['MCP'][0], links['MCP'][1], links['MCP'][2]]))
                keypoints[kp_idx + 2] = pos  # PIP position
                
                # PIP: flex
                pip_def = self.joints_def[f'{fname}_PIP']
                pip_axis = pip_def['axis']
                pip_rot = R.from_rotvec(finger_joints[2] * chain_rot.apply(pip_axis))
                chain_rot = pip_rot * chain_rot
                pos = pos + chain_rot.apply(np.array([links['PIP'][0], links['PIP'][1], links['PIP'][2]]))
                keypoints[kp_idx + 3] = pos  # DIP position
                
                # DIP: flex → tip
                dip_def = self.joints_def[f'{fname}_DIP']
                dip_axis = dip_def['axis']
                dip_rot = R.from_rotvec(finger_joints[3] * chain_rot.apply(dip_axis))
                chain_rot = dip_rot * chain_rot
                pos = pos + chain_rot.apply(np.array([links['DIP'][0], links['DIP'][1], links['DIP'][2]]))
                keypoints[kp_idx + 3] = pos  # overwrite with tip
                
                kp_idx += 4
        
        return keypoints
    
    def get_joint_limits(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return joint limits (lower, upper) arrays."""
        return self.joint_ranges[:, 0], self.joint_ranges[:, 1]
    
    def get_joint_names(self) -> List[str]:
        return self.joint_names


def create_revo3_mjcf_scene(mjcf_path: str, save_path: str = None):
    """Create a MuJoCo scene XML with Revo3 hand + ground plane + object.
    
    Can be used for retargeting validation and RL training.
    """
    import xml.etree.ElementTree as ET
    
    tree = ET.parse(mjcf_path)
    root = tree.getroot()
    
    # Add ground plane
    worldbody = root.find('worldbody')
    ground = ET.SubElement(worldbody, 'geom', {
        'name': 'ground', 'type': 'plane', 'size': '0.5 0.5 0.01',
        'rgba': '0.5 0.5 0.5 1', 'pos': '0 0 0'
    })
    
    # Add light
    light = ET.SubElement(worldbody, 'light', {
        'pos': '0 0 0.5', 'dir': '0 0 -1', 'diffuse': '1 1 1'
    })
    
    # Add actuators for all joints
    actuator = ET.SubElement(root, 'actuator')
    for name in REVO3_JOINT_NAMES:
        ET.SubElement(actuator, 'position', {
            'name': name, 'joint': f'right_{name}_joint',
            'ctrlrange': '-1 1', 'kp': '10'
        })
    
    xml_str = ET.tostring(root, encoding='unicode')
    
    if save_path:
        with open(save_path, 'w') as f:
            f.write(xml_str)
        print(f"Saved scene to {save_path}")
    
    return xml_str
