# TopoRetarget: Interaction-Preserving Retargeting for Dexterous Manipulation

Unofficial implementation of [TopoRetarget (arXiv 2606.16272v2)](https://arxiv.org/html/2606.16272v2) by Wu et al. (Tsinghua University, 2026).

## What It Does

Converts human hand-object demonstrations (MediaPipe 21-keypoint trajectories + object poses) into robot hand reference trajectories that preserve local hand-object interaction. The retargeted references are then tracked by a PPO RL policy for contact-rich dexterous manipulation.

## Supported Robot Hands

| Hand | DOF | Status | Source |
|------|-----|--------|--------|
| **BrainCo Revo3** | 21 (5+4×4) | ✅ Verified | [brainco-description](https://github.com/BrainCoTech/brainco-description) |
| Wuji Hand | 16 (4+3×4) | ✅ FK test | Simplified model |
| Leap Hand | 16 (4+3×4) | ✅ FK test | Simplified model |
| Simplified | 15 (3×5) | ✅ Full pipeline | Test only |

## Quick Start

### Demo with Revo3

```bash
cd /home/iouoi/workspace/toporetarget
python3 demo_revo3.py --frames 10
```

### From Python

```python
from toporetarget import TopoRetargetPipeline, RetargetConfig
from toporetarget.core.revo3 import Revo3Hand

# Load inputs (MediaPipe format)
hand_traj = ...   # (N, 21, 3) MediaPipe keypoints
obj_poses = ...   # (N, 7) [pos(3) + quat(4)]
obj_mesh = ...    # trimesh.Trimesh

# Setup
robot = Revo3Hand()
pipeline = TopoRetargetPipeline(robot, RetargetConfig(n_obj_samples=30))
robot_joints, robot_base_poses = pipeline.retarget(hand_traj, obj_poses, obj_mesh)

# robot_joints: (N, 21) — joint angles matching MJCF joint order
# robot_base_poses: (N, 7) — [x,y,z, qw,qx,qy,qz]
```

### Run Tests

```bash
python3 tests/test_toporetarget.py
# All 10 tests should pass
```

## Architecture

```
Human Demo (MediaPipe 21 kp + object pose)
    │
    ▼
┌─────────────────────────────┐
│  Bone Direction Init        │  ← match relative finger articulation
│  (Eq. 1-2, L-BFGS-B)       │
└─────────┬───────────────────┘
          ▼
┌─────────────────────────────┐
│  Interaction Mesh Build     │  ← Delaunay on [hand kp + obj surface samples]
│  (Eq. 3-4)                  │
└─────────┬───────────────────┘
          ▼
┌─────────────────────────────┐
│  Laplacian Optimization     │  ← distance-weighted deformation
│  (Eq. 5-8, L-BFGS-B)       │
│  - E_IM: interaction mesh    │
│  - E_bone: bone direction   │
│  - E_reg: temporal smooth   │
│  - penetration penalty     │
└─────────┬───────────────────┘
          ▼
    Robot Reference Trajectory (base pose + joint angles)
          │
          ▼
┌─────────────────────────────┐
│  PPO RL Tracking Controller  │  ← residual action tracking
│  q_target = q_ref + a_t     │
│  + domain randomization     │
└─────────────────────────────┘
```

## Project Structure

```
toporetarget/
├── toporetarget/
│   ├── core/
│   │   ├── retarget.py      # Core pipeline (TopoRetargetPipeline)
│   │   ├── revo3.py         # BrainCo Revo3 hand model (21-DOF)
│   │   ├── robot.py         # Wuji/Leap hand models + factory
│   │   └── __init__.py
│   ├── rl/
│   │   ├── tracking_controller.py  # PPO policy, reference buffer
│   │   └── trainer.py              # Training loop
│   ├── utils/
│   │   └── mesh_utils.py   # Mesh IO, synthetic demo, visualization
│   └── __init__.py
├── tests/
│   └── test_toporetarget.py  # 10 tests, all passing
├── demo.py                   # Generic demo
├── demo_revo3.py             # Revo3-specific demo with MuJoCo
├── pyproject.toml
└── README.md
```

## Requirements

```bash
pip install numpy scipy trimesh torch
# Optional:
pip install mujoco       # for MJCF visualization
pip install mediapipe    # for real hand tracking input
pip install gymnasium[mujoco]  # for RL training
```

## 关于 Manus 手套

**TopoRetarget 的输入是 21 点手部关键点轨迹（MediaPipe 格式）。** 你可以用以下任何方式获取：

1. **Manus 手套** — 直接输出 21 关键点，最精确，论文推荐方式
2. **MediaPipe Hands** — 普通摄像头 + MediaPipe 即可，免费但精度差一些
3. **现有数据集** — 一些公开的灵巧操作数据集已含标注

**不需要 Manus 手套也能用**，MediaPipe 是最简单的替代方案。但 Manus 的优势是：
- 精度更高（IMU 传感器 vs 单目估计）
- 手指遮挡时更稳定
- 可以捕捉精细的力控动作

对于你的 Revo3 测试，直接用 `generate_synthetic_demo()` 生成数据就够验证 pipeline 了。

## Paper Reference

```bibtex
@article{wu2026toporetarget,
  title={TopoRetarget: Interaction-Preserving Retargeting for Dexterous Manipulation},
  author={Wu, Jielin and Yao, Shenzhe and He, Guanqi and Liu, Xiaohan and Zeng, Zhaoqing and Jiang, Xiangrui and Yang, Han and Zhang, Wentao and Zhao, Hang},
  journal={arXiv preprint arXiv:2606.16272},
  year={2026}
}
```
