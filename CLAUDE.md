# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

SparseDriveV2 is an end-to-end autonomous driving model that performs 3D detection, online mapping, motion prediction, and trajectory planning via a scoring-based approach. It factorizes trajectories into geometric paths and velocity profiles, then uses coarse-to-fine scoring over a combinatorially dense trajectory vocabulary. Built on mmdetection 2.28.2 + mmcv 1.7.1.

## Environment

- Python 3.8, PyTorch 2.0.1+cu118, CUDA 11.8
- Install: `pip3 install -r requirement.txt`
- Compile custom CUDA ops: `cd projects/mmdet3d_plugin/ops && python3 setup.py develop`

## Commands

```bash
# Training (distributed, default 8 GPUs)
bash tools/dist_train.sh projects/configs/sparsedrive_stage2.py 8

# Or via convenience script
sh scripts/train.sh

# Testing / evaluation
bash tools/dist_test.sh projects/configs/sparsedrive_stage2.py ckpt/sparsedrive_small_b2d_stage2.pth 8 --eval bbox

# Or via convenience script
sh scripts/test.sh

# Single-GPU test
python tools/test.py projects/configs/sparsedrive_stage2.py ckpt/xxx.pth --eval bbox

# K-means anchor generation (before training)
sh scripts/kmeans.sh

# Visualization
sh scripts/visualize.sh

# Closed-loop evaluation (CARLA)
python scripts/eval_b2d_multi.py
```

## Architecture

### Model structure (`projects/mmdet3d_plugin/models/`)

```
SparseDrive (DETECTORS)
├── img_backbone (ResNet, e.g. ResNet-34)
├── img_neck (Custom FPN)
└── SparseDriveHead (HEADS)
    ├── det_head (Sparse4DHead) — 3D object detection via sparse instance queries
    │   ├── anchor_encoder — encodes K-means anchors
    │   ├── instance_bank — stores/updates instance features across frames
    │   └── decoder layers (self-attn → deformable cross-attn → FFN)
    ├── map_head — online HD map prediction (lane dividers, road boundaries, etc.)
    └── motion_plan_head (MotionPlanningHeadV13) — factorized trajectory scoring
        ├── Coarse stage: scores paths (1024 anchors) and velocity profiles (256 anchors) independently
        └── Fine stage: scores composed trajectory pairs (selected top-k from each)
```

### Two-stage training

- **Stage 1** (`sparsedrive_stage1.py`): Perception pre-training — only detection + map heads active. 32 GPUs, 20 epochs.
- **Stage 2** (`sparsedrive_stage2.py`): Full end-to-end training — all heads active including motion/planning. 16 GPUs, 10 epochs. `freeze_perception=True` freezes detection and map head weights.

### Key directories

| Directory | Purpose |
|---|---|
| `projects/mmdet3d_plugin/` | Core model code (mmdet plugin) |
| `projects/mmdet3d_plugin/models/` | Model definitions — detectors, heads, attention, blocks |
| `projects/mmdet3d_plugin/models/motionV2/` | Motion planning head and trajectory scoring logic |
| `projects/mmdet3d_plugin/models/detection3d/` | 3D detection head (Sparse4D-style) |
| `projects/mmdet3d_plugin/datasets/` | Dataset classes, evaluation, data pipelines |
| `projects/mmdet3d_plugin/ops/` | Custom CUDA ops (deformable aggregation) |
| `projects/configs/` | Training configs for stage 1 and stage 2 |
| `tools/` | Train/test/benchmark scripts |
| `tools/close_loop/` | CARLA closed-loop evaluation utilities |
| `tools/kmeans/` | K-means anchor clustering for trajectories/paths/speeds |
| `tools/data_converter/` | Dataset format conversion (Bench2Drive → pkl info files) |
| `tools/visualization/` | BEV and camera view rendering |
| `scripts/` | Convenience shell wrappers |
| `leaderboard/` | CARLA leaderboard submission code |
| `scenario_runner/` | CARLA scenario runner (OpenSCENARIO-based) |
| `data/` | Dataset, info pkl files, K-means anchors |
| `ckpt/` | Pretrained weights |

### Data format

The dataset pipeline converts raw Bench2Drive/NuScenes data into `.pkl` info files stored in `data/infos/`. Each info dict contains camera images, LiDAR points, 3D bounding box annotations, map elements, and planning trajectories. K-means anchors (paths, speeds, trajectories) are pre-computed and loaded from `data/kmeans/`.

### Motion planning head variants

`MotionPlanningHeadV13` is the primary planning head. Other versions (v1, v3, v5) exist as earlier iterations. The head uses a factorized scoring approach: lateral paths and longitudinal velocity profiles are scored independently in coarse stage, then combined trajectories are scored in a fine stage. Config is in `plan_config` and `plan_refine_config` dicts within the model config.
