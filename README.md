# Dexify: Dexterous Hand–Object Retargeting Made Easy with a Differentiable World Model

[![Dexify project website](static/project-badge.svg)](https://sanbens.github.io/dexify/) [![Paper on arXiv: 2611.41056](static/arxiv-badge.svg)](https://arxiv.org/abs/2611.41056) [![Dexify dataset on Hugging Face](static/dataset-badge.svg)](https://huggingface.co/datasets/sanbens/Dexify)

Dexify converts human hand–object interactions into physically feasible robot-hand trajectories with a differentiable world model.

![Dexify retargets recorded human hand–object interactions to robot hands.](static/web/paper-teaser.png)

## Overview

- **Differentiable Contact World Model & Dyna-BPTT (`dexify/algo/dyna_bptt.py`, `dexify/models/`)**: learns a contact-aware rigid-body + hand dynamics model over compact object SDF features and trains a PointNet-conditioned policy via imagined backpropagation through time (BPTT) with real + imagined GAE critic targets.
- **Data-Driven Multi-Hand Support (`configs/hands/`)**: supports **XHAND** (18 DoF), **Sharpa Wave** (28 DoF), **Inspire** (18 DoF with mimic coupling), and **[WUJI Hand 2.2](#wuji-hand-22)** (26 DoF) under a single unified codebase via `HandSpec` YAML files, including virtual left-hand mirroring for shared bimanual policies.
- **Self-Contained Checkpoints & Typed Configs (`dexify/config.py`)**: every run is configured via strongly-typed YAML dataclasses and saved verbatim inside each checkpoint so evaluation reproduces training settings without manual flags.
- **Pluggable Dual Simulation Backends (`dexify/sim/`)**: core training, MDP, models, and evaluation have zero simulator imports and communicate through the `SimBackend` protocol. Ships with both **Isaac Lab 3 + Newton / MuJoCo-Warp** (`--backend isaaclab`) and **UniLab + MuJoCo-Warp** (`--backend unilab`, pure MJCF with no IsaacLab/USD dependency), plus custom backends via `REGISTRY["sim"]`.

## Repository Layout

```text
dexify/
├── configs/
│   ├── hands/              # HandSpec YAMLs (xhand, sharpa, inspire, wuji2)
│   └── train/              # Paper training recipes (dexify_v1_*.yaml)
├── dexify/
│   ├── algo/               # Dyna-BPTT trainer, EMA, checkpoint I/O
│   ├── core/               # Kinematics, rotations, replay buffer, SimState, NN ops
│   ├── data/               # Manifest & MotionDataset loader, lazy SDF cache, EnvSampler
│   ├── eval/               # Closed-loop evaluator (SR_MT, SR@1.0 obj, SPIDER)
│   ├── mdp/                # Unified 1-/2-hand observations, features, actions, rewards
│   ├── models/             # ContactWorldModel, PointNetPolicy, PrivilegedCritic
│   ├── robots/             # Data-driven HandSpec loader
│   └── sim/                # SimBackend protocol & IsaacLab / UniLab MJWarp adapters
├── scripts/
│   ├── convert_hf_dataset.py  # Convert HF sanbens/Dexify HDF5 release -> motion.pt
│   ├── train.py               # Training entry point
│   └── eval.py                # Evaluation & rollout recording entry point
└── tests/                  # Standalone unit & end-to-end smoke tests
```

## Installation

1. **Install a supported GPU simulation backend**: either **Isaac Lab 3 (with Newton / MuJoCo-Warp)** per the [Isaac Lab documentation](https://isaac-sim.github.io/IsaacLab/) or **UniLab (`unisim` + MuJoCo-Warp)** for pure-MJCF simulation without USD/IsaacLab. For UniLab install the pinned release (unilab 1.7.0 with unisim-core 2.11 and MuJoCo-Warp 4.1; the same versions are declared as the project extra `[unilab]`) into an environment whose CUDA build of torch is from 2.9 to 2.14:

```bash
pip install "unilab[mjwarp,mujoco]==1.7.0"
```

2. **Install `dexify`** in editable mode inside your environment:

```bash
pip install --no-deps --no-build-isolation -e .
```

> **Note:** Core CPU/PyTorch modules and all unit tests run without Isaac Lab or UniLab installed (`torch`, `numpy`, `pyyaml`, `mujoco`, `trimesh`, `scipy`, plus `warp-lang` and `fast-simplification` for on-the-fly SDF baking). Either Isaac Lab 3 or UniLab is required for GPU physics rollouts in `scripts/train.py` and `scripts/eval.py`.

## Data Preparation (Hugging Face `sanbens/Dexify`)

The public Hugging Face release ([`sanbens/Dexify`](https://huggingface.co/datasets/sanbens/Dexify)) distributes **11,575 XHAND trajectories (13.26 h)** across the 7 redistributable source datasets (`DexCanvas`, `EgoHOR`, `HOI4D`, `HOT3D`, `HRDexDB`, `OakInk2`, `TACO`) in HDF5 format, together with aligned human references (`<hand>/reference/<Dataset>.h5`), object models (`objects/<Dataset>.tar.gz`), and robot MJCF assets (`xhand/robot/xhand/`).

> **Note:** The HF release covers only the redistributable subsets (excluding non-redistributable datasets such as GRAB and EgoStandard used in the full paper).

Convert a local download of `sanbens/Dexify` into the `DEXIFY_DATA_DIR` layout expected by `MotionDataset` (`h5py` required):

```bash
# 1. Download the HF dataset (or only specific subsets)
huggingface-cli download sanbens/Dexify --repo-type dataset --local-dir /path/to/sanbens-Dexify

# 2. Convert to Dexify motion.pt + unpacked robot/object assets
python scripts/convert_hf_dataset.py \
    --hf-dir /path/to/sanbens-Dexify \
    --out-dir ./data \
    --hand xhand
# Optional: convert a single subset for a quick run, e.g. --datasets TACO --max-clips 100
```

This creates the following `$DEXIFY_DATA_DIR` layout (defaults to `./data`):

```text
$DEXIFY_DATA_DIR/
├── xhand_single/           # xhand_{right,left}[_env].xml & meshes/ (plus xhand_env_usd/ for IsaacLab)
├── hf_xhand/
│   └── motion.pt           # Converted trajectories + aligned human references (bimanual & single-hand)
└── objects/
    └── <Dataset>/<object_id>/
        ├── visual.obj              # Surface mesh (used for FPS keypoints & SDF baking)
        └── mjcf/
            ├── object.xml          # Rigid-body inertial & collision XML
            └── meshes/             # Convex decomposition parts
```

- **UniLab backend (`--backend unilab`)** runs directly on the pure-MJCF robot and object assets produced by `convert_hf_dataset.py` with no USD conversion needed.
- **Isaac Lab backend (`--backend isaaclab`)** additionally expects USD hand assets under `$DEXIFY_DATA_DIR/<hand>_single/<hand>_env_usd/` (convertible from `<hand>_{right,left}_env.xml` via Isaac Lab's MJCF converter) and supports `data.use_obj_assets=false` for standalone `motion.pt` runs.
- Object signed-distance grids (`.sdf_cache/` / `.sdf_pack/`) and FPS surface keypoints (`.kp_cache/`) are computed and cached automatically on first load.

### WUJI Hand 2.2

Each hand has six floating wrist coordinates and 20 finger joints. Use the
[pinned WUJI description](https://github.com/wuji-technology/wuji-description/tree/829c9aa27cb12c3a49d5b8d63c9869dd8f656702/hand2/hand2_2/body)
to build both hands. The builder copies referenced meshes and the upstream license
into the output directory. Keep the generated files together when moving them.

```bash
export DEXIFY_DATA_DIR="$PWD/data"
git clone https://github.com/wuji-technology/wuji-description.git ../wuji-description
git -C ../wuji-description checkout 829c9aa27cb12c3a49d5b8d63c9869dd8f656702
body=../wuji-description/hand2/hand2_2/body

# UniLab and CPU kinematics
python scripts/build_wuji2_assets.py --wuji2-root "$body" --out-dir "$DEXIFY_DATA_DIR/wuji2_single"
python -m unittest discover -s tests -p 'test_wuji2_port.py'
```

For the default Isaac Lab backend, add `--usd` to generate the MJCFs and
`wuji2_env_usd/<stem>/<stem>.usda` for both sides. The script checks the
`Physics=mujoco` variant, joint names, fingertip colliders and excluded body
pairs. The [standalone MJCF importer](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/import_new_asset.html)
pins its own MuJoCo and USD dependencies. Use a separate conversion environment.

```bash
python3.12 -m venv ../wuji2-convert
../wuji2-convert/bin/python -m pip install scipy isaacsim-asset-isolated==6.2.0.0
../wuji2-convert/bin/python scripts/build_wuji2_assets.py \
    --wuji2-root "$body" --out-dir "$DEXIFY_DATA_DIR/wuji2_single" --usd
```

Supply a WUJI2 `motion.pt` or a manifest at `data/manifests/wuji2_train.json`.
For locally retargeted HDF5 data, use `--hand wuji2` with `scripts/convert_hf_dataset.py`.
It reads `wuji2/data/<Dataset>.h5`, optional aligned `wuji2/reference/<Dataset>.h5`,
the shared objects and either `wuji2/robot/wuji2/` or the generated assets above.
Each active side needs `(T, 26)` joint positions in `HandSpec.joint_names(side)` order.
The wrist uses X, Y, Z translations followed by rotations around Z, X and negative Y.
The public XHAND trajectories require retargeting before this conversion.

The Isaac Lab backend also needs matching object assets. With the default
`data.use_obj_assets=true`, provide `object_union/assets.pt` and
`object_union/object_body_assets.usda` next to each source `motion.pt`, or set
the source's `assets` directory in the manifest. A standalone `motion.pt` with
`data.use_obj_assets=false` still needs `object_union/object_body.usda`.
The hand builder and HDF5 converter do not generate these object files.

```bash
# Isaac Lab with the default manifest and object assets
python scripts/train.py --config configs/train/dexify_v1_wuji2.yaml
# UniLab with a converted motion file
python scripts/train.py --config configs/train/dexify_v1_wuji2.yaml --backend unilab \
    --override data.manifest="$DEXIFY_DATA_DIR/hf_wuji2/motion.pt"
# Evaluate with the backend and hand saved in the checkpoint
python scripts/eval.py --ckpt logs/dexify_v1_wuji2/last.pt --policy ema
```

## Training

```bash
export DEXIFY_DATA_DIR=./data

# Train on converted HF dataset with UniLab (pure MJCF) or IsaacLab
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml --backend unilab \
    --override data.manifest=data/hf_xhand/motion.pt
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml --backend isaaclab \
    --override data.manifest=data/hf_xhand/motion.pt data.use_obj_assets=false

# Train on Sharpa Wave or Inspire
python scripts/train.py --config configs/train/dexify_v1_sharpa.yaml
python scripts/train.py --config configs/train/dexify_v1_inspire.yaml

# Override any config field from the command line
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml \
    --override data.manifest=/path/to/motion.pt sim.num_envs=2048 algo.lr=1e-4

# Resume from the latest checkpoint in log_dir
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml --resume auto

# Warm-start finetuning from an existing checkpoint (fresh iteration=0 & optimizers)
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml --init_ckpt /path/to/ckpt.pt
```

### Fast training path

Two switches, on by default, remove the host from the training loop:

- `algo.fast_step` — the collector of the UniLab backend (`--backend unilab`) runs as one fixed-shape pass
  over all environments: the outcome of every world, the reset of the ended ones and the buffer write,
  with no host read per step. Ended worlds restart through the simulator's `set_state_tensor_mask`
  instead of a packed reset (no mass restaging, no `forward` replay, no host mirror refresh), drawing
  their start frame from per-object tables instead of dense masks. The step is two CUDA graphs around
  the physics step, which the simulator keeps on its own graphs (`dexify/sim/fast_step.py`).
- `algo.cuda_graphs` — the world-model epoch, the policy gradient and the critic fit each record into
  a CUDA graph after a few eager iterations, with fused capturable Adam reading a device-resident
  learning rate; the log lines read the values of the latest iteration from the device once per period,
  as the eager path reports them, and the only host read of an iteration is the gradient norm that
  decides the policy step (`dexify/core/cuda_graphs.py`).
  This path runs `torch.compile` in default mode.

Smaller pieces are shared by both paths: the wrist limiter solves its 3x3 systems by Cramer's rule
instead of `torch.linalg.solve` (no cuSOLVER call, no error check on the host), the cumprod backward
of the imagination rollout no longer synchronizes, the running normalizers never read their count on
the host, and the reset-frame sampler is rejection-free. Set either switch to `false` for the previous
eager path; checkpoints are interchangeable, and a capture that fails keeps running eagerly with a
warning.

`torch.compile` is back on the default configuration (`algo.compile: true`), which is what makes
these paths GPU-bound: with the Triton 3.8 of torch 2.14 its LLVM backend used to abort the process on
some fused pointwise kernel of the hand kinematics whenever it contracted multiply-adds (`Cannot
BITCAST between types of different sizes`), so the trainer has inductor generate its Triton kernels
without the contraction (`dexify/core/compile.py`); each operation then rounds on its own, as the
eager ops do.

On that path the iteration is GPU-bound, so the remaining gains came from GPU work that repeated:

- the object encoder of the world model embeds every object slot once per batch; with a lazy SDF
  table larger than the object set (`lazy_sdf_objects: 4000` for the 1,280 objects of Dexify) it used
  to embed the padded rows of that table too, three quarters of them one slot again;
- the critic inputs of an imagination rollout and of the real windows are extracted in one batch
  each instead of one call per step: the same features in far fewer launches;
- the reset-frame sampler gathers the softmax weight of every bin from where it sits in its table
  instead of scattering the padded table, whose padding all landed on one address.

### Device memory

The paper recipe (4 096 environments) holds about 46 GiB on one card with the UniLab backend, in three
parts:

- **Simulator scratch, 11.5 GiB.** For every convex geom pair a physics step may check, MuJoCo-Warp keeps
  a row of GJK/EPA and multi-CCD scratch; the convex parts of the Dexify objects have polygons with up to
  354 vertices, which makes a row 42 KB. unisim sizes it like the contact capacity, 200 pairs per world
  (33 GiB here, kept for good once the step is recorded into its CUDA graph), while the busiest step has
  about 25 pairs per world. `sim.nccdmax` sets the budget (64 per world; `0` keeps unisim's). A step
  with more pairs drops the extra ones, and the next log line warns (`MuJoCo-Warp overflow`).
- **The policy update's CUDA graph pool, 17 GiB:** the saved activations of the 24-step imagined rollout
  at `algo.pi_batch_size` 4096; it scales with that batch size and with `algo.horizon`. With
  `models.policy.mlp_ckpt` the backward recomputes the policy's MLPs instead of keeping their activations
  for every step: 5 GiB less, 5 % more time per iteration.
- **Resident data, 11.5 GiB:** the SDF grids of the resident objects (3.5 GiB for the 1 280 objects of
  the Hugging Face release, which is also the most the lazy table ever grows to), the replay buffer (4.3 GiB at
  `algo.buffer_steps` 1000), the batched critic inputs (1 GiB) and the reset tables (0.9 GiB).

## Evaluation

Checkpoints store their full `TrainConfig`, so evaluation automatically restores hand specs, observation normalization, and physics settings:

```bash
python scripts/eval.py \
    --ckpt logs/dexify_v1_xhand/ckpt_040000.pt \
    --motion /path/to/eval_manifest.json \
    --backend isaaclab  # or --backend unilab

# Record closed-loop trajectories to .npz
python scripts/eval.py \
    --ckpt logs/dexify_v1_xhand/ckpt_040000.pt \
    --motion /path/to/eval_manifest.json \
    --record rollout.npz
```

## Verification & Unit Tests

All unit and end-to-end trainer/evaluator smoke tests are completely self-contained (synthetic MJCF hand, object mesh, and trajectories) and require no external dataset:

```bash
python -m unittest discover -s tests -v
```

## Citation

If you use Dexify in your research, please cite our paper:

```bibtex
@misc{wang2026dexify,
  title   = {Dexify: Dexterous Hand--Object Retargeting Made Easy with a Differentiable World Model},
  author  = {Wang, Tenghui and Song, Kaiwen and Ren, Kerui and Yang, Xijie and Wang, Xinzhe and
             Miao, Xingyu and Xiangli, Yuanbo and Lu, Tao and Yu, Mulin and Gao, Feng},
  year    = {2026},
  eprint  = {2611.41056},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url     = {https://arxiv.org/abs/2611.41056}
}
```

## Acknowledgements

Dexify builds on the following projects. We thank their authors for sharing their work.

- [Holiday-Robot/FlashDexRetarget](https://github.com/Holiday-Robot/FlashDexRetarget)
- [zita-ch/supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)
- [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic)

## License

Dexify's original code is licensed under the [MIT License](LICENSE). Third-party code remains subject to its original license terms.
