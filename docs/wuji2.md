# WUJI Hand 2.2 Setup Guide

WUJI Hand 2.2 (`wuji2`) has **26 DoF per hand** (6 floating wrist coordinates + 20 independently actuated finger joints) and uses the same `HandSpec`, `DynaBPTTTrainer`, checkpoint, and evaluation pipeline as XHAND, Sharpa Wave, and Inspire.

## 1. Build Hand Assets

Build portable left and right MJCFs from the pinned [WUJI description](https://github.com/wuji-technology/wuji-description/tree/829c9aa27cb12c3a49d5b8d63c9869dd8f656702/hand2/hand2_2/body). The builder copies referenced meshes and the upstream license into the output directory — keep the generated files together when moving them.

```bash
export DEXIFY_DATA_DIR="$PWD/data"
git clone https://github.com/wuji-technology/wuji-description.git ../wuji-description
git -C ../wuji-description checkout 829c9aa27cb12c3a49d5b8d63c9869dd8f656702
body=../wuji-description/hand2/hand2_2/body

# UniLab and CPU kinematics
python scripts/build_wuji2_assets.py --wuji2-root "$body" --out-dir "$DEXIFY_DATA_DIR/wuji2_single"
python -m unittest discover -s tests -p 'test_wuji2_port.py'
```

### Optional: Generate Isaac Lab USD Assets (`--usd`)

For `--backend isaaclab`, pass `--usd` to generate both the MJCFs and `wuji2_env_usd/<stem>/<stem>.usda` for both sides. The script verifies the `Physics=mujoco` variant, joint names, fingertip colliders, and excluded body pairs. Because the [standalone MJCF importer](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/how-to/import_new_asset.html) pins its own MuJoCo and USD dependencies, run it in a separate conversion environment:

```bash
python3.12 -m venv ../wuji2-convert
../wuji2-convert/bin/python -m pip install scipy isaacsim-asset-isolated==6.2.0.0
../wuji2-convert/bin/python scripts/build_wuji2_assets.py \
    --wuji2-root "$body" --out-dir "$DEXIFY_DATA_DIR/wuji2_single" --usd
```

## 2. Prepare Retargeted Motion Data

Supply a WUJI2 `motion.pt` or a manifest at `data/manifests/wuji2_train.json`.

For locally retargeted HDF5 data, pass `--hand wuji2` to `scripts/convert_hf_dataset.py`:
- Reads `wuji2/data/<Dataset>.h5`, optional aligned `wuji2/reference/<Dataset>.h5`, shared object archives (`objects/<Dataset>.tar.gz`), and either `wuji2/robot/wuji2/` or the generated assets under `$DEXIFY_DATA_DIR/wuji2_single/`.
- Each active side requires `(T, 26)` joint positions in `HandSpec.joint_names(side)` order (wrist translations `X, Y, Z` followed by rotations around `Z, X, -Y`).
- The public XHAND trajectories in `sanbens/Dexify` require retargeting to WUJI2 before conversion.

For `--backend isaaclab`, also provide matching object assets:
- With `data.use_obj_assets=true` (default): `object_union/assets.pt` and `object_union/object_body_assets.usda` next to each source `motion.pt` (or via the manifest's `assets` directory).
- With `data.use_obj_assets=false`: `object_union/object_body.usda`.

## 3. Train & Evaluate

The training recipe (`configs/train/dexify_v1_wuji2.yaml`) defaults to `sim.finger.effort: "real*4"` in simulation; override with `sim.finger.effort=real` for nominal MJCF torque limits.

```bash
# Isaac Lab with the default manifest and object assets
python scripts/train.py --config configs/train/dexify_v1_wuji2.yaml

# UniLab with a converted motion file
python scripts/train.py --config configs/train/dexify_v1_wuji2.yaml --backend unilab \
    --override data.manifest="$DEXIFY_DATA_DIR/hf_wuji2/motion.pt"

# Evaluate with the backend and hand saved in the checkpoint
python scripts/eval.py --ckpt logs/dexify_v1_wuji2/last.pt --policy ema
```
