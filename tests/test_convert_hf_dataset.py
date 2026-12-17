"""Standalone unit test for scripts/convert_hf_dataset.py (HF HDF5 -> MotionDataset -> DynaBPTTTrainer)."""

from __future__ import annotations

import importlib.util
import tarfile
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
import trimesh

from dexify.algo import DynaBPTTTrainer, load_checkpoint
from dexify.config import load_config
from dexify.core.kinematics import HandKinematics
from dexify.core.rotations import mat_to_quat, so3_exp
from dexify.data.motion import MotionDataset
from dexify.data.sdf_cache import SDF_EXTENT, SDF_N, SDF_NC, sdf_chunk_path
from dexify.eval import evaluate_policy
from dexify.mdp.features import normalize_xi, xi_dim
from dexify.mdp.obs import DexMDP
from dexify.models import ContactWorldModel, PointNetPolicy, PrivilegedCritic
from dexify.robots import load_hand_spec

from tests._synthetic import FINGERS, _write_synthetic_hand_xml
from tests.test_trainer_smoke import _MockSimBackend


def _load_converter_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "convert_hf_dataset.py"
    spec = importlib.util.spec_from_file_location("convert_hf_dataset", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_synthetic_hf_release(hf_dir: Path, hand_name: str, assets: Path | None = None) -> None:
    """Create a minimal synthetic directory matching Hugging Face `sanbens/Dexify` layout."""
    spec = load_hand_spec(hand_name)
    robot_dir = spec.asset_dir(assets) if assets else hf_dir / hand_name / "robot" / hand_name
    for side in ("right", "left"):
        _write_synthetic_hand_xml(spec, side, robot_dir / f"{hand_name}_{side}_env.xml")

    # Package an object archive objects/TACO.tar.gz with <obj_id>/object.xml & meshes/{visual,convex_0}.obj
    obj_id = "taco_mug_01"
    with tempfile.TemporaryDirectory() as stage:
        stage_p = Path(stage)
        obj_p = stage_p / obj_id
        (obj_p / "meshes").mkdir(parents=True, exist_ok=True)
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.04)
        sphere.export(obj_p / "meshes" / "visual.obj")
        sphere.export(obj_p / "meshes" / "convex_0.obj")
        (obj_p / "object.xml").write_text(
            """<mujoco model="taco_mug_01">
  <worldbody>
    <body name="object" pos="0 0 0">
      <inertial pos="0 0 0" mass="0.18" diaginertia="1e-4 1e-4 1e-4"/>
      <geom type="sphere" size="0.04"/>
    </body>
  </worldbody>
</mujoco>
""",
            encoding="utf-8",
        )
        tar_path = hf_dir / "objects" / "TACO.tar.gz"
        tar_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(obj_p, arcname=obj_id)

    # Build kinematics from the robot XMLs to produce valid reference poses
    tmp_assets = assets or hf_dir / "_kin_tmp"
    for side in ("right", "left"):
        _write_synthetic_hand_xml(spec, side, spec.xml_path(side, tmp_assets))
    kins = {s: HandKinematics(spec, side=s, device="cpu", data_dir=tmp_assets) for s in ("right", "left")}

    data_h5_path = hf_dir / hand_name / "data" / "TACO.h5"
    ref_h5_path = hf_dir / hand_name / "reference" / "TACO.h5"
    data_h5_path.parent.mkdir(parents=True, exist_ok=True)
    ref_h5_path.parent.mkdir(parents=True, exist_ok=True)

    joint_names = [f"{f}_{lv}" for f in FINGERS for lv in ("proximal", "distal", "tip")]
    T = 36
    t = torch.linspace(0.0, 1.0, T)
    nj = spec.num_joints

    # 3 clips covering all hand activity patterns: bimanual, right-only, left-only
    clip_specs = [
        ("clip_bi", ("right", "left")),
        ("clip_right", ("right",)),
        ("clip_left", ("left",)),
    ]

    with h5py.File(data_h5_path, "w") as h_dat, h5py.File(ref_h5_path, "w") as h_ref:
        h_ref.attrs["joint_names"] = np.array(joint_names, dtype="S")
        for clip_id, active_sides in clip_specs:
            gd = h_dat.create_group(clip_id)
            gr = h_ref.create_group(clip_id)
            gd.attrs["dataset"] = "TACO"
            gd.attrs["object_id"] = obj_id
            gd.attrs["hands"] = "both" if len(active_sides) == 2 else active_sides[0]

            obj_p = torch.zeros(T, 3)
            obj_p[:, 0] = 0.04 + 0.03 * torch.sin(2.0 * np.pi * t)
            obj_p[:, 2] = 0.16 + 0.02 * t
            obj_R = so3_exp(torch.stack([torch.zeros(T), torch.zeros(T), 0.15 * t], dim=-1))
            obj_q = mat_to_quat(obj_R)

            gd.create_dataset("object_pos", data=obj_p.numpy().astype(np.float32))
            gd.create_dataset("object_quat", data=obj_q.numpy().astype(np.float32))
            gd.create_dataset("support_disks", data=np.array([[0.0, 0.0, 0.05, 0.15, 0.01]], dtype=np.float32))
            gr.create_dataset("object_pos", data=obj_p.numpy().astype(np.float32))
            gr.create_dataset("object_quat", data=obj_q.numpy().astype(np.float32))

            for side in active_sides:
                q = torch.zeros(T, nj)
                q[:, 0] = 0.03 * torch.sin(2.0 * np.pi * t)
                q[:, 1] = 0.08 if side == "left" else -0.08
                q[:, 2] = 0.16 + 0.02 * t
                q[:, 6:] = 0.25 + 0.08 * torch.sin(np.pi * t).unsqueeze(-1)

                bp, _, _, tp = kins[side].forward(q)
                wp, wR, _, _, _, _, _ = kins[side].full(q, torch.zeros_like(q), all_vel=True)
                wq = mat_to_quat(wR)
                l1_idx = [kins[side].body_names.index(f"{side}_{b}") for b in spec.robot_levels["l1"]]
                l2_idx = [kins[side].body_names.index(f"{side}_{b}") for b in spec.robot_levels["l2"]]
                joints = torch.zeros(T, len(joint_names), 3)
                for fi in range(5):
                    joints[:, 3 * fi + 0] = bp[:, l1_idx[fi]]
                    joints[:, 3 * fi + 1] = bp[:, l2_idx[fi]]
                    joints[:, 3 * fi + 2] = tp[:, fi]
                td = (tp - obj_p.unsqueeze(1)).norm(dim=-1) - 0.04

                sd = gd.create_group(side)
                sd.create_dataset("qpos", data=q.numpy().astype(np.float32))
                sd.create_dataset("wrist_pos", data=wp.numpy().astype(np.float32))
                sd.create_dataset("wrist_quat", data=wq.numpy().astype(np.float32))
                sd.create_dataset("contact", data=np.ones(T, dtype=np.uint8))

                sr = gr.create_group(side)
                sr.create_dataset("wrist_pos", data=wp.numpy().astype(np.float32))
                sr.create_dataset("wrist_quat", data=wq.numpy().astype(np.float32))
                sr.create_dataset("joints", data=joints.numpy().astype(np.float32))
                sr.create_dataset("tips_distance", data=td.numpy().astype(np.float32))


def _prebuild_sphere_sdf_chunk(obj_dir: Path) -> None:
    """Populate a small analytical SDF chunk so CPU tests run quickly even without warp."""
    xs = torch.linspace(-SDF_EXTENT, SDF_EXTENT, SDF_N)
    gx, gy, gz = torch.meshgrid(xs, xs, xs, indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1)
    r = pts.norm(dim=-1)
    g = torch.cat([(r - 0.04).unsqueeze(0), (pts / r.clamp_min(1e-6).unsqueeze(-1)).permute(3, 0, 1, 2)], dim=0)
    near = (g[0] <= 0.1).nonzero()
    a = (near.amin(0) - 1).clamp(min=0)
    b = torch.maximum((near.amax(0) + 1).clamp(max=SDF_N - 1), a + 1)
    blk = g[:, a[0] : b[0] + 1, a[1] : b[1] + 1, a[2] : b[2] + 1].reshape(4, -1).half()
    xs_c = torch.linspace(-SDF_EXTENT, SDF_EXTENT, SDF_NC)
    cx, cy, cz = torch.meshgrid(xs_c, xs_c, xs_c, indexing="ij")
    cpts = torch.stack([cx, cy, cz], dim=-1)
    cr = cpts.norm(dim=-1)
    cg = torch.cat([(cr - 0.04).unsqueeze(0), (cpts / cr.clamp_min(1e-6).unsqueeze(-1)).permute(3, 0, 1, 2)], dim=0)
    c_p = Path(sdf_chunk_path(str(obj_dir), 0.1))
    c_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"blk": blk, "c": cg.reshape(4, -1).half(), "lo": a, "dim": b - a + 1}, c_p)


class TestConvertHFDataset(unittest.TestCase):
    def test_hf_hdf5_convert_to_motion_and_train(self) -> None:
        self._check_convert_and_train("xhand")

    def test_wuji2_hdf5_convert_to_motion_and_train(self) -> None:
        self._check_convert_and_train("wuji2")

    def test_wuji2_requires_retargeted_qpos(self) -> None:
        conv = _load_converter_module()
        with tempfile.TemporaryDirectory() as td:
            hf = Path(td) / "hf"
            _build_synthetic_hf_release(hf, "wuji2")
            with h5py.File(hf / "wuji2/data/TACO.h5", "r+") as data:
                side = data["clip_bi/right"]
                q = side["qpos"][:, :18]
                del side["qpos"]
                side.create_dataset("qpos", data=q)
            with self.assertRaisesRegex(ValueError, "wuji2 requires qpos"):
                conv.convert_hf_dataset(hf, Path(td) / "data", hand_name="wuji2")

    def _check_convert_and_train(self, hand_name: str) -> None:
        conv = _load_converter_module()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hf_dir = root / "hf_release"
            out_dir = root / "dexify_data"
            # Cover both packaged robot XMLs and locally generated assets.
            _build_synthetic_hf_release(hf_dir, hand_name, assets=out_dir if hand_name == "wuji2" else None)
            spec = load_hand_spec(hand_name)
            motion_pt = conv.convert_hf_dataset(hf_dir=hf_dir, out_dir=out_dir, hand_name=hand_name, datasets=["TACO"])
            self.assertTrue(motion_pt.is_file())
            self.assertTrue(spec.xml_path("right", out_dir).exists())
            self.assertTrue(spec.xml_path("left", out_dir).exists())
            obj_dir = out_dir / "objects" / "TACO" / "taco_mug_01"
            self.assertTrue((obj_dir / "visual.obj").exists())
            self.assertTrue((obj_dir / "mjcf" / "object.xml").exists())
            _prebuild_sphere_sdf_chunk(obj_dir)

            # Verify MotionDataset loads bimanual + right-only + left-only clips cleanly
            motion = MotionDataset(motion_pt, spec, device="cpu", hands=("right", "left"), sdf_margin=0.1, mano_levels=True)
            self.assertEqual(motion.num_clips, 3)
            self.assertEqual(motion.total_frames, 3 * 36)
            self.assertIsNotNone(motion.frame_active)

            # Verify full DexMDP + DynaBPTTTrainer + evaluate_policy works directly on converted motion.pt
            cfg = load_config(
                f"configs/train/dexify_v1_{hand_name}.yaml",
                overrides=[
                    "sim.num_envs=4",
                    "algo.compile=false",
                    "algo.amp=fp32",
                    "algo.buffer_steps=32",
                    "algo.warmup_steps=8",
                    "algo.wm_only_iters=1",
                    "algo.wm_window=4",
                    "algo.wm_batches=1",
                    "algo.wm_batch_size=4",
                    "algo.pi_batch_size=4",
                    "algo.horizon=4",
                    "algo.critic_real=4",
                    "algo.critic_real_len=4",
                    "algo.critic_epochs=1",
                    "algo.critic_minibatches=2",
                    "algo.ckpt_every=2",
                    "algo.log_every=1",
                ],
            )
            cfg.models.world_model.hidden = (64, 64)
            cfg.models.policy.enc_hidden = (64,)
            cfg.models.policy.dec_hidden = (64,)
            cfg.models.critic.hidden = (32, 16)

            kins = [HandKinematics(spec, side=s, device="cpu", data_dir=out_dir) for s in ("right", "left")]
            mdp = DexMDP(spec, kins, motion, cfg.obs, cfg.rewards, cfg.sim.wrist)
            f0 = torch.zeros(1, dtype=torch.long)
            S0 = (motion.q[f0], motion.qd[f0], motion.obj_p[f0], motion.obj_R[f0], motion.obj_v[f0], motion.obj_w[f0])
            xi0 = torch.zeros(1, xi_dim(spec))
            goal_dim = mdp.goal(S0, f0, cfg.obs.goal_frames).shape[-1]
            crit_dim = mdp.critic_features(S0, f0, normalize_xi(xi0, spec)).shape[-1] + goal_dim

            wm = ContactWorldModel(mdp, hidden=cfg.models.world_model.hidden)
            pi = PointNetPolicy(
                obs_dim=mdp.obs_dim,
                goal_dim=goal_dim,
                shape_dim=mdp.shape_dim,
                num_joints_per_hand=spec.num_joints,
                hands=mdp.H,
                hist=cfg.obs.hist,
                enc_hidden=cfg.models.policy.enc_hidden,
                dec_hidden=cfg.models.policy.dec_hidden,
                pnet_ckpt=False,
            )
            critic = PrivilegedCritic(crit_dim, hidden=cfg.models.critic.hidden)
            env = _MockSimBackend(cfg.sim.num_envs, motion, mdp)

            trainer = DynaBPTTTrainer(cfg, env, motion, mdp, wm, pi, critic, log_dir=root / "logs")
            trainer.train(iterations=2)
            restored_cfg, ckpt = load_checkpoint(root / "logs" / "ckpt_000002.pt")
            self.assertEqual(load_hand_spec(restored_cfg.hand), spec)
            pi.load_state_dict(ckpt["pi"])

            eval_env = _MockSimBackend(3, motion, mdp)
            res = evaluate_policy(
                eval_env, mdp, motion, pi, torch.tensor([0, 1, 2]), hist=cfg.obs.hist, goal_frames=cfg.obs.goal_frames
            )
            self.assertEqual(res.num_clips, 3)
            self.assertAlmostEqual(res.sr_obj, 100.0)
            self.assertAlmostEqual(res.sr_mt, 100.0)


if __name__ == "__main__":
    unittest.main()
