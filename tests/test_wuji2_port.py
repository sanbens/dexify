"""WUJI Hand 2.2 asset and backend checks. See docs/wuji2.md for asset generation."""

from __future__ import annotations

import re
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from dexify.config import load_config
from dexify.core.kinematics import HandKinematics
from dexify.data.mirror import mirror_pos, mirror_q_sign, mirror_rot
from dexify.mdp.actions import wrist_rot_axes
from dexify.robots import load_hand_spec
from dexify.sim import get_sim_backend
from dexify.sim.unilab_mjwarp import _build_unilab_scene, _extract_hand_xml, _placeholder_obj_text
from tests._synthetic import _write_synthetic_hand_xml


class TestHandScene(unittest.TestCase):
    def test_wuji2_config(self) -> None:
        cfg = load_config("configs/train/dexify_v1_wuji2.yaml")
        hand = load_hand_spec(cfg.hand)
        self.assertEqual(hand, load_hand_spec("wuji2"))
        self.assertEqual(hand.num_finger, 20)
        self.assertIs(get_sim_backend(cfg.sim.backend), get_sim_backend("isaaclab"))

    def test_unilab_extract_excludes(self) -> None:
        sim = load_config("configs/train/dexify_v1_wuji2.yaml").sim
        with tempfile.TemporaryDirectory() as td:
            data = Path(td)
            for name in ("xhand", "sharpa", "inspire", "wuji2"):
                hand = load_hand_spec(name)
                path = hand.env_xml_path("right", data)
                _write_synthetic_hand_xml(hand, "right", path)
                self.assertEqual(_extract_hand_xml(hand, "right", sim, data)[-1], [])
                tree = ET.parse(path)
                contact = ET.SubElement(tree.getroot(), "contact")
                a, b = sorted((hand.tracked_bodies("right")[0], hand.tracked_bodies("right")[-1]))
                ET.SubElement(contact, "exclude", body1=a, body2=b)
                ET.SubElement(contact, "exclude", body1=b, body2=a)
                tree.write(path)
                self.assertEqual(_extract_hand_xml(hand, "right", sim, data)[-1], [(a, b)])


class TestWuji2Port(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.hand = load_hand_spec("wuji2")
        if not cls.hand.asset_dir().exists():
            raise unittest.SkipTest("Generate WUJI2 assets with scripts/build_wuji2_assets.py")

    def test_unilab_scene(self) -> None:
        sim = load_config("configs/train/dexify_v1_wuji2.yaml").sim
        with tempfile.TemporaryDirectory() as td:
            obj = Path(td)
            (obj / "visual.obj").write_text(_placeholder_obj_text(0.05), encoding="utf-8")
            motion = SimpleNamespace(obj_dirs=[obj], support_disks=torch.zeros(1, 4, 5))
            for hands in (("right",), ("right", "left")):
                xml = _build_unilab_scene(self.hand, hands, sim, motion, [0], None)[0]
                m = mujoco.MjModel.from_xml_path(str(xml))
                self.assertEqual(m.nexclude, 10 * len(hands))
                self.assertEqual(m.nu, 26 * len(hands))
                d = mujoco.MjData(m)
                for side, y in zip(hands, (-0.5, 0.5)):
                    names = self.hand.joint_names(side)
                    d.qpos[m.joint(names[1]).qposadr[0]] = y
                    for name, force in zip(names[6:], self.hand.finger_effort_real):
                        self.assertAlmostEqual(m.actuator(name).forcerange[1], 4 * force)
                mujoco.mj_forward(m, d)
                self.assertEqual(d.ncon, 0)

    def test_isaaclab_hand_inputs(self) -> None:
        for side in ("right", "left"):
            m = mujoco.MjModel.from_xml_path(str(self.hand.env_xml_path(side)))
            names = self.hand.joint_names(side)
            self.assertEqual([m.joint(j).name for j in range(m.njnt)], list(names))
            kp, kv = self.hand.pd_gains(side)
            np.testing.assert_allclose(kp, m.actuator_gainprm[:, 0])
            np.testing.assert_allclose(kv, -m.actuator_biasprm[:, 2])
            np.testing.assert_allclose(m.actuator_forcerange[6:, 1], self.hand.finger_effort_real)
            pads = [m.geom(i).name for i in range(m.ngeom) if re.fullmatch(r"collision_hand_\w+_tip", m.geom(i).name)]
            self.assertEqual(len(pads), 5)
            for level in ("l1", "l2"):
                for body in self.hand.level_bodies(level, side):
                    self.assertGreater(m.body(body).id, 0)

    def test_fk_matches_mujoco_both_hands(self) -> None:
        rng = np.random.default_rng(42)
        for side in ("right", "left"):
            xml = str(self.hand.xml_path(side))
            m = mujoco.MjModel.from_xml_path(xml)
            d = mujoco.MjData(m)
            kin = HandKinematics(self.hand, side=side, device="cpu")
            names = self.hand.joint_names(side)
            qadr = [int(m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in names]
            dadr = [int(m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in names]

            lo = kin.q_lo.numpy()
            hi = kin.q_hi.numpy()
            q = rng.uniform(np.maximum(lo, -0.5), np.minimum(hi, 0.5)).astype(np.float32)
            qd = rng.uniform(-1.0, 1.0, size=q.shape).astype(np.float32)

            d.qpos[qadr] = q
            d.qvel[dadr] = qd
            mujoco.mj_forward(m, d)
            palm_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, self.hand.palm_site(side))
            vel6 = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, palm_sid, vel6, 0)

            qt = torch.from_numpy(q).unsqueeze(0)
            qdt = torch.from_numpy(qd).unsqueeze(0)
            _, _, palm_p, tip_p = kin.forward(qt)
            wp, wR, wv, ww = kin.wrist_pose_vel(qt, qdt)

            self.assertLess(float(np.abs(palm_p[0].numpy() - d.site_xpos[palm_sid]).max()), 1e-5)
            self.assertLess(float(np.abs(wp[0].numpy() - d.site_xpos[palm_sid]).max()), 1e-5)
            self.assertLess(float(np.abs(wR[0].numpy() - d.site_xmat[palm_sid].reshape(3, 3)).max()), 1e-5)
            self.assertLess(float(np.abs(wv[0].numpy() - vel6[3:6]).max()), 1e-5)
            self.assertLess(float(np.abs(ww[0].numpy() - vel6[0:3]).max()), 1e-5)

            for k, ts in enumerate(self.hand.tip_sites(side)):
                sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, ts)
                self.assertLess(float(np.abs(tip_p[0, k].numpy() - d.site_xpos[sid]).max()), 1e-5)

    def test_wrist_rot_axes_matches_kinematics(self) -> None:
        torch.manual_seed(0)
        for side in ("right", "left"):
            kin = HandKinematics(self.hand, side=side, device="cpu")
            q = torch.randn(16, 26) * 0.5
            qd = torch.zeros(16, 26)
            qd[:, 3:6] = torch.randn(16, 3)
            _, _, _, ww = kin.wrist_pose_vel(q, qd)
            J = wrist_rot_axes(q[:, 3], q[:, 4])
            ww_jac = (J @ qd[:, 3:6].unsqueeze(-1)).squeeze(-1)
            err = float((ww - ww_jac).abs().max())
            self.assertLess(err, 1e-5, f"{side} wrist_rot_axes Jacobian mismatch: {err}")

    def test_left_right_mirror_symmetry(self) -> None:
        kin_r = HandKinematics(self.hand, side="right", device="cpu")
        kin_l = HandKinematics(self.hand, side="left", device="cpu")
        sq = mirror_q_sign(self.hand, "cpu")
        q_probe = torch.linspace(-0.2, 0.2, self.hand.num_joints).unsqueeze(0)
        pr, Rr, palm_r, tip_r = kin_r.forward(q_probe * sq)
        pl, Rl, palm_l, tip_l = kin_l.forward(q_probe)
        pos_err = float((pr - mirror_pos(pl)).abs().max())
        rot_err = float((Rr - mirror_rot(Rl)).abs().max())
        palm_err = float((palm_r - mirror_pos(palm_l)).abs().max())
        tip_err = float((tip_r - mirror_pos(tip_l)).abs().max())
        self.assertLess(pos_err, 5e-5, f"mirror body pos err={pos_err}")
        self.assertLess(rot_err, 5e-5, f"mirror body rot err={rot_err}")
        self.assertLess(palm_err, 5e-5, f"mirror palm err={palm_err}")
        self.assertLess(tip_err, 5e-5, f"mirror tip err={tip_err}")


if __name__ == "__main__":
    unittest.main()
