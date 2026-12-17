"""Build Dexify MJCFs from the WUJI Hand 2.2 bare hand description.

Align axes, limits and fingertip frames with the URDF. Fold the fixed mount
and sensor links into adjacent bodies using the parallel-axis theorem, then
add the six single-joint wrist bodies expected by HandKinematics.
"""

from __future__ import annotations

import argparse
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


TIP_MAP = {
    "thumb_tip": "thumb_tip",
    "index_finger_tip": "index_tip",
    "middle_finger_tip": "middle_tip",
    "ring_finger_tip": "ring_tip",
    "pinky_tip": "pinky_tip",
}


def _fmt(vals) -> str:
    arr = np.atleast_1d(np.asarray(vals, dtype=np.float64))
    return " ".join(f"{float(v):.10g}" for v in arr)


def _wxyz_to_mat(q) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return Rotation.from_quat([x, y, z, w]).as_matrix()


def _mat_to_wxyz(R: np.ndarray) -> np.ndarray:
    q = Rotation.from_matrix(R).as_quat()  # xyzw
    wxyz = np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)
    if wxyz[0] < 0:
        wxyz = -wxyz
    return wxyz


def _inertial_to_full(elem: ET.Element) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (mass, com (3,), inertia_about_com (3,3)) in body frame."""
    mass = float(elem.attrib["mass"])
    com = np.fromstring(elem.attrib.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
    diag = np.fromstring(elem.attrib["diaginertia"], sep=" ", dtype=np.float64)
    if "quat" in elem.attrib:
        R = _wxyz_to_mat(np.fromstring(elem.attrib["quat"], sep=" ", dtype=np.float64))
    else:
        R = np.eye(3, dtype=np.float64)
    I_com = R @ np.diag(diag) @ R.T
    return mass, com, I_com


def _combine_inertials(
    m1: float, c1: np.ndarray, I1: np.ndarray,
    m2: float, c2: np.ndarray, I2: np.ndarray,
    p2_in_1: np.ndarray, R2_in_1: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Exact parallel-axis combination of body 1 and rigidly attached child body 2 into frame 1.

    Returns (mass, com (3,), iquat_wxyz (4,), diaginertia (3,)).
    """
    c2_in_1 = p2_in_1 + R2_in_1 @ c2
    I2_in_1 = R2_in_1 @ I2 @ R2_in_1.T
    M = m1 + m2
    c = (m1 * c1 + m2 * c2_in_1) / M
    d1 = c1 - c
    d2 = c2_in_1 - c
    I_tot = (
        I1 + m1 * (float(d1 @ d1) * np.eye(3) - np.outer(d1, d1))
        + I2_in_1 + m2 * (float(d2 @ d2) * np.eye(3) - np.outer(d2, d2))
    )
    I_tot = 0.5 * (I_tot + I_tot.T)
    eigvals, eigvecs = np.linalg.eigh(I_tot)
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 0] *= -1.0
    iquat = _mat_to_wxyz(eigvecs)
    return M, c, iquat, np.maximum(eigvals, 1e-10)


def _apply_urdf(xml: ET.ElementTree, urdf_path: Path, side: str) -> None:
    """Use the URDF for named frames, joint axes and motion limits."""
    definitions = {
        joint.find("child").get("link"): joint for joint in ET.parse(urdf_path).findall("joint")
    }
    wrist = side[0] + "_wrist"
    for parent in xml.findall(".//worldbody//body"):
        for node in (*parent.findall("body"), *parent.findall("site")):
            name = node.get("name", "")
            joint = node.find("joint")
            if joint is None and name != wrist and not name.endswith("_tip"):
                continue
            source = definitions[name]
            if source.find("parent").get("link") != parent.get("name"):
                raise ValueError(f"{urdf_path}: parent mismatch for {name}")
            origin = source.find("origin")
            node.set("pos", origin.get("xyz", "0 0 0"))
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            node.set("quat", _fmt(Rotation.from_euler("xyz", rpy).as_quat()[[3, 0, 1, 2]]))
            if joint is not None:
                if source.get("name") != joint.get("name") or source.get("type") != "revolute":
                    raise ValueError(f"{urdf_path}: joint mismatch for {name}")
                joint.set("axis", source.find("axis").get("xyz"))
                limit = source.find("limit")
                joint.set("range", f"{limit.get('lower')} {limit.get('upper')}")


def _rename_side(name: str, side: str) -> str:
    p = side[0] + "_"
    if name.startswith(p):
        return f"{side}_{name[2:]}"
    return name


def build_hand_xml(wuji2_root: Path, side: str, out_dir: Path) -> Path:
    """Build `<out_dir>/wuji2_<side>_env.xml` and `wuji2_<side>.xml`."""
    xml_src = wuji2_root / "mjcf" / f"{side}.xml"
    urdf_src = wuji2_root / "urdf" / f"{side}.urdf"
    mesh_dir = (wuji2_root / "meshes" / side).resolve()
    rel_dir = Path("meshes") / side
    dst_dir = out_dir / rel_dir
    dst_dir.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(xml_src)
    _apply_urdf(tree, urdf_src, side)
    src_root = tree.getroot()

    defaults = src_root.find("default/joint").attrib
    mount_body = src_root.find("worldbody/body")
    assert mount_body is not None and mount_body.get("name") == f"{side[0]}_mount"
    wrist_body = mount_body.find("body")
    assert wrist_body is not None and wrist_body.get("name") == f"{side[0]}_wrist"

    w_pos = np.fromstring(wrist_body.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
    w_quat = np.fromstring(wrist_body.get("quat", "1 0 0 0"), sep=" ", dtype=np.float64)
    w_R = _wxyz_to_mat(w_quat)

    # Combine mount + wrist inertial into mount frame (which becomes right_wrist_5 / left_wrist_5)
    m_mount, c_mount, I_mount = _inertial_to_full(mount_body.find("inertial"))
    m_wrist, c_wrist, I_wrist = _inertial_to_full(wrist_body.find("inertial"))
    m_palm, c_palm, iq_palm, diag_palm = _combine_inertials(
        m_mount, c_mount, I_mount, m_wrist, c_wrist, I_wrist, w_pos, w_R
    )

    out_root = ET.Element("mujoco", {"model": f"wuji2_{side}"})
    ET.SubElement(out_root, "compiler", {"angle": "radian", "autolimits": "true", "meshdir": rel_dir.as_posix()})
    ET.SubElement(out_root, "option", {"timestep": str(1.0 / 240.0), "integrator": "implicitfast"})
    out_default = ET.SubElement(out_root, "default")
    ET.SubElement(out_default, "joint", dict(defaults))
    ET.SubElement(out_default, "geom", {"condim": "3", "friction": "1.0 0.005 0.0001"})

    out_asset = ET.SubElement(out_root, "asset")
    for m_elem in src_root.findall("asset/mesh"):
        att = dict(m_elem.attrib)
        att["name"] = _rename_side(att["name"], side)
        filename = Path(att["file"]).name
        src, dst = mesh_dir / filename, dst_dir / filename
        if src.resolve() != dst.resolve():
            shutil.copyfile(src, dst)
        att["file"] = filename
        att.pop("content_type", None)
        ET.SubElement(out_asset, "mesh", att)

    out_world = ET.SubElement(out_root, "worldbody")
    out_act = ET.SubElement(out_root, "actuator")
    out_contact = ET.SubElement(out_root, "contact")

    # 6-DoF floating wrist chain: 6 nested 1-joint bodies (R/L_forearm_pos_{x,y,z}, rot_{z,x,y})
    fp = "R_forearm" if side == "right" else "L_forearm"
    wrist_spec = [
        (f"{fp}_pos_x_joint", "slide", "1 0 0", "-2 2", 100.0),
        (f"{fp}_pos_y_joint", "slide", "0 1 0", "-2 2", 100.0),
        (f"{fp}_pos_z_joint", "slide", "0 0 1", "-2 2", 100.0),
        (f"{fp}_rot_z_joint", "hinge", "0 0 1", f"{-2 * math.pi:.8g} {2 * math.pi:.8g}", 12.0),
        (f"{fp}_rot_x_joint", "hinge", "1 0 0", f"{-2 * math.pi:.8g} {2 * math.pi:.8g}", 12.0),
        (f"{fp}_rot_y_joint", "hinge", "0 -1 0", f"{-2 * math.pi:.8g} {2 * math.pi:.8g}", 12.0),
    ]

    parent_el = out_world
    for idx, (jname, jtype, axis, rng, force) in enumerate(wrist_spec):
        b = ET.SubElement(parent_el, "body", {"name": f"{side}_wrist_{idx}", "pos": "0 0 0"})
        if idx < 5:
            ET.SubElement(b, "inertial", {"pos": "0 0 0", "mass": "1e-4", "diaginertia": "1e-6 1e-6 1e-6"})
        else:
            ET.SubElement(
                b,
                "inertial",
                {"pos": _fmt(c_palm), "quat": _fmt(iq_palm), "mass": _fmt(m_palm), "diaginertia": _fmt(diag_palm)},
            )
        ET.SubElement(b, "joint", {"name": jname, "type": jtype, "axis": axis, "range": rng, "limited": "true", "damping": "0.0", "armature": "0.0"})
        # Nominal wrist actuator (overridden to exact 5 Hz / zeta=1.0 bandwidth in backend)
        kp0, kv0 = 500.0, 20.0
        ET.SubElement(
            out_act,
            "general",
            {
                "name": jname,
                "joint": jname,
                "gaintype": "fixed",
                "biastype": "affine",
                "gainprm": _fmt([kp0, *([0.0] * 9)]),
                "biasprm": _fmt([0.0, -kp0, -kv0, *([0.0] * 7)]),
                "ctrllimited": "true",
                "ctrlrange": rng,
                "forcelimited": "true",
                "forcerange": _fmt([-force, force]),
            },
        )
        parent_el = b

    palm_body = parent_el  # body index 5 (0-based in HandKinematics)
    # The tracking site stays in the wrist frame after folding the mount.
    ET.SubElement(palm_body, "site", {"name": f"{side}_palm", "pos": _fmt(w_pos), "quat": _fmt(w_quat), "size": "0.004"})

    # Add mount collision geoms directly to palm_body
    for g in mount_body.findall("geom"):
        if g.get("contype") == "0" and g.get("conaffinity") == "0":
            continue
        ga = {"name": f"{side}_mount_col", "type": "mesh", "mesh": _rename_side(g.get("mesh"), side), "contype": "1", "conaffinity": "3", "condim": "3"}
        ET.SubElement(palm_body, "geom", ga)

    # Add wrist collision geoms transformed into mount frame
    for g in wrist_body.findall("geom"):
        if g.get("contype") == "0" and g.get("conaffinity") == "0":
            continue
        ga = {
            "name": f"{side}_wrist_col",
            "type": "mesh",
            "mesh": _rename_side(g.get("mesh"), side),
            "pos": _fmt(w_pos),
            "quat": _fmt(w_quat),
            "contype": "1",
            "conaffinity": "3",
            "condim": "3",
        }
        ET.SubElement(palm_body, "geom", ga)

    # Read finger actuators from source XML
    act_by_joint = {}
    for act in src_root.findall("actuator/position"):
        act_by_joint[act.get("joint")] = dict(act.attrib)

    def _copy_finger_body(src_b: ET.Element, dst_parent: ET.Element, in_wrist_frame: bool) -> None:
        raw_name = src_b.get("name")
        new_name = _rename_side(raw_name, side)
        b_pos = np.fromstring(src_b.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
        b_quat = np.fromstring(src_b.get("quat", "1 0 0 0"), sep=" ", dtype=np.float64)
        if in_wrist_frame:
            b_R = _wxyz_to_mat(b_quat)
            b_pos = w_pos + w_R @ b_pos
            b_quat = _mat_to_wxyz(w_R @ b_R)

        nb = ET.SubElement(dst_parent, "body", {"name": new_name, "pos": _fmt(b_pos), "quat": _fmt(b_quat)})

        # Check if this body has a fixed child tip_sensor_frame body to merge
        sensor_child = None
        for ch in src_b.findall("body"):
            if ch.find("joint") is None and "tip_sensor_frame" in ch.get("name", ""):
                sensor_child = ch
                break

        if sensor_child is not None:
            m1, c1, I1 = _inertial_to_full(src_b.find("inertial"))
            m2, c2, I2 = _inertial_to_full(sensor_child.find("inertial"))
            s_pos = np.fromstring(sensor_child.get("pos", "0 0 0"), sep=" ", dtype=np.float64)
            s_quat = np.fromstring(sensor_child.get("quat", "1 0 0 0"), sep=" ", dtype=np.float64)
            m_tot, c_tot, iq_tot, diag_tot = _combine_inertials(m1, c1, I1, m2, c2, I2, s_pos, _wxyz_to_mat(s_quat))
            ET.SubElement(
                nb,
                "inertial",
                {"pos": _fmt(c_tot), "quat": _fmt(iq_tot), "mass": _fmt(m_tot), "diaginertia": _fmt(diag_tot)},
            )
        else:
            inert = src_b.find("inertial")
            ET.SubElement(nb, "inertial", dict(inert.attrib))

        j = src_b.find("joint")
        assert j is not None, f"Expected 1 joint in {raw_name}"
        raw_jname = j.get("name")
        new_jname = _rename_side(raw_jname, side)
        ja = dict(j.attrib)
        ja["name"] = new_jname
        ja.setdefault("armature", defaults.get("armature", "0.0002"))
        ja.setdefault("damping", defaults.get("damping", "0.0"))
        ja.pop("actuatorfrcrange", None)  # Set limits at the actuator so effort scaling works.
        ET.SubElement(nb, "joint", ja)

        # Actuator
        a_src = act_by_joint[raw_jname]
        kp = float(a_src["kp"])
        kv = float(a_src["kv"])
        ET.SubElement(
            out_act,
            "general",
            {
                "name": new_jname,
                "joint": new_jname,
                "gaintype": "fixed",
                "biastype": "affine",
                "gainprm": _fmt([kp, *([0.0] * 9)]),
                "biasprm": _fmt([0.0, -kp, -kv, *([0.0] * 7)]),
                "ctrllimited": "true",
                "ctrlrange": a_src["ctrlrange"],
                "forcelimited": "true",
                "forcerange": a_src["forcerange"],
            },
        )

        # Collision geoms on this link
        for g in src_b.findall("geom"):
            if g.get("contype") == "0" and g.get("conaffinity") == "0":
                continue
            ga = {
                "name": f"{new_name}_col",
                "type": "mesh",
                "mesh": _rename_side(g.get("mesh"), side),
                "contype": "1",
                "conaffinity": "3",
                "condim": "3",
            }
            ET.SubElement(nb, "geom", ga)

        # Preserve the pad as a separate geom for both backends' friction classes.
        if sensor_child is not None:
            for g in sensor_child.findall("geom"):
                if g.get("contype") == "0" and g.get("conaffinity") == "0":
                    continue
                ga = {
                    "name": f"collision_hand_{new_name}_tip",
                    "type": "mesh",
                    "mesh": _rename_side(g.get("mesh"), side),
                    "pos": _fmt(s_pos),
                    "quat": _fmt(s_quat),
                    "contype": "1",
                    "conaffinity": "3",
                    "condim": "3",
                }
                ET.SubElement(nb, "geom", ga)

        # Tip site
        for s in src_b.findall("site"):
            sname = s.get("name", "")
            if sname.endswith("_tip"):
                suffix = sname[2:]  # strip r_ / l_
                tip_canon = TIP_MAP[suffix]
                ET.SubElement(
                    nb,
                    "site",
                    {
                        "name": f"track_hand_{side}_{tip_canon}",
                        "pos": s.get("pos", "0 0 0"),
                        "quat": s.get("quat", "1 0 0 0"),
                        "size": "0.002",
                    },
                )

        for ch in src_b.findall("body"):
            if ch is sensor_child:
                continue
            _copy_finger_body(ch, nb, in_wrist_frame=False)

    for fb in wrist_body.findall("body"):
        _copy_finger_body(fb, palm_body, in_wrist_frame=True)

    # Contact excludes (wrist <-> proximal / proximal_abd)
    def _map_b(bn: str) -> str:
        if bn == f"{side[0]}_wrist":
            return f"{side}_wrist_5"
        return _rename_side(bn, side)

    for ex in src_root.findall("contact/exclude"):
        b1, b2 = ex.get("body1"), ex.get("body2")
        if "tip_sensor_frame" in b1 or "tip_sensor_frame" in b2:
            continue
        ET.SubElement(out_contact, "exclude", {"body1": _map_b(b1), "body2": _map_b(b2)})

    ET.indent(out_root, space="  ")
    xml_text = ET.tostring(out_root, encoding="unicode") + "\n"
    env_path = out_dir / f"wuji2_{side}_env.xml"
    kin_path = out_dir / f"wuji2_{side}.xml"
    env_path.write_text(xml_text, encoding="utf-8")
    kin_path.write_text(xml_text, encoding="utf-8")

    # Sanity-compile with MuJoCo
    m = mujoco.MjModel.from_xml_path(str(env_path))
    assert m.njnt == 26 and m.nu == 26, f"Expected 26 joints/actuators, got {m.njnt}/{m.nu}"
    for b in range(1, m.nbody):
        assert m.body_jntnum[b] == 1, f"Body {m.body(b).name} has {m.body_jntnum[b]} joints"
    for j in range(m.njnt):
        lo, hi = m.jnt_range[j]
        assert hi > lo, f"Joint {m.joint(j).name} has degenerate range [{lo}, {hi}]"
    return env_path


def build_hand_usd(env_xml: Path) -> Path:
    """Convert the environment XML and validate the variant used by Isaac Lab."""
    try:
        from isaacsim.asset.importer.mjcf import MJCFImporter, MJCFImporterConfig
        from pxr import Usd, UsdPhysics
    except ImportError as exc:
        raise RuntimeError("For --usd, install isaacsim-asset-isolated in a conversion environment (see docs/wuji2.md).") from exc

    env_xml = env_xml.resolve()
    usd_root = env_xml.parent / "wuji2_env_usd"
    usd_root.mkdir(exist_ok=True)
    target = usd_root / env_xml.stem / f"{env_xml.stem}.usda"
    config = MJCFImporterConfig(
        mjcf_path=str(env_xml),
        usd_path=str(usd_root),
        import_scene=False,
        allow_self_collision=True,
        merge_mesh=False,
        run_multi_physics_conversion=True,
    )
    generated = MJCFImporter(config).import_mjcf()
    if not generated or Path(generated).resolve() != target or not target.is_file():
        raise RuntimeError(f"Expected {target}, importer returned {generated!r}")

    stage = Usd.Stage.Open(str(target))
    stage.SetEditTarget(stage.GetSessionLayer())
    physics = stage.GetDefaultPrim().GetVariantSet("Physics")
    if "mujoco" not in physics.GetVariantNames() or not physics.SetVariantSelection("mujoco"):
        raise ValueError(f"{target} is missing the mujoco physics variant")
    xml = ET.parse(env_xml)
    expected = {j.attrib["name"] for j in xml.findall("worldbody//joint")}
    joints = {p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)}
    if joints != expected:
        raise ValueError(f"{target} has different joint names: {sorted(joints ^ expected)}")
    # Match the fingertip label convention used by the Isaac Lab friction code.
    pads = {
        p.GetParent().GetName()
        for p in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies())
        if p.HasAPI(UsdPhysics.CollisionAPI) and p.GetParent().GetName().endswith("_tip")
    }
    expected_pads = {g.get("name") for g in xml.findall("worldbody//geom") if g.get("name", "").endswith("_tip")}
    if len(pads) != 5 or pads != expected_pads:
        raise ValueError(f"{target} has unexpected fingertip colliders: {sorted(pads)}")
    pairs = {
        frozenset((p.GetName(), other.name))
        for p in stage.Traverse()
        for other in p.GetRelationship("physics:filteredPairs").GetTargets()
    }
    for pair in xml.findall("contact/exclude"):
        if frozenset((pair.attrib["body1"], pair.attrib["body2"])) not in pairs:
            raise ValueError(f"{target} dropped contact exclusion {pair.attrib}")
    return target


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Dexify MJCFs for WUJI Hand 2.2")
    ap.add_argument("--wuji2-root", required=True, type=Path, help="Bare hand directory with mjcf/, urdf/ and meshes/")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output DEXIFY_DATA_DIR/wuji2_single directory")
    ap.add_argument("--usd", action="store_true", help="Also generate and check Isaac Lab hand USDs")
    args = ap.parse_args()
    # Support either a wuji-description checkout or a staged bare hand.
    root = args.wuji2_root.resolve()
    licenses = [root / "LICENSE"]
    if root.parts[-3:] == ("hand2", "hand2_2", "body"):
        licenses.append(root.parents[2] / "LICENSE")
    for license_path in licenses:
        if license_path.is_file():
            args.out_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(license_path, args.out_dir / "LICENSE.wuji-description")
            break
    for side in ("right", "left"):
        p = build_hand_xml(args.wuji2_root, side, args.out_dir)
        print(f"[build_wuji2_assets] wrote {p}", flush=True)
        if args.usd:
            usd = build_hand_usd(p)
            print(f"[build_wuji2_assets] verified {usd}", flush=True)


if __name__ == "__main__":
    main()
