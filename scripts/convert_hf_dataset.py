"""Convert the public Hugging Face `sanbens/Dexify` HDF5 release into Dexify `motion.pt` format.

Usage:
    # Convert all available subsets from a local clone/download of sanbens/Dexify:
    python scripts/convert_hf_dataset.py --hf-dir /path/to/sanbens-Dexify --out-dir ./data

    # Convert only selected subsets (e.g. TACO for a fast test):
    python scripts/convert_hf_dataset.py --hf-dir /path/to/sanbens-Dexify --out-dir ./data --datasets TACO

This script unpacks the released robot MJCFs and object archives (`objects/<Dataset>.tar.gz`),
sets up the directory layout expected by `MotionDataset`, and packs the selected HDF5 clips
(`<hand>/data/<Dataset>.h5` + aligned `<hand>/reference/<Dataset>.h5`) into
`<out-dir>/hf_<hand>/motion.pt`.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tarfile
from pathlib import Path

import h5py
import numpy as np
import torch

from dexify.core.kinematics import HandKinematics
from dexify.core.rotations import quat_to_mat, so3_log
from dexify.data.motion import MANO_LEVELS, MAX_DISKS
from dexify.robots import HandSpec, load_hand_spec

HF_HAND_MAP = {
    "xhand": "xhand",
    "sharpa": "sharpa_wave",
    "inspire": "inspire",
    "wuji2": "wuji2",
}

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def _finite_diff(x: torch.Tensor, dt: float) -> torch.Tensor:
    v = torch.zeros_like(x)
    if x.shape[0] > 1:
        v[:-1] = (x[1:] - x[:-1]) / dt
        v[-1] = v[-2]
    return v


def _angvel_from_rotmat(R: torch.Tensor, dt: float) -> torch.Tensor:
    """World-frame angular velocity from (T, 3, 3) rotation matrices via SO(3) log."""
    w = torch.zeros((R.shape[0], 3), dtype=R.dtype, device=R.device)
    if R.shape[0] > 1:
        dR = R[1:] @ R[:-1].transpose(-1, -2)
        w[:-1] = so3_log(dR) / dt
        w[-1] = w[-2]
    return w


def _decode_str_list(vals) -> list[str]:
    return [v.decode("utf-8") if isinstance(v, (bytes, np.bytes_)) else str(v) for v in vals]


def _symlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    try:
        rel = os.path.relpath(src, dst.parent)
        dst.symlink_to(rel)
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def prepare_robot_assets(hf_dir: Path, hf_hand: str, spec: HandSpec, out_dir: Path) -> Path:
    """Copy/link robot MJCFs & meshes from HF `<hf_hand>/robot/<name>/` into `<out_dir>/<asset_subdir>/`."""
    robot_root = hf_dir / hf_hand / "robot"
    if not robot_root.is_dir():
        # Locally retargeted releases may use assets already built in the output tree.
        if all(
            spec.xml_path(side, out_dir).is_file() and spec.env_xml_path(side, out_dir).is_file()
            for side in ("right", "left")
        ):
            return spec.asset_dir(out_dir)
        raise FileNotFoundError(f"Provide {robot_root} or generate hand XMLs under {spec.asset_dir(out_dir)}")
    cand = robot_root / spec.name
    if not cand.is_dir():
        subdirs = sorted(p for p in robot_root.iterdir() if p.is_dir())
        if not subdirs:
            raise FileNotFoundError(f"No robot model subfolder found under {robot_root}")
        cand = subdirs[0]

    dst = spec.asset_dir(out_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for item in cand.iterdir():
        _symlink_or_copy(item, dst / item.name)
    for side in ("right", "left"):
        env_xml = spec.env_xml_path(side, out_dir)
        kin_xml = spec.xml_path(side, out_dir)
        if env_xml.exists() and not kin_xml.exists():
            _symlink_or_copy(env_xml, kin_xml)
    return dst


def prepare_object_archive(hf_dir: Path, dataset_name: str, out_dir: Path) -> Path:
    """Extract `objects/<Dataset>.tar.gz` and create `visual.obj` & `mjcf/{object.xml,meshes}` links."""
    ds_obj_dir = out_dir / "objects" / dataset_name
    ds_obj_dir.mkdir(parents=True, exist_ok=True)
    archive = hf_dir / "objects" / f"{dataset_name}.tar.gz"
    if archive.is_file():
        marker = ds_obj_dir / ".extracted"
        if not marker.exists():
            with tarfile.open(archive, "r:gz") as tf:
                tf.extractall(ds_obj_dir, filter="data")
            marker.write_text("ok\n", encoding="utf-8")
    elif (hf_dir / "objects" / dataset_name).is_dir():
        for obj in (hf_dir / "objects" / dataset_name).iterdir():
            if obj.is_dir():
                _symlink_or_copy(obj, ds_obj_dir / obj.name)

    for obj in ds_obj_dir.iterdir():
        if not obj.is_dir() or obj.name.startswith("."):
            continue
        vis_src = obj / "meshes" / "visual.obj"
        if vis_src.exists():
            _symlink_or_copy(vis_src, obj / "visual.obj")
        xml_src = obj / "object.xml"
        if xml_src.exists():
            _symlink_or_copy(xml_src, obj / "mjcf" / "object.xml")
        mesh_src = obj / "meshes"
        if mesh_src.is_dir():
            _symlink_or_copy(mesh_src, obj / "mjcf" / "meshes")
    return ds_obj_dir


def _parked_hand_arrays(
    spec: HandSpec,
    kin: HandKinematics,
    side: str,
    T: int,
    obj_p0: torch.Tensor,
    joint_names: list[str],
    obj_p: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Build a collision-free constant parked trajectory for an inactive hand."""
    q0 = torch.tensor(spec.default_joint_pos, dtype=torch.float32)
    q0[0] = float(obj_p0[0])
    q0[1] = float(obj_p0[1]) + (0.45 if side == "left" else -0.45)
    q0[2] = max(float(obj_p0[2]) + 0.25, 0.30)
    q = q0.unsqueeze(0).expand(T, -1).clone()
    qd = torch.zeros_like(q)

    bp, _, _, _ = kin.forward(q0.unsqueeze(0))
    wp, wR, _, _, _, tp, _ = kin.full(q0.unsqueeze(0), torch.zeros_like(q0).unsqueeze(0), all_vel=True)

    l1_idx = [kin.body_names.index(f"{side}_{b}") for b in spec.robot_levels["l1"]]
    l2_idx = [kin.body_names.index(f"{side}_{b}") for b in spec.robot_levels["l2"]]
    j_pos = torch.zeros(len(joint_names), 3, dtype=torch.float32)
    for fi, f in enumerate(FINGERS):
        for suffix, vec in (
            (f"{f}_proximal", bp[0, l1_idx[fi]]),
            (f"{f}_distal", bp[0, l2_idx[fi]]),
            (f"{f}_tip", tp[0, fi]),
        ):
            if suffix in joint_names:
                j_pos[joint_names.index(suffix)] = vec

    tip_dist = (tp[0].unsqueeze(0) - obj_p.unsqueeze(1)).norm(dim=-1)
    return {
        "q": q,
        "qd": qd,
        "mano_wrist_p": wp[0].unsqueeze(0).expand(T, 3).clone(),
        "mano_wrist_R": wR[0].unsqueeze(0).expand(T, 3, 3).clone(),
        "mano_wrist_v": torch.zeros(T, 3, dtype=torch.float32),
        "mano_wrist_w": torch.zeros(T, 3, dtype=torch.float32),
        "mano_joints": j_pos.unsqueeze(0).expand(T, len(joint_names), 3).clone(),
        "tips_distance": tip_dist,
    }


def _synth_joint_positions(
    spec: HandSpec,
    kin: HandKinematics,
    side: str,
    q: torch.Tensor,
    joint_names: list[str],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fallback MANO-format joints and fingertip positions from HandKinematics when no reference H5 exists."""
    bp, _, _, tp = kin.forward(q)
    l1_idx = [kin.body_names.index(f"{side}_{b}") for b in spec.robot_levels["l1"]]
    l2_idx = [kin.body_names.index(f"{side}_{b}") for b in spec.robot_levels["l2"]]
    T = q.shape[0]
    j_pos = torch.zeros(T, len(joint_names), 3, dtype=torch.float32)
    for fi, f in enumerate(FINGERS):
        for suffix, vec in (
            (f"{f}_proximal", bp[:, l1_idx[fi]]),
            (f"{f}_distal", bp[:, l2_idx[fi]]),
            (f"{f}_tip", tp[:, fi]),
        ):
            if suffix in joint_names:
                j_pos[:, joint_names.index(suffix)] = vec
    return j_pos, tp


def convert_hf_dataset(
    hf_dir: Path,
    out_dir: Path,
    hand_name: str = "xhand",
    datasets: list[str] | None = None,
    target: str = "reference",
    max_clips: int | None = None,
) -> Path:
    """Convert HF `sanbens/Dexify` HDF5 subsets into `<out_dir>/hf_<hand>/motion.pt`."""
    spec = load_hand_spec(hand_name)
    hf_hand = HF_HAND_MAP.get(spec.name, spec.name)
    data_dir_h5 = hf_dir / hf_hand / "data"
    ref_dir_h5 = hf_dir / hf_hand / "reference"
    if not data_dir_h5.is_dir():
        raise FileNotFoundError(
            f"HF data folder not found: {data_dir_h5}. Provide trajectories already retargeted to {spec.name}."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    prepare_robot_assets(hf_dir, hf_hand, spec, out_dir)
    kins = {side: HandKinematics(spec, side=side, device="cpu", data_dir=out_dir) for side in ("right", "left")}

    available = sorted(p.stem for p in data_dir_h5.glob("*.h5"))
    selected = list(datasets) if datasets else available
    missing = [d for d in selected if d not in available]
    if missing:
        raise FileNotFoundError(f"Requested dataset(s) {missing} not found in {data_dir_h5}; available: {available}")

    dt = spec.control_dt
    default_joint_names = [f"{f}_{lv}" for f in FINGERS for lv in ("proximal", "distal", "tip")]
    joint_names: list[str] | None = None

    motion_dir = out_dir / f"hf_{spec.name}"
    motion_dir.mkdir(parents=True, exist_ok=True)

    obj_map: dict[str, int] = {}
    obj_rel_dirs: list[str] = []

    q_list, qd_list = [], []
    obj_p_list, obj_R_list, obj_v_list, obj_w_list = [], [], [], []
    per_side: dict[str, dict[str, list[torch.Tensor]]] = {
        s: {k: [] for k in ("mano_wrist_p", "mano_wrist_R", "mano_wrist_v", "mano_wrist_w", "mano_joints", "tips_distance")}
        for s in ("right", "left")
    }
    clip_names: list[str] = []
    clip_lengths: list[int] = []
    clip_slots: list[int] = []
    clip_active: list[list[bool]] = []
    clip_disks: list[torch.Tensor] = []

    total_clips = 0
    for ds_name in selected:
        ds_obj_dir = prepare_object_archive(hf_dir, ds_name, out_dir)
        data_h5_path = data_dir_h5 / f"{ds_name}.h5"
        ref_h5_path = ref_dir_h5 / f"{ds_name}.h5"
        use_ref = target == "reference" and ref_h5_path.is_file()

        with h5py.File(data_h5_path, "r") as hf_data:
            hf_ref = h5py.File(ref_h5_path, "r") if use_ref else None
            try:
                if hf_ref is not None and "joint_names" in hf_ref.attrs:
                    cur_names = _decode_str_list(hf_ref.attrs["joint_names"])
                    for lv_names in MANO_LEVELS.values():
                        for n in lv_names:
                            if n not in cur_names:
                                raise ValueError(f"{ref_h5_path} joint_names missing required entry {n!r}")
                    if joint_names is None:
                        joint_names = cur_names
                    elif cur_names != joint_names:
                        raise ValueError(f"Mismatched joint_names in {ref_h5_path}")
                elif joint_names is None:
                    joint_names = list(default_joint_names)

                for clip_id in sorted(hf_data.keys()):
                    if max_clips is not None and total_clips >= max_clips:
                        break
                    g_dat = hf_data[clip_id]
                    g_ref = hf_ref[clip_id] if (hf_ref is not None and clip_id in hf_ref) else None

                    obj_id = str(g_dat.attrs["object_id"])
                    obj_abs = ds_obj_dir / obj_id
                    if not (obj_abs / "visual.obj").exists():
                        raise FileNotFoundError(
                            f"Missing visual.obj for {ds_name}/{obj_id} under {obj_abs}; "
                            f"ensure objects/{ds_name}.tar.gz is present in {hf_dir}"
                        )
                    obj_rel = os.path.relpath(obj_abs, motion_dir)
                    if obj_rel not in obj_map:
                        obj_map[obj_rel] = len(obj_rel_dirs)
                        obj_rel_dirs.append(obj_rel)
                    slot = obj_map[obj_rel]

                    src_obj = g_ref if g_ref is not None else g_dat
                    obj_p = torch.from_numpy(np.asarray(src_obj["object_pos"][()], dtype=np.float32))
                    obj_q = torch.from_numpy(np.asarray(src_obj["object_quat"][()], dtype=np.float32))
                    obj_R = quat_to_mat(obj_q)
                    T = int(obj_p.shape[0])
                    if T < 2:
                        continue
                    obj_v = _finite_diff(obj_p, dt)
                    obj_w = _angvel_from_rotmat(obj_R, dt)

                    side_q: dict[str, torch.Tensor] = {}
                    side_qd: dict[str, torch.Tensor] = {}
                    active = [False, False]

                    for si, side in enumerate(("right", "left")):
                        if side in g_dat:
                            active[si] = True
                            q = torch.from_numpy(np.asarray(g_dat[side]["qpos"][()], dtype=np.float32))
                            if q.shape != (T, spec.num_joints):
                                raise ValueError(
                                    f"{ds_name}/{clip_id}/{side}: {spec.name} requires qpos shaped "
                                    f"({T}, {spec.num_joints}), got {tuple(q.shape)}. "
                                    "Retarget the trajectories to the selected hand before conversion."
                                )
                            qd = _finite_diff(q, dt)
                            side_q[side] = q
                            side_qd[side] = qd
                            if g_ref is not None and side in g_ref:
                                wp = torch.from_numpy(np.asarray(g_ref[side]["wrist_pos"][()], dtype=np.float32))
                                wq = torch.from_numpy(np.asarray(g_ref[side]["wrist_quat"][()], dtype=np.float32))
                                wR = quat_to_mat(wq)
                                joints = torch.from_numpy(np.asarray(g_ref[side]["joints"][()], dtype=np.float32))
                                td = torch.from_numpy(np.asarray(g_ref[side]["tips_distance"][()], dtype=np.float32))
                            else:
                                wp = torch.from_numpy(np.asarray(g_dat[side]["wrist_pos"][()], dtype=np.float32))
                                wq = torch.from_numpy(np.asarray(g_dat[side]["wrist_quat"][()], dtype=np.float32))
                                wR = quat_to_mat(wq)
                                joints, tp = _synth_joint_positions(spec, kins[side], side, q, joint_names)
                                td = (tp - obj_p.unsqueeze(1)).norm(dim=-1)
                            per_side[side]["mano_wrist_p"].append(wp)
                            per_side[side]["mano_wrist_R"].append(wR)
                            per_side[side]["mano_wrist_v"].append(_finite_diff(wp, dt))
                            per_side[side]["mano_wrist_w"].append(_angvel_from_rotmat(wR, dt))
                            per_side[side]["mano_joints"].append(joints)
                            per_side[side]["tips_distance"].append(td)
                        else:
                            parked = _parked_hand_arrays(spec, kins[side], side, T, obj_p[0], joint_names, obj_p)
                            side_q[side] = parked["q"]
                            side_qd[side] = parked["qd"]
                            for k in per_side[side]:
                                per_side[side][k].append(parked[k])

                    if not any(active):
                        continue

                    q_list.append(torch.cat([side_q["right"], side_q["left"]], dim=-1))
                    qd_list.append(torch.cat([side_qd["right"], side_qd["left"]], dim=-1))
                    obj_p_list.append(obj_p)
                    obj_R_list.append(obj_R)
                    obj_v_list.append(obj_v)
                    obj_w_list.append(obj_w)

                    disks_raw = (
                        torch.from_numpy(np.asarray(g_dat["support_disks"][()], dtype=np.float32))
                        if "support_disks" in g_dat
                        else torch.zeros((0, 5), dtype=torch.float32)
                    )
                    disks_raw = disks_raw[:MAX_DISKS]
                    disks_pad = torch.zeros((MAX_DISKS, 5), dtype=torch.float32)
                    if disks_raw.shape[0] > 0:
                        disks_pad[: disks_raw.shape[0]] = disks_raw
                    clip_disks.append(disks_pad)

                    clip_names.append(f"{ds_name}_{clip_id}" if clip_id in clip_names else clip_id)
                    clip_lengths.append(T)
                    clip_slots.append(slot)
                    clip_active.append(active)
                    total_clips += 1
            finally:
                if hf_ref is not None:
                    hf_ref.close()
        if max_clips is not None and total_clips >= max_clips:
            break

    if total_clips == 0:
        raise RuntimeError(f"No valid clips converted from {hf_dir} (datasets={selected})")

    lengths_t = torch.tensor(clip_lengths, dtype=torch.long)
    starts_t = torch.cumsum(lengths_t, dim=0) - lengths_t
    slots_t = torch.tensor(clip_slots, dtype=torch.long)

    packed: dict = {
        "joint_pos": torch.cat(q_list, dim=0),
        "joint_vel": torch.cat(qd_list, dim=0),
        "motion_num_frames": lengths_t,
        "length_starts": starts_t,
        "motion_filename": clip_names,
        "hand_active": torch.tensor(clip_active, dtype=torch.bool),
        "obj_right_pos": torch.cat(obj_p_list, dim=0),
        "obj_right_rotmat": torch.cat(obj_R_list, dim=0),
        "obj_right_vel": torch.cat(obj_v_list, dim=0),
        "obj_right_angvel": torch.cat(obj_w_list, dim=0),
        "motion_object_slot_right": slots_t,
        "right_object_mesh_dirs": list(obj_rel_dirs),
        "right_object_mesh_scales": [1.0] * len(obj_rel_dirs),
        "motion_object_slot_left": slots_t.clone(),
        "left_object_mesh_dirs": list(obj_rel_dirs),
        "left_object_mesh_scales": [1.0] * len(obj_rel_dirs),
        "support_disks": torch.stack(clip_disks, dim=0),
        "ik_lag_shift": 0,
    }
    assert joint_names is not None
    for side in ("right", "left"):
        packed[f"mano_{side}_joint_names"] = list(joint_names)
        packed[f"mano_{side}_wrist_pos"] = torch.cat(per_side[side]["mano_wrist_p"], dim=0)
        packed[f"mano_{side}_wrist_rot"] = torch.cat(per_side[side]["mano_wrist_R"], dim=0)
        packed[f"mano_{side}_wrist_vel"] = torch.cat(per_side[side]["mano_wrist_v"], dim=0)
        packed[f"mano_{side}_wrist_angvel"] = torch.cat(per_side[side]["mano_wrist_w"], dim=0)
        packed[f"mano_{side}_joints"] = torch.cat(per_side[side]["mano_joints"], dim=0)
        packed[f"tips_distance_{side}"] = torch.cat(per_side[side]["tips_distance"], dim=0)

    out_path = motion_dir / "motion.pt"
    torch.save(packed, out_path)
    print(
        f"[convert_hf_dataset] wrote {out_path} | {total_clips} clips | {int(lengths_t.sum())} frames | "
        f"{len(obj_rel_dirs)} objects | datasets={selected}",
        flush=True,
    )
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Hugging Face sanbens/Dexify HDF5 dataset to Dexify motion.pt")
    ap.add_argument("--hf-dir", required=True, type=Path, help="Local path to downloaded sanbens/Dexify dataset")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output DEXIFY_DATA_DIR directory")
    ap.add_argument("--hand", default="xhand", choices=tuple(HF_HAND_MAP), help="Hand used for the input qpos")
    ap.add_argument(
        "--datasets",
        default=None,
        help="Optional comma-separated subset names (e.g. TACO,HOT3D); defaults to all available .h5 files",
    )
    ap.add_argument(
        "--target",
        default="reference",
        choices=("reference", "data"),
        help="Track aligned human reference (default) or simulated rollout trajectory",
    )
    ap.add_argument("--max-clips", type=int, default=None, help="Optional cap on total clips (for quick smoke runs)")
    args = ap.parse_args()
    ds_list = [s.strip() for s in args.datasets.split(",") if s.strip()] if args.datasets else None
    convert_hf_dataset(
        hf_dir=args.hf_dir,
        out_dir=args.out_dir,
        hand_name=args.hand,
        datasets=ds_list,
        target=args.target,
        max_clips=args.max_clips,
    )


if __name__ == "__main__":
    main()
