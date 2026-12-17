"""Data-driven HandSpec replacing hardcoded robot.py constants and per-hand dev copies."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import yaml

from ..config import REPO_ROOT, resolve_data_dir, resolve_path

HANDS = ("right", "left")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


@dataclass(frozen=True)
class HandSpec:
    """Immutable specification of a dexterous hand mounted on a 6-DoF floating wrist chain."""

    name: str
    joint_names_right: tuple[str, ...]
    tracked_bodies_right: tuple[str, ...]
    finger_joints: tuple[tuple[int, ...], ...]
    distal_bodies: tuple[int, ...]
    palm_site_right: str
    tip_sites_right: tuple[str, ...]
    mirror_q_flip: tuple[int, ...]
    horiz_slides: tuple[int, int]
    mimic: dict[int, tuple[int, float]]
    finger_effort_real: tuple[float, ...]
    default_finger_pos: tuple[float, ...]
    residual_scale_wrist: tuple[float, ...]
    lpf_cutoff_wrist_hz: tuple[float | None, ...]
    robot_levels: dict[str, tuple[str, ...]]
    asset_subdir: str
    palm_body: int = 5
    sim_dt: float = 1.0 / 240.0
    decimation: int = 4

    def __post_init__(self) -> None:
        if self.num_wrist != 6:
            raise ValueError(f"{self.name}: expected 6 wrist joints, got {self.num_wrist}")
        n_f = self.num_finger
        if not (n_f == len(self.tracked_bodies_right) == len(self.finger_effort_real) == len(self.default_finger_pos)):
            raise ValueError(f"{self.name}: finger counts do not match ({n_f})")
        if sum(len(js) for js in self.finger_joints) != n_f:
            raise ValueError(f"{self.name}: finger_joints total != num_finger")

    @property
    def num_joints(self) -> int:
        return len(self.joint_names_right)

    @property
    def num_wrist(self) -> int:
        return len(self.residual_scale_wrist)

    @property
    def num_finger(self) -> int:
        return self.num_joints - self.num_wrist

    @property
    def finger_max(self) -> int:
        return max(len(js) for js in self.finger_joints)

    @property
    def phal_bodies(self) -> tuple[int, ...]:
        return tuple(range(self.num_wrist, self.num_joints))

    @property
    def control_dt(self) -> float:
        return self.sim_dt * self.decimation

    @property
    def residual_scale(self) -> tuple[float | None, ...]:
        return self.residual_scale_wrist + (None,) * self.num_finger

    @property
    def lpf_cutoff_hz(self) -> tuple[float | None, ...]:
        return self.lpf_cutoff_wrist_hz + (None,) * self.num_finger

    @property
    def default_joint_pos(self) -> tuple[float, ...]:
        return (0.0,) * self.num_wrist + self.default_finger_pos

    def side_name(self, name: str, side: str = "right") -> str:
        if side == "right":
            return name
        if side != "left":
            raise ValueError(f"Unknown hand side {side!r}")
        return name.replace("R_forearm", "L_forearm").replace("right", "left")

    def joint_names(self, side: str = "right") -> list[str]:
        return [self.side_name(n, side) for n in self.joint_names_right]

    def tracked_bodies(self, side: str = "right") -> list[str]:
        return [self.side_name(n, side) for n in self.tracked_bodies_right]

    def palm_site(self, side: str = "right") -> str:
        return self.side_name(self.palm_site_right, side)

    def tip_sites(self, side: str = "right") -> list[str]:
        return [self.side_name(n, side) for n in self.tip_sites_right]

    def level_bodies(self, level: str, side: str = "right") -> list[str]:
        return [f"{side}_{n}" for n in self.robot_levels[level]]

    def asset_dir(self, data_dir: Path | None = None) -> Path:
        root = data_dir or resolve_data_dir()
        return root / self.asset_subdir

    def xml_path(self, side: str = "right", data_dir: Path | None = None) -> Path:
        return self.asset_dir(data_dir) / f"{self.name}_{side}.xml"

    def env_xml_path(self, side: str = "right", data_dir: Path | None = None) -> Path:
        return self.asset_dir(data_dir) / f"{self.name}_{side}_env.xml"

    def env_usd_path(self, side: str = "right", data_dir: Path | None = None) -> Path:
        return self.asset_dir(data_dir) / f"{self.name}_env_usd" / f"{self.name}_{side}_env" / f"{self.name}_{side}_env.usda"

    def lpf_alpha(self, finger_hz: float | None = None, wrist_hz: float | None = None) -> list[float]:
        """EMA weight per joint: 2*pi*fc*dt / (1 + 2*pi*fc*dt); 1.0 = passthrough."""
        cut = list(self.lpf_cutoff_hz)
        if finger_hz is not None:
            for j in range(self.num_wrist, self.num_joints):
                cut[j] = finger_hz
        if wrist_hz is not None:
            for j in range(self.num_wrist):
                cut[j] = wrist_hz
        dt = self.control_dt
        return [1.0 if fc is None else 2.0 * math.pi * fc * dt / (1.0 + 2.0 * math.pi * fc * dt) for fc in cut]

    def pd_gains(self, side: str = "right", data_dir: Path | None = None) -> tuple[list[float], list[float]]:
        """Read actuator (kp, kv) in joint_names order from the kinematic MJCF."""
        m = mujoco.MjModel.from_xml_path(str(self.xml_path(side, data_dir)))
        names = self.joint_names(side)
        kp = [0.0] * self.num_joints
        kv = [0.0] * self.num_joints
        for a in range(m.nu):
            j = names.index(m.joint(m.actuator_trnid[a, 0]).name)
            kp[j] = float(m.actuator_gainprm[a, 0])
            kv[j] = float(-m.actuator_biasprm[a, 2])
        return kp, kv


def load_hand_spec(spec_or_name: str | Path | HandSpec) -> HandSpec:
    """Load a HandSpec from a built-in name ('xhand'|'sharpa'|'inspire'|'wuji2') or YAML path."""
    if isinstance(spec_or_name, HandSpec):
        return spec_or_name
    s = str(spec_or_name)
    if not s.endswith(".yaml"):
        for root in (Path.cwd(), REPO_ROOT):
            cand = root / "configs" / "hands" / f"{s}.yaml"
            if cand.exists():
                p = cand
                break
        else:
            p = resolve_path(s)
    else:
        p = resolve_path(s)
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    mimic = {int(k): (int(v[0]), float(v[1])) for k, v in (raw.get("mimic") or {}).items()}
    levels = {k: tuple(v) for k, v in raw["robot_levels"].items()}
    return HandSpec(
        name=raw["name"],
        joint_names_right=tuple(raw["joint_names_right"]),
        tracked_bodies_right=tuple(raw["tracked_bodies_right"]),
        finger_joints=tuple(tuple(int(i) for i in js) for js in raw["finger_joints"]),
        distal_bodies=tuple(int(i) for i in raw["distal_bodies"]),
        palm_site_right=raw["palm_site_right"],
        tip_sites_right=tuple(raw["tip_sites_right"]),
        mirror_q_flip=tuple(int(i) for i in raw["mirror_q_flip"]),
        horiz_slides=(int(raw["horiz_slides"][0]), int(raw["horiz_slides"][1])),
        mimic=mimic,
        finger_effort_real=tuple(float(x) for x in raw["finger_effort_real"]),
        default_finger_pos=tuple(float(x) for x in raw["default_finger_pos"]),
        residual_scale_wrist=tuple(float(x) for x in raw.get("residual_scale_wrist", [0.1, 0.1, 0.1, 1.0, 1.0, 1.0])),
        lpf_cutoff_wrist_hz=tuple(raw.get("lpf_cutoff_wrist_hz", [5.0] * 6)),
        robot_levels=levels,
        asset_subdir=raw["asset_subdir"],
        palm_body=int(raw.get("palm_body", 5)),
        sim_dt=float(raw.get("sim_dt", 1.0 / 240.0)),
        decimation=int(raw.get("decimation", 4)),
    )
