"""Gymnasium-compatible MuJoCo Coffee Shop environment around Unitree G1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


ASSET_ROOT = Path(__file__).resolve().parent.parent / "assets" / "mujoco_menagerie" / "unitree_g1"
G1_WITH_HANDS_XML = ASSET_ROOT / "g1_with_hands.xml"
G1_FALLBACK_NAME = "fallback_g1_upper_body"

CONTROLLED_JOINTS = (
    "waist_yaw_joint",
    "waist_pitch_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

RIGHT_FINGER_JOINTS = (
    "right_hand_thumb_0_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
    "right_hand_index_0_joint",
    "right_hand_index_1_joint",
    "right_hand_middle_0_joint",
    "right_hand_middle_1_joint",
)

READY_POSE = {
    "waist_yaw_joint": -0.18,
    "waist_pitch_joint": 0.10,
    "right_shoulder_pitch_joint": -0.40,
    "right_shoulder_roll_joint": -0.30,
    "right_shoulder_yaw_joint": -0.10,
    "right_elbow_joint": 0.35,
    "right_wrist_roll_joint": 1.45,
    "right_wrist_pitch_joint": 0.0,
    "right_wrist_yaw_joint": 0.0,
    # Left arm parked cleanly out of the counter workspace
    "left_shoulder_pitch_joint": 0.15,
    "left_shoulder_roll_joint": 0.25,
    "left_elbow_joint": 0.95,
}

# Finger open vs closed joint angles (radians, within g1_with_hands.xml joint limits)
FINGER_OPEN = {
    "right_hand_thumb_0_joint": 0.15,
    "right_hand_thumb_1_joint": 0.10,
    "right_hand_thumb_2_joint": -0.35,
    "right_hand_index_0_joint": 0.35,
    "right_hand_index_1_joint": 0.35,
    "right_hand_middle_0_joint": 0.35,
    "right_hand_middle_1_joint": 0.35,
}

FINGER_CLOSED = {
    "right_hand_thumb_0_joint": 0.35,
    "right_hand_thumb_1_joint": -0.65,
    "right_hand_thumb_2_joint": -1.10,
    "right_hand_index_0_joint": 1.15,
    "right_hand_index_1_joint": 1.20,
    "right_hand_middle_0_joint": 1.15,
    "right_hand_middle_1_joint": 1.20,
}

COUNTER_BASE_Z = 0.84
COUNTER_CENTER_X = 0.43
COUNTER_CENTER_Y = -0.06
COUNTER_HALF_X = 0.20
COUNTER_HALF_Y = 0.36
CUP_RADIUS = 0.046
CUP_HALF_HEIGHT = 0.038
CUP_BASE_MASS = 0.30
TILT_LIMIT_RAD = float(np.deg2rad(25.0))


@dataclass
class DomainConfig:
    """Physics and task randomization bounds for a cafe domain."""

    name: str
    friction_modes: tuple[tuple[float, float], ...]
    cup_mass_range: tuple[float, float]
    counter_z_offset_range: tuple[float, float]
    spawn_x_range: tuple[float, float]
    spawn_y_range: tuple[float, float]
    target_x_range: tuple[float, float]
    target_y_range: tuple[float, float]
    num_obstacles_range: tuple[int, int]
    obstacle_radius: float = 0.022
    wipe_span_y: tuple[float, float] = (-0.18, 0.02)

    def sample(self, rng: np.random.Generator) -> dict[str, Any]:
        mode_idx = int(rng.integers(0, len(self.friction_modes)))
        f_lo, f_hi = self.friction_modes[mode_idx]
        friction = float(rng.uniform(f_lo, f_hi))
        cup_mass = float(rng.uniform(*self.cup_mass_range))
        counter_z_offset = float(rng.uniform(*self.counter_z_offset_range))
        spawn_x = float(rng.uniform(*self.spawn_x_range))
        spawn_y = float(rng.uniform(*self.spawn_y_range))
        target_x = float(rng.uniform(*self.target_x_range))
        target_y = float(rng.uniform(*self.target_y_range))
        lo_obs, hi_obs = self.num_obstacles_range
        num_obstacles = int(rng.integers(lo_obs, hi_obs + 1))
        return {
            "domain_name": self.name,
            "friction": friction,
            "cup_mass": cup_mass,
            "counter_z_offset": counter_z_offset,
            "counter_z": COUNTER_BASE_Z + counter_z_offset,
            "spawn_x": spawn_x,
            "spawn_y": spawn_y,
            "target_x": target_x,
            "target_y": target_y,
            "num_obstacles": num_obstacles,
        }


def get_domain_config(name: str) -> DomainConfig:
    """Return canonical DomainConfig for nominal, shifted_cafe_a, or unseen_cafe_b."""
    configs = {
        "nominal": DomainConfig(
            name="nominal",
            friction_modes=((0.60, 0.60),),
            cup_mass_range=(0.30, 0.30),
            counter_z_offset_range=(0.0, 0.0),
            spawn_x_range=(0.35, 0.37),
            spawn_y_range=(-0.21, -0.18),
            target_x_range=(0.36, 0.38),
            target_y_range=(-0.04, 0.02),
            num_obstacles_range=(0, 0),
            wipe_span_y=(-0.16, -0.02),
        ),
        "shifted_cafe_a": DomainConfig(
            name="shifted_cafe_a",
            # Bimodal wet (0.20..0.30) vs sticky (0.95..1.10) surface friction
            friction_modes=((0.20, 0.30), (0.95, 1.10)),
            cup_mass_range=(0.15, 0.65),
            counter_z_offset_range=(-0.04, 0.04),
            spawn_x_range=(0.32, 0.38),
            spawn_y_range=(-0.25, -0.15),
            target_x_range=(0.36, 0.43),
            target_y_range=(-0.03, 0.06),
            num_obstacles_range=(1, 2),
            wipe_span_y=(-0.21, 0.04),
        ),
        "unseen_cafe_b": DomainConfig(
            name="unseen_cafe_b",
            # Out-of-distribution ultra-slick (0.16..0.19) and extra-sticky (1.15..1.25)
            friction_modes=((0.16, 0.19), (1.15, 1.25)),
            cup_mass_range=(0.12, 0.75),
            counter_z_offset_range=(-0.045, 0.045),
            spawn_x_range=(0.32, 0.39),
            spawn_y_range=(-0.25, -0.16),
            target_x_range=(0.35, 0.43),
            target_y_range=(0.02, 0.07),
            num_obstacles_range=(2, 2),
            wipe_span_y=(-0.22, 0.07),
        ),
    }
    if name not in configs:
        raise ValueError(f"Unknown domain '{name}'. Valid options: {list(configs)}")
    return configs[name]


def _build_fallback_mjcf() -> str:
    """Clean articulated G1-compatible upper-body MJCF used only if menagerie clone is unavailable."""
    return """
<mujoco model="fallback_g1_upper_body">
  <compiler angle="radian"/>
  <option integrator="implicitfast"/>
  <default>
    <default class="g1">
      <joint armature="0.01" frictionloss="0.3"/>
      <position kp="500" dampratio="1" inheritrange="1"/>
    </default>
  </default>
  <worldbody>
    <body name="pelvis" pos="0 0 0.793" childclass="g1">
      <inertial pos="0 0 0" mass="4.0" diaginertia="0.02 0.02 0.02"/>
      <geom type="box" size="0.08 0.10 0.08" rgba="0.2 0.2 0.2 1"/>
      <body name="waist_yaw_link" pos="0 0 0.05">
        <inertial pos="0 0 0.02" mass="0.3" diaginertia="0.001 0.001 0.001"/>
        <joint name="waist_yaw_joint" axis="0 0 1" range="-2.618 2.618"/>
        <body name="torso_link" pos="0 0 0.04">
          <inertial pos="0 0 0.18" mass="7.8" diaginertia="0.12 0.11 0.03"/>
          <joint name="waist_pitch_joint" axis="0 1 0" range="-0.52 0.52"/>
          <geom type="box" size="0.08 0.12 0.18" pos="0 0 0.18" rgba="0.6 0.6 0.6 1"/>
          <body name="right_shoulder_pitch_link" pos="0.004 -0.10 0.248">
            <inertial pos="0 -0.03 0" mass="0.7" diaginertia="0.001 0.001 0.001"/>
            <joint name="right_shoulder_pitch_joint" axis="0 1 0" range="-3.0892 2.6704"/>
            <body name="right_shoulder_roll_link" pos="0 -0.038 -0.014">
              <inertial pos="0 0 -0.06" mass="0.6" diaginertia="0.001 0.001 0.001"/>
              <joint name="right_shoulder_roll_joint" axis="1 0 0" range="-2.2515 1.5882"/>
              <geom type="capsule" fromto="0 0 0 0 0 -0.10" size="0.03"/>
              <body name="right_shoulder_yaw_link" pos="0 -0.006 -0.103">
                <inertial pos="0 0 -0.05" mass="0.7" diaginertia="0.001 0.001 0.001"/>
                <joint name="right_shoulder_yaw_joint" axis="0 0 1" range="-2.618 2.618"/>
                <body name="right_elbow_link" pos="0.016 0 -0.081">
                  <inertial pos="0.06 0 0" mass="0.6" diaginertia="0.001 0.001 0.001"/>
                  <joint name="right_elbow_joint" axis="0 1 0" range="-1.0472 2.0944"/>
                  <geom type="capsule" fromto="0 0 0 0.10 0 -0.01" size="0.025"/>
                  <body name="right_wrist_roll_link" pos="0.10 0 -0.01">
                    <inertial pos="0.02 0 0" mass="0.1" diaginertia="0.0002 0.0002 0.0002"/>
                    <joint name="right_wrist_roll_joint" axis="1 0 0" range="-1.97222 1.97222"/>
                    <body name="right_wrist_pitch_link" pos="0.038 0 0">
                      <inertial pos="0.02 0 0" mass="0.4" diaginertia="0.0004 0.0004 0.0002"/>
                      <joint name="right_wrist_pitch_joint" axis="0 1 0" range="-1.61443 1.61443"/>
                      <body name="right_wrist_yaw_link" pos="0.046 0 0">
                        <inertial pos="0.07 0 0" mass="0.45" diaginertia="0.001 0.001 0.0003"/>
                        <joint name="right_wrist_yaw_joint" axis="0 0 1" range="-1.61443 1.61443"/>
                        <geom type="box" pos="0.055 0 0" size="0.035 0.025 0.018"/>
                        <body name="right_hand_thumb_0_link" pos="0.067 -0.003 0">
                          <inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
                          <joint name="right_hand_thumb_0_joint" axis="0 1 0" range="-1.0472 1.0472"/>
                          <body name="right_hand_thumb_1_link" pos="-0.002 0.019 0">
                            <inertial pos="0 0.02 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
                            <joint name="right_hand_thumb_1_joint" axis="0 0 1" range="-1.0472 0.7243"/>
                            <geom type="box" size="0.01 0.015 0.01" pos="0 0.02 0"/>
                            <body name="right_hand_thumb_2_link" pos="0 0.04 0">
                              <inertial pos="0 0.01 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
                              <joint name="right_hand_thumb_2_joint" axis="0 0 1" range="-1.74533 0"/>
                            </body>
                          </body>
                        </body>
                        <body name="right_hand_index_0_link" pos="0.115 -0.005 0.025">
                          <inertial pos="0.02 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
                          <joint name="right_hand_index_0_joint" axis="0 0 1" range="0 1.5708"/>
                          <geom type="box" size="0.018 0.008 0.01" pos="0.02 0 0"/>
                          <body name="right_hand_index_1_link" pos="0.04 0 0">
                            <inertial pos="0.015 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
                            <joint name="right_hand_index_1_joint" axis="0 0 1" range="0 1.74533"/>
                          </body>
                        </body>
                        <body name="right_hand_middle_0_link" pos="0.115 -0.005 -0.025">
                          <inertial pos="0.02 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>
                          <joint name="right_hand_middle_0_joint" axis="0 0 1" range="0 1.5708"/>
                          <geom type="box" size="0.018 0.008 0.01" pos="0.02 0 0"/>
                          <body name="right_hand_middle_1_link" pos="0.04 0 0">
                            <inertial pos="0.015 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
                            <joint name="right_hand_middle_1_joint" axis="0 0 1" range="0 1.74533"/>
                          </body>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position class="g1" name="waist_yaw_joint" joint="waist_yaw_joint" forcerange="-88 88"/>
    <position class="g1" name="waist_pitch_joint" joint="waist_pitch_joint" forcerange="-50 50"/>
    <position class="g1" name="right_shoulder_pitch_joint" joint="right_shoulder_pitch_joint" forcerange="-25 25"/>
    <position class="g1" name="right_shoulder_roll_joint" joint="right_shoulder_roll_joint" forcerange="-25 25"/>
    <position class="g1" name="right_shoulder_yaw_joint" joint="right_shoulder_yaw_joint" forcerange="-25 25"/>
    <position class="g1" name="right_elbow_joint" joint="right_elbow_joint" forcerange="-25 25"/>
    <position class="g1" name="right_wrist_roll_joint" joint="right_wrist_roll_joint" forcerange="-25 25"/>
    <position class="g1" name="right_wrist_pitch_joint" joint="right_wrist_pitch_joint" forcerange="-5 5"/>
    <position class="g1" name="right_wrist_yaw_joint" joint="right_wrist_yaw_joint" forcerange="-5 5"/>
    <position class="g1" name="right_hand_thumb_0_joint" joint="right_hand_thumb_0_joint" forcerange="-2.45 2.45"/>
    <position class="g1" name="right_hand_thumb_1_joint" joint="right_hand_thumb_1_joint" forcerange="-1.4 1.4"/>
    <position class="g1" name="right_hand_thumb_2_joint" joint="right_hand_thumb_2_joint" forcerange="-1.4 1.4"/>
    <position class="g1" name="right_hand_index_0_joint" joint="right_hand_index_0_joint" forcerange="-1.4 1.4"/>
    <position class="g1" name="right_hand_index_1_joint" joint="right_hand_index_1_joint" forcerange="-1.4 1.4"/>
    <position class="g1" name="right_hand_middle_0_joint" joint="right_hand_middle_0_joint" forcerange="-1.4 1.4"/>
    <position class="g1" name="right_hand_middle_1_joint" joint="right_hand_middle_1_joint" forcerange="-1.4 1.4"/>
  </actuator>
</mujoco>
"""


def _build_coffee_shop_spec() -> tuple[mujoco.MjSpec, bool]:
    """Load official Unitree G1 MJCF via MjSpec and attach the coffee counter scene."""
    using_official_g1 = G1_WITH_HANDS_XML.exists()
    if using_official_g1:
        spec = mujoco.MjSpec.from_file(str(G1_WITH_HANDS_XML))
    else:
        spec = mujoco.MjSpec.from_string(_build_fallback_mjcf())

    # Fix pelvis/base behind the coffee counter by removing floating_base_joint
    for jnt in list(spec.joints):
        if jnt.name == "floating_base_joint":
            spec.delete(jnt)
            break

    # Remove keyframes whose dimensions change when floating_base_joint is removed
    for key in list(spec.keys):
        spec.delete(key)

    # Add tactile end-effector site and compliant palm wiping pad on right_wrist_yaw_link
    wrist_body = spec.body("right_wrist_yaw_link")
    wrist_body.add_site(
        name="right_ee_site",
        pos=[0.085, -0.003, 0.0],
        size=[0.012, 0.012, 0.012],
        rgba=[0.1, 0.8, 0.2, 0.8],
    )
    wrist_body.add_geom(
        name="right_palm_pad",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.032, 0.028, 0.006],
        pos=[0.072, -0.003, -0.008],
        friction=[0.7, 0.005, 0.0001],
        condim=4,
        rgba=[0.15, 0.45, 0.85, 0.9],
    )

    # Coffee counter (static body, z-adjustable at reset via body_pos)
    counter = spec.worldbody.add_body(
        name="coffee_counter",
        pos=[COUNTER_CENTER_X, COUNTER_CENTER_Y, COUNTER_BASE_Z],
    )
    counter.add_geom(
        name="counter_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[COUNTER_HALF_X, COUNTER_HALF_Y, 0.02],
        pos=[0.0, 0.0, -0.02],
        friction=[0.60, 0.005, 0.0001],
        condim=4,
        priority=1,
        rgba=[0.42, 0.28, 0.16, 1.0],
    )

    # Dynamic rigid-body coffee cup with freejoint
    cup = spec.worldbody.add_body(
        name="coffee_cup",
        pos=[0.36, -0.20, COUNTER_BASE_Z + CUP_HALF_HEIGHT],
    )
    cup.add_freejoint(name="cup_freejoint")
    # Slightly bottom-heavy COM (filled coffee cup) so upright contact slides cleanly,
    # while high/abrupt lateral impacts tip the cup past 25 degrees.
    cup.explicitinertial = True
    cup.ipos = [0.0, 0.0, -0.015]
    cup.mass = CUP_BASE_MASS
    cup.inertia = [0.00032, 0.00032, 0.00024]
    cup.add_geom(
        name="cup_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[CUP_RADIUS, CUP_HALF_HEIGHT, 0.0],
        mass=CUP_BASE_MASS,
        friction=[0.60, 0.005, 0.0001],
        condim=4,
        rgba=[0.95, 0.95, 0.97, 1.0],
    )

    # Static counter obstacles (toggled active/parked per domain)
    for idx in range(2):
        obs_body = spec.worldbody.add_body(
            name=f"counter_obstacle_{idx}",
            pos=[0.40, 0.0, -2.0],
        )
        obs_body.add_geom(
            name=f"obstacle_geom_{idx}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.022, 0.042, 0.0],
            friction=[0.6, 0.005, 0.0001],
            condim=3,
            rgba=[0.22, 0.24, 0.28, 1.0],
        )

    # Parking shelf for cup when running skill_counter_wipe
    park_shelf = spec.worldbody.add_body(name="cup_park_shelf", pos=[1.2, 1.2, 0.0])
    park_shelf.add_geom(
        name="cup_park_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.15, 0.15, 0.02],
        pos=[0.0, 0.0, -0.02],
        rgba=[0.2, 0.2, 0.2, 0.0],
    )

    # Non-colliding visual serving/target marker site
    spec.worldbody.add_site(
        name="target_zone_site",
        pos=[0.37, -0.01, COUNTER_BASE_Z + 0.002],
        size=[0.05, 0.05, 0.002],
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        rgba=[0.1, 0.85, 0.35, 0.35],
    )

    return spec, using_official_g1


class CoffeeShopEnv(gym.Env):
    """Headless MuJoCo environment for Unitree G1 coffee shop continual learning.

    Supports two distinct skills sharing a unified 60-dim observation space and 10-dim action space:
      - ``skill_barista_serve``: Transport a freejoint coffee cup across the counter into the
        serving zone without tipping (>25 deg) or dropping off the counter.
      - ``skill_counter_wipe``: Sweep the end-effector pad across a 3-waypoint contaminated
        region while maintaining real normal contact pressure on the counter under varying friction.
    """

    metadata = {"render_modes": []}

    OBS_DIM = 60
    ACT_DIM = 10

    def __init__(
        self,
        skill_name: str = "skill_barista_serve",
        domain_name: str = "nominal",
        domain_config: DomainConfig | None = None,
        max_steps: int = 150,
        frame_skip: int = 10,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if skill_name not in ("skill_barista_serve", "skill_counter_wipe"):
            raise ValueError(f"Unsupported skill_name: {skill_name}")

        self.skill_name = skill_name
        self.domain_config = domain_config or get_domain_config(domain_name)
        self.max_steps = max_steps
        self.frame_skip = frame_skip

        self.spec, self.using_official_g1 = _build_coffee_shop_spec()
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.ACT_DIM,), dtype=np.float32
        )

        # Cache MuJoCo IDs
        self._ctrl_qpos_ids = np.array(
            [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
                ]
                for j in CONTROLLED_JOINTS
            ],
            dtype=np.int32,
        )
        self._ctrl_dof_ids = np.array(
            [
                self.model.jnt_dofadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
                ]
                for j in CONTROLLED_JOINTS
            ],
            dtype=np.int32,
        )
        self._ctrl_act_ids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, j)
                for j in CONTROLLED_JOINTS
            ],
            dtype=np.int32,
        )

        # Joint limits for controlled arm/waist joints (tightened on waist for safe posture)
        jnt_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
            for j in CONTROLLED_JOINTS
        ]
        self._ctrl_low = self.model.jnt_range[jnt_ids, 0].copy()
        self._ctrl_high = self.model.jnt_range[jnt_ids, 1].copy()
        # Keep waist yaw/pitch within ergonomic counter-facing range
        self._ctrl_low[0], self._ctrl_high[0] = -0.55, 0.55
        self._ctrl_low[1], self._ctrl_high[1] = -0.15, 0.40

        self._finger_act_ids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, j)
                for j in RIGHT_FINGER_JOINTS
            ],
            dtype=np.int32,
        )
        self._finger_qpos_ids = np.array(
            [
                self.model.jnt_qposadr[
                    mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j)
                ]
                for j in RIGHT_FINGER_JOINTS
            ],
            dtype=np.int32,
        )
        self._finger_open_vec = np.array(
            [FINGER_OPEN[j] for j in RIGHT_FINGER_JOINTS], dtype=np.float64
        )
        self._finger_closed_vec = np.array(
            [FINGER_CLOSED[j] for j in RIGHT_FINGER_JOINTS], dtype=np.float64
        )

        self._all_ready_qpos: dict[int, tuple[int, float]] = {}
        for jname, val in READY_POSE.items():
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                aid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, jname)
                self._all_ready_qpos[jid] = (aid, val)

        self._ee_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "right_ee_site"
        )
        self._target_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "target_zone_site"
        )
        self._counter_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "coffee_counter"
        )
        self._counter_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "counter_top"
        )
        self._cup_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "coffee_cup"
        )
        self._cup_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "cup_geom"
        )
        cup_jnt_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "cup_freejoint"
        )
        self._cup_qpos_adr = int(self.model.jnt_qposadr[cup_jnt_id])
        self._cup_dof_adr = int(self.model.jnt_dofadr[cup_jnt_id])
        self._base_cup_inertia = self.model.body_inertia[self._cup_body_id].copy()

        self._obstacle_body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"counter_obstacle_{i}")
            for i in range(2)
        ]
        self._obstacle_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"obstacle_geom_{i}")
            for i in range(2)
        ]

        # Right-hand body IDs for contact force attribution
        self._ee_body_ids = set()
        for bname in (
            "right_wrist_yaw_link",
            "right_hand_thumb_0_link",
            "right_hand_thumb_1_link",
            "right_hand_thumb_2_link",
            "right_hand_index_0_link",
            "right_hand_index_1_link",
            "right_hand_middle_0_link",
            "right_hand_middle_1_link",
        ):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                self._ee_body_ids.add(bid)

        # Episode state
        self._step_count = 0
        self._action_scale = 0.055  # max rad per 20ms step
        self._ctrl_targets = np.zeros(9, dtype=np.float64)
        self._grip_level = 0.0
        self.current_physics: dict[str, Any] = {}
        self._active_obstacles: list[tuple[float, float, float]] = []
        self._target_pos = np.zeros(3, dtype=np.float64)
        self._wipe_waypoints: list[np.ndarray] = []
        self._wipe_idx = 0
        self._prev_ee_obj_dist = 0.0
        self._prev_cup_target_dist = 0.0
        self._init_cup_target_dist = 0.20
        self._tipped_or_spilled = False
        self._settled_steps = 0
        self._hard_jam_steps = 0
        self._wipe_contact_steps = 0
        self._ep_reward = 0.0

        self.np_random = np.random.default_rng(seed)

    def reset(
        self,
        *,
        seed: int | None = None,
        domain_params: dict[str, Any] | DomainConfig | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        if domain_params is None and options and "domain_params" in options:
            domain_params = options["domain_params"]

        if isinstance(domain_params, DomainConfig):
            physics = domain_params.sample(self.np_random)
        elif isinstance(domain_params, dict):
            physics = {**self.domain_config.sample(self.np_random), **domain_params}
            physics["counter_z"] = COUNTER_BASE_Z + float(physics.get("counter_z_offset", 0.0))
        else:
            physics = self.domain_config.sample(self.np_random)

        self.current_physics = physics
        mujoco.mj_resetData(self.model, self.data)

        # Apply randomized counter height & friction
        counter_z = float(physics["counter_z"])
        friction = float(physics["friction"])
        self.model.body_pos[self._counter_body_id, 2] = counter_z
        self.model.geom_friction[self._counter_geom_id, 0] = friction

        # Apply randomized cup mass & scaled inertia, then recompute model constants
        # BEFORE writing initial qpos/ctrl (mj_setConst resets data.qpos to qpos0).
        cup_mass = float(physics["cup_mass"])
        self.model.body_mass[self._cup_body_id] = cup_mass
        self.model.body_inertia[self._cup_body_id] = (
            self._base_cup_inertia * (cup_mass / CUP_BASE_MASS)
        )
        self.model.geom_friction[self._cup_geom_id, 0] = max(0.25, friction)
        mujoco.mj_setConst(self.model, self.data)

        # Apply neutral standing + ready arm posture
        for jid, (aid, val) in self._all_ready_qpos.items():
            qadr = self.model.jnt_qposadr[jid]
            self.data.qpos[qadr] = val
            if aid >= 0:
                self.data.ctrl[aid] = val

        # Slight per-episode arm jitter so policies generalize cleanly
        self._ctrl_targets = self.data.qpos[self._ctrl_qpos_ids].copy()
        self._ctrl_targets[2:6] += self.np_random.uniform(-0.025, 0.025, size=4)
        self._ctrl_targets = np.clip(self._ctrl_targets, self._ctrl_low, self._ctrl_high)
        self.data.qpos[self._ctrl_qpos_ids] = self._ctrl_targets
        self.data.ctrl[self._ctrl_act_ids] = self._ctrl_targets

        self._grip_level = 0.15
        finger_q = (1.0 - self._grip_level) * self._finger_open_vec + self._grip_level * self._finger_closed_vec
        self.data.qpos[self._finger_qpos_ids] = finger_q
        self.data.ctrl[self._finger_act_ids] = finger_q

        # Configure skill-specific object, target, and obstacle placements
        self._active_obstacles = []
        if self.skill_name == "skill_barista_serve":
            spawn_xy = np.array([physics["spawn_x"], physics["spawn_y"]], dtype=np.float64)
            target_xy = np.array([physics["target_x"], physics["target_y"]], dtype=np.float64)
            self._target_pos = np.array([target_xy[0], target_xy[1], counter_z + CUP_HALF_HEIGHT])

            self.data.qpos[self._cup_qpos_adr : self._cup_qpos_adr + 3] = [
                spawn_xy[0],
                spawn_xy[1],
                counter_z + CUP_HALF_HEIGHT + 0.001,
            ]
            self.data.qpos[self._cup_qpos_adr + 3 : self._cup_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[self._cup_dof_adr : self._cup_dof_adr + 6] = 0.0
            self.model.site_pos[self._target_site_id] = [target_xy[0], target_xy[1], counter_z + 0.002]

            self._place_obstacles(
                num_obstacles=int(physics["num_obstacles"]),
                counter_z=counter_z,
                avoid_points=[spawn_xy, target_xy],
                min_clearance=0.105,
            )
        else:
            # skill_counter_wipe: park cup safely on off-workspace resting shelf
            self.data.qpos[self._cup_qpos_adr : self._cup_qpos_adr + 3] = [1.2, 1.2, CUP_HALF_HEIGHT + 0.001]
            self.data.qpos[self._cup_qpos_adr + 3 : self._cup_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[self._cup_dof_adr : self._cup_dof_adr + 6] = 0.0

            y_lo, y_hi = self.domain_config.wipe_span_y
            base_x = float(self.np_random.uniform(0.35, 0.43))
            ys = np.linspace(y_lo, y_hi, 3) + self.np_random.uniform(-0.015, 0.015, size=3)
            xs = np.clip(base_x + self.np_random.uniform(-0.025, 0.025, size=3), 0.32, 0.45)
            # Pad z sits ~0.014m above counter when palm pad touches counter
            self._wipe_waypoints = [
                np.array([xs[i], ys[i], counter_z + 0.016], dtype=np.float64)
                for i in range(3)
            ]
            self._wipe_idx = 0
            self._target_pos = self._wipe_waypoints[0].copy()
            self.model.site_pos[self._target_site_id] = [
                self._target_pos[0],
                self._target_pos[1],
                counter_z + 0.002,
            ]
            self._place_obstacles(
                num_obstacles=int(physics["num_obstacles"]),
                counter_z=counter_z,
                avoid_points=[wp[:2] for wp in self._wipe_waypoints],
                min_clearance=0.095,
            )

        mujoco.mj_forward(self.model, self.data)
        # Let cup settle cleanly on counter for 5 substeps
        for _ in range(5):
            mujoco.mj_step(self.model, self.data)

        self._step_count = 0
        self._tipped_or_spilled = False
        self._settled_steps = 0
        self._hard_jam_steps = 0
        self._wipe_contact_steps = 0
        self._ep_reward = 0.0

        ee_pos = self.data.site_xpos[self._ee_site_id]
        if self.skill_name == "skill_barista_serve":
            cup_pos = self.data.xpos[self._cup_body_id]
            approach_pt = self._get_serve_approach_point(cup_pos)
            self._prev_ee_obj_dist = float(np.linalg.norm(ee_pos - approach_pt))
            self._prev_cup_target_dist = float(np.linalg.norm(cup_pos[:2] - self._target_pos[:2]))
            self._init_cup_target_dist = max(0.05, self._prev_cup_target_dist)
        else:
            self._prev_ee_obj_dist = float(np.linalg.norm(ee_pos - self._target_pos))
            self._prev_cup_target_dist = 0.0

        return self._get_obs(), {"physics": dict(self.current_physics)}

    @staticmethod
    def _dist_to_segment(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < 1e-8:
            return float(np.linalg.norm(pt - a))
        t = float(np.clip(np.dot(pt - a, ab) / denom, 0.0, 1.0))
        proj = a + t * ab
        return float(np.linalg.norm(pt - proj))

    def _place_obstacles(
        self,
        num_obstacles: int,
        counter_z: float,
        avoid_points: list[np.ndarray],
        min_clearance: float,
    ) -> None:
        obs_half_h = 0.042
        obs_radius = self.domain_config.obstacle_radius
        for idx in range(2):
            bid = self._obstacle_body_ids[idx]
            gid = self._obstacle_geom_ids[idx]
            if idx >= num_obstacles:
                self.model.body_pos[bid] = [0.40, 0.0, -2.0]
                self.model.geom_contype[gid] = 0
                self.model.geom_conaffinity[gid] = 0
                continue

            placed = False
            for _ in range(50):
                ox = float(self.np_random.uniform(0.32, 0.50))
                oy = float(self.np_random.uniform(-0.24, 0.12))
                cand = np.array([ox, oy], dtype=np.float64)
                ok = all(np.linalg.norm(cand - pt) >= min_clearance for pt in avoid_points)
                if ok and len(avoid_points) >= 2:
                    for k in range(len(avoid_points) - 1):
                        if self._dist_to_segment(cand, avoid_points[k], avoid_points[k + 1]) < 0.068:
                            ok = False
                            break
                if ok and all(
                    np.linalg.norm(cand - np.array(prev[:2])) >= 0.07
                    for prev in self._active_obstacles
                ):
                    self.model.body_pos[bid] = [ox, oy, counter_z + obs_half_h]
                    self.model.geom_contype[gid] = 1
                    self.model.geom_conaffinity[gid] = 1
                    self._active_obstacles.append((ox, oy, obs_radius))
                    placed = True
                    break
            if not placed:
                self.model.body_pos[bid] = [0.54, -0.28 + 0.50 * idx, counter_z + obs_half_h]
                self.model.geom_contype[gid] = 1
                self.model.geom_conaffinity[gid] = 1
                self._active_obstacles.append((0.54, -0.28 + 0.50 * idx, obs_radius))

    def _get_serve_approach_point(self, cup_pos: np.ndarray) -> np.ndarray:
        """Ideal approach side behind the cup relative to the serving target."""
        delta = self._target_pos[:2] - cup_pos[:2]
        norm = float(np.linalg.norm(delta))
        if norm > 1e-4:
            dir_xy = delta / norm
        else:
            dir_xy = np.array([0.0, 1.0])
        return np.array(
            [
                cup_pos[0] - 0.056 * dir_xy[0],
                cup_pos[1] - 0.056 * dir_xy[1],
                cup_pos[2] - 0.006,
            ],
            dtype=np.float64,
        )

    def _compute_contacts(self) -> tuple[np.ndarray, float, float, float]:
        """Compute net EE world contact force and scalar cup/counter/obstacle contact forces."""
        net_ee_force = np.zeros(3, dtype=np.float64)
        ee_cup_force = 0.0
        ee_counter_force = 0.0
        ee_obs_force = 0.0
        c_force = np.zeros(6, dtype=np.float64)
        obs_body_set = set(self._obstacle_body_ids)

        for i in range(self.data.ncon):
            con = self.data.contact[i]
            b1 = int(self.model.geom_bodyid[con.geom1])
            b2 = int(self.model.geom_bodyid[con.geom2])
            b1_ee = b1 in self._ee_body_ids
            b2_ee = b2 in self._ee_body_ids
            if not (b1_ee or b2_ee):
                continue

            mujoco.mj_contactForce(self.model, self.data, i, c_force)
            # MuJoCo contact force is expressed in contact frame acting on geom2
            f_world = con.frame.reshape(3, 3).T @ c_force[:3]
            normal_mag = abs(float(c_force[0]))
            other_body = b2 if b1_ee else b1
            sign = -1.0 if b1_ee else 1.0
            net_ee_force += sign * f_world

            if other_body == self._cup_body_id:
                ee_cup_force += normal_mag
            elif other_body == self._counter_body_id:
                ee_counter_force += normal_mag
            elif other_body in obs_body_set:
                ee_obs_force += normal_mag

        return net_ee_force, ee_cup_force, ee_counter_force, ee_obs_force

    def _get_cup_tilt_rad(self) -> float:
        cup_rot = self.data.xmat[self._cup_body_id].reshape(3, 3)
        cos_tilt = float(np.clip(cup_rot[2, 2], -1.0, 1.0))
        return float(np.arccos(cos_tilt))

    def _get_obs(self) -> np.ndarray:
        qpos_ctrl = self.data.qpos[self._ctrl_qpos_ids]
        qvel_ctrl = self.data.qvel[self._ctrl_dof_ids] * 0.25

        # 10th proprioception element: normalized gripper closure + velocity
        qpos_10 = np.append(qpos_ctrl, self._grip_level * 2.0 - 1.0)
        finger_vel_mean = float(np.mean(self.data.qvel[self._finger_qpos_ids])) * 0.25
        qvel_10 = np.append(qvel_ctrl, finger_vel_mean)

        ee_pos = self.data.site_xpos[self._ee_site_id].copy()
        ee_quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(ee_quat, self.data.site_xmat[self._ee_site_id])

        net_f, cup_f, cnt_f, _ = self._compute_contacts()
        contact_feats = np.array(
            [
                np.clip(net_f[0] / 25.0, -2.0, 2.0),
                np.clip(net_f[1] / 25.0, -2.0, 2.0),
                np.clip(net_f[2] / 25.0, -2.0, 2.0),
                np.clip(cup_f / 25.0, 0.0, 2.0),
                np.clip(cnt_f / 25.0, 0.0, 2.0),
            ],
            dtype=np.float64,
        )

        if self.skill_name == "skill_barista_serve":
            cup_pos = self.data.xpos[self._cup_body_id].copy()
            cup_linvel = self.data.qvel[self._cup_dof_adr : self._cup_dof_adr + 3].copy()
            cup_angvel = self.data.qvel[self._cup_dof_adr + 3 : self._cup_dof_adr + 6].copy() * 0.2
            cup_quat = self.data.xquat[self._cup_body_id].copy()
            ee_to_obj = cup_pos - ee_pos
            obj_to_target = self._target_pos - cup_pos
            progress = 1.0 - min(1.0, float(np.linalg.norm(obj_to_target[:2])) / 0.30)
        else:
            cup_pos = self._target_pos.copy()
            cup_linvel = np.zeros(3, dtype=np.float64)
            cup_angvel = np.zeros(3, dtype=np.float64)
            cup_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            ee_to_obj = self._target_pos - ee_pos
            final_wp = self._wipe_waypoints[-1] if self._wipe_waypoints else self._target_pos
            obj_to_target = final_wp - ee_pos
            progress = float(self._wipe_idx) / 3.0

        # Nearest active obstacle relative to EE
        if self._active_obstacles:
            dists = [
                np.hypot(ox - ee_pos[0], oy - ee_pos[1]) for (ox, oy, _) in self._active_obstacles
            ]
            best_i = int(np.argmin(dists))
            ox, oy, orad = self._active_obstacles[best_i]
            nearest_obs = np.array([ox - ee_pos[0], oy - ee_pos[1], orad], dtype=np.float64)
        else:
            nearest_obs = np.zeros(3, dtype=np.float64)

        skill_onehot = (
            np.array([1.0, 0.0], dtype=np.float64)
            if self.skill_name == "skill_barista_serve"
            else np.array([0.0, 1.0], dtype=np.float64)
        )

        obs = np.concatenate(
            [
                qpos_10,
                qvel_10,
                ee_pos,
                ee_quat,
                contact_feats,
                cup_pos,
                cup_linvel,
                cup_angvel,
                cup_quat,
                self._target_pos,
                ee_to_obj,
                obj_to_target,
                nearest_obs,
                np.array([progress], dtype=np.float64),
                skill_onehot,
            ]
        ).astype(np.float32)
        return obs

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._step_count += 1

        # Delta position control on waist + right arm actuators
        self._ctrl_targets = np.clip(
            self._ctrl_targets + action[:9] * self._action_scale,
            self._ctrl_low,
            self._ctrl_high,
        )
        self.data.ctrl[self._ctrl_act_ids] = self._ctrl_targets

        # Gripper control on right-hand fingers
        self._grip_level = float(np.clip(self._grip_level + 0.15 * action[9], 0.0, 1.0))
        finger_q = (1.0 - self._grip_level) * self._finger_open_vec + self._grip_level * self._finger_closed_vec
        self.data.ctrl[self._finger_act_ids] = finger_q

        # Step real rigid-body contact physics
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        if self.skill_name == "skill_barista_serve":
            reward, terminated, info = self._step_barista_serve(action)
        else:
            reward, terminated, info = self._step_counter_wipe(action)

        truncated = bool(self._step_count >= self.max_steps and not terminated)
        self._ep_reward += reward
        info["episode_reward"] = float(self._ep_reward)
        info["physics"] = dict(self.current_physics)
        return self._get_obs(), float(reward), terminated, truncated, info

    def _step_barista_serve(self, action: np.ndarray) -> tuple[float, bool, dict[str, Any]]:
        ee_pos = self.data.site_xpos[self._ee_site_id]
        cup_pos = self.data.xpos[self._cup_body_id]
        cup_vel = self.data.qvel[self._cup_dof_adr : self._cup_dof_adr + 3]
        cup_speed = float(np.linalg.norm(cup_vel))
        tilt_rad = self._get_cup_tilt_rad()
        counter_z = float(self.current_physics["counter_z"])

        _, ee_cup_force, _, ee_obs_force = self._compute_contacts()

        approach_pt = self._get_serve_approach_point(cup_pos)
        ee_obj_dist = float(np.linalg.norm(ee_pos - approach_pt))
        cup_target_dist = float(np.linalg.norm(cup_pos[:2] - self._target_pos[:2]))

        # Dense physics reward: time-discounted completion incentivizes fast, centered settling
        reach_progress = 6.0 * (self._prev_ee_obj_dist - ee_obj_dist)
        transport_progress = 45.0 * (self._prev_cup_target_dist - cup_target_dist)
        reach_shaping = 0.15 * float(np.exp(-10.0 * ee_obj_dist))
        progress_frac = max(0.0, 1.0 - cup_target_dist / self._init_cup_target_dist)
        transport_shaping = 0.6 * progress_frac + (0.4 * float(np.exp(-18.0 * cup_target_dist)) if cup_target_dist < 0.09 else 0.0)
        energy_penalty = -0.01 * float(np.sum(action ** 2))
        tilt_penalty = -1.5 * max(0.0, tilt_rad - 0.12)
        obs_penalty = -0.6 if ee_obs_force > 0.5 else 0.0
        contact_bonus = 0.25 if (ee_cup_force > 0.2 and transport_progress > 0.0) else 0.0

        self._prev_ee_obj_dist = ee_obj_dist
        self._prev_cup_target_dist = cup_target_dist

        reward = (
            reach_progress
            + transport_progress
            + reach_shaping
            + transport_shaping
            + energy_penalty
            + tilt_penalty
            + obs_penalty
            + contact_bonus
        )

        # Check spill/tip or falling off counter
        fell_off = bool(
            cup_pos[2] < counter_z + 0.012
            or abs(cup_pos[0] - COUNTER_CENTER_X) > COUNTER_HALF_X + 0.02
            or abs(cup_pos[1] - COUNTER_CENTER_Y) > COUNTER_HALF_Y + 0.02
        )
        tipped = bool(tilt_rad > TILT_LIMIT_RAD)
        terminated = False
        success = False

        if tipped or fell_off:
            self._tipped_or_spilled = True
            reward -= 12.0
            terminated = True
        else:
            if cup_target_dist <= 0.036 and cup_speed < 0.28:
                self._settled_steps += 1
            else:
                self._settled_steps = 0

            if self._settled_steps >= 3:
                success = True
                remaining = max(0, self.max_steps - self._step_count)
                reward += 42.0 + 0.40 * remaining
                terminated = True
            elif self._step_count >= self.max_steps and cup_target_dist <= 0.072:
                success = True
                reward += 25.0

        return (
            reward,
            terminated,
            {
                "success": success,
                "pos_error_m": cup_target_dist,
                "tipped_or_spilled": self._tipped_or_spilled,
                "cup_tilt_deg": float(np.rad2deg(tilt_rad)),
            },
        )

    def _step_counter_wipe(self, action: np.ndarray) -> tuple[float, bool, dict[str, Any]]:
        ee_pos = self.data.site_xpos[self._ee_site_id]
        _, _, ee_counter_force, ee_obs_force = self._compute_contacts()
        wp_dist = float(np.linalg.norm(ee_pos - self._target_pos))

        progress = 10.0 * (self._prev_ee_obj_dist - wp_dist)
        dist_penalty = -2.2 * wp_dist
        energy_penalty = -0.02 * float(np.sum(action ** 2))
        obs_penalty = -0.6 if ee_obs_force > 0.5 else 0.0

        # Reward controlled normal pressure against the counter during sweeping
        in_pressure_band = 0.8 <= ee_counter_force <= 35.0
        contact_reward = 0.6 if (in_pressure_band and wp_dist < 0.14) else 0.0
        jam_penalty = -0.5 * min(1.0, max(0.0, ee_counter_force - 45.0) / 40.0)

        if ee_counter_force >= 0.8:
            self._wipe_contact_steps += 1
        if ee_counter_force > 120.0 or ee_obs_force > 30.0:
            self._hard_jam_steps += 1

        reward = progress + dist_penalty + energy_penalty + obs_penalty + contact_reward + jam_penalty
        self._prev_ee_obj_dist = wp_dist

        terminated = False
        success = False

        # Clear current waypoint if wiping pad is on target with physical counter contact
        if wp_dist <= 0.048 and ee_counter_force >= 0.8:
            reward += 12.0
            self._wipe_idx += 1
            if self._wipe_idx >= len(self._wipe_waypoints):
                success = True
                reward += 25.0
                terminated = True
            else:
                self._target_pos = self._wipe_waypoints[self._wipe_idx].copy()
                counter_z = float(self.current_physics["counter_z"])
                self.model.site_pos[self._target_site_id] = [
                    self._target_pos[0],
                    self._target_pos[1],
                    counter_z + 0.002,
                ]
                self._prev_ee_obj_dist = float(np.linalg.norm(ee_pos - self._target_pos))

        # Flag fault/spill-equivalent failure if jammed violently or zero counter contact
        tipped_or_jammed = bool(self._hard_jam_steps >= 8 or (self._step_count >= self.max_steps and self._wipe_contact_steps < 5))
        if tipped_or_jammed:
            self._tipped_or_spilled = True

        final_err = 0.0 if success else float(np.linalg.norm(ee_pos[:2] - self._target_pos[:2]))
        return (
            reward,
            terminated,
            {
                "success": success,
                "pos_error_m": final_err,
                "tipped_or_spilled": self._tipped_or_spilled,
                "wipe_waypoints_cleared": int(self._wipe_idx),
                "counter_contact_force": float(ee_counter_force),
            },
        )
