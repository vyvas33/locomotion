from pathlib import Path

import mujoco
import numpy as np

from models.muscle import Muscle
from models.specs import load_specs
from models import moment_arm

REPO_ROOT = Path(__file__).resolve().parent.parent
XML_PATH  = REPO_ROOT / "walker" / "assets" / "walker.xml"

LEGS = ("R", "L")
QPOS_OFFSETS = {"R": 3, "L": 6}   # right/left leg start indices in qpos
WALKING_SPEED = 1.0

# Names of scalar signals reported by read_sensors()/step(). Re-export so the
# control loop can size a StateBuffer with the matching keys.
STATE_SIGNALS = (
    "theta", "theta_dot",
    "phi_h_R",     "phi_k_R",     "phi_a_R",
    "phi_h_L",     "phi_k_L",     "phi_a_L",
    "phi_h_dot_R", "phi_k_dot_R", "phi_a_dot_R",
    "phi_h_dot_L", "phi_k_dot_L", "phi_a_dot_L",
    "grf_R", "grf_L",
)

class WalkerEnv:
    def __init__(self, cfg):
        self.model = mujoco.MjModel.from_xml_path(str(XML_PATH))
        self.data  = mujoco.MjData(self.model)
        self.specs = load_specs(cfg)
        self.dt = self.model.opt.timestep

        self.muscles = {
            leg: {
                name: Muscle(spec, cfg, self.dt)
                for name, spec in self.specs.items()
            }
            for leg in LEGS
        }

        self._foot_body_id = {
            "R": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_foot"),
            "L": mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_foot"),
        }

        self._renderer = None
        self._camera   = None

    def render(self, width: int = 960, height: int = 540) -> np.ndarray:
        """Return an RGB frame (H, W, 3) uint8 of the current state, tracking the trunk."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
            self._camera   = mujoco.MjvCamera()
            self._camera.type        = mujoco.mjtCamera.mjCAMERA_TRACKING
            self._camera.trackbodyid = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, "hat"
            )
            self._camera.distance    = 5.0
            self._camera.azimuth     = 90.0
            self._camera.elevation   = -10.0
        self._renderer.update_scene(self.data, camera=self._camera)
        return self._renderer.render()

    def reset(self):
        """Reset to the mid-stride init: L leg in stance, R leg in swing,
        trunk pitched ~5° forward, forward speed 1.3 m/s, L foot planted on ground.
        Muscle l_ce set so SE is at slack length.
        """
        mujoco.mj_resetData(self.model, self.data)
        for leg in LEGS:
            for name, m in self.muscles[leg].items():
                m.l_ce = self.specs[name].l_opt
                m.act  = 0.01
        self._set_initial_pose()
        self._init_muscle_lengths()

    def _set_initial_pose(self):
        """Write the mid-stride joint angles, drop pelvis so L foot rests on ground,
        and set joint velocities so the L foot is approximately planted at v=0.
        """
        d   = self.data
        deg = np.radians

        # R leg (swing): hip flexed forward 40°, knee/ankle near neutral.
        d.qpos[3] = deg(140) - np.pi    # R hip
        d.qpos[4] = np.pi   - deg(175)  # R knee
        d.qpos[5] = np.pi/2 - deg(90)   # R ankle
        # L leg (stance).
        d.qpos[6] = deg(175) - np.pi    # L hip
        d.qpos[7] = np.pi   - deg(175)  # L knee
        d.qpos[8] = np.pi/2 - deg(85)   # L ankle
        # Trunk pitched 5° forward, pelvis x = 0.
        d.qpos[1] = 0.0
        d.qpos[2] = deg(5)

        # Drop pelvis so L foot capsule sits ~5 mm into the ground for a meaningful GRF.
        FOOT_RADIUS = 0.025
        PENETRATION = 0.005
        heel_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_heel")
        toe_id  = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_toe")
        for _ in range(5):
            d.qpos[0] = 0.0
            mujoco.mj_forward(self.model, d)
            foot_bottom = min(d.site_xpos[heel_id, 2], d.site_xpos[toe_id, 2]) - FOOT_RADIUS
            d.qpos[0] = -foot_bottom - PENETRATION
            mujoco.mj_forward(self.model, d)

        # Forward speed 1.3 m/s on pelvis; then cancel the L foot's forward velocity
        # by adjusting L hip qvel (otherwise the planted foot slides forward at 1.3 m/s).
        d.qvel[:] = 0.0
        d.qvel[1] = WALKING_SPEED
        left_foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_foot")
        jacp = np.zeros((3, self.model.nv))
        mujoco.mj_jacBodyCom(self.model, d, jacp, None, left_foot_id)
        v_foot = jacp @ d.qvel
        if abs(jacp[0, 6]) > 1e-9:
            d.qvel[6] -= v_foot[0] / jacp[0, 6]
        mujoco.mj_forward(self.model, d)

    def _init_muscle_lengths(self):
        """Set each muscle's l_ce so SE is at slack length, given current pose."""
        phi = self._phi()
        l_ms = self._mtu_lengths(phi)
        for leg in LEGS:
            for name, m in self.muscles[leg].items():
                m.l_ce = l_ms[leg][name] - self.specs[name].l_slack

    # ---- kinematics readouts ------------------------------------------------

    def _phi(self) -> dict[str, dict[str, float]]:
        return {leg: moment_arm.qpos_to_phi(self.data.qpos, leg) for leg in LEGS}

    def _mtu_lengths(self, phi) -> dict[str, dict[str, float]]:
        return {leg: moment_arm.mtu_lengths(self.specs, phi[leg]) for leg in LEGS}

    def _grf_magnitude(self, leg: str) -> float:
        """Magnitude of the contact force on this foot (sum across contacts).
        """
        foot_body = self._foot_body_id[leg]
        total = 0.0
        force6 = np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            b1 = self.model.geom_bodyid[c.geom1]
            b2 = self.model.geom_bodyid[c.geom2]
            if foot_body not in (b1, b2):
                continue
            mujoco.mj_contactForce(self.model, self.data, i, force6)
            # force6[0:3] = (normal, tangent1, tangent2) in contact frame
            total += float(np.linalg.norm(force6[:3]))
        return total

    # ---- muscle dynamics ----------------------------------------------------

    def _muscle_forces(self, l_ms):
        forces, v_ces = {}, {}
        for leg in LEGS:
            f_leg, v_leg = {}, {}
            for name, m in self.muscles[leg].items():
                f_m, v_ce = m.get_muscle_dynamics(m.l_ce, m.act, l_ms[leg][name])
                f_leg[name] = f_m
                v_leg[name] = v_ce
            forces[leg] = f_leg
            v_ces[leg]  = v_leg
        return forces, v_ces

    def _integrate_muscle_state(self, stims, v_ces):
        for leg in LEGS:
            for name, m in self.muscles[leg].items():
                stim = stims[leg][name]
                m.act += self.dt * m.get_activation_derivative(m.act, stim)
                m.l_ce += self.dt * v_ces[leg][name]

    # ---- sensors ------------------------------------------------------------

    def read_sensors(self) -> dict:
        """Snapshot of current sensed state, fresh from current MuJoCo + muscle state.

        Returns:
          {
            "muscle": {leg: {"forces": {name: F}, "lengths": {name: l_ce}, "velocities": {name: v}}},
            "state":  {theta, theta_dot, phi_h_R, phi_k_R, phi_a_R, phi_h_L, phi_k_L, phi_a_L, grf_R, grf_L}
          }
        """
        phi  = self._phi()
        l_ms = self._mtu_lengths(phi)

        muscle_sensors = {}
        torque_sensors = {}
        for leg in LEGS:
            forces, lengths, vels, acts = {}, {}, {}, {}
            for name, m in self.muscles[leg].items():
                f_m, v_ce = m.get_muscle_dynamics(m.l_ce, m.act, l_ms[leg][name])
                forces[name]  = f_m
                lengths[name] = m.l_ce
                vels[name]    = v_ce
                acts[name]    = m.act
            muscle_sensors[leg] = {"forces": forces, "lengths": lengths,
                                   "velocities": vels, "activations": acts}
            torque_sensors[leg] = moment_arm.joint_torques(self.specs, phi[leg], forces)

        # phi_dot derived from data.qvel using the q->phi mapping:
        #   phi_h = pi + q_h   =>  phi_h_dot = +q_h_dot
        #   phi_k = pi - q_k   =>  phi_k_dot = -q_k_dot
        #   phi_a = pi/2 - q_a =>  phi_a_dot = -q_a_dot
        v = self.data.qvel
        state_sensors = {
            "theta":         float(self.data.qpos[2]),
            "theta_dot":     float(v[2]),
            "phi_h_R":       phi["R"]["hip"],
            "phi_k_R":       phi["R"]["knee"],
            "phi_a_R":       phi["R"]["ankle"],
            "phi_h_L":       phi["L"]["hip"],
            "phi_k_L":       phi["L"]["knee"],
            "phi_a_L":       phi["L"]["ankle"],
            "phi_h_dot_R":   +float(v[3]),
            "phi_k_dot_R":   -float(v[4]),
            "phi_a_dot_R":   -float(v[5]),
            "phi_h_dot_L":   +float(v[6]),
            "phi_k_dot_L":   -float(v[7]),
            "phi_a_dot_L":   -float(v[8]),
            "grf_R":         self._grf_magnitude("R"),
            "grf_L":         self._grf_magnitude("L"),
        }

        return {"muscle": muscle_sensors, "state": state_sensors, "torques": torque_sensors}

    def zero_sensors(self) -> dict:
        """Sensor dict with the same shape as read_sensors() but all zeros.

        Useful for prefilling a Buffer so get_delayed never returns None during
        the initial transient.
        """
        def _zero_leg():
            return {
                "forces":      {n: 0.0 for n in self.specs},
                "lengths":     {n: 0.0 for n in self.specs},
                "velocities":  {n: 0.0 for n in self.specs},
                "activations": {n: 0.0 for n in self.specs},
            }
        return {
            "muscle":  {leg: _zero_leg() for leg in LEGS},
            "state":   {k: 0.0 for k in STATE_SIGNALS},
            "torques": {leg: {"hip": 0.0, "knee": 0.0, "ankle": 0.0} for leg in LEGS},
        }

    # ---- torques into MuJoCo ------------------------------------------------

    def _apply_joint_torques(self, phi, forces):
        self.data.qfrc_applied[:] = 0.0
        for leg in LEGS:
            taus = moment_arm.joint_torques(self.specs, phi[leg], forces[leg])
            o = QPOS_OFFSETS[leg]
            self.data.qfrc_applied[o    ] = taus["hip"]
            self.data.qfrc_applied[o + 1] = taus["knee"]
            self.data.qfrc_applied[o + 2] = taus["ankle"]

    # ---- main loop ----------------------------------------------------------

    def step(self, stims) -> dict:
        """One control tick. `stims` is {"R": {name: stim}, "L": {name: stim}}.

        Returns the post-step sensor snapshot (see read_sensors).

        Order:
          1. read MuJoCo state -> phi, l_m
          2. compute current-tick forces from muscle state + new l_m
          3. integrate muscle ODEs (act, l_ce)
          4. apply joint torques and mj_step
          5. snapshot sensors from new state and return
        """
        phi  = self._phi()
        l_ms = self._mtu_lengths(phi)

        forces, v_ces = self._muscle_forces(l_ms)
        self._integrate_muscle_state(stims, v_ces)
        self._apply_joint_torques(phi, forces)

        mujoco.mj_step(self.model, self.data)
        return self.read_sensors()
