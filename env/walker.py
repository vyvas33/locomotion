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

# Names of scalar signals reported by read_sensors()/step(). Re-export so the
# control loop can size a StateBuffer with the matching keys.
STATE_SIGNALS = (
    "theta", "theta_dot",
    "phi_h_R", "phi_k_R", "phi_a_R",
    "phi_h_L", "phi_k_L", "phi_a_L",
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

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        for leg in LEGS:
            for name, m in self.muscles[leg].items():
                m.l_ce = self.specs[name].l_opt
                m.act  = 0.0

    def equilibrate_muscles(self):
        """Set each muscle's l_ce so SE is at slack length (zero passive force).

        Call AFTER any initial pose changes to qpos.
        """
        mujoco.mj_forward(self.model, self.data)
        phi = self._phi()
        l_ms = self._mtu_lengths(phi)
        for leg in LEGS:
            for name, m in self.muscles[leg].items():
                spec = self.specs[name]
                m.l_ce = l_ms[leg][name] - spec.l_slack

    # ---- kinematics readouts ------------------------------------------------

    def _phi(self) -> dict[str, dict[str, float]]:
        return {leg: moment_arm.qpos_to_phi(self.data.qpos, leg) for leg in LEGS}

    def _mtu_lengths(self, phi) -> dict[str, dict[str, float]]:
        return {leg: moment_arm.mtu_lengths(self.specs, phi[leg]) for leg in LEGS}

    def _grf_magnitude(self, leg: str) -> float:
        # cfrc_ext is the net external 6D wrench on a body in world frame:
        #   [torque(3), force(3)]. For the foot, this is essentially the GRF.
        return float(np.linalg.norm(self.data.cfrc_ext[self._foot_body_id[leg], 3:6]))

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
        for leg in LEGS:
            forces, lengths, vels = {}, {}, {}
            for name, m in self.muscles[leg].items():
                f_m, v_ce = m.get_muscle_dynamics(m.l_ce, m.act, l_ms[leg][name])
                forces[name]  = f_m
                lengths[name] = m.l_ce
                vels[name]    = v_ce
            muscle_sensors[leg] = {"forces": forces, "lengths": lengths, "velocities": vels}

        state_sensors = {
            "theta":     float(self.data.qpos[2]),
            "theta_dot": float(self.data.qvel[2]),
            "phi_h_R":   phi["R"]["hip"],
            "phi_k_R":   phi["R"]["knee"],
            "phi_a_R":   phi["R"]["ankle"],
            "phi_h_L":   phi["L"]["hip"],
            "phi_k_L":   phi["L"]["knee"],
            "phi_a_L":   phi["L"]["ankle"],
            "grf_R":     self._grf_magnitude("R"),
            "grf_L":     self._grf_magnitude("L"),
        }

        return {"muscle": muscle_sensors, "state": state_sensors}

    def zero_sensors(self) -> dict:
        """Sensor dict with the same shape as read_sensors() but all zeros.

        Useful for prefilling a Buffer so get_delayed never returns None during
        the initial transient.
        """
        zero_muscle_leg = {
            "forces":     {n: 0.0 for n in self.specs},
            "lengths":    {n: 0.0 for n in self.specs},
            "velocities": {n: 0.0 for n in self.specs},
        }
        return {
            "muscle": {leg: zero_muscle_leg for leg in LEGS},
            "state":  {k: 0.0 for k in STATE_SIGNALS},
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
