"""Analytical moment arms and MTU lengths from Geyer Table III.

Conventions:
  Joint interior angles (Geyer):
    phi_h = pi + q_h    (q_h > 0  =>  hip extension)
    phi_k = pi - q_k    (q_k > 0  =>  knee flexion)
    phi_a = pi/2 - q_a  (q_a > 0  =>  ankle plantarflexion)

  Moment arm:
    hip muscles:        r(phi) = r0
    ankle/knee muscles: r(phi) = r0 * cos(phi - phi_ref)

  MTU length deviation from rest (rest = l_opt + l_slack at phi = phi_ref):
    hip:                d_lMTU = rho * r0 * (phi - phi_ref)
    ankle/knee:         d_lMTU = rho * r0 * [sin(phi - phi_max) - sin(phi_ref - phi_max)]
"""

from typing import Mapping

import numpy as np

from .specs import MuscleSpec, Attachment


# qpos layout from walker.xml:
#   [root_z, root_x, root_py, R_hip, R_knee, R_ankle, L_hip, L_knee, L_ankle]
_LEG_QPOS_OFFSETS = {"R": 3, "L": 6}


# Anatomical action of each muscle on each spanned joint, expressed as the sign
# of MuJoCo joint torque produced by a positive muscle force.
# q convention: q_h>0 hip ext, q_k>0 knee flex, q_a>0 ankle plantarflex.
_TORQUE_SIGN: dict[tuple[str, str], int] = {
    ("SOL", "ankle"): +1,   # plantarflexor
    ("TA",  "ankle"): -1,   # dorsiflexor
    ("GAS", "ankle"): +1,   # plantarflexor
    ("GAS", "knee"):  +1,   # knee flexor
    ("VAS", "knee"):  -1,   # knee extensor
    ("HAM", "knee"):  +1,   # knee flexor
    ("HAM", "hip"):   +1,   # hip extensor
    ("GLU", "hip"):   +1,   # hip extensor
    ("HFL", "hip"):   -1,   # hip flexor
}


def qpos_to_phi(qpos: np.ndarray, leg: str) -> dict[str, float]:
    """Convert MuJoCo qpos slice to Geyer interior angles for one leg."""
    if leg not in _LEG_QPOS_OFFSETS:
        raise ValueError(f"leg must be 'R' or 'L', got {leg!r}")
    o = _LEG_QPOS_OFFSETS[leg]
    q_h, q_k, q_a = qpos[o], qpos[o + 1], qpos[o + 2]
    return {
        "hip":   np.pi   + q_h,
        "knee":  np.pi   - q_k,
        "ankle": np.pi/2 - q_a,
    }


def moment_arm(spec: MuscleSpec, joint: str, phi: Mapping[str, float]) -> float:
    """r_{m,j}(phi). Returns 0 if `spec` does not span `joint`."""
    if joint not in spec.attachments:
        return 0.0
    a = spec.attachments[joint]
    if joint == "hip":
        return a.r0
    return a.r0 * float(np.cos(phi[joint] - a.phi_ref))


def mtu_length(spec: MuscleSpec, phi: Mapping[str, float]) -> float:
    """Total MTU length: rest length + sum of per-joint deviations."""
    d_total = 0.0
    for joint, a in spec.attachments.items():
        if joint not in phi:
            raise KeyError(f"phi missing joint {joint!r} for muscle {spec.name!r}")
        d_total += _delta_l(a, spec.name, joint, phi[joint])
    return spec.l_rest + d_total


def _delta_l_sign(muscle: str, joint: str) -> int:
    """Sign required to make dl_MTU/dq consistent with _TORQUE_SIGN via virtual work.

    Virtual work: tau_q = -f_m * dl/dq.
      hip:        dphi/dq = +1  -> tau_q = -f_m*dl/dphi   -> sign(dl/dphi) = -tau_sign
      ankle/knee: dphi/dq = -1  -> tau_q = +f_m*dl/dphi   -> sign(dl/dphi) = +tau_sign
    Geyer's base formula has dl/dphi > 0 in the operating range, so flip when
    the required sign is negative.
    """
    tau_sign = _TORQUE_SIGN[(muscle, joint)]
    required = -tau_sign if joint == "hip" else tau_sign
    return required


def _delta_l(a: Attachment, muscle: str, joint: str, phi_j: float) -> float:
    """Per-joint MTU length deviation from rest, signed per muscle's action."""
    s = _delta_l_sign(muscle, joint)
    if joint == "hip":
        return s * a.rho * a.r0 * (phi_j - a.phi_ref)
    return s * a.rho * a.r0 * (
        float(np.sin(phi_j - a.phi_max)) - float(np.sin(a.phi_ref - a.phi_max))
    )


def joint_torque(spec: MuscleSpec, joint: str, phi: Mapping[str, float], f_m: float) -> float:
    """Signed MuJoCo torque this muscle exerts on `joint` for muscle force `f_m`."""
    if joint not in spec.attachments:
        return 0.0
    sign = _TORQUE_SIGN[(spec.name, joint)]
    return sign * moment_arm(spec, joint, phi) * f_m


# --- batch helpers (dict in, dict out) -------------------------------------

def mtu_lengths(
    specs: Mapping[str, MuscleSpec], phi: Mapping[str, float]
) -> dict[str, float]:
    """{muscle_name: l_m} for all specs at the given leg's phi."""
    return {name: mtu_length(spec, phi) for name, spec in specs.items()}


def moment_arms(
    specs: Mapping[str, MuscleSpec], phi: Mapping[str, float]
) -> dict[str, dict[str, float]]:
    """{muscle_name: {joint: r_{m,j}}} — only spanned joints listed."""
    return {
        name: {j: moment_arm(spec, j, phi) for j in spec.joints_spanned}
        for name, spec in specs.items()
    }

def joint_torques(
    specs: Mapping[str, MuscleSpec],
    phi: Mapping[str, float],
    forces: Mapping[str, float],
) -> dict[str, float]:
    """{joint: total_signed_torque} summed across muscles spanning that joint."""
    out = {"hip": 0.0, "knee": 0.0, "ankle": 0.0}
    for name, spec in specs.items():
        f_m = forces[name]
        for j in spec.joints_spanned:
            out[j] += joint_torque(spec, j, phi, f_m)
    return out
