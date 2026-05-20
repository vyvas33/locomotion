"""Two sanity probes:

  PROBE 1 — moment-arm signs:
    For every (muscle, joint), perturb that joint's q by +dq, recompute l_MTU,
    and verify sign(dl/dq) == -_TORQUE_SIGN  (virtual work).

  PROBE 2 — trunk-pitch effect of each muscle:
    At the stance init pose, apply unit force (1000 N) on one muscle at a time
    for 5 ms with everything else frozen, then report Δtheta. Tells us which
    muscles, when active, rotate the trunk forward (Δθ > 0) vs backward (Δθ < 0).
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import mujoco
import numpy as np

from config_loader import load_config
from env.walker import WalkerEnv, QPOS_OFFSETS
from models import moment_arm
from models.moment_arm import _TORQUE_SIGN


JOINT_OFFSET = {"hip": 0, "knee": 1, "ankle": 2}


def probe_signs(env):
    print("\n=== PROBE 1 — moment-arm sign vs _TORQUE_SIGN ===")
    print(f"{'muscle':>6} {'joint':>6} {'τ_sign':>7} {'dl/dq':>10} "
          f"{'sign(dl/dq)':>12} {'expected':>9} {'ok':>4}")

    leg = "L"
    qpos0 = env.data.qpos.copy()
    dq = 1e-4
    bad = []
    for name, spec in env.specs.items():
        for joint in spec.joints_spanned:
            phi0 = moment_arm.qpos_to_phi(env.data.qpos, leg)
            l0 = moment_arm.mtu_length(spec, phi0)

            env.data.qpos[:] = qpos0
            env.data.qpos[QPOS_OFFSETS[leg] + JOINT_OFFSET[joint]] += dq
            phi1 = moment_arm.qpos_to_phi(env.data.qpos, leg)
            l1 = moment_arm.mtu_length(spec, phi1)
            env.data.qpos[:] = qpos0

            slope = (l1 - l0) / dq
            tau_sign = _TORQUE_SIGN[(name, joint)]
            expected = -tau_sign
            got = int(np.sign(slope))
            ok = "OK" if got == expected else "BAD"
            if ok == "BAD":
                bad.append((name, joint))
            print(f"{name:>6} {joint:>6} {tau_sign:>+7d} {slope:>+10.5f} "
                  f"{got:>+12d} {expected:>+9d} {ok:>4}")

    if bad:
        print(f"\n  FAILS: {bad}")
    else:
        print("\n  all consistent.")


def probe_trunk_effect(env):
    print("\n=== PROBE 2 — Δθ from 5 ms of unit force per muscle (L leg, stance) ===")
    print("  applies f_m = 1000 N on one muscle at a time; reports Δθ (positive = "
          "trunk forward).")
    print(f"{'muscle':>6} {'τ_hip':>8} {'τ_knee':>8} {'τ_ankle':>9} "
          f"{'Δθ (rad)':>10}")

    leg = "L"
    DT_MS    = 5
    FORCE    = 1000.0  # N
    n_steps  = int((DT_MS * 1e-3) / env.dt)

    # snapshot full state to restore between probes
    qpos0 = env.data.qpos.copy()
    qvel0 = env.data.qvel.copy()
    qacc0 = env.data.qacc.copy()
    act0_R = {n: m.act  for n, m in env.muscles["R"].items()}
    act0_L = {n: m.act  for n, m in env.muscles["L"].items()}
    lce0_R = {n: m.l_ce for n, m in env.muscles["R"].items()}
    lce0_L = {n: m.l_ce for n, m in env.muscles["L"].items()}

    for name, spec in env.specs.items():
        env.data.qpos[:] = qpos0
        env.data.qvel[:] = qvel0
        env.data.qacc[:] = qacc0
        for n, m in env.muscles["R"].items():
            m.act, m.l_ce = act0_R[n], lce0_R[n]
        for n, m in env.muscles["L"].items():
            m.act, m.l_ce = act0_L[n], lce0_L[n]
        mujoco.mj_forward(env.model, env.data)

        # Compute torque this muscle exerts at FORCE on each L joint (in L's coords).
        phi = moment_arm.qpos_to_phi(env.data.qpos, leg)
        tau_h = moment_arm.joint_torque(spec, "hip",   phi, FORCE)
        tau_k = moment_arm.joint_torque(spec, "knee",  phi, FORCE)
        tau_a = moment_arm.joint_torque(spec, "ankle", phi, FORCE)

        theta0 = float(env.data.qpos[2])
        for _ in range(n_steps):
            env.data.qfrc_applied[:] = 0.0
            o = QPOS_OFFSETS[leg]
            env.data.qfrc_applied[o    ] = tau_h
            env.data.qfrc_applied[o + 1] = tau_k
            env.data.qfrc_applied[o + 2] = tau_a
            mujoco.mj_step(env.model, env.data)
        dtheta = float(env.data.qpos[2]) - theta0

        print(f"{name:>6} {tau_h:>+8.2f} {tau_k:>+8.2f} {tau_a:>+9.2f} "
              f"{dtheta:>+10.5f}")


def main():
    cfg = load_config()
    env = WalkerEnv(cfg)
    env.reset()
    probe_signs(env)
    env.reset()
    probe_trunk_effect(env)


if __name__ == "__main__":
    main()
