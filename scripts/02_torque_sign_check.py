"""Verify per-(muscle, joint) torque sign by applying f_m=1 and observing joint motion.

For each muscle and each spanned joint, we apply the signed MuJoCo torque from
joint_torque() to that joint of the right leg only (with gravity off and feet
clear of the ground), step a few times, and confirm the joint position changes
in the direction the anatomical action predicts.

Run from the repo root:
    python scripts/02_torque_sign_check.py
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import mujoco

import config_loader
from models.specs import load_specs
from models.moment_arm import qpos_to_phi, joint_torque

XML_PATH  = REPO_ROOT / "walker" / "assets" / "walker.xml"

# Predicted direction of qpos change for each (muscle, joint) under positive f_m.
EXPECTED_DIR: dict[tuple[str, str], int] = {
    ("SOL", "ankle"): +1,   # plantarflex => q_a +
    ("TA",  "ankle"): -1,   # dorsiflex   => q_a -
    ("GAS", "ankle"): +1,
    ("GAS", "knee"):  +1,   # knee flex   => q_k +
    ("VAS", "knee"):  -1,   # knee ext    => q_k -
    ("HAM", "knee"):  +1,
    ("HAM", "hip"):   +1,   # hip ext     => q_h +
    ("GLU", "hip"):   +1,
    ("HFL", "hip"):   -1,   # hip flex    => q_h -
}

# qpos indices for the right leg.
QIDX = {"hip": 3, "knee": 4, "ankle": 5}


def main():
    cfg   = config_loader.load_config("config.yaml")
    specs = load_specs(cfg)

    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    model.opt.gravity[:] = 0.0   # isolate the muscle's effect

    f_m   = 1.0
    n_steps = 20
    rows = []

    for (muscle, joint), expected in EXPECTED_DIR.items():
        data = mujoco.MjData(model)
        data.qpos[0] = 2.0       # lift body so feet can't touch ground
        mujoco.mj_forward(model, data)

        phi = qpos_to_phi(data.qpos, "R")
        tau = joint_torque(specs[muscle], joint, phi, f_m)
        q_idx = QIDX[joint]
        q_before = float(data.qpos[3 + q_idx - 3])    # right-leg q before

        for _ in range(n_steps):
            data.qfrc_applied[:] = 0.0
            data.qfrc_applied[q_idx] = tau
            mujoco.mj_step(model, data)

        q_after = float(data.qpos[q_idx])
        delta   = q_after - q_before
        observed = +1 if delta > 0 else -1 if delta < 0 else 0
        ok = (observed == expected)
        rows.append((muscle, joint, tau, delta, expected, observed, ok))

    print(f"{'muscle':<5} {'joint':<6} {'tau':>9} {'dq':>11} {'pred':>5} {'obs':>4}  ok")
    print("-" * 50)
    for m, j, tau, dq, e, o, ok in rows:
        flag = "✓" if ok else "✗"
        print(f"{m:<5} {j:<6} {tau:+9.4f} {dq:+11.6f} {e:>+5d} {o:>+4d}  {flag}")

    if all(r[-1] for r in rows):
        print("\nAll signs correct.")
    else:
        bad = [(r[0], r[1]) for r in rows if not r[-1]]
        print(f"\nSign mismatches: {bad}")


if __name__ == "__main__":
    main()
