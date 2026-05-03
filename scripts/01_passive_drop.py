"""Passive drop test: load the walker, give it a small initial pitch, no torques.

Run from the repo root:
    python scripts/01_passive_drop.py
"""
import time
from pathlib import Path

import mujoco
import mujoco.viewer

REPO_ROOT = Path(__file__).resolve().parent.parent
XML_PATH = REPO_ROOT / "walker" / "assets" / "walker.xml"


def main():
    model = mujoco.MjModel.from_xml_path(str(XML_PATH))
    data = mujoco.MjData(model)

    # qpos layout: [root_z, root_x, root_py, R_hip, R_knee, R_ankle, L_hip, L_knee, L_ankle]
    data.qpos[0] = 1.05         # pelvis 5 cm above ground (feet clear at z=0)
    data.qpos[1] = 0.0          # root_x
    data.qpos[2] = 0.087        # 5 deg forward pitch (rad)
    # legs left at q=0 (fully extended standing)

    mujoco.mj_forward(model, data)
    print(f"loaded {XML_PATH.name}: nq={model.nq} nv={model.nv} mass={model.body_mass.sum():.1f} kg")
    print("starting viewer — close the window to exit")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        sim_start = data.time
        wall_start = time.time()
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()
            # real-time pacing
            elapsed_sim = data.time - sim_start
            elapsed_wall = time.time() - wall_start
            if elapsed_sim > elapsed_wall:
                time.sleep(elapsed_sim - elapsed_wall)


if __name__ == "__main__":
    main()
