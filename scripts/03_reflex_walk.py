import time
import sys
import os
from pathlib import Path

# Add repo root to path so we can import modules
sys.path.append(str(Path(__file__).resolve().parent.parent))

import mujoco
import mujoco.viewer

from config_loader import load_config
from env.walker import WalkerEnv
from control.reflex import ReflexController

def main():
    cfg = load_config()
    env = WalkerEnv(cfg)
    controller = ReflexController(cfg)
    
    # qpos layout: [root_z, root_x, root_py, R_hip, R_knee, R_ankle, L_hip, L_knee, L_ankle]
    env.data.qpos[0] = 1.05         # pelvis 5 cm above ground
    env.data.qpos[1] = 0.0          # root_x
    env.data.qpos[2] = 0.087        # 5 deg forward pitch
    
    # Must equilibrate muscles after setting pose
    env.equilibrate_muscles()
    
    # Prefill the controller buffer with zero sensors
    zero_sensors = env.zero_sensors()
    controller.reset(zero_sensors)
    
    # Pre-step to populate initial sensors
    mujoco.mj_forward(env.model, env.data)
    sensors = env.read_sensors()
    
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        sim_start = env.data.time
        wall_start = time.time()
        
        while viewer.is_running():
            stims = controller.step(sensors)
            sensors = env.step(stims)
            viewer.sync()
            
            elapsed_sim = env.data.time - sim_start
            elapsed_wall = time.time() - wall_start
            if elapsed_sim > elapsed_wall:
                time.sleep(elapsed_sim - elapsed_wall)

if __name__ == "__main__":
    main()
