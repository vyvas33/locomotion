"""Headless variant of the walking test for fast iteration."""
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from config_loader import load_config
from env.walker import WalkerEnv
from control.reflex import ReflexController


def run(steps=5000, every=100, label=""):
    cfg = load_config()
    env = WalkerEnv(cfg)
    env.reset()
    ctrl = ReflexController(cfg, env.zero_sensors())

    sensors = env.read_sensors()
    print(f"\n=== {label} ===")
    print(f"{'t':>6} {'z':>7} {'th':>7} "
          f"{'hR':>5} {'kR':>5} {'aR':>5} "
          f"{'hL':>5} {'kL':>5} {'aL':>5} "
          f"{'grfR':>5} {'grfL':>5} "
          f"{'F_VAS_L':>8} {'a_VAS_L':>7}")
    for i in range(steps):
        if i % every == 0:
            s = sensors["state"]
            f_vas_l = sensors["muscle"]["L"]["forces"]["VAS"]
            a_vas_l = env.muscles["L"]["VAS"].act
            print(f"{env.data.time:6.3f} {env.data.qpos[0]:+.3f} {s['theta']:+.3f} "
                  f"{s['phi_h_R']:5.2f} {s['phi_k_R']:5.2f} {s['phi_a_R']:5.2f} "
                  f"{s['phi_h_L']:5.2f} {s['phi_k_L']:5.2f} {s['phi_a_L']:5.2f} "
                  f"{s['grf_R']:5.0f} {s['grf_L']:5.0f} "
                  f"{f_vas_l:8.1f} {a_vas_l:7.3f}")
        stims = ctrl.compute(sensors)
        sensors = env.step(stims)


if __name__ == "__main__":
    run(label="refactored reset()")
