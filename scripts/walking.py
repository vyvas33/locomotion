"""Run the walker from its mid-stride init and record an mp4."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from config_loader import load_config
from env.walker import WalkerEnv
from control.reflex import ReflexController
from utils.video import VideoRecorder
from utils.plotting import plot_joint_diagnostics


FPS        = 30
DURATION_S = 5 # sim seconds to run
SPEED      = 1  # playback speed: 1.0 real time, 0.1 = 10x slow-mo, 4.0 = 4x fast


def main():
    cfg = load_config()
    env = WalkerEnv(cfg)
    env.reset()
    ctrl = ReflexController(cfg, env.zero_sensors())

    n_steps         = int(DURATION_S / env.dt)
    steps_per_frame = int(round(SPEED / (env.dt * FPS)))

    recorder = VideoRecorder(REPO_ROOT / "walking.mp4", fps=FPS)
    sensors  = env.read_sensors()
    history  = []
    try:
        for i in range(n_steps):
            stims   = ctrl.compute(sensors)
            sensors = env.step(stims)
            history.append(sensors)
            if i % steps_per_frame == 0:
                recorder.capture(env.render())
    finally:
        recorder.close()

    plot_joint_diagnostics(
        history, env.dt,
        title=f"{DURATION_S}s, dt={env.dt}",
        save_path=REPO_ROOT / "plot.png",
        show=False,
    )


if __name__ == "__main__":
    main()
