"""Plot helpers"""
import matplotlib.pyplot as plt
import numpy as np


JOINT_MUSCLES = {
    "hip":   ["HAM", "GLU", "HFL"],
    "knee":  ["GAS", "VAS", "HAM"],
    "ankle": ["SOL", "TA",  "GAS"],
}
MUSCLE_COLORS = {
    "SOL": "tab:red",   "TA":  "tab:blue",   "GAS": "tab:orange",
    "VAS": "tab:green", "HAM": "tab:purple", "GLU": "tab:brown",
    "HFL": "tab:pink",
}
LEGS = ("R", "L")


def plot_joint_diagnostics(sensor_history, dt, title="", save_path=None, show=True):
    """5x3 grid: cols = hip/knee/ankle.
      Rows 0..2 = activation of each muscle spanning the joint.
      Row 3 = net joint torque, Row 4 = joint angle.
    `sensor_history` is a list of per-tick sensors dicts (output of env.step).
    Solid lines = R, dashed = L.
    """
    n = len(sensor_history)
    t = np.arange(n) * dt
    phi_key = {"hip": "phi_h", "knee": "phi_k", "ankle": "phi_a"}

    def series_act(leg, muscle):
        return np.array([s["muscle"][leg]["activations"][muscle] for s in sensor_history])
    def series_torque(leg, joint):
        return np.array([s["torques"][leg][joint] for s in sensor_history])
    def series_angle(leg, joint):
        return np.degrees([s["state"][f"{phi_key[joint]}_{leg}"] for s in sensor_history])

    fig, axes = plt.subplots(5, 3, figsize=(15, 12), sharex=True)
    if title:
        fig.suptitle(title, fontsize=12)

    for col, joint in enumerate(("hip", "knee", "ankle")):
        for row, muscle in enumerate(JOINT_MUSCLES[joint]):
            ax = axes[row, col]
            c = MUSCLE_COLORS[muscle]
            ax.plot(t, series_act("R", muscle), color=c, linestyle="-",  label=f"{muscle}_R")
            ax.plot(t, series_act("L", muscle), color=c, linestyle="--", label=f"{muscle}_L")
            if row == 0:
                ax.set_title(joint)
            ax.set_ylabel(f"{muscle} act")
            ax.set_ylim(-0.05, 1.05)
            ax.legend(loc="upper right", fontsize=7)
            ax.grid(True, alpha=0.3)

        ax = axes[3, col]
        ax.plot(t, series_torque("R", joint), "k-",  label="tau_R")
        ax.plot(t, series_torque("L", joint), "k--", label="tau_L")
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_ylabel("torque (N·m)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        ax = axes[4, col]
        ax.plot(t, series_angle("R", joint), "k-",  label="phi_R")
        ax.plot(t, series_angle("L", joint), "k--", label="phi_L")
        ax.set_ylabel("phi (deg)")
        ax.set_xlabel("time (s)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=110)
    if show:
        plt.show()
    return fig
