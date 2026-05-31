"""Plot helpers"""
import matplotlib.pyplot as plt
import numpy as np


JOINT_MUSCLES = {
    "hip":   ["HAM", "GLU", "HFL"],
    "knee":  ["GAS", "VAS", "HAM"],
    "ankle": ["SOL", "TA",  "GAS"],
}
LEG_COLOR = {"R": "black", "L": "0.55"}  # grey for L
STANCE_COLOR = {"R": "#1f77b4", "L": "#ff7f0e"}  # blue / orange, overlap = darker
STANCE_ALPHA = 0.18
GRF_THRESHOLD = 20.0  # N — leg considered "in stance" above this
LEGS = ("R", "L")


def _stance_masks(sensor_history):
    grf_r = np.array([s["state"]["grf_R"] for s in sensor_history])
    grf_l = np.array([s["state"]["grf_L"] for s in sensor_history])
    return grf_r > GRF_THRESHOLD, grf_l > GRF_THRESHOLD


def _shade_stance(ax, t, stance_r, stance_l):
    tr = ax.get_xaxis_transform()
    ax.fill_between(t, 0, 1, where=stance_r, transform=tr,
                    color=STANCE_COLOR["R"], alpha=STANCE_ALPHA, linewidth=0, step="pre")
    ax.fill_between(t, 0, 1, where=stance_l, transform=tr,
                    color=STANCE_COLOR["L"], alpha=STANCE_ALPHA, linewidth=0, step="pre")


def plot_joint_diagnostics(sensor_history, dt, title="", save_path=None, show=True):
    """6x3 grid: cols = hip/knee/ankle.
      Rows 0..2 = activation of each muscle spanning the joint (area plot).
      Row 3 = net joint torque, Row 4 = joint angle.
      Row 5 = ground reaction force (full width, R & L).
    `sensor_history` is a list of per-tick sensors dicts (output of env.step).
    Solid/filled = R, dashed/hatched = L.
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
    def series_grf(leg):
        return np.array([s["state"][f"grf_{leg}"] for s in sensor_history])

    fig = plt.figure(figsize=(15, 14))
    gs  = fig.add_gridspec(6, 3, height_ratios=[1, 1, 1, 1, 1, 1.1])
    axes = np.empty((5, 3), dtype=object)
    for r in range(5):
        for c in range(3):
            sharex = axes[0, 0] if (r, c) != (0, 0) else None
            axes[r, c] = fig.add_subplot(gs[r, c], sharex=sharex)
    ax_grf = fig.add_subplot(gs[5, :], sharex=axes[0, 0])

    if title:
        fig.suptitle(title, fontsize=12)

    stance_r, stance_l = _stance_masks(sensor_history)

    for col, joint in enumerate(("hip", "knee", "ankle")):
        for row, muscle in enumerate(JOINT_MUSCLES[joint]):
            ax = axes[row, col]
            act_r = series_act("R", muscle)
            act_l = series_act("L", muscle)
            ax.fill_between(t, 0, act_r, color=LEG_COLOR["R"], alpha=0.55, label=f"{muscle}_R")
            ax.fill_between(t, 0, act_l, color=LEG_COLOR["L"], alpha=0.55, label=f"{muscle}_L")
            ax.plot(t, act_r, color=LEG_COLOR["R"], lw=0.8)
            ax.plot(t, act_l, color=LEG_COLOR["L"], lw=0.8, linestyle="--")
            _shade_stance(ax, t, stance_r, stance_l)
            if row == 0:
                ax.set_title(joint)
            ax.set_ylabel(f"{muscle} act")
            ax.set_ylim(0.0, 1.05)
            ax.legend(loc="upper right", fontsize=7)
            ax.grid(True, alpha=0.3)

        ax = axes[3, col]
        ax.plot(t, series_torque("R", joint), color=LEG_COLOR["R"], linestyle="-",  label="tau_R")
        ax.plot(t, series_torque("L", joint), color=LEG_COLOR["L"], linestyle="--", label="tau_L")
        ax.axhline(0, color="gray", lw=0.5)
        _shade_stance(ax, t, stance_r, stance_l)
        ax.set_ylabel("torque (N·m)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

        ax = axes[4, col]
        ax.plot(t, series_angle("R", joint), color=LEG_COLOR["R"], linestyle="-",  label="phi_R")
        ax.plot(t, series_angle("L", joint), color=LEG_COLOR["L"], linestyle="--", label="phi_L")
        _shade_stance(ax, t, stance_r, stance_l)
        ax.set_ylabel("phi (deg)")
        ax.set_xlabel("time (s)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)

    grf_r = series_grf("R")
    grf_l = series_grf("L")
    ax_grf.fill_between(t, 0, grf_r, color=LEG_COLOR["R"], alpha=0.55, label="GRF_R")
    ax_grf.fill_between(t, 0, grf_l, color=LEG_COLOR["L"], alpha=0.55, label="GRF_L")
    ax_grf.plot(t, grf_r, color=LEG_COLOR["R"], lw=0.9)
    ax_grf.plot(t, grf_l, color=LEG_COLOR["L"], lw=0.9, linestyle="--")
    _shade_stance(ax_grf, t, stance_r, stance_l)
    ax_grf.set_ylabel("GRF (N)")
    ax_grf.set_xlabel("time (s)")
    ax_grf.set_ylim(bottom=0)
    ax_grf.legend(loc="upper right", fontsize=8)
    ax_grf.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=110)
    if show:
        plt.show()
    return fig
