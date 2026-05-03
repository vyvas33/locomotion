"""Typed views over config.yaml: immutable per-muscle parameters.

Built once from the config dict at startup. Source of truth remains config.yaml;
these classes are just typed accessors.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Attachment:
    """Geometric attachment of a muscle at one joint (Geyer Table III)."""
    r0: float          # m
    phi_max: float     # rad, joint angle at which r is maximal (ankle/knee)
    phi_ref: float     # rad, joint angle at which l_MTU = l_opt + l_slack
    rho: float         # pennation factor


@dataclass(frozen=True)
class MuscleSpec:
    """Static parameters for one muscle-tendon unit."""
    name: str
    F_max: float                          # N
    l_opt: float                          # m, optimal CE length
    l_slack: float                        # m, SE slack length
    v_max: float                          # m/s
    attachments: dict[str, Attachment]    # joint name -> Attachment

    @property
    def joints_spanned(self) -> list[str]:
        return list(self.attachments.keys())

    @property
    def l_rest(self) -> float:
        """MTU length at phi_ref of every spanned joint."""
        return self.l_opt + self.l_slack


def load_specs(cfg: dict) -> dict[str, MuscleSpec]:
    """Build typed MuscleSpec objects from a loaded config dict."""
    muscles_cfg = cfg["muscles"]
    ma_cfg      = cfg["moment_arms"]

    if set(muscles_cfg.keys()) != set(ma_cfg.keys()):
        raise ValueError(
            f"muscles and moment_arms keys differ: "
            f"only in muscles={set(muscles_cfg) - set(ma_cfg)}, "
            f"only in moment_arms={set(ma_cfg) - set(muscles_cfg)}"
        )

    specs = {}
    for name, mp in muscles_cfg.items():
        attachments = {
            joint: Attachment(**ap) for joint, ap in ma_cfg[name].items()
        }
        specs[name] = MuscleSpec(
            name=name,
            F_max=mp["F_max"],
            l_opt=mp["l_opt"],
            l_slack=mp["l_slack"],
            v_max=mp["v_max"],
            attachments=attachments,
        )
    return specs
