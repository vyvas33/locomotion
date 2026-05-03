"""Delay buffers for the sensorimotor loop.

Two named classes, one for each kind of sensor snapshot:
  - StateBuffer:  scalar state signals (trunk pitch, joint angles, GRFs).
  - MuscleBuffer: per-leg per-muscle (force, l_ce, velocity).

Both store full snapshots — they don't try to be selective. A push records
the whole dict; a get_delayed returns the whole dict from N steps ago.

`get_delayed(0)` returns the most recent push. Slots start as None until pushed
to or prefilled.
"""


def _check_args(max_size, delay_steps):
    if not isinstance(max_size, int) or max_size <= 0:
        raise ValueError(f"max_size must be a positive int, got {max_size!r}")
    if not isinstance(delay_steps, int) or delay_steps < 0:
        raise ValueError(f"delay_steps must be a non-negative int, got {delay_steps!r}")
    if delay_steps >= max_size:
        raise ValueError(f"delay_steps {delay_steps} >= max_size {max_size}")


class StateBuffer:
    """Stores {signal_name: float} snapshots (trunk + per-leg kinematics + GRFs)."""

    def __init__(self, max_size: int) -> None:
        if not isinstance(max_size, int) or max_size <= 0:
            raise ValueError(f"max_size must be a positive int, got {max_size!r}")
        self.max_size: int = max_size
        self.entries: list = [None] * max_size
        self.ptr: int = 0
        self.size: int = 0

    def push(self, state: dict) -> None:
        self.entries[self.ptr] = state
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def get_delayed(self, delay_steps: int) -> dict:
        _check_args(self.max_size, delay_steps)
        return self.entries[(self.ptr - 1 - delay_steps) % self.max_size]

    def prefill(self, state: dict) -> None:
        self.entries = [state] * self.max_size

    def __len__(self) -> int:
        return self.size


class MuscleBuffer:
    """Stores per-leg per-muscle dicts of the shape:
        {"R": {"forces": {name: F}, "lengths": {name: l_ce}, "velocities": {name: v}},
         "L": {...}}
    """

    def __init__(self, max_size: int) -> None:
        if not isinstance(max_size, int) or max_size <= 0:
            raise ValueError(f"max_size must be a positive int, got {max_size!r}")
        self.max_size: int = max_size
        self.entries: list = [None] * max_size
        self.ptr: int = 0
        self.size: int = 0

    def push(self, muscle: dict) -> None:
        self.entries[self.ptr] = muscle
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def get_delayed(self, delay_steps: int) -> dict:
        _check_args(self.max_size, delay_steps)
        return self.entries[(self.ptr - 1 - delay_steps) % self.max_size]

    def prefill(self, muscle: dict) -> None:
        self.entries = [muscle] * self.max_size

    def __len__(self) -> int:
        return self.size
