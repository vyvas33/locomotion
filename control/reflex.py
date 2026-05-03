from env.walker import WalkerEnv
from delay.buffer import StateBuffer, MuscleBuffer


class ReflexController:
    def __init__(self, cfg):
        self.cfg = cfg 

        self.state_buffer = StateBuffer(cfg["max_size"])

