from delay.buffer import StateBuffer, MuscleBuffer

LEGS = ("R", "L")

# Phase detection uses hysteresis to avoid chatter when the foot bounces
# momentarily during stance: enter stance only on solid loading, leave only
# when fully unloaded.
GRF_ENTER_STANCE_N = 40.0   # swing -> stance threshold (~5% BW)
GRF_LEAVE_STANCE_N = 5.0    # stance -> swing threshold (essentially unloaded)


class ReflexController:
    def __init__(self, cfg, zero_sensors):
        self.cfg = cfg
        self.muscle_names = list(cfg["muscles"].keys())

        max_size = cfg["buffer"]["max_size"]
        self.state_buffer  = StateBuffer(max_size)
        self.muscle_buffer = MuscleBuffer(max_size)
        self.state_buffer.prefill(zero_sensors["state"])
        self.muscle_buffer.prefill(zero_sensors["muscle"])

        dt = cfg["sim"]["dt"]
        self.long_steps   = int(round(cfg["delays"]["long_s"]   / dt))   # 20
        self.medium_steps = int(round(cfg["delays"]["medium_s"] / dt))   # 10
        self.short_steps  = int(round(cfg["delays"]["short_s"]  / dt))   #  5

        self.S0_default = cfg["reflex"]["S0_default"]

        self.prev_phase = {"R": "stance", "L": "stance"}  #need to verify the startup phase
        self.theta_pto  = {"R": cfg["reflex"]["theta_ref"], "L": cfg["reflex"]["theta_ref"]}


    def compute(self, sensors) -> dict:
        """Push fresh sensors, read delayed views, return stims per leg per muscle."""
        self.state_buffer.push(sensors["state"])
        self.muscle_buffer.push(sensors["muscle"])

        # Delayed views at the three pathway timescales.
        delayed = {
            "state": {
                "long":   self.state_buffer.get_delayed(self.long_steps),
                "medium": self.state_buffer.get_delayed(self.medium_steps),
                "short":  self.state_buffer.get_delayed(self.short_steps),
            },
            "muscle": {
                "long":   self.muscle_buffer.get_delayed(self.long_steps),
                "medium": self.muscle_buffer.get_delayed(self.medium_steps),
                "short":  self.muscle_buffer.get_delayed(self.short_steps),
            },
        }

        # Phase determination is on the *current* GRF (mechanoreceptors are fast).
        phase = self._state_machine(sensors["state"])



        stims = {leg: {} for leg in LEGS}
        for leg in LEGS:
           
            if self.prev_phase[leg] == "stance" and phase[leg] == "swing":
                self.theta_pto[leg] = sensors["state"]["theta"] #previous take off trunk pitch

            ctrl = self._stance_control if phase[leg] == "stance" else self._swing_control
            stims[leg] = ctrl(leg, delayed)

    

        self.prev_phase = dict(phase)
        return stims

    #state machine

    def _state_machine(self, state: dict) -> dict:
        """Return {'R': 'stance'|'swing', 'L': ...} from current GRF + previous phase.

        Hysteresis: enter stance only when grf > ENTER threshold; leave stance
        only when grf drops below LEAVE threshold. Prevents chatter when the
        foot bounces momentarily mid-stance.
        """
        out = {}
        for leg in LEGS:
            grf = state[f"grf_{leg}"]
            if self.prev_phase[leg] == "stance":
                out[leg] = "swing" if grf < GRF_LEAVE_STANCE_N else "stance"
            else:  # swing
                out[leg] = "stance" if grf > GRF_ENTER_STANCE_N else "swing"
        return out

    def _f_plus(self, name, leg, muscle_at_delay):
        """G_m * F_m / F_max,m — unitless force feedback."""
        G = self.cfg["reflex"][f"G_{name}"]
        F = muscle_at_delay[leg]["forces"][name]
        return G * F / self.cfg["muscles"][name]["F_max"]

    def _l_plus(self, name, leg, muscle_at_delay):
        """G_m * (l_CE/l_opt - l_off,m) — unitless length feedback."""
        G = self.cfg["reflex"][f"G_{name}"]
        l_off = self.cfg["reflex"][f"l_off_{name}"]
        l_ce = muscle_at_delay[leg]["lengths"][name]
        l_opt = self.cfg["muscles"][name]["l_opt"]
        return G * (l_ce / l_opt - l_off)

    def _trunk_pd(self, state_at_delay, scale=1.0):
        """Raw PD: scale * k_p * (theta - theta_ref) + k_d * theta_dot."""
        rfx = self.cfg["reflex"]
        return (scale * rfx["k_p"] * (state_at_delay["theta"] - rfx["theta_ref"])
                + rfx["k_d"] * state_at_delay["theta_dot"])

    def _trunk_pd_pos(self, state_at_delay, scale=1.0):
        return max(self._trunk_pd(state_at_delay, scale), 0.0)

    def _trunk_pd_neg(self, state_at_delay):
        """HFL fires when trunk leans backward — negative half of PD."""
        return max(-self._trunk_pd(state_at_delay), 0.0)

    @staticmethod
    def _clip(stims):
        """Geyer Appendix I: stimulations limited to [0.01, 1]."""
        return {n: max(0.01, min(1.0, s)) for n, s in stims.items()}

    # ---- stance reflex law --------------------------------------------------

    def _stance_control(self, leg: str, delayed: dict) -> dict:
        cfg = self.cfg
        rfx = cfg["reflex"]
        BW  = cfg["skeleton"]["body_mass_kg"] * 9.81
        other = "L" if leg == "R" else "R"

        long_muscle   = delayed["muscle"]["long"]
        medium_muscle = delayed["muscle"]["medium"]
        medium_state  = delayed["state"]["medium"]
        short_state   = delayed["state"]["short"]

        F_SOL_long = long_muscle[leg]["forces"]["SOL"]
        F_max_SOL  = cfg["muscles"]["SOL"]["F_max"]

        # Knee overextension: only suppress VAS when (a) knee passes phi_k_off
        # AND (b) knee is actively extending (positive phi_k_dot at the same delay).
        d_phi_k     = medium_state[f"phi_k_{leg}"]     - rfx["phi_k_off"]
        d_phi_k_dot = medium_state[f"phi_k_dot_{leg}"]
        knee_overext = (
            rfx["k_phi"] * d_phi_k if (d_phi_k > 0 and d_phi_k_dot > 0) else 0.0
        )

        # Double-support: both feet bearing weight, and this leg has the
        # smaller GRF (proxy for "trailing" — about to lift off).
        grf_ipsi   = short_state[f"grf_{leg}"]
        grf_contra = short_state[f"grf_{other}"]
        in_ds = (grf_ipsi > GRF_ENTER_STANCE_N) and (grf_contra > GRF_ENTER_STANCE_N)
        DSup  = 1.0 if (in_ds and grf_ipsi < grf_contra) else 0.0

        # k_bw normalized by body weight.
        grf_mod_ipsi   = rfx["k_bw"] * grf_ipsi   / BW
        grf_mod_contra = rfx["k_bw"] * grf_contra / BW

        dS = rfx["delta_S"]
        S0 = rfx["S0_default"]

        stims = {
            "SOL": S0           + self._f_plus("SOL", leg, long_muscle),
            "TA":  S0           + self._l_plus("TA",  leg, long_muscle)
                                - rfx["G_SOLTA"] * F_SOL_long / F_max_SOL,
            "GAS": S0           + self._f_plus("GAS", leg, long_muscle),
            "VAS": rfx["S0_VAS"] + self._f_plus("VAS", leg, medium_muscle)
                                 - knee_overext
                                 - grf_mod_contra * DSup,
            "HAM": rfx["S0_BAL"] + self._trunk_pd_pos(short_state)
                                 + grf_mod_ipsi,
            "GLU": rfx["S0_BAL"] + self._trunk_pd_pos(short_state, scale=0.68)
                                 + grf_mod_ipsi - dS * DSup,
            "HFL": rfx["S0_BAL"] + self._trunk_pd_neg(short_state)
                                 - grf_mod_ipsi + dS * DSup,
        }
        return self._clip(stims)

    # ---- swing reflex law --------------------------------------------------

    def _swing_control(self, leg: str, delayed: dict) -> dict:
        cfg = self.cfg
        rfx = cfg["reflex"]

        long_muscle  = delayed["muscle"]["long"]
        short_muscle = delayed["muscle"]["short"]
        short_state  = delayed["state"]["short"]

        S0 = rfx["S0_default"]   # in swing all S_0 fall back to default (per Table I caption)

        # HFL has multiple terms:
        #   - PD-negative-half on trunk pitch (extension when trunk leans back)
        #   - L+ on its own l_CE
        #   - L- (cross-inhibition) from HAM, positive-half only
        #   - k_lean bias latched at previous take-off (constant for this swing)
        l_HAM = short_muscle[leg]["lengths"]["HAM"]
        l_opt_HAM = cfg["muscles"]["HAM"]["l_opt"]
        ham_cross = rfx["G_HAMHFL"] * max(l_HAM / l_opt_HAM - rfx["l_off_HAM"], 0.0)
        k_lean_term = rfx["k_lean"] * (self.theta_pto[leg] - rfx["theta_ref"])

        stims = {
            "SOL": S0,
            "TA":  S0 + self._l_plus("TA",  leg, long_muscle),
            "GAS": S0,
            "VAS": S0,
            "GLU": S0 + self._f_plus("GLU", leg, short_muscle),
            "HAM": S0 + self._f_plus("HAM", leg, short_muscle),
            "HFL": (S0 + self._trunk_pd_neg(short_state)
                       + self._l_plus("HFL", leg, short_muscle)
                       - ham_cross
                       + k_lean_term),
        }
        return self._clip(stims)
