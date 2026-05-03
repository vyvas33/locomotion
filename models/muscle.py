"""
Muscle actuator model class without force-buffer elasticity
"""

import numpy as np

from .specs import MuscleSpec


class Muscle:
    def __init__(self, spec: MuscleSpec, cfg: dict, dt: float):
        self.name       = spec.name
        self.F_max      = spec.F_max
        self.l_opt      = spec.l_opt
        self.l_slack    = spec.l_slack
        self.v_max      = spec.v_max
        self.dt         = dt

        m = cfg["muscle"]
        self.w          = m["W"]
        self.eps_ref    = m["EPS_REF"]
        self.N          = m["N"]
        self.K          = m["K_HILL"]
        self.tau        = m["TAU"]

        self.l_ce       = self.l_opt
        self.act        = 0.0
        self.stim0      = 0.01  

    def force_length_relationship_CE(self, l_ce):
        w = self.w
        l_opt = self.l_opt
        c = np.log(0.05) 

        f_l = np.exp(c*np.abs((l_ce - l_opt) / (l_opt*w))**3)     
        return f_l

    def force_velocity_relationship_CE(self, v_ce):
        v_max = self.v_max
        K = self.K
        N = self.N

        if v_ce <= 0:
            f_v = (v_max + v_ce) / (v_max - K * v_ce)   

        else:
            f_v = N  + (N-1)*(( - v_max + v_ce)/(7.56*K*v_ce + v_max))

        return f_v
    
    def force_length_relationship_SEE(self, l_see):
        l_slack = self.l_slack
        eps = (l_see - l_slack)/l_slack

        eps_ref = self.eps_ref 

        if eps > 0:
            f_see = (eps/eps_ref)**2
        else:
            f_see = 0

        return f_see
    
    def force_length_relationship_PE(self, l_ce):
        l_opt = self.l_opt

        if l_ce > l_opt:
            f_pe = ((l_ce/l_opt - 1) / self.w)**2
        else:
            f_pe = 0

        #return f_pe #2003 paper did not use a passive element. to test this model, can set this to 0.
        return f_pe
    
    def inverse_force_velocity_CE(self, f_v):
        v_max = self.v_max
        K = self.K
        N = self.N

        if f_v <= 1:
            v_ce = v_max * (f_v - 1) / (1 + K * f_v)    
        elif (f_v > 1)   and (f_v <= N):
            v_ce = (((f_v - 1) * v_max) / (N - 1- 7.56*K*(f_v - N)))
        else:
            v_ce = v_max*(1 + 0.01*(f_v - N))
        return v_ce
    
    def get_activation_derivative(self, act, stim):
        return (stim - act) / self.tau
    
    def get_muscle_dynamics(self, l_ce, act, l_m):        
        """
        Computes the muscle force based on current muscle state and activation.
        This function calculates derivatives without mutating state.

        f_m = f_see_norm * self.F_max_iso
        f_ce = f_see_norm - f_pe_norm

        we calculate v_ce here and return f_see and v_ce. f_see is the muscle force (or basically f_m).
        """
        l_see = l_m - l_ce
        f_see_norm = self.force_length_relationship_SEE(l_see)
        f_pe_norm = self.force_length_relationship_PE(l_ce)

        f_l_ce_norm = self.force_length_relationship_CE(l_ce)

        f_ce = (f_see_norm - f_pe_norm) * self.F_max

        if f_ce < 0:
            f_ce = 0

        denom = act * f_l_ce_norm * self.F_max
        if denom < 1e-6:
            f_v = 1  # Update this later after discussing how to handle near-zero activation or force-length conditions (adding a small number may not be accurate)
        else:
            f_v = f_ce / denom #to avoid division by zero
        v_ce = self.inverse_force_velocity_CE(f_v)
        f_m = f_see_norm * self.F_max
        # try clipping muscle force?
        #f_m = np.clip(f_m, 0, self.F_max)
        return f_m, v_ce 

    def get_muscle_force(self, l_ce, act, l_m):
        f, _ = self.get_muscle_dynamics(l_ce, act, l_m)
        return f
        
    # def commit_state(self, l_ce, act, f_m, v_ce):
    #     """
    #     Commits state variables after an integration step and appends to history.
    #     """
    #     self.l_ce = l_ce
    #     self.act = act
    #     self.current_force = f_m
    #     self.current_velocity = v_ce
    #     # self.force_history.append(f_m)
    #     # self.length_history.append(self.l_ce)
    #     # self.velocity_history.append(v_ce)