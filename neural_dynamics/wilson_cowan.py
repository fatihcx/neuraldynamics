"""Wilson–Cowan neural-mass model (Wilson & Cowan, 1972).

Mean-field dynamics of coupled excitatory (E) and inhibitory (I) populations.
For suitable coupling and drive the system has a limit cycle: the populations
oscillate, a minimal model of rhythm generation in cortical tissue.

    τ_E dE/dt = −E + (1 − E) · σ(w_EE E − w_EI I + P)
    τ_I dI/dt = −I + (1 − I) · σ(w_IE E − w_II I + Q)
    σ(x) = 1 / (1 + exp(−a (x − θ)))
"""
from __future__ import annotations
import numpy as np


class WilsonCowan:
    def __init__(self, *, w_EE=16.0, w_EI=12.0, w_IE=15.0, w_II=3.0,
                 tau_E=1.0, tau_I=1.0, a=1.3, theta=4.0, P=1.25, Q=0.0):
        self.w_EE, self.w_EI, self.w_IE, self.w_II = w_EE, w_EI, w_IE, w_II
        self.tau_E, self.tau_I, self.a, self.theta = tau_E, tau_I, a, theta
        self.P, self.Q = P, Q

    def sigma(self, x):
        return 1.0 / (1.0 + np.exp(-self.a * (x - self.theta)))

    def derivatives(self, E, I):
        dE = (-E + (1 - E) * self.sigma(self.w_EE * E - self.w_EI * I + self.P)) / self.tau_E
        dI = (-I + (1 - I) * self.sigma(self.w_IE * E - self.w_II * I + self.Q)) / self.tau_I
        return dE, dI

    def simulate(self, t_max=100.0, dt=0.01, E0=0.1, I0=0.1):
        n = int(t_max / dt)
        t = np.arange(n) * dt
        E = np.empty(n); I = np.empty(n)
        E[0], I[0] = E0, I0
        for k in range(n - 1):
            dE, dI = self.derivatives(E[k], I[k])
            E[k + 1] = E[k] + dt * dE
            I[k + 1] = I[k] + dt * dI
        return t, E, I

    def nullclines(self, grid=400):
        """Return (E_grid, I on dE=0) and (E on dI=0, I_grid) for the phase plane."""
        E = np.linspace(1e-4, 0.999, grid)
        I = np.linspace(1e-4, 0.999, grid)
        # dE/dt = 0  →  solve for I along an E grid (scan I, take sign change)
        Igrid = np.linspace(0, 1, 2000)
        e_null_I = []
        for e in E:
            f = -e + (1 - e) * self.sigma(self.w_EE * e - self.w_EI * Igrid + self.P)
            idx = np.where(np.diff(np.sign(f)))[0]
            e_null_I.append(Igrid[idx[0]] if idx.size else np.nan)
        # dI/dt = 0  →  solve for I along an E grid
        i_null_I = []
        for e in E:
            f = -Igrid + (1 - Igrid) * self.sigma(self.w_IE * e - self.w_II * Igrid + self.Q)
            idx = np.where(np.diff(np.sign(f)))[0]
            i_null_I.append(Igrid[idx[0]] if idx.size else np.nan)
        return E, np.array(e_null_I), np.array(i_null_I)
