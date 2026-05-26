"""Hodgkin–Huxley point neuron (Hodgkin & Huxley, 1952).

Conductance-based model of the squid giant axon: a membrane capacitance in
parallel with voltage-gated sodium and potassium conductances and a passive
leak. Units follow the classical convention — mV, ms, µF/cm², mS/cm², µA/cm².
"""
from __future__ import annotations
import numpy as np


class HodgkinHuxley:
    def __init__(self):
        self.C_m = 1.0
        self.g_Na, self.g_K, self.g_L = 120.0, 36.0, 0.3
        self.E_Na, self.E_K, self.E_L = 50.0, -77.0, -54.387

    # ── gating kinetics (rate constants α, β) ────────────────────────────
    @staticmethod
    def _safe(num, den):
        # L'Hôpital limit where den → 0 (removable singularities at V=-40,-55)
        small = np.abs(den) < 1e-7
        return np.where(small, 1.0, num / np.where(small, 1.0, den))

    def alpha_m(self, V): return self._safe(0.1 * (V + 40.0), 1.0 - np.exp(-(V + 40.0) / 10.0))
    def beta_m(self, V):  return 4.0 * np.exp(-(V + 65.0) / 18.0)
    def alpha_h(self, V): return 0.07 * np.exp(-(V + 65.0) / 20.0)
    def beta_h(self, V):  return 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))
    def alpha_n(self, V): return self._safe(0.01 * (V + 55.0), 1.0 - np.exp(-(V + 55.0) / 10.0))
    def beta_n(self, V):  return 0.125 * np.exp(-(V + 65.0) / 80.0)

    def _inf(self, a, b):
        return a / (a + b)

    def simulate(self, I_ext, t_max=50.0, dt=0.01, V0=-65.0):
        """Integrate the model with forward Euler.

        ``I_ext`` may be a scalar (constant drive) or a callable I_ext(t).
        Returns (t, V, gates) with gates = dict(m, h, n).
        """
        n_steps = int(t_max / dt)
        t = np.arange(n_steps) * dt
        V = np.empty(n_steps); m = np.empty(n_steps)
        h = np.empty(n_steps); n = np.empty(n_steps)
        V[0] = V0
        m[0] = self._inf(self.alpha_m(V0), self.beta_m(V0))
        h[0] = self._inf(self.alpha_h(V0), self.beta_h(V0))
        n[0] = self._inf(self.alpha_n(V0), self.beta_n(V0))
        I_of = I_ext if callable(I_ext) else (lambda _t: I_ext)
        for k in range(n_steps - 1):
            Vk = V[k]
            I_Na = self.g_Na * m[k] ** 3 * h[k] * (Vk - self.E_Na)
            I_K = self.g_K * n[k] ** 4 * (Vk - self.E_K)
            I_L = self.g_L * (Vk - self.E_L)
            V[k + 1] = Vk + dt * (I_of(t[k]) - I_Na - I_K - I_L) / self.C_m
            m[k + 1] = m[k] + dt * (self.alpha_m(Vk) * (1 - m[k]) - self.beta_m(Vk) * m[k])
            h[k + 1] = h[k] + dt * (self.alpha_h(Vk) * (1 - h[k]) - self.beta_h(Vk) * h[k])
            n[k + 1] = n[k] + dt * (self.alpha_n(Vk) * (1 - n[k]) - self.beta_n(Vk) * n[k])
        return t, V, {"m": m, "h": h, "n": n}

    def firing_rate(self, I_ext, t_max=500.0, dt=0.01, warmup=50.0):
        """Spikes/second for constant drive (upward crossings of 0 mV)."""
        t, V, _ = self.simulate(I_ext, t_max=t_max, dt=dt)
        mask = t >= warmup
        Vw = V[mask]
        crossings = np.sum((Vw[:-1] < 0.0) & (Vw[1:] >= 0.0))
        return crossings / ((t_max - warmup) / 1000.0)
