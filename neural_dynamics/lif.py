"""Sparse balanced network of leaky integrate-and-fire neurons.

A recurrent network of excitatory and inhibitory LIF neurons in the balanced
regime (Brunel, 2000): strong, sparse, random recurrent connectivity in which
excitation and inhibition cancel on average, so neurons fire irregularly and
asynchronously, driven by input fluctuations rather than the mean. Reduced
("Brunel") units: membrane potential in mV, time in ms.
"""
from __future__ import annotations
import numpy as np


class LIFNetwork:
    def __init__(self, N_E=1000, N_I=250, epsilon=0.1, *,
                 tau=20.0, V_th=20.0, V_reset=10.0, V_rest=0.0, t_ref=2.0,
                 delay=1.5, J=0.1, g=5.0, mu_ext=1.2, sigma_ext=0.9, seed=0):
        self.rng = np.random.default_rng(seed)
        self.N_E, self.N_I, self.N = N_E, N_I, N_E + N_I
        self.tau, self.V_th, self.V_reset, self.V_rest = tau, V_th, V_reset, V_rest
        self.t_ref, self.delay = t_ref, delay
        self.J, self.g = J, g
        self.mu_ext, self.sigma_ext = mu_ext, sigma_ext
        # Per-source synaptic weight: +J for excitatory, -gJ for inhibitory.
        self.w_src = np.concatenate([np.full(N_E, J), np.full(N_I, -g * J)])
        # Sparse Erdős–Rényi connectivity; store each source's postsynaptic targets.
        self.targets = []
        for _ in range(self.N):
            mask = self.rng.random(self.N) < epsilon
            self.targets.append(np.flatnonzero(mask))

    def simulate(self, t_max=1000.0, dt=0.1):
        N, rng = self.N, self.rng
        n_steps = int(t_max / dt)
        delay_steps = max(1, int(round(self.delay / dt)))
        ref_steps = int(round(self.t_ref / dt))
        V = rng.uniform(self.V_rest, self.V_th, size=N)
        refractory = np.zeros(N, dtype=int)
        ring = np.zeros((delay_steps, N))          # delayed synaptic input buffer
        decay = np.exp(-dt / self.tau)
        spike_t, spike_i = [], []
        for k in range(n_steps):
            slot = k % delay_steps
            syn_in = ring[slot].copy()
            ring[slot] = 0.0
            ext = self.mu_ext * dt + self.sigma_ext * np.sqrt(dt) * rng.standard_normal(N)
            active = refractory <= 0
            # Leaky integration (exact exponential step for the leak) + inputs.
            V[active] = self.V_rest + (V[active] - self.V_rest) * decay + syn_in[active] + ext[active]
            refractory[~active] -= 1
            fired = np.flatnonzero(active & (V >= self.V_th))
            if fired.size:
                V[fired] = self.V_reset
                refractory[fired] = ref_steps
                tgt = np.concatenate([self.targets[i] for i in fired])
                wts = np.concatenate([np.full(self.targets[i].size, self.w_src[i]) for i in fired])
                dest = (k + delay_steps) % delay_steps
                np.add.at(ring[dest], tgt, wts)
                spike_t.append(np.full(fired.size, k * dt))
                spike_i.append(fired)
        spike_t = np.concatenate(spike_t) if spike_t else np.array([])
        spike_i = np.concatenate(spike_i) if spike_i else np.array([])
        return {"spike_t": spike_t, "spike_i": spike_i,
                "t_max": t_max, "dt": dt, "N_E": self.N_E, "N": self.N}

    @staticmethod
    def population_rate(result, bin_ms=2.0):
        t_max, N = result["t_max"], result["N"]
        edges = np.arange(0, t_max + bin_ms, bin_ms)
        counts, _ = np.histogram(result["spike_t"], bins=edges)
        rate = counts / (N * bin_ms / 1000.0)     # spikes / s / neuron
        return 0.5 * (edges[:-1] + edges[1:]), rate

    @staticmethod
    def mean_rate(result):
        return result["spike_t"].size / (result["N"] * result["t_max"] / 1000.0)
