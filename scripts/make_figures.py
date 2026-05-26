"""Generate every figure for the repository into ``figures/``.

Run:  python -m scripts.make_figures
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from neural_dynamics import HodgkinHuxley, LIFNetwork, WilsonCowan

ACCENT = "#2B4D7A"; GOLD = "#8A6520"; INK = "#1A1C20"; MUTE = "#6B7080"; RED = "#9C3328"
FIG = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#B5B0A0", "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTE, "ytick.color": MUTE,
    "axes.titlecolor": INK, "figure.dpi": 120, "axes.spines.top": False,
    "axes.spines.right": False,
})


def hodgkin_huxley():
    hh = HodgkinHuxley()
    step = lambda t: 10.0 if 5.0 <= t <= 45.0 else 0.0
    t, V, gates = hh.simulate(step, t_max=50.0, dt=0.01)
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1]})
    ax[0].plot(t, V, color=ACCENT, lw=1.3)
    ax[0].set_ylabel("membrane potential (mV)")
    ax[0].set_title("Hodgkin–Huxley neuron — action potentials under 10 µA/cm² step")
    ax[1].plot(t, gates["m"], color=RED, lw=1.2, label="m (Na activation)")
    ax[1].plot(t, gates["h"], color=GOLD, lw=1.2, label="h (Na inactivation)")
    ax[1].plot(t, gates["n"], color=ACCENT, lw=1.2, label="n (K activation)")
    ax[1].set_ylabel("gating"); ax[1].set_xlabel("time (ms)")
    ax[1].legend(fontsize=8, frameon=False, ncol=3, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "hh_dynamics.png"), bbox_inches="tight")
    plt.close(fig); print("  saved hh_dynamics.png")


def hh_fi_curve():
    hh = HodgkinHuxley()
    currents = np.arange(0.0, 20.1, 1.0)
    rates = [hh.firing_rate(float(I), t_max=400.0, dt=0.01) for I in currents]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(currents, rates, "o-", color=ACCENT, lw=1.6, ms=5)
    ax.set_xlabel("injected current (µA/cm²)"); ax.set_ylabel("firing rate (Hz)")
    ax.set_title("Frequency–current (f–I) curve — a sharp onset near rheobase")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "hh_fi_curve.png"), bbox_inches="tight")
    plt.close(fig); print("  saved hh_fi_curve.png")


def lif_network():
    net = LIFNetwork(seed=1)
    res = net.simulate(t_max=1000.0, dt=0.1)
    rate_t, rate = LIFNetwork.population_rate(res, bin_ms=2.0)
    mean_hz = LIFNetwork.mean_rate(res)
    fig, ax = plt.subplots(2, 1, figsize=(7.6, 5.2), sharex=True,
                           gridspec_kw={"height_ratios": [3, 1]})
    sel = res["spike_i"] < 200                      # raster a 200-neuron sample
    ax[0].scatter(res["spike_t"][sel], res["spike_i"][sel], s=1.2,
                  color=ACCENT, marker="|", alpha=0.7)
    ax[0].set_ylabel("neuron"); ax[0].set_ylim(0, 200)
    ax[0].set_title(f"Balanced LIF network — asynchronous irregular firing "
                    f"(mean rate ≈ {mean_hz:.1f} Hz)")
    ax[1].plot(rate_t, rate, color=GOLD, lw=1.0)
    ax[1].set_ylabel("pop. rate (Hz)"); ax[1].set_xlabel("time (ms)")
    ax[1].set_xlim(0, 1000)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "lif_raster.png"), bbox_inches="tight")
    plt.close(fig); print(f"  saved lif_raster.png  (mean rate {mean_hz:.2f} Hz)")


def wilson_cowan():
    wc = WilsonCowan()
    t, E, I = wc.simulate(t_max=60.0, dt=0.005, E0=0.1, I0=0.1)
    Eg, e_null, i_null = wc.nullclines()
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 4.0))
    ax[0].plot(t, E, color=ACCENT, lw=1.4, label="E (excitatory)")
    ax[0].plot(t, I, color=RED, lw=1.4, label="I (inhibitory)")
    ax[0].set_xlabel("time"); ax[0].set_ylabel("activity")
    ax[0].set_title("Population oscillation"); ax[0].legend(fontsize=8, frameon=False)
    ax[1].plot(Eg, e_null, color=ACCENT, lw=1.3, label=r"$dE/dt=0$")
    ax[1].plot(Eg, i_null, color=RED, lw=1.3, label=r"$dI/dt=0$")
    ax[1].plot(E[2000:], I[2000:], color=GOLD, lw=1.0, alpha=0.9, label="limit cycle")
    ax[1].set_xlabel("E"); ax[1].set_ylabel("I"); ax[1].set_xlim(0, 1); ax[1].set_ylim(0, 1)
    ax[1].set_title("Phase plane & nullclines"); ax[1].legend(fontsize=8, frameon=False)
    fig.suptitle("Wilson–Cowan neural mass — a limit-cycle rhythm", y=1.02, fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "wilson_cowan.png"), bbox_inches="tight")
    plt.close(fig); print("  saved wilson_cowan.png")


if __name__ == "__main__":
    print("Generating figures ...")
    hodgkin_huxley(); hh_fi_curve(); lif_network(); wilson_cowan()
    print("Done. Figures in figures/.")
