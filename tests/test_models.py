"""Sanity checks — run: python tests/test_models.py  (or python -m pytest)."""
import numpy as np
from neural_dynamics import HodgkinHuxley, LIFNetwork, WilsonCowan


def test_hh_spikes_above_rheobase():
    hh = HodgkinHuxley()
    assert hh.firing_rate(0.0, t_max=200.0) == 0.0       # silent at zero drive
    assert hh.firing_rate(10.0, t_max=200.0) > 20.0      # repetitive firing


def test_lif_irregular():
    net = LIFNetwork(N_E=200, N_I=50, seed=0)
    res = net.simulate(t_max=400.0, dt=0.1)
    assert res["spike_t"].size > 0
    assert LIFNetwork.mean_rate(res) > 0.5
    # irregularity: pooled ISI coefficient of variation should be sizeable
    order = np.argsort(res["spike_t"])
    isi = np.diff(res["spike_t"][order])
    assert isi.std() / isi.mean() > 0.5


def test_wilson_cowan_oscillates():
    wc = WilsonCowan()
    _, E, _ = wc.simulate(t_max=60.0, dt=0.01)
    tail = E[2000:]
    assert tail.max() - tail.min() > 0.05               # sustained oscillation


if __name__ == "__main__":
    test_hh_spikes_above_rheobase(); test_lif_irregular(); test_wilson_cowan_oscillates()
    print("All tests passed.")
