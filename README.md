# Neural Dynamics

[![tests](https://github.com/fatihcx/neural-dynamics/actions/workflows/ci.yml/badge.svg)](https://github.com/fatihcx/neural-dynamics/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-1A1C20?style=flat-square&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-1A1C20?style=flat-square&logo=numpy&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-2B4D7A?style=flat-square)

Clean, from-scratch implementations of three canonical models in computational
neuroscience, spanning the levels at which the nervous system is usually modelled:
a single spiking neuron, a recurrent network, and a population mean field. Each
model is a small, readable NumPy module with a script that reproduces its figures.

---

## Models

### 1 · Hodgkin–Huxley neuron

The conductance-based model of the action potential: membrane capacitance with
voltage-gated Na⁺ and K⁺ conductances and a passive leak. A step current drives
repetitive spiking; the gating variables show the fast Na⁺ activation (`m`),
its inactivation (`h`), and the slower K⁺ activation (`n`) that repolarises the cell.

![Hodgkin–Huxley dynamics](figures/hh_dynamics.png)

Sweeping the injected current traces the frequency–current relationship, with a
sharp firing onset near rheobase.

![f–I curve](figures/hh_fi_curve.png)

### 2 · Balanced leaky integrate-and-fire network

A sparse, randomly connected network of excitatory and inhibitory LIF neurons in
the balanced regime (Brunel, 2000). Excitation and inhibition cancel on average,
so cells fire **irregularly and asynchronously**, driven by input fluctuations
rather than the mean — the activity statistics seen in cortex at rest.

![LIF raster](figures/lif_raster.png)

### 3 · Wilson–Cowan neural mass

Mean-field dynamics of coupled excitatory and inhibitory populations. For suitable
coupling the fixed point loses stability and the populations settle onto a **limit
cycle** — a minimal model of rhythm generation, shown below in time and in the phase
plane with its nullclines.

![Wilson–Cowan](figures/wilson_cowan.png)

## Install & run

```bash
git clone https://github.com/fatihcx/neural-dynamics.git
cd neural-dynamics
pip install -r requirements.txt

python -m scripts.make_figures     # regenerates every figure in figures/
python tests/test_models.py        # sanity checks
```

## Usage

```python
from neural_dynamics import HodgkinHuxley, LIFNetwork, WilsonCowan

# 1 — spike train under constant drive
t, V, gates = HodgkinHuxley().simulate(I_ext=10.0, t_max=50.0)

# 2 — balanced network statistics
res = LIFNetwork(seed=1).simulate(t_max=1000.0)
print(LIFNetwork.mean_rate(res), "Hz mean")

# 3 — population oscillation
t, E, I = WilsonCowan().simulate(t_max=60.0)
```

## Layout

```
neural_dynamics/
  hodgkin_huxley.py   conductance-based spiking neuron + f–I curve
  lif.py              sparse balanced E/I LIF network (Brunel regime)
  wilson_cowan.py     two-population neural-mass model + nullclines
scripts/
  make_figures.py     reproduces the four figures above
tests/
  test_models.py      spiking, irregularity, and oscillation checks
```

## References

- Hodgkin, A. L., & Huxley, A. F. (1952). A quantitative description of membrane
  current and its application to conduction and excitation in nerve. *J. Physiol.*
- Brunel, N. (2000). Dynamics of sparsely connected networks of excitatory and
  inhibitory spiking neurons. *J. Comput. Neurosci.*
- Wilson, H. R., & Cowan, J. D. (1972). Excitatory and inhibitory interactions in
  localized populations of model neurons. *Biophys. J.*

## License

MIT © 2026 Fatih Çelik
