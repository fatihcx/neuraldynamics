"""neural-dynamics — compact, classical models of neural computation:
Hodgkin–Huxley spiking, a balanced LIF network, and Wilson–Cowan dynamics."""
from .hodgkin_huxley import HodgkinHuxley
from .lif import LIFNetwork
from .wilson_cowan import WilsonCowan

__all__ = ["HodgkinHuxley", "LIFNetwork", "WilsonCowan"]
