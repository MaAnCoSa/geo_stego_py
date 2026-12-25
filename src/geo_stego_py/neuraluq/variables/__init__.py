"""Package for variables module."""

__all__ = [
    #"Variable",
    "_Trainable",  # geo_stego_py change: re-enabled for the deterministic PINN
    "_Samplable",
    #"_Variational",
    "fnn",
    #"pfnn",
    #"const",
    #"pconst",
]

# geo_stego_py change: _Trainable re-enabled for the deterministic PINN.
from .variables import _Samplable, _Trainable #Variable, _Samplable, _Variational

from . import fnn
#from . import pfnn
#from . import const
#from . import pconst
