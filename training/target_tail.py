"""The far tail of the training targets, compressed (training.target_tail; docs/tempered_training.md).

A depth d = best - y beyond `scale` becomes scale * (1 + ln(d / scale)): continuous with a continuous first
derivative at d = scale, monotonic, and the identity within `scale` of the best. The training set keeps the true
values; only the arrays a tempered-loop training sees are compressed, so that a few catastrophic points of a wide box
no longer set the network's output scale. `expand` is the inverse, for comparing a network trained on compressed
targets with true values.
"""
import numpy as np


def tail_scale(setting, temperature, ndim):
    """D' of training.target_tail: the setting in units of temperature x ndim / 2 (None: no compression)."""
    return None if setting is None else float(setting) * float(temperature) * int(ndim) / 2.0


def compress(targets, best, scale):
    """Targets with depths beyond `scale` below `best` compressed; the same shape and dtype."""
    y = np.asarray(targets)
    d = best - y.astype(float)
    far = d > scale
    out = y.copy()                        # the values within `scale` of the best stay bit for bit
    out[far] = best - scale * (1.0 + np.log(d[far] / scale))
    return out


def expand(values, best, scale):
    """The inverse of compress, for network outputs."""
    v = np.asarray(values, dtype=float)
    d = best - v
    far = d > scale
    out = v.copy()
    out[far] = best - scale * np.exp(np.minimum(d[far] / scale - 1.0, 700.0))
    return out
