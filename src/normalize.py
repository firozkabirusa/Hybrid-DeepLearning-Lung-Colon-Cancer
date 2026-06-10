"""
Image normalisation utilities.

Three modes:
  - min_max:    pixel ∈ [0, 1]
  - z_score:    pixel ~ N(0, 1)
  - decimal:    pixel divided by 10^d where d = ceil(log10(max_abs))

Author: Md Firoz Kabir
"""

import math
import numpy as np


def min_max(x: np.ndarray) -> np.ndarray:
    x = x.astype("float32")
    return (x - x.min()) / (x.max() - x.min() + 1e-8)


def z_score(x: np.ndarray) -> np.ndarray:
    x = x.astype("float32")
    return (x - x.mean()) / (x.std() + 1e-8)


def decimal(x: np.ndarray) -> np.ndarray:
    x = x.astype("float32")
    max_abs = np.max(np.abs(x))
    d = math.ceil(math.log10(max_abs + 1.0))
    return x / (10 ** d)


NORMALIZERS = {"min_max": min_max, "z_score": z_score, "decimal": decimal}
