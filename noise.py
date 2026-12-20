import numpy as np
import pandas as pd

def add_noise(X, sigma, seed=None):
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0, scale=sigma, size=X.shape)
    return np.clip(X + noise, 0, 1)

