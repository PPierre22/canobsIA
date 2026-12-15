"""Sliding-window helpers: tile origins and blending windows."""
import numpy as np


def starts(length, size, stride):
    """
    Origins (pixels) of tiles of `size` with step `stride` covering [0, length).

    The last tile is aligned on the stride grid and may go past the end of the image (it is padded), so that every
    tile origin stays a multiple of `stride` and every token falls exactly on the output grid.
    """
    if stride <= 0 or size <= 0:
        raise ValueError("size and stride must be > 0")
    out = list(range(0, max(length - size, 0) + 1, stride))
    if out[-1] + size < length:
        out.append(out[-1] + stride)
        while out[-1] + size < length:
            out.append(out[-1] + stride)
    return out


def gaussian_window(grid_size=37, sigma_frac=0.5):
    """2-D Gaussian window (max 1 at the centre) used to blend overlapping tiles (same formula as DL_pheno)."""
    coords = np.arange(grid_size) - (grid_size - 1) / 2.0
    sigma = sigma_frac * (grid_size / 2.0)
    g1d = np.exp(-(coords ** 2) / (2 * sigma ** 2))
    return np.outer(g1d, g1d).astype(np.float32)
