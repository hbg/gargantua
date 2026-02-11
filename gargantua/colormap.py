"""Blackbody spectrum to sRGB color conversion.

Builds a lookup table mapping temperature (Kelvin) to linear RGB,
using Planck's law integrated against the CIE 1931 2-degree
color-matching functions, then converted to sRGB.
"""

import numpy as np


# ------------------------------------------------------------------ #
#  CIE 1931 color matching (analytic Gaussian fit)                    #
# ------------------------------------------------------------------ #

def _cie_x(lam):
    """CIE x-bar approximation (Wyman et al. 2013)."""
    t1 = (lam - 442.0) * (0.0624 if lam < 442.0 else 0.0374)
    t2 = (lam - 599.8) * (0.0264 if lam < 599.8 else 0.0323)
    t3 = (lam - 501.1) * (0.0490 if lam < 501.1 else 0.0382)
    return 0.362 * np.exp(-0.5 * t1 * t1) + \
           1.056 * np.exp(-0.5 * t2 * t2) - \
           0.065 * np.exp(-0.5 * t3 * t3)


def _cie_y(lam):
    """CIE y-bar approximation."""
    t1 = (lam - 568.8) * (0.0213 if lam < 568.8 else 0.0247)
    t2 = (lam - 530.9) * (0.0613 if lam < 530.9 else 0.0322)
    return 0.821 * np.exp(-0.5 * t1 * t1) + \
           0.286 * np.exp(-0.5 * t2 * t2)


def _cie_z(lam):
    """CIE z-bar approximation."""
    t1 = (lam - 437.0) * (0.0845 if lam < 437.0 else 0.0278)
    t2 = (lam - 459.0) * (0.0385 if lam < 459.0 else 0.0725)
    return 1.217 * np.exp(-0.5 * t1 * t1) + \
           0.681 * np.exp(-0.5 * t2 * t2)


def _planck(lam_nm, T):
    """Planck spectral radiance (arbitrary units, wavelength in nm).

    B(lam, T) ~ 1 / (lam^5 * (exp(hc/(lam kT)) - 1))
    """
    lam_m = lam_nm * 1e-9
    hc_over_k = 0.014387768  # m K
    x = hc_over_k / (lam_m * T)
    # Clip to avoid overflow
    x = np.minimum(x, 500.0)
    return 1.0 / (lam_m ** 5 * (np.exp(x) - 1.0))


# ------------------------------------------------------------------ #
#  Build LUT                                                          #
# ------------------------------------------------------------------ #

def build_temperature_lut(T_min=500.0, T_max=5e7, n_temp=4096):
    """Build a lookup table: temperature -> linear sRGB (R, G, B).

    Parameters
    ----------
    T_min, T_max : float
        Temperature range in Kelvin.
    n_temp : int
        Number of entries (log-spaced).

    Returns
    -------
    T_table : ndarray, shape (n_temp,)
        Temperature values.
    rgb_table : ndarray, shape (n_temp, 3)
        Corresponding linear sRGB values, normalized so max = 1.
    """
    T_table = np.geomspace(T_min, T_max, n_temp)
    wavelengths = np.arange(380.0, 781.0, 5.0)  # nm

    # Pre-compute CIE functions
    xbar = np.array([_cie_x(w) for w in wavelengths])
    ybar = np.array([_cie_y(w) for w in wavelengths])
    zbar = np.array([_cie_z(w) for w in wavelengths])

    rgb_table = np.zeros((n_temp, 3))

    for i, T in enumerate(T_table):
        B = _planck(wavelengths, T)

        X = np.trapz(B * xbar, wavelengths)
        Y = np.trapz(B * ybar, wavelengths)
        Z = np.trapz(B * zbar, wavelengths)

        # XYZ -> linear sRGB (D65)
        R = 3.2406 * X - 1.5372 * Y - 0.4986 * Z
        G = -0.9689 * X + 1.8758 * Y + 0.0415 * Z
        Bv = 0.0557 * X - 0.2040 * Y + 1.0570 * Z

        rgb_table[i] = [R, G, Bv]

    # Normalize each temperature entry individually so the LUT
    # represents chromaticity only; brightness comes from g^4.
    rgb_table = np.maximum(rgb_table, 0.0)
    row_max = rgb_table.max(axis=1, keepdims=True)
    row_max = np.where(row_max > 0, row_max, 1.0)
    rgb_table /= row_max

    return T_table, rgb_table


def temperature_to_rgb(T, T_table, rgb_table):
    """Map temperatures to linear RGB using the LUT.

    Parameters
    ----------
    T : ndarray
        Temperatures in Kelvin.
    T_table : ndarray
        LUT temperature axis (must be sorted, log-spaced).
    rgb_table : ndarray, shape (N, 3)
        LUT color values.

    Returns
    -------
    rgb : ndarray, shape (*T.shape, 3)
    """
    # Log-space interpolation
    log_T = np.log(np.maximum(T, T_table[0]))
    log_table = np.log(T_table)

    # Find indices
    idx = np.searchsorted(log_table, log_T) - 1
    idx = np.clip(idx, 0, len(T_table) - 2)

    # Fractional position
    frac = (log_T - log_table[idx]) / (log_table[idx + 1] - log_table[idx])
    frac = np.clip(frac, 0.0, 1.0)

    # Interpolate
    rgb = (1.0 - frac)[..., np.newaxis] * rgb_table[idx] + \
          frac[..., np.newaxis] * rgb_table[idx + 1]

    return rgb
