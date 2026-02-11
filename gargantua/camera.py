"""Observer camera and pixel-to-ray mapping.

Converts each pixel (i, j) to a photon with well-defined conserved
quantities (E, L_z, Q) and initial covariant momenta in
Boyer-Lindquist coordinates.
"""

import numpy as np
from numba import njit

from . import config
from .kerr_metric import sigma, delta, metric_contra


def pixel_grid():
    """Build the (alpha, beta) impact-parameter grid for the full image.

    Returns
    -------
    alpha : ndarray, shape (H, W)
        Horizontal celestial coordinate.
    beta : ndarray, shape (H, W)
        Vertical celestial coordinate.
    """
    W, H = config.WIDTH, config.HEIGHT
    # Pixel centres in [-1, 1], offset by half a pixel so no ray lands
    # exactly at alpha=0 (the numerically sensitive lam=0 boundary).
    aspect = W / H
    half_px = 1.0 / W
    x = np.linspace(-1.0 + half_px, 1.0 - half_px, W)
    half_py = 1.0 / H
    y = np.linspace(-1.0 + half_py, 1.0 - half_py, H)
    xx, yy = np.meshgrid(x, y)
    # Scale to angular FOV
    half_fov = config.FOV_RAD / 2.0
    alpha = -xx * half_fov * aspect * config.R_OBS   # sign: right-handed sky
    beta = -yy * half_fov * config.R_OBS
    return alpha, beta


def conserved_quantities(alpha, beta):
    """Compute conserved (E, L_z, Q) from impact parameters.

    Parameters
    ----------
    alpha, beta : ndarray
        Bardeen celestial coordinates (already scaled by r_obs).

    Returns
    -------
    lam : ndarray   (lambda = L_z / E)
    eta : ndarray   (eta = Q / E^2)
    """
    a = config.SPIN
    sth = np.sin(config.THETA_OBS_RAD)
    cth = np.cos(config.THETA_OBS_RAD)

    lam = -alpha * sth                            # lambda = L_z / E
    eta = beta * beta + (alpha * alpha - a * a) * cth * cth   # Carter constant / E^2
    return lam, eta


def initial_momenta(alpha, beta, lam, eta):
    """Compute per-ray initial state arrays for the integrator.

    We set E = 1 so p_t = -1.  Covariant momenta p_r and p_theta are
    derived from the null condition H = 0.

    Returns
    -------
    r0, theta0 : float
    pr0, ptheta0 : ndarray, shape (H, W)
    """
    a = config.SPIN
    r0 = config.R_OBS
    theta0 = config.THETA_OBS_RAD

    sig = r0 * r0 + a * a * np.cos(theta0) ** 2
    delt = r0 * r0 - 2.0 * r0 + a * a
    r2a2 = r0 * r0 + a * a

    # Radial effective potential  R(r) = (r^2+a^2 - a lam)^2 - delt*(eta + (lam-a)^2)
    # p_r = sqrt(R) / delt  (with sign: photon moving inward -> negative)
    R_val = (r2a2 - a * lam) ** 2 - delt * (eta + (lam - a) ** 2)
    R_val = np.maximum(R_val, 0.0)
    pr0 = -np.sqrt(R_val) / delt   # negative: inward-directed

    # Theta effective potential  Theta = eta + a^2 cos^2 - lam^2 cot^2
    cth = np.cos(theta0)
    sth = np.sin(theta0)
    Theta_val = eta + a * a * cth * cth - lam * lam * (cth * cth / (sth * sth))
    Theta_val = np.maximum(Theta_val, 0.0)
    # Sign: if observer above midplane (theta < pi/2), photon directed toward midplane -> positive p_theta
    sign_pth = np.where(beta <= 0.0, 1.0, -1.0)
    ptheta0 = sign_pth * np.sqrt(Theta_val)

    return r0, theta0, pr0, ptheta0
