"""Novikov-Thorne thin accretion disk model.

Computes the radiative flux, temperature profile, and Doppler/
gravitational redshift for a geometrically thin, optically thick
disk in the equatorial plane of a Kerr black hole.
"""

import numpy as np
from scipy import integrate

from .kerr_metric import isco_radius


# ------------------------------------------------------------------ #
#  Keplerian orbit functions                                          #
# ------------------------------------------------------------------ #

def omega_kepler(r, a):
    """Keplerian angular velocity for prograde circular orbits.

    Omega = 1 / (r^{3/2} + a)
    """
    return 1.0 / (r ** 1.5 + a)


def energy_circular(r, a):
    """Specific energy of a circular equatorial orbit.

    E = (1 - 2/r + a/r^{3/2}) / sqrt(1 - 3/r + 2a/r^{3/2})
    """
    x = np.sqrt(r)
    num = 1.0 - 2.0 / r + a / (r * x)
    den = np.sqrt(1.0 - 3.0 / r + 2.0 * a / (r * x))
    return num / den


def lz_circular(r, a):
    """Specific angular momentum of a circular equatorial orbit.

    L = sqrt(r) (1 - 2a/r^{3/2} + a^2/r^2) / sqrt(1 - 3/r + 2a/r^{3/2})
    """
    x = np.sqrt(r)
    num = x * (1.0 - 2.0 * a / (r * x) + a * a / (r * r))
    den = np.sqrt(1.0 - 3.0 / r + 2.0 * a / (r * x))
    return num / den


# ------------------------------------------------------------------ #
#  Novikov-Thorne flux profile                                        #
# ------------------------------------------------------------------ #

def novikov_thorne_flux(r_arr, a):
    """Compute the Page-Thorne radiative flux F(r) for the disk.

    Uses the integral formulation:
        F(r) = -(dOmega/dr) / (4 pi sqrt(-g) (E - Omega L)^2)
               * integral_{r_isco}^{r} (E - Omega L) dL/dr' dr'

    Returns a normalized flux array (same shape as r_arr).
    """
    r_isco = isco_radius(a)

    # Build a fine radial grid for the integral
    r_fine = np.linspace(r_isco, r_arr.max() + 1.0, 5000)

    E_fine = energy_circular(r_fine, a)
    L_fine = lz_circular(r_fine, a)
    Om_fine = omega_kepler(r_fine, a)

    # dL/dr via central differences
    dL_dr = np.gradient(L_fine, r_fine)
    # dE/dr
    dE_dr = np.gradient(E_fine, r_fine)
    # dOmega/dr
    dOm_dr = np.gradient(Om_fine, r_fine)

    # Integrand:  (E - Omega * L) * dL/dr
    integrand = (E_fine - Om_fine * L_fine) * dL_dr

    # Cumulative integral from r_isco
    cum_int = integrate.cumulative_trapezoid(integrand, r_fine, initial=0.0)

    # Flux  F ~ -dOm/dr / ((E - Om*L)^2) * cum_int
    denom = (E_fine - Om_fine * L_fine) ** 2
    # Avoid division by zero at ISCO
    denom = np.where(np.abs(denom) < 1e-30, 1e-30, denom)

    F_fine = -dOm_dr / denom * cum_int

    # Interpolate to requested radii
    F_out = np.interp(r_arr, r_fine, F_fine)

    # Zero out flux inside ISCO
    F_out[r_arr < r_isco] = 0.0

    # Normalize to [0, 1]
    F_max = np.max(F_out)
    if F_max > 0:
        F_out /= F_max

    return F_out


# ------------------------------------------------------------------ #
#  Temperature profile                                                #
# ------------------------------------------------------------------ #

def temperature_profile(r_arr, a, T_peak):
    """Effective temperature T(r) from the flux profile.

    T = T_peak * F(r)^{1/4}

    Parameters
    ----------
    r_arr : ndarray
        Radial coordinates of disk points.
    a : float
        Spin parameter.
    T_peak : float
        Peak temperature in Kelvin.

    Returns
    -------
    T : ndarray
        Temperature array (Kelvin).
    """
    F = novikov_thorne_flux(r_arr, a)
    return T_peak * np.power(np.maximum(F, 0.0), 0.25)


# ------------------------------------------------------------------ #
#  Redshift / blueshift factor                                        #
# ------------------------------------------------------------------ #

def redshift_factor(r_disk, phi_disk, lam_lz, a):
    """Combined Doppler + gravitational redshift factor g.

    g = 1 / (u^t (1 - Omega * lambda))

    where u^t = 1 / sqrt(-g_tt - 2 g_tphi Omega - g_phiphi Omega^2)
    and lambda = L_z / E is the photon's conserved ratio.

    The observed intensity scales as I_obs = g^4 * I_emit.

    Parameters
    ----------
    r_disk : ndarray
        Radial coordinate of disk hit points.
    phi_disk : ndarray
        Azimuthal angle at disk hit (not used in axisymmetric case but
        included for completeness).
    lam_lz : ndarray
        Photon lambda = L_z / E.
    a : float
        Spin parameter.

    Returns
    -------
    g : ndarray
        Redshift factor (g > 1 = blueshift, g < 1 = redshift).
    """
    r = r_disk
    Om = omega_kepler(r, a)

    # Covariant metric components at equatorial plane (theta = pi/2)
    # g_tt = -(1 - 2/r)
    # g_tphi = -2a/r
    # g_phiphi = r^2 + a^2 + 2 a^2 / r  (at theta=pi/2)
    g_tt = -(1.0 - 2.0 / r)
    g_tphi = -2.0 * a / r
    g_phiphi = r * r + a * a + 2.0 * a * a / r

    # u^t for circular orbit
    denom = -g_tt - 2.0 * g_tphi * Om - g_phiphi * Om * Om
    denom = np.maximum(denom, 1e-30)
    u_t = 1.0 / np.sqrt(denom)

    # Photon frequency ratio
    g = 1.0 / (u_t * (1.0 - Om * lam_lz))

    return g
