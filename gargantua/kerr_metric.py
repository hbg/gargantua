"""Kerr spacetime geometry in Boyer-Lindquist coordinates.

Provides contravariant metric components g^{mu nu} and their analytic
partial derivatives with respect to r and theta.  All quantities in
geometrized units (G = c = M = 1).

Coordinates: (t, r, theta, phi).
"""

import numpy as np
from numba import njit


# ------------------------------------------------------------------ #
#  Fundamental metric functions                                       #
# ------------------------------------------------------------------ #

@njit
def sigma(r, theta, a):
    """Sigma = r^2 + a^2 cos^2(theta)."""
    ct = np.cos(theta)
    return r * r + a * a * ct * ct


@njit
def delta(r, a):
    """Delta = r^2 - 2r + a^2."""
    return r * r - 2.0 * r + a * a


@njit
def big_a(r, theta, a):
    """A = (r^2 + a^2)^2 - a^2 Delta sin^2(theta)."""
    r2a2 = r * r + a * a
    st = np.sin(theta)
    return r2a2 * r2a2 - a * a * delta(r, a) * st * st


# ------------------------------------------------------------------ #
#  Contravariant metric components                                    #
# ------------------------------------------------------------------ #

@njit
def metric_contra(r, theta, a):
    """Return (g^tt, g^tphi, g^rr, g^thth, g^phiphi).

    These are the non-zero independent components of the inverse Kerr
    metric in Boyer-Lindquist coordinates.
    """
    sig = sigma(r, theta, a)
    delt = delta(r, a)
    A = big_a(r, theta, a)
    st = np.sin(theta)
    st2 = st * st

    gtt = -A / (sig * delt)
    gtphi = -2.0 * a * r / (sig * delt)
    grr = delt / sig
    gthth = 1.0 / sig
    gphiphi = (delt - a * a * st2) / (sig * delt * st2)

    return gtt, gtphi, grr, gthth, gphiphi


# ------------------------------------------------------------------ #
#  Analytic partial derivatives of contravariant metric               #
# ------------------------------------------------------------------ #

@njit
def metric_derivs(r, theta, a):
    """Partial derivatives of the 5 contravariant metric components.

    Returns (dgtt_dr, dgtt_dth,
             dgtphi_dr, dgtphi_dth,
             dgrr_dr, dgrr_dth,
             dgthth_dr, dgthth_dth,
             dgphiphi_dr, dgphiphi_dth).
    """
    a2 = a * a
    r2 = r * r
    ct = np.cos(theta)
    st = np.sin(theta)
    ct2 = ct * ct
    st2 = st * st

    sig = r2 + a2 * ct2
    delt = r2 - 2.0 * r + a2
    r2a2 = r2 + a2
    A = r2a2 * r2a2 - a2 * delt * st2

    # Derivatives of basic quantities
    dsig_dr = 2.0 * r
    dsig_dth = -2.0 * a2 * ct * st
    ddelt_dr = 2.0 * r - 2.0
    dA_dr = 4.0 * r * r2a2 - a2 * ddelt_dr * st2
    dA_dth = -a2 * delt * 2.0 * st * ct

    # g^tt = -A / (sig * delt)
    sd = sig * delt
    dsd_dr = dsig_dr * delt + sig * ddelt_dr
    dsd_dth = dsig_dth * delt

    dgtt_dr = -(dA_dr * sd - A * dsd_dr) / (sd * sd)
    dgtt_dth = -(dA_dth * sd - A * dsd_dth) / (sd * sd)

    # g^tphi = -2 a r / (sig * delt)
    num_tphi = -2.0 * a * r
    dnum_tphi_dr = -2.0 * a

    dgtphi_dr = (dnum_tphi_dr * sd - num_tphi * dsd_dr) / (sd * sd)
    dgtphi_dth = (-num_tphi * dsd_dth) / (sd * sd)

    # g^rr = delt / sig
    dgrr_dr = (ddelt_dr * sig - delt * dsig_dr) / (sig * sig)
    dgrr_dth = (-delt * dsig_dth) / (sig * sig)

    # g^thth = 1 / sig
    dgthth_dr = -dsig_dr / (sig * sig)
    dgthth_dth = -dsig_dth / (sig * sig)

    # g^phiphi = (delt - a^2 sin^2(theta)) / (sig * delt * sin^2(theta))
    num_pp = delt - a2 * st2
    dnum_pp_dr = ddelt_dr
    dnum_pp_dth = -a2 * 2.0 * st * ct

    den_pp = sig * delt * st2
    dden_pp_dr = (dsig_dr * delt + sig * ddelt_dr) * st2
    dden_pp_dth = dsig_dth * delt * st2 + sig * delt * 2.0 * st * ct

    dgphiphi_dr = (dnum_pp_dr * den_pp - num_pp * dden_pp_dr) / (den_pp * den_pp)
    dgphiphi_dth = (dnum_pp_dth * den_pp - num_pp * dden_pp_dth) / (den_pp * den_pp)

    return (dgtt_dr, dgtt_dth,
            dgtphi_dr, dgtphi_dth,
            dgrr_dr, dgrr_dth,
            dgthth_dr, dgthth_dth,
            dgphiphi_dr, dgphiphi_dth)


# ------------------------------------------------------------------ #
#  ISCO radius (prograde, Bardeen-Press-Teukolsky)                    #
# ------------------------------------------------------------------ #

def isco_radius(a):
    """Innermost stable circular orbit for prograde orbits.

    Bardeen, Press & Teukolsky (1972) formula.
    """
    z1 = 1.0 + (1.0 - a * a) ** (1.0 / 3.0) * (
        (1.0 + a) ** (1.0 / 3.0) + (1.0 - a) ** (1.0 / 3.0)
    )
    z2 = np.sqrt(3.0 * a * a + z1 * z1)
    # Prograde: minus sign
    return 3.0 + z2 - np.sqrt((3.0 - z1) * (3.0 + z1 + 2.0 * z2))
