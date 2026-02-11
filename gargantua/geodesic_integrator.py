"""Hamiltonian geodesic integrator with Numba JIT acceleration.

Integrates null geodesics in Kerr spacetime using an RK4 scheme.
The state per ray is (r, theta, p_r, p_theta) with conserved E = 1
and L_z = lambda (stored externally).  phi is tracked separately
for Doppler shift computation.

The Hamiltonian is  H = 1/2 g^{mu nu} p_mu p_nu = 0  for null rays.
Hamilton's equations:
    dr/dlam     = dH/dp_r     = g^rr p_r
    dtheta/dlam = dH/dp_theta = g^thth p_theta
    dp_r/dlam   = -dH/dr
    dp_theta/dlam = -dH/dtheta
    dphi/dlam   = g^tphi p_t + g^phiphi p_phi
"""

import numpy as np
from numba import njit, prange

from .kerr_metric import metric_contra, metric_derivs


# ------------------------------------------------------------------ #
#  Single-ray RHS                                                     #
# ------------------------------------------------------------------ #

@njit
def geodesic_rhs(r, theta, pr, pth, lam_lz, a):
    """Right-hand side of Hamilton's equations for a single ray.

    Parameters
    ----------
    r, theta, pr, pth : float
        Phase-space coordinates.
    lam_lz : float
        Conserved angular momentum L_z / E  (with E=1, this equals L_z).
    a : float
        Spin parameter.

    Returns
    -------
    dr, dtheta, dpr, dpth, dphi : float
    """
    pt = -1.0           # p_t = -E = -1
    pphi = lam_lz       # p_phi = L_z

    gtt, gtphi, grr, gthth, gphiphi = metric_contra(r, theta, a)

    # Velocities (dq/dlambda = dH/dp)
    dr_dl = grr * pr
    dth_dl = gthth * pth

    # dphi/dlambda for Doppler tracking
    dphi_dl = gtphi * pt + gphiphi * pphi

    # Metric derivatives
    (dgtt_dr, dgtt_dth,
     dgtphi_dr, dgtphi_dth,
     dgrr_dr, dgrr_dth,
     dgthth_dr, dgthth_dth,
     dgphiphi_dr, dgphiphi_dth) = metric_derivs(r, theta, a)

    # Forces (dp/dlambda = -dH/dq)
    # -dH/dr = -1/2 * sum(dg^{mu nu}/dr * p_mu p_nu)
    dpr_dl = -0.5 * (dgtt_dr * pt * pt
                      + 2.0 * dgtphi_dr * pt * pphi
                      + dgrr_dr * pr * pr
                      + dgthth_dr * pth * pth
                      + dgphiphi_dr * pphi * pphi)

    dpth_dl = -0.5 * (dgtt_dth * pt * pt
                       + 2.0 * dgtphi_dth * pt * pphi
                       + dgrr_dth * pr * pr
                       + dgthth_dth * pth * pth
                       + dgphiphi_dth * pphi * pphi)

    return dr_dl, dth_dl, dpr_dl, dpth_dl, dphi_dl


# ------------------------------------------------------------------ #
#  Vectorized RK4 integrator                                          #
# ------------------------------------------------------------------ #

@njit(parallel=True)
def integrate_geodesics(r0, theta0, pr0_arr, pth0_arr, lam_arr,
                        a, r_horizon, r_max,
                        r_isco, r_disk_outer,
                        max_steps, h_base):
    """Integrate all rays in parallel using RK4.

    Parameters
    ----------
    r0 : float
        Initial radial coordinate (same for all rays).
    theta0 : float
        Initial polar angle (same for all rays).
    pr0_arr : 1-D float64 array, shape (N,)
        Initial p_r per ray.
    pth0_arr : 1-D float64 array, shape (N,)
        Initial p_theta per ray.
    lam_arr : 1-D float64 array, shape (N,)
        Conserved L_z per ray.
    a : float
        Black hole spin.
    r_horizon : float
        Event horizon radius (with margin).
    r_max : float
        Escape radius.
    r_isco, r_disk_outer : float
        Disk inner / outer radii.
    max_steps : int
        Maximum integration steps.
    h_base : float
        Base step size.

    Returns
    -------
    status : int8 array, shape (N,)
        0 = escaped, 1 = captured (horizon), 2 = hit disk
    r_disk : float64 array, shape (N,)
        Disk intersection radius (valid only when status==2).
    phi_disk : float64 array, shape (N,)
        Azimuthal angle at disk hit (for Doppler).
    """
    N = pr0_arr.shape[0]
    status = np.zeros(N, dtype=np.int8)     # 0 = escaped
    r_disk_hit = np.zeros(N, dtype=np.float64)
    phi_disk_hit = np.zeros(N, dtype=np.float64)

    for idx in prange(N):
        r = r0
        theta = theta0
        pr = pr0_arr[idx]
        pth = pth0_arr[idx]
        lz = lam_arr[idx]
        phi = 0.0

        # Flag for rays near the prograde/retrograde boundary (lam~0).
        # These need smaller steps throughout their entire trajectory.
        near_lam_zero = abs(lz) < 1.0

        for step in range(max_steps):
            # Adaptive step size: shrink near horizon AND photon sphere
            dist = r - r_horizon
            if dist < 5.0:
                h = h_base * 0.05
            elif dist < 20.0:
                h = h_base * 0.2
            elif r < 6.0:
                # Photon sphere region: need small steps to catch
                # equatorial crossings for orbiting rays
                h = h_base * 0.15
            else:
                h = h_base
            # Also shrink step when theta is near equatorial plane
            # to avoid stepping over the disk
            theta_dist = abs(theta - np.pi / 2.0)
            if theta_dist < 0.1 and r < r_disk_outer * 1.5:
                h = min(h, h_base * 0.1)
            # Shrink step for rays near the lambda=0 boundary where
            # trajectories are extremely sensitive to numerical error.
            if near_lam_zero:
                h = min(h, h_base * 0.15)

            # Clamp theta to avoid coordinate singularity at poles
            if theta < 1e-6:
                theta = 1e-6
            elif theta > np.pi - 1e-6:
                theta = np.pi - 1e-6

            # RK4
            k1r, k1th, k1pr, k1pth, k1phi = geodesic_rhs(r, theta, pr, pth, lz, a)

            r2 = r + 0.5 * h * k1r
            th2 = theta + 0.5 * h * k1th
            pr2 = pr + 0.5 * h * k1pr
            pth2 = pth + 0.5 * h * k1pth
            if th2 < 1e-6:
                th2 = 1e-6
            elif th2 > np.pi - 1e-6:
                th2 = np.pi - 1e-6
            k2r, k2th, k2pr, k2pth, k2phi = geodesic_rhs(r2, th2, pr2, pth2, lz, a)

            r3 = r + 0.5 * h * k2r
            th3 = theta + 0.5 * h * k2th
            pr3 = pr + 0.5 * h * k2pr
            pth3 = pth + 0.5 * h * k2pth
            if th3 < 1e-6:
                th3 = 1e-6
            elif th3 > np.pi - 1e-6:
                th3 = np.pi - 1e-6
            k3r, k3th, k3pr, k3pth, k3phi = geodesic_rhs(r3, th3, pr3, pth3, lz, a)

            r4 = r + h * k3r
            th4 = theta + h * k3th
            pr4 = pr + h * k3pr
            pth4 = pth + h * k3pth
            if th4 < 1e-6:
                th4 = 1e-6
            elif th4 > np.pi - 1e-6:
                th4 = np.pi - 1e-6
            k4r, k4th, k4pr, k4pth, k4phi = geodesic_rhs(r4, th4, pr4, pth4, lz, a)

            r_new = r + (h / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
            theta_new = theta + (h / 6.0) * (k1th + 2.0 * k2th + 2.0 * k3th + k4th)
            pr_new = pr + (h / 6.0) * (k1pr + 2.0 * k2pr + 2.0 * k3pr + k4pr)
            pth_new = pth + (h / 6.0) * (k1pth + 2.0 * k2pth + 2.0 * k3pth + k4pth)
            phi_new = phi + (h / 6.0) * (k1phi + 2.0 * k2phi + 2.0 * k3phi + k4phi)

            # --- Check equatorial plane crossing (disk hit) ---
            # theta crosses pi/2: sign change of (theta - pi/2)
            half_pi = np.pi / 2.0
            cross_old = theta - half_pi
            cross_new = theta_new - half_pi
            if cross_old * cross_new < 0.0:
                # Linear interpolation for crossing point
                frac = cross_old / (cross_old - cross_new)
                r_cross = r + frac * (r_new - r)
                phi_cross = phi + frac * (phi_new - phi)
                if r_isco <= r_cross <= r_disk_outer:
                    status[idx] = 2
                    r_disk_hit[idx] = r_cross
                    phi_disk_hit[idx] = phi_cross
                    break

            r = r_new
            theta = theta_new
            pr = pr_new
            pth = pth_new
            phi = phi_new

            # Clamp theta
            if theta < 1e-6:
                theta = 1e-6
            elif theta > np.pi - 1e-6:
                theta = np.pi - 1e-6

            # --- Termination checks ---
            if r < r_horizon:
                status[idx] = 1   # captured
                break
            if r > r_max:
                status[idx] = 0   # escaped
                break

    return status, r_disk_hit, phi_disk_hit
