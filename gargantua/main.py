"""Main orchestrator for the Gargantua ray tracer.

Usage:
    python -m gargantua.main
"""

import time
import numpy as np

from . import config
from .kerr_metric import isco_radius
from .camera import pixel_grid, conserved_quantities, initial_momenta
from .geodesic_integrator import integrate_geodesics
from .accretion_disk import temperature_profile, redshift_factor, novikov_thorne_flux
from .colormap import build_temperature_lut, temperature_to_rgb
from .renderer import assemble_image, save_image


def main():
    a = config.SPIN
    r_isco = isco_radius(a)
    r_horizon = config.R_HORIZON * config.R_HORIZON_MARGIN

    print("=" * 60)
    print("  Gargantua: Kerr Black Hole Ray Tracer")
    print("=" * 60)
    print(f"  Spin parameter a     = {a}")
    print(f"  Event horizon r+     = {config.R_HORIZON:.4f}")
    print(f"  ISCO radius          = {r_isco:.4f}")
    print(f"  Observer distance    = {config.R_OBS}")
    print(f"  Observer inclination = {config.THETA_OBS} deg")
    print(f"  Field of view        = {config.FOV_DEG} deg")
    print(f"  Resolution           = {config.WIDTH} x {config.HEIGHT}")
    print(f"  Total rays           = {config.WIDTH * config.HEIGHT:,}")
    print("=" * 60)

    # -------------------------------------------------------------- #
    # Step 1: Camera setup                                            #
    # -------------------------------------------------------------- #
    print("\n[1/5] Setting up camera and computing initial conditions...")
    t0 = time.time()

    alpha, beta = pixel_grid()
    lam, eta = conserved_quantities(alpha, beta)
    r0, theta0, pr0, pth0 = initial_momenta(alpha, beta, lam, eta)

    # Flatten for the integrator
    H, W = config.HEIGHT, config.WIDTH
    N = H * W
    pr0_flat = pr0.ravel().astype(np.float64)
    pth0_flat = pth0.ravel().astype(np.float64)
    lam_flat = lam.ravel().astype(np.float64)
    alpha_flat = alpha.ravel()
    beta_flat = beta.ravel()

    print(f"    Done in {time.time() - t0:.1f}s")

    # -------------------------------------------------------------- #
    # Step 2: Geodesic integration                                    #
    # -------------------------------------------------------------- #
    print("\n[2/5] Integrating geodesics (Numba JIT, first call compiles)...")
    t0 = time.time()

    status, r_disk, phi_disk = integrate_geodesics(
        r0, theta0, pr0_flat, pth0_flat, lam_flat,
        a, r_horizon, config.R_MAX,
        r_isco, config.R_DISK_OUTER,
        config.MAX_STEPS, config.STEP_SIZE,
    )

    elapsed = time.time() - t0
    n_escaped = np.sum(status == 0)
    n_captured = np.sum(status == 1)
    n_disk = np.sum(status == 2)
    print(f"    Done in {elapsed:.1f}s")
    print(f"    Escaped:  {n_escaped:>10,}  ({100*n_escaped/N:.1f}%)")
    print(f"    Captured: {n_captured:>10,}  ({100*n_captured/N:.1f}%)")
    print(f"    Disk hit: {n_disk:>10,}  ({100*n_disk/N:.1f}%)")

    # -------------------------------------------------------------- #
    # Step 3: Disk physics                                            #
    # -------------------------------------------------------------- #
    print("\n[3/5] Computing disk temperature and redshift...")
    t0 = time.time()

    disk_mask = status == 2
    disk_r = r_disk[disk_mask]
    disk_phi = phi_disk[disk_mask]
    disk_lam = lam_flat[disk_mask]

    # Temperature from Novikov-Thorne profile
    T_disk = temperature_profile(disk_r, a, config.DISK_PEAK_TEMP)

    # Redshift factor
    g = redshift_factor(disk_r, disk_phi, disk_lam, a)

    # Observed temperature: T_obs = g * T_emit
    T_obs = np.abs(g) * T_disk

    # Intensity: flux profile * g^4
    flux = novikov_thorne_flux(disk_r, a)
    intensity = flux * np.power(np.abs(g), 4.0)

    print(f"    Done in {time.time() - t0:.1f}s")
    print(f"    Redshift range: g = [{g.min():.3f}, {g.max():.3f}]")
    if len(T_obs) > 0:
        print(f"    Observed T range: [{T_obs.min():.0f}, {T_obs.max():.0f}] K")

    # -------------------------------------------------------------- #
    # Step 4: Colormap                                                #
    # -------------------------------------------------------------- #
    print("\n[4/5] Building blackbody color lookup table...")
    t0 = time.time()

    T_table, rgb_table = build_temperature_lut()

    # Map disk temperatures to RGB
    disk_rgb_full = np.zeros((N, 3))
    disk_intensity_full = np.zeros(N)

    if np.sum(disk_mask) > 0:
        disk_colors = temperature_to_rgb(T_obs, T_table, rgb_table)
        disk_rgb_full[disk_mask] = disk_colors
        disk_intensity_full[disk_mask] = intensity

    print(f"    Done in {time.time() - t0:.1f}s")

    # -------------------------------------------------------------- #
    # Step 4b: Supersample center columns to fix vertical seam        #
    # -------------------------------------------------------------- #
    # Rays near alpha=0 (center columns) straddle the lambda=0
    # prograde/retrograde boundary in Kerr spacetime.  The capture
    # threshold is chaotic here, causing sporadic dark pixels.
    # Supersampling averages over the instability.
    print("\n[4b/5] Supersampling center columns...")
    t0_ss = time.time()

    ss_hw = 12  # half-width: supersample ±12 columns from center
    n_sub = 5   # sub-rays per pixel (horizontal jitter)
    cx = W // 2
    c_lo = max(0, cx - ss_hw)
    c_hi = min(W, cx + ss_hw + 1)
    n_cols = c_hi - c_lo

    # Build sub-pixel alpha offsets: spread across the pixel width
    # Pixel spacing in x-coordinate space
    dx = 2.0 / W
    aspect = W / H
    half_fov = config.FOV_RAD / 2.0
    dalpha = dx * half_fov * aspect * config.R_OBS  # alpha per pixel
    sth = np.sin(config.THETA_OBS_RAD)

    # Sub-pixel offsets (centered, excluding exact center)
    sub_offsets = np.linspace(-0.4, 0.4, n_sub) * dalpha

    # For each sub-ray offset, retrace center-band rays and accumulate
    # HDR colors + per-status vote counts to determine dominant outcome.
    center_hdr = np.zeros((H, n_cols, 3), dtype=np.float64)
    # Vote counters: how many sub-rays escaped / captured / hit disk
    votes_escaped = np.zeros((H, n_cols), dtype=np.int32)
    votes_captured = np.zeros((H, n_cols), dtype=np.int32)
    votes_disk = np.zeros((H, n_cols), dtype=np.int32)

    for si, d_alpha in enumerate(sub_offsets):
        # Perturbed alpha for center columns
        alpha_sub = alpha[:, c_lo:c_hi] + d_alpha
        beta_sub = beta[:, c_lo:c_hi]

        # Recompute conserved quantities for perturbed rays
        lam_sub = -alpha_sub * sth
        cth = np.cos(config.THETA_OBS_RAD)
        eta_sub = beta_sub**2 + (alpha_sub**2 - a**2) * cth**2

        # Initial momenta
        _, _, pr0_sub, pth0_sub = initial_momenta(
            alpha_sub, beta_sub, lam_sub, eta_sub)

        # Flatten and trace
        n_sub_rays = H * n_cols
        st_sub, rd_sub, phd_sub = integrate_geodesics(
            r0, theta0,
            pr0_sub.ravel().astype(np.float64),
            pth0_sub.ravel().astype(np.float64),
            lam_sub.ravel().astype(np.float64),
            a, r_horizon, config.R_MAX,
            r_isco, config.R_DISK_OUTER,
            config.MAX_STEPS, config.STEP_SIZE,
        )

        # Tally votes per pixel
        st_2d = st_sub.reshape(H, n_cols)
        votes_escaped += (st_2d == 0).astype(np.int32)
        votes_captured += (st_2d == 1).astype(np.int32)
        votes_disk += (st_2d == 2).astype(np.int32)

        # Compute per-sub-ray HDR color (only for disk-hit rays)
        sub_hdr = np.zeros((n_sub_rays, 3), dtype=np.float64)
        dm = st_sub == 2
        if np.any(dm):
            sr = rd_sub[dm]
            sp = phd_sub[dm]
            sl = lam_sub.ravel()[dm]
            sT = temperature_profile(sr, a, config.DISK_PEAK_TEMP)
            sg = redshift_factor(sr, sp, sl, a)
            sT_obs = np.abs(sg) * sT
            sflux = novikov_thorne_flux(sr, a)
            sintensity = sflux * np.power(np.abs(sg), 4.0)
            scolors = temperature_to_rgb(sT_obs, T_table, rgb_table)
            sub_hdr[dm] = scolors * sintensity[:, np.newaxis] * config.TONE_EXPOSURE

        center_hdr += sub_hdr.reshape(H, n_cols, 3)

    # Average disk HDR across sub-rays that hit the disk
    safe_disk = np.where(votes_disk > 0, votes_disk, 1).astype(np.float64)
    center_hdr /= safe_disk[:, :, np.newaxis]

    # Determine dominant status by majority vote
    center_status = np.zeros((H, n_cols), dtype=np.int8)
    # Default: escaped (0)
    # Override with captured where captured votes win
    center_status = np.where(votes_captured > votes_escaped, 1, 0).astype(np.int8)
    # Override with disk where disk votes are highest
    center_status = np.where(
        (votes_disk >= votes_captured) & (votes_disk >= votes_escaped),
        2, center_status).astype(np.int8)

    center_pixel_data = {
        'c_lo': c_lo,
        'c_hi': c_hi,
        'hdr': center_hdr,
        'status': center_status,
    }
    print(f"    Supersampled {H}x{n_cols} pixels with {n_sub} sub-rays each")
    print(f"    Done in {time.time() - t0_ss:.1f}s")

    # -------------------------------------------------------------- #
    # Step 5: Render image                                            #
    # -------------------------------------------------------------- #
    print("\n[5/5] Assembling and tone-mapping image...")
    t0 = time.time()

    img = assemble_image(status, disk_rgb_full, disk_intensity_full,
                         alpha_flat, beta_flat,
                         center_hdr_override=center_pixel_data)

    output_path = "gargantua_4k.png"
    save_image(img, output_path)

    print(f"    Done in {time.time() - t0:.1f}s")
    print(f"\nComplete! Output: {output_path}")


if __name__ == "__main__":
    main()
