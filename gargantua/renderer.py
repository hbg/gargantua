"""Image assembly, tone mapping, and output.

Takes ray-tracing results and produces the final 4K image with:
- Accretion disk: temperature + redshift -> blackbody color
- Black hole shadow: pure black
- Background: simple gravitationally-lensed starfield
- ACES filmic tone mapping for HDR compression
"""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, distance_transform_edt

from . import config


# ------------------------------------------------------------------ #
#  ACES filmic tone mapping                                           #
# ------------------------------------------------------------------ #

def aces_tonemap(x):
    """ACES filmic tone mapping curve.

    Attempt to approximate cinematic HDR -> LDR conversion.
    x is linear HDR color (can be > 1).
    """
    a = 2.51
    b = 0.03
    c = 2.43
    d = 0.59
    e = 0.14
    return np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)


# ------------------------------------------------------------------ #
#  sRGB gamma                                                         #
# ------------------------------------------------------------------ #

def linear_to_srgb(c):
    """Apply sRGB gamma curve to linear color values in [0, 1]."""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308,
                    12.92 * c,
                    1.055 * np.power(c, 1.0 / 2.4) - 0.055)


# ------------------------------------------------------------------ #
#  Starfield background                                               #
# ------------------------------------------------------------------ #

def _smooth_noise(height, width, scale, rng):
    """Generate smooth 2D noise by upscaling random values."""
    sh = max(2, height // scale)
    sw = max(2, width // scale)
    from scipy.ndimage import zoom
    small = rng.standard_normal((sh, sw))
    return zoom(small, (height / sh, width / sw), order=3)


def generate_starfield(height, width, seed=42):
    """Generate a starfield with gas nebulae and background noise.

    Returns an (H, W, 3) float64 image.
    """
    rng = np.random.default_rng(seed)
    bg = np.zeros((height, width, 3))

    # --- Gas / nebula clouds ---
    # Layered smooth noise at different scales, tinted with warm and cool hues
    nebula = np.zeros((height, width, 3))
    # Large-scale structure (warm amber/brown tint, like dust near the disk)
    n1 = _smooth_noise(height, width, 120, rng)
    n1 = np.clip(n1, 0.0, None)  # keep positive lobes only
    nebula[:, :, 0] += n1 * 0.004
    nebula[:, :, 1] += n1 * 0.002
    nebula[:, :, 2] += n1 * 0.0008
    # Medium-scale wisps (cool blue-purple)
    n2 = _smooth_noise(height, width, 60, rng)
    n2 = np.clip(n2, 0.0, None)
    nebula[:, :, 0] += n2 * 0.0006
    nebula[:, :, 1] += n2 * 0.0008
    nebula[:, :, 2] += n2 * 0.0025
    # Fine detail
    n3 = _smooth_noise(height, width, 25, rng)
    n3 = np.clip(n3, 0.0, None)
    nebula[:, :, 0] += n3 * 0.0012
    nebula[:, :, 1] += n3 * 0.0006
    nebula[:, :, 2] += n3 * 0.0006
    bg += nebula

    # --- Scattered dim background glow ---
    bg += rng.exponential(0.0015, (height, width, 1))

    # --- Stars ---
    density = config.STARFIELD_DENSITY * 3.0  # 3x more stars
    n_stars = int(height * width * density)
    rows = rng.integers(0, height, n_stars)
    cols = rng.integers(0, width, n_stars)
    brightness = np.minimum(
        rng.exponential(config.STARFIELD_INTENSITY, n_stars),
        config.STARFIELD_INTENSITY * 8.0,
    )

    # Color variation: blue-white, white, yellow, orange-red
    colors = np.ones((n_stars, 3))
    temp_type = rng.uniform(0.0, 1.0, n_stars)
    # Blue-white (O/B stars)
    m = temp_type > 0.7
    colors[m, 0] = 0.75;  colors[m, 1] = 0.85;  colors[m, 2] = 1.0
    # Yellow (G/K stars)
    m = (temp_type > 0.3) & (temp_type <= 0.45)
    colors[m, 0] = 1.0;   colors[m, 1] = 0.92;  colors[m, 2] = 0.7
    # Orange-red (M stars)
    m = temp_type <= 0.15
    colors[m, 0] = 1.0;   colors[m, 1] = 0.65;  colors[m, 2] = 0.25

    # Place point stars
    for i in range(n_stars):
        bg[rows[i], cols[i]] += brightness[i] * colors[i]

    # A handful of brighter stars with a 3x3 glow halo
    n_bright = int(n_stars * 0.03)
    bright_idx = rng.choice(n_stars, size=n_bright, replace=False)
    for i in bright_idx:
        r, c = rows[i], cols[i]
        glow = brightness[i] * 0.3 * colors[i]
        for dr in range(-1, 2):
            for dc in range(-1, 2):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < height and 0 <= cc < width:
                    bg[rr, cc] += glow

    # --- Fine background noise (sensor / cosmic noise) ---
    noise_tex = rng.exponential(0.001, (height, width, 1))
    bg += noise_tex

    return np.maximum(bg, 0.0)


# ------------------------------------------------------------------ #
#  Assemble final image                                               #
# ------------------------------------------------------------------ #

def assemble_image(status, disk_rgb, disk_intensity, alpha_flat, beta_flat,
                   center_hdr_override=None):
    """Combine disk, shadow, and starfield into the final image.

    Parameters
    ----------
    status : ndarray, shape (H*W,)
        Ray status: 0=escaped, 1=captured, 2=disk hit.
    disk_rgb : ndarray, shape (H*W, 3)
        Linear RGB from blackbody (only valid for disk pixels).
    disk_intensity : ndarray, shape (H*W,)
        Brightness scaling from g^4 factor.
    alpha_flat : ndarray, shape (H*W,)
        Impact parameter alpha (for starfield mapping).
    beta_flat : ndarray, shape (H*W,)
        Impact parameter beta.

    Returns
    -------
    image : ndarray, shape (H, W, 3), uint8
        Final sRGB image.
    """
    H, W = config.HEIGHT, config.WIDTH
    N = H * W

    # Start with starfield for escaped rays
    starfield = generate_starfield(H, W).reshape(N, 3)

    # Build HDR linear image
    hdr = np.zeros((N, 3), dtype=np.float64)

    # Escaped rays -> starfield
    escaped = status == 0
    hdr[escaped] = starfield[escaped]

    # Captured rays -> black (already zero)

    # Disk rays -> blackbody color * intensity
    disk_mask = status == 2
    intensity = disk_intensity[disk_mask, np.newaxis]
    hdr[disk_mask] = disk_rgb[disk_mask] * intensity * config.TONE_EXPOSURE

    # Reshape to image
    hdr = hdr.reshape(H, W, 3)
    status_2d = status.reshape(H, W)

    # ---- Apply supersampled center-band HDR override ----
    # Replace center-column pixels with properly anti-aliased values
    # computed from multiple sub-rays, eliminating the chaotic seam.
    # Escaped pixels keep the original starfield; only disk and captured
    # pixels are overridden.
    if center_hdr_override is not None:
        c_lo = center_hdr_override['c_lo']
        c_hi = center_hdr_override['c_hi']
        center_hdr = center_hdr_override['hdr']
        center_status = center_hdr_override['status']
        cs = status_2d[:, c_lo:c_hi]
        ch = hdr[:, c_lo:c_hi, :]
        disk_ss = center_status == 2
        cap_ss = center_status == 1
        ch[disk_ss] = center_hdr[disk_ss]
        cs[disk_ss] = 2
        ch[cap_ss] = 0.0
        cs[cap_ss] = 1

    # ---- Remove isolated bright blobs inside the shadow ----
    # Stray disk-hit pixels near the critical impact parameter can appear
    # as small bright spots inside the black hole shadow.  Remove disk
    # pixels that are surrounded predominantly by captured (shadow) pixels.
    disk_2d = (status_2d == 2)
    captured_2d_raw = (status_2d == 1)
    # Use 8-connected neighborhood to count captured neighbors
    padded_cap = np.pad(captured_2d_raw, 1, constant_values=False)
    cap_neighbors = np.zeros((H, W), dtype=np.float64)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if dy == 0 and dx == 0:
                continue
            cap_neighbors += padded_cap[1+dy:H+1+dy, 1+dx:W+1+dx].astype(np.float64)
    # Disk pixels with >= 5 out of 8 captured neighbors are noise
    blob_mask = disk_2d & (cap_neighbors >= 5)
    hdr[blob_mask] = 0.0
    status_2d[blob_mask] = 1  # reclassify as captured
    disk_2d = (status_2d == 2)
    # Second pass: expand cleanup to catch small clusters (2-3 pixel blobs)
    padded_cap2 = np.pad((status_2d == 1), 1, constant_values=False)
    cap_neighbors2 = np.zeros((H, W), dtype=np.float64)
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if dy == 0 and dx == 0:
                continue
            cap_neighbors2 += padded_cap2[1+dy:H+1+dy, 1+dx:W+1+dx].astype(np.float64)
    blob_mask2 = disk_2d & (cap_neighbors2 >= 4)
    hdr[blob_mask2] = 0.0
    status_2d[blob_mask2] = 1
    disk_2d = (status_2d == 2)

    # Fill in photon-ring gaps: non-disk pixels surrounded by disk
    # neighbors get interpolated to avoid dark streaks between
    # winding-number images.  Fully vectorized for speed.
    for _pass in range(4):
        non_disk = ~disk_2d
        if not np.any(non_disk):
            break
        # Padded disk mask for safe neighbor access
        padded = np.pad(disk_2d, 1, constant_values=False)
        padded_hdr = np.pad(hdr, ((1, 1), (1, 1), (0, 0)), constant_values=0.0)
        # Count disk neighbors (4-connected)
        count = (padded[:-2, 1:-1].astype(np.float64) +
                 padded[2:, 1:-1].astype(np.float64) +
                 padded[1:-1, :-2].astype(np.float64) +
                 padded[1:-1, 2:].astype(np.float64))
        # Sum neighbor colors (only disk neighbors contribute)
        neighbor_sum = np.zeros_like(hdr)
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            shifted_mask = padded[1+dy:H+1+dy, 1+dx:W+1+dx]
            shifted_color = padded_hdr[1+dy:H+1+dy, 1+dx:W+1+dx]
            neighbor_sum += shifted_color * shifted_mask[:, :, np.newaxis]
        # Fill pixels with >= 2 disk neighbors
        fill = non_disk & (count >= 2)
        if not np.any(fill):
            break
        safe_count = np.where(count > 0, count, 1.0)
        avg_color = neighbor_sum / safe_count[:, :, np.newaxis]
        hdr[fill] = avg_color[fill]
        disk_2d[fill] = True

    # ---- Soften black hole shadow edges ----
    # Create a smooth transition at the shadow boundary instead of a
    # hard 1-pixel cutoff.  Use a wider transition with a quintic
    # (Perlin) smoothstep for a gentler, more natural falloff.
    captured_2d = (status_2d == 1)
    dist_from_shadow = distance_transform_edt(~captured_2d)
    edge_width = 8.0  # wider transition for softer edges at 4K
    # Smooth alpha: 0 inside shadow, ramps to 1 over edge_width pixels
    shadow_alpha = np.clip(dist_from_shadow / edge_width, 0.0, 1.0)
    # Quintic smoothstep (6t^5 - 15t^4 + 10t^3) — C2-continuous, no
    # visible inflection at the boundary unlike cubic smoothstep.
    t = shadow_alpha
    shadow_alpha = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    # Apply to all pixels near the shadow boundary
    near_edge = (dist_from_shadow > 0) & (dist_from_shadow < edge_width)
    hdr[near_edge] *= shadow_alpha[near_edge, np.newaxis]

    # Luminance-preserving tone mapping: compress dynamic range on
    # luminance only so chromaticity (blue-shift / red-shift) is kept.
    luminance = 0.2126 * hdr[:, :, 0] + 0.7152 * hdr[:, :, 1] + 0.0722 * hdr[:, :, 2]
    lum_mapped = aces_tonemap(luminance)
    # Scale factor per pixel (avoid divide-by-zero)
    safe_lum = np.where(luminance > 1e-10, luminance, 1.0)
    scale = np.where(luminance > 1e-10, lum_mapped / safe_lum, 0.0)
    ldr = hdr * scale[:, :, np.newaxis]
    ldr = np.clip(ldr, 0.0, 1.0)

    # sRGB gamma
    srgb = linear_to_srgb(ldr)

    # ---- Add subtle film grain ----
    rng_grain = np.random.default_rng(seed=7)
    # Luminance-dependent grain: stronger in midtones, weaker in
    # shadows and highlights (mimics real film stock).
    lum_srgb = 0.2126 * srgb[:, :, 0] + 0.7152 * srgb[:, :, 1] + 0.0722 * srgb[:, :, 2]
    grain_strength = 0.03 * (4.0 * lum_srgb * (1.0 - lum_srgb))  # peak at mid-gray
    grain_strength = np.clip(grain_strength, 0.003, 0.03)  # floor so dark areas get some too
    noise = rng_grain.standard_normal((H, W))
    srgb += noise[:, :, np.newaxis] * grain_strength[:, :, np.newaxis]
    srgb = np.clip(srgb, 0.0, 1.0)

    # Convert to uint8
    img_uint8 = (srgb * 255.0).astype(np.uint8)

    return img_uint8


def save_image(img_array, filename="gargantua_4k.png"):
    """Save the image array as a PNG file."""
    img = Image.fromarray(img_array, mode="RGB")
    img.save(filename)
    print(f"Saved {filename} ({img.size[0]}x{img.size[1]})")
