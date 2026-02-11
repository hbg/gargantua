"""Physical and rendering parameters for the Gargantua ray tracer.

All quantities in geometrized units: G = c = M = 1.
"""

import numpy as np

# ---------- Black hole parameters ----------
SPIN = 0.999               # Kerr spin parameter a/M (near-extremal)

# ---------- Observer parameters ----------
R_OBS = 1000.0             # Observer radial coordinate (r/M)
THETA_OBS = 85.0           # Observer inclination (degrees from pole)
THETA_OBS_RAD = np.radians(THETA_OBS)
FOV_DEG = 2.0              # Field of view (degrees)
FOV_RAD = np.radians(FOV_DEG)

# ---------- Image resolution ----------
WIDTH = 3840               # 4K width
HEIGHT = 2160              # 4K height

# ---------- Integration parameters ----------
MAX_STEPS = 40000          # Maximum RK4 steps per ray
STEP_SIZE = 0.5            # Base affine parameter step
R_MAX = 1500.0             # Escape radius
R_HORIZON_MARGIN = 1.01    # Stop when r < r_+ * this factor

# ---------- Accretion disk ----------
R_DISK_OUTER = 20.0        # Outer disk radius (r/M)
DISK_PEAK_TEMP = 7000.0    # Peak temperature in Kelvin (for normalization)

# ---------- Rendering ----------
TONE_EXPOSURE = 5.0        # Exposure adjustment for tone mapping
STARFIELD_INTENSITY = 0.008 # Background star brightness
STARFIELD_DENSITY = 0.0004  # Fraction of background pixels that are stars

# ---------- Derived quantities ----------
def event_horizon(a: float) -> float:
    """Outer event horizon radius r_+."""
    return 1.0 + np.sqrt(1.0 - a * a)

R_HORIZON = event_horizon(SPIN)
