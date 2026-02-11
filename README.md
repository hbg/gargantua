# Gargantua

A physically accurate Kerr black hole ray tracer that renders gravitationally lensed accretion disks.

![Gargantua render](gargantua_4k.png)

Traces null geodesics through Kerr spacetime using a Hamiltonian RK4 integrator with adaptive step sizing. The accretion disk uses a Novikov-Thorne temperature profile with full relativistic redshift (Doppler + gravitational), and colors come from integrating Planck's law against CIE color matching functions.

## Running

```
pip install -r requirements.txt
python generator.py
```

The default render is 1920x1080. For 4K, edit the `WIDTH`/`HEIGHT` in `generator.py` or `gargantua/config.py`.

Expect ~7-10 minutes on a modern machine (the geodesic integrator is Numba JIT-compiled and runs in parallel).

## Physics

- **Spacetime**: Kerr metric with spin a = 0.999 (near-extremal)
- **Geodesics**: Hamiltonian formulation with analytic metric derivatives
- **Disk**: Novikov-Thorne flux profile, ISCO to 20M
- **Color**: Full blackbody spectrum → XYZ → sRGB pipeline
- **Intensity**: g⁴ relativistic beaming (energy shift × photon count × solid angle)
- **Tone mapping**: ACES filmic curve, luminance-preserving
