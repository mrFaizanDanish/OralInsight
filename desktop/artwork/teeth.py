"""Builds the 3D teeth of the logo and of the start page as meshes (needs scikit-image).

    python teeth.py OUT_FOLDER

Every tooth is a formula: the cross-section from neck to biting edge, cut off by a chewing surface in which each cusp is a
rounded cone, so that the grooves arise where two cones meet. Units are millimetres; y points up, z to the cheek or lip.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

# half width, half depth, height, roundness of the outline, steepness of the cusps, cusps (x, z, height), depth left at the edge
SHAPES = {
    "central": (2.75, 2.9, 9.0, 2.3, 0.0, [], 0.20), "lateral": (2.95, 3.1, 9.2, 2.3, 0.0, [], 0.20),
    "canine": (3.5, 3.8, 10.6, 2.2, 0.62, [(0, 0.9, 10.6)], 0.42),
    "premolar1": (3.6, 3.9, 8.8, 2.4, 0.72, [(0, 1.5, 8.8), (0, -2.0, 6.6)], 1.0),
    "premolar2": (3.7, 4.2, 8.2, 2.5, 0.66, [(0, 1.8, 8.2), (-1.5, -2.1, 7.2), (1.5, -2.1, 7.1)], 1.0),
    "molar1": (5.7, 5.2, 7.8, 2.9, 0.60, [(-3.1, 2.5, 7.8), (0.6, 2.9, 7.7), (3.7, 2.0, 7.1), (-2.8, -2.5, 7.9), (2.3, -2.6, 7.7)], 1.0),
    "molar2": (5.4, 5.0, 7.3, 2.9, 0.60, [(-2.6, 2.4, 7.3), (2.5, 2.4, 7.2), (-2.5, -2.4, 7.3), (2.4, -2.4, 7.2)], 1.0),
}
FDI = [47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37]
KIND = {1: "central", 2: "lateral", 3: "canine", 4: "premolar1", 5: "premolar2", 6: "molar1", 7: "molar2"}


def soft_max(a, b, k):
    h = np.clip(k - np.abs(a - b), 0, None) / k
    return np.maximum(a, b) + h * h * h * k / 6


def soft_min(a, b, k):
    return -soft_max(-a, -b, k)


def crown(x, y, z, kind):
    a, b, height, n, steep, cusps, edge = SHAPES[kind]
    t = np.clip(y / height, -0.6, 1.1)
    front = kind in ("central", "lateral", "canine")
    if front:
        wide = a * (0.70 + 0.30 * np.clip(t, 0, 1) ** 0.75) - 0.25 * a * np.clip(-t, 0, 1)
        deep = b * (1 - (1 - edge) * np.clip(t, 0, 1) ** 1.15) - 0.15 * b * np.clip(-t, 0, 1)
        middle = 0.10 * b - 0.55 * b * np.clip(t, 0, 1) ** 2 * 0.5 + 0.16 * b * np.sin(np.pi * np.clip(t, 0, 1))
        deep = np.maximum(deep, 0.55)
    else:
        bulge = np.sin(np.pi * np.clip((t + 0.28) / 1.22, 0, 1))
        wide, deep, middle = a * (0.74 + 0.27 * bulge), b * (0.76 + 0.26 * bulge), 0.0
        # the grooves run over the edge and a little way down the cheek side
        deep = deep * (1 - 0.055 * np.exp(-((x - 0.25 * a * (kind == "molar1") * -1) / 0.9) ** 2) * np.clip(t * 1.6 - 0.5, 0, 1) * (len(cusps) > 3))
    side = ((np.abs(x) / wide) ** n + (np.abs(z - middle) / deep) ** n + 1e-9) ** (1 / n) - 1
    side = side * np.minimum(wide, deep)
    if cusps:
        top = None
        for cx, cz, high in cusps:
            cone = high - steep * (np.sqrt((x - cx) ** 2 + (z - cz - middle) ** 2 + 0.9) - 0.95)
            top = cone if top is None else soft_max(top, cone, 0.55)
        if front:
            top = soft_max(top, np.full_like(x, height - 2.6) - 0.10 * np.abs(x), 0.8)
    else:
        top = height - 0.035 * x ** 2 - 0.02 * np.cos(x * 3.4)
    return soft_max(side, (y - top) * 0.86, 0.75 if front else 1.5)


def root(x, y, z, path, radii, flat=1.0):
    """A tapering, curved root along a quadratic curve through three points."""
    p, best = np.stack([x, y, z], -1), None
    for t in np.linspace(0, 1, 160):
        c = (1 - t) ** 2 * np.array(path[0]) + 2 * t * (1 - t) * np.array(path[1]) + t * t * np.array(path[2])
        r = radii[0] + (radii[1] - radii[0]) * t ** 0.85
        d = np.sqrt((p[..., 0] - c[0]) ** 2 + (p[..., 1] - c[1]) ** 2 + ((p[..., 2] - c[2]) / flat) ** 2) - r
        best = d if best is None else np.minimum(best, d)
    return best


def grid(low, high, step):
    axes = [np.arange(a, b + step, step, dtype=np.float32) for a, b in zip(low, high)]
    return np.meshgrid(*axes, indexing="ij")


def mesh(values, low, step):
    points, faces, _, _ = marching_cubes(values, 0, spacing=(step,) * 3)
    return points + np.array(low), faces[:, ::-1]


def save(path, points, faces):
    np.savez(path, points=points.astype(np.float32), faces=faces.astype(np.int32))


def logo_tooth(out):
    """A molar with two roots, shorter than in nature so that it stays clear in a small icon."""
    low, high, step = (-8.5, -15.5, -7.5), (8.5, 9.6, 7.5), 0.10
    x, y, z = grid(low, high, step)
    d = soft_max(crown(x, y, z, "molar2"), -(y + 0.6), 2.6)                    # the crown ends at the neck
    for s in (-1, 1):
        d = soft_min(d, root(x, y, z, ((s * 2.0, 0.6, 0), (s * 4.7, -4.6, 0), (s * 3.3, -8.8, 0)), (3.15, 0.95), 1.25), 1.5)
    save(out / "logo.npz", *mesh(d, low, step))


def curve():
    """The dental arch seen from above: points (x, z) and the length along them, from tooth 47 to tooth 37."""
    angle = np.linspace(-np.pi / 2 * 1.02, np.pi / 2 * 1.02, 4001)
    x, z = 25.5 * np.sin(angle), 44 * np.abs(np.cos(angle)) ** 0.95 * np.sign(np.cos(angle))
    length = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(z)))])
    return x, z, length - length[-1] / 2


def arch(out):
    x, z, length = curve()
    widths = [2 * SHAPES[KIND[f % 10]][0] * 0.975 for f in FDI]
    borders = np.concatenate([[0], np.cumsum(widths)]) - sum(widths) / 2
    places = {}
    for kind, (a, b, height, *_) in SHAPES.items():
        low, high, step = (-a - 1.5, -5.0, -b - 2), (a + 1.5, height + 1.2, b + 2), 0.075
        save(out / f"{kind}.npz", *mesh(crown(*grid(low, high, step), kind), low, step))
    for fdi, start, end in zip(FDI, borders, borders[1:]):
        middle = (start + end) / 2
        px, pz = np.interp(middle, length, x), np.interp(middle, length, z)
        ax, az = np.interp(middle + 1, length, x) - np.interp(middle - 1, length, x), np.interp(middle + 1, length, z) - np.interp(middle - 1, length, z)
        places[fdi] = {"kind": KIND[fdi % 10], "at": [float(px), float(pz)], "along": [float(ax), float(az)], "mirrored": fdi < 40}
    (out / "places.json").write_text(json.dumps(places))

    # the gum: a ridge along the arch, a little higher between two teeth
    low, high, step = (-37, -15, -9), (37, 4.2, 55), 0.30
    gx, gy, gz = grid(low, high, step)
    plan_x, plan_z = gx[:, 0, :], gz[:, 0, :]
    best, at = np.full(plan_x.shape, 1e9, np.float32), np.zeros(plan_x.shape, np.float32)
    for i in range(0, len(x), 12):
        d = np.hypot(plan_x - x[i], plan_z - z[i])
        at, best = np.where(d < best, length[i], at), np.minimum(d, best)
    gap = np.min([np.abs(at - b) for b in borders], axis=0)
    thick = 6.6 + 1.6 * np.clip((np.abs(at) - 18) / 20, 0, 1)
    top = 0.1 + 1.7 * np.exp(-(gap / 1.7) ** 2)
    missing = [(borders[i], borders[i + 1]) for i, f in enumerate(FDI) if f == 46][0]        # healed gum where a tooth is missing
    inside = np.clip(np.minimum(at - missing[0], missing[1] - at) / 1.4 + 0.5, 0, 1)
    top, thick = gaussian_filter(top * (1 - inside) + 0.7 * inside, 4), gaussian_filter(thick, 6)
    across = best[:, None, :] / thick[:, None, :]
    up = (gy - top[:, None, :] + 8.0) / 8.0
    d = (np.sqrt(across ** 2 + np.clip(up, 0, None) ** 2) - 1) * 6.5
    d = soft_max(d, -(gy + 12.5), 2.5)
    points, faces = mesh(gaussian_filter(d, 1.5), low, step)
    save(out / "gum.npz", points, faces)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    logo_tooth(folder)
    arch(folder)
    print(*(f"{p.name} {p.stat().st_size / 1e6:.1f} MB" for p in sorted(folder.iterdir())), sep="\n")
