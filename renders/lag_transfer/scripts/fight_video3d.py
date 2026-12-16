"""
3D video of one recorded BVR fight (fight_record60.py), drawn with a small software renderer on matplotlib's 2D canvas:
perspective cameras, Lambert + specular shading, painter's depth sort, sky/ground/clouds, smoke.

Every frame comes from the 1/60 s record, so attitude jitter, control-surface motion and the flight controller's
stick commands are shown as they were simulated (no smoothing of the aircraft; only the cameras are smoothed).

Panels (1920x1080, 60 fps):
    main      chase camera behind the red aircraft (the policy). The camera follows the smoothed flight path with the
              horizon level, so roll/pitch jitter shows as the aircraft moving against the horizon. True scale:
              stabilators, flaperons, rudder and leading-edge flaps move with the recorded surface positions;
              afterburner flame from the recorded thrust; vapour from the wingtips above 4 g.
    overview  orbiting camera over the whole fight; models enlarged, altitude exaggerated (stated in the panel)
    info      both aircraft and the missiles: speed, altitude, g, AoA, policy decision, missile range
    charts    last 8 s of the red aircraft at 60 Hz: attitude, body rates, AoA/sideslip, load factor, surfaces, stick

Behaviour-tree records (fight_record60.py with scripted_pilot: bt; 2026-12-10, overnight_1210 WORKLOG section 21):
the info panel shows each aircraft's active tree leaf and the option it commanded, and whether it is warned of a missile
(and how far it is); the last chart becomes the leaf timeline of both aircraft over the whole fight (launches marked);
the traits each pilot drew are written under the overview.

Time: by default the playback speed changes with the situation (x4 while nothing happens, slowing to x0.1 as an
enemy missile closes in); the factor is shown on screen. --realtime plays at x1 throughout.

usage:
    python fight_video3d.py <rec60 .npz> --fight 25 [--t0 0 --t1 1e9] [--realtime] [--workers 22]
    python fight_video3d.py <rec60 .npz> --fight 25 --still 93.5     # one PNG at that sim time (for checking)
output: renders/lag_transfer/video3d/fight<k>_<tag>.mp4 (an existing file is never overwritten: a suffix is added)
"""
import argparse
import math
import multiprocessing as mproc
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import subprocess
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection, LineCollection  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
import imageio_ffmpeg  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(HERE), 'video3d')
FT = 0.3048
KT = 1.68781            # ft/s per knot
W_PX, H_PX, FPS = 1920, 1080, 60
SUN = np.array([math.cos(math.radians(42)) * math.cos(math.radians(140)),
                math.cos(math.radians(42)) * math.sin(math.radians(140)), -math.sin(math.radians(42))])  # NED, to sun
UP = np.array([0.0, 0.0, -1.0])
DOWN = np.array([0.0, 0.0, 1.0])
BG = '#0e1117'
TXT = '#e6e8eb'
TXT2 = '#9aa3ad'
RED, BLUE, MSL = '#ff5a4f', '#4ea3ff', '#ffb347'
HAZE = np.array(to_rgb('#b9c8d6'))
GHOST = '#3ee6ff'


# ====================================================================== geometry
class Part:
    """Quads (triangles repeat a vertex) in body axes (x forward, y right, z down). closed: faces are wound outward
    and back faces are dropped; otherwise both sides are drawn. hinge = (point, axis, key, sign): the part turns
    about that axis by sign * control[key] degrees."""

    def __init__(self, V, F, color, closed=True, hinge=None, spec=0.25, emissive=False, alpha=1.0, tag=None):
        self.V = np.asarray(V, float)
        self.F = np.asarray(F, int)
        c = np.asarray(color, float)
        self.C = np.repeat(c[None], len(self.F), 0) if c.ndim == 1 else c
        self.closed, self.hinge, self.spec, self.emissive, self.alpha, self.tag = closed, hinge, spec, emissive, alpha, tag


def _orient(V, F, refs):
    """Wind each face so its normal points away from its reference point."""
    P = V[F]
    n = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])
    out = (n * (P.mean(1) - refs)).sum(1) < 0
    F = F.copy()
    F[out] = F[out][:, ::-1]
    return F


def loft(sections, nseg, color, a0=0.0, a1=2 * math.pi, closed=True, cap_front=None, cap_back=None, spec=0.25, **kw):
    """Surface through cross-sections (x, half-width, half-height up, half-height down, z centre, exponent)."""
    full = abs(a1 - a0 - 2 * math.pi) < 1e-9
    na = nseg if full else nseg + 1
    ang = np.linspace(a0, a1, na, endpoint=not full)
    V, F, refs = [], [], []
    for (x, w, ht, hb, zc, e) in sections:
        c, s = np.cos(ang), np.sin(ang)
        y = w * np.sign(c) * np.abs(c) ** (2 / e)
        z = zc - np.where(s > 0, ht, hb) * np.sign(s) * np.abs(s) ** (2 / e)
        V += [(x, yy, zz) for yy, zz in zip(y, z)]
    for i in range(len(sections) - 1):
        xm = (sections[i][0] + sections[i + 1][0]) / 2
        zm = (sections[i][4] + sections[i + 1][4]) / 2
        for j in range(na if full else na - 1):
            j1 = (j + 1) % na
            F.append((i * na + j, i * na + j1, (i + 1) * na + j1, (i + 1) * na + j))
            refs.append((xm, 0.0, zm))
    V, F, refs = np.array(V), np.array(F), np.array(refs)
    F = _orient(V, F, refs)
    parts = [Part(V, F, color, closed=closed, spec=spec, **kw)]
    for cap, idx, sign in ((cap_front, 0, 1), (cap_back, len(sections) - 1, -1)):
        if cap is None:
            continue
        x, w, ht, hb, zc, e = sections[idx]
        ring = V[idx * na:(idx + 1) * na]
        cen = np.array([[x, 0.0, zc]])
        Vc = np.vstack([cen, ring])
        Fc = np.array([(0, 0, 1 + j, 1 + (j + 1) % na) for j in range(na)])
        Fc = _orient(Vc, Fc, np.tile([[x - sign, 0.0, zc]], (len(Fc), 1)))
        parts.append(Part(Vc, Fc, cap if not isinstance(cap, dict) else cap['color'], closed=True,
                          spec=0.05, **({} if not isinstance(cap, dict) else {k: v for k, v in cap.items() if k != 'color'})))
    return parts


def plate(outline_rows, color, hinge=None, spec=0.2, **kw):
    """Double-sided surface from rows of points (each row a list of 3D points, rows of equal length)."""
    rows = np.asarray(outline_rows, float)
    nr, nc = rows.shape[:2]
    V = rows.reshape(-1, 3)
    F = [(i * nc + j, i * nc + j + 1, (i + 1) * nc + j + 1, (i + 1) * nc + j) for i in range(nr - 1) for j in range(nc - 1)]
    return Part(V, F, color, closed=False, hinge=hinge, spec=spec, **kw)


def mirror(part, hinge_key=None, hinge_sign=None):
    V = part.V * np.array([1, -1, 1])
    F = part.F[:, ::-1]
    hinge = None
    if part.hinge is not None:
        pt, ax, key, sign = part.hinge
        ax = np.asarray(ax) * np.array([1, -1, 1])
        if ax[1] < 0:
            ax = -ax
        hinge = (np.asarray(pt) * np.array([1, -1, 1]), ax, hinge_key or key, sign if hinge_sign is None else hinge_sign)
    return Part(V, F, part.C, part.closed, hinge, part.spec, part.emissive, part.alpha, part.tag)


def rgb(h):
    return np.array(to_rgb(h))


def f16_model(team_color, under_wing_missiles=0):
    """F-16C-like model, about 15 m long, 9.6 m span. Origin near the centre of gravity."""
    top, low, dark = rgb('#8e969e'), rgb('#a7aeb5'), rgb('#5d636a')
    parts = []
    # fuselage: (x, half width, half height up, half height down, z centre, exponent)
    fus = [(8.30, 0.001, 0.001, 0.001, 0.12, 2), (7.95, 0.17, 0.17, 0.17, 0.11, 2), (7.40, 0.32, 0.33, 0.31, 0.09, 2),
           (6.60, 0.46, 0.48, 0.44, 0.06, 2.1), (5.70, 0.57, 0.62, 0.52, 0.03, 2.2), (4.80, 0.65, 0.72, 0.57, 0.01, 2.4),
           (3.80, 0.72, 0.80, 0.60, 0.0, 2.6), (2.80, 0.80, 0.82, 0.63, 0.0, 2.8), (1.80, 0.86, 0.80, 0.66, 0.0, 3.0),
           (0.60, 0.89, 0.74, 0.70, 0.0, 3.0), (-0.80, 0.90, 0.70, 0.71, 0.0, 3.0), (-2.20, 0.88, 0.66, 0.68, 0.0, 3.0),
           (-3.50, 0.82, 0.62, 0.62, 0.0, 2.8), (-4.60, 0.72, 0.58, 0.57, 0.0, 2.5), (-5.50, 0.62, 0.55, 0.55, 0.0, 2.2),
           (-6.10, 0.57, 0.53, 0.53, 0.0, 2.0)]
    fp = loft(fus, 32, top)[0]
    zc_face = fp.V[fp.F].mean(1)[:, 2]
    fp.C = np.where((zc_face > 0.05)[:, None], low, top)        # lighter underside
    nose = fp.V[fp.F].mean(1)[:, 0] > 6.9
    fp.C[nose] = rgb('#7d848b')                                  # radome a shade darker
    parts.append(fp)
    # canopy: tinted bubble on top
    xs = np.linspace(5.35, 1.55, 12)
    u = (5.35 - xs) / (5.35 - 1.55)
    top_z = lambda x: np.interp(-x, [-s[0] for s in fus], [s[4] - s[2] for s in fus])
    can = [(x, 0.43 * math.sin(math.pi * min(max(uu, 0.0), 1.0)) ** 0.45 + 1e-3,
            0.60 * math.sin(math.pi * min(max(uu * 0.85 + 0.08, 0.0), 1.0)) ** 0.7 + 1e-3, 0.01,
            top_z(x) + 0.12, 2.0) for x, uu in zip(xs, u)]
    cp = loft(can, 18, rgb('#4c4430'), a0=0.0, a1=math.pi, spec=0.9)[0]
    parts.append(cp)
    # canopy frame (bow at about x = 3.3)
    parts += loft([(3.36, 0.45, 0.73, 0.01, top_z(3.33) + 0.12, 2.0), (3.26, 0.45, 0.73, 0.01, top_z(3.28) + 0.12, 2.0)],
                  18, rgb('#3a3d41'), a0=0.0, a1=math.pi, spec=0.1)
    # chin intake with a dark mouth
    intake = [(3.15, 0.50, 0.33, 0.33, 0.98, 3.0), (2.40, 0.54, 0.36, 0.36, 1.00, 3.0), (1.20, 0.56, 0.34, 0.34, 0.96, 3.0),
              (0.00, 0.54, 0.30, 0.28, 0.88, 3.0), (-1.40, 0.42, 0.16, 0.16, 0.78, 2.5)]
    parts += loft(intake, 24, low, cap_front=rgb('#101317'))
    # nozzle: darker petals
    noz = [(-6.05, 0.57, 0.57, 0.57, 0.0, 2), (-6.55, 0.53, 0.53, 0.53, 0.0, 2), (-6.95, 0.47, 0.47, 0.47, 0.0, 2)]
    nz_parts = loft(noz, 32, rgb('#55524d'), cap_back=rgb('#1d1712'), spec=0.5)
    nz_parts[0].C[::2] = rgb('#45423e')
    parts += nz_parts

    # wing (right; left mirrored). leading edge 40 deg sweep, straight trailing edge
    zw = 0.10
    LE = lambda y: 1.84 - y * math.tan(math.radians(40))
    TE = -3.20
    lefc = lambda y: 0.55 - (y - 1.40) / (4.45 - 1.40) * 0.28
    flap_hinge = TE + 0.78
    st = [0.86, 0.95, 1.40, 2.0, 2.6, 3.0, 3.5, 4.0, 4.45]
    main_rows, lef_rows, flap_rows = [], [], []
    for y in st:
        front = LE(y) - lefc(y) if y >= 1.40 else LE(y)
        back = flap_hinge if 0.95 <= y <= 3.0 else TE
        main_rows.append((y, front, back))
    wing_q = []
    for (y0, f0, b0), (y1, f1, b1) in zip(main_rows[:-1], main_rows[1:]):
        if y0 < 0.95 or y1 > 3.0:     # no flaperon here: the panel runs to the trailing edge
            b0 = b1 = TE
        for c0, c1 in ((0.0, 0.5), (0.5, 1.0)):
            pa = lambda y, f, b, c: (f + (b - f) * c, y, zw)
            wing_q.append([[pa(y0, f0, b0, c0), pa(y1, f1, b1, c0)], [pa(y0, f0, b0, c1), pa(y1, f1, b1, c1)]])
    for q in wing_q:
        p = plate(q, top)
        parts += [p, mirror(p)]
    # leading-edge flap (right / left), turning down about its hinge line
    lef_pts = [[(LE(y), y, zw) for y in (1.40, 2.4, 3.4, 4.45)], [(LE(y) - lefc(y), y, zw) for y in (1.40, 2.4, 3.4, 4.45)]]
    h0, h1 = np.array([LE(1.40) - lefc(1.40), 1.40, zw]), np.array([LE(4.45) - lefc(4.45), 4.45, zw])
    ax = (h1 - h0) / np.linalg.norm(h1 - h0)
    lef = plate(lef_pts, top * 0.97, hinge=(h0, ax, 'lef', -1.0))
    parts += [lef, mirror(lef)]
    # flaperons: right trailing edge down = +aileron (rolls left), left = -aileron
    fl_pts = [[(flap_hinge, y, zw) for y in (0.95, 1.7, 2.4, 3.0)], [(TE, y, zw) for y in (0.95, 1.7, 2.4, 3.0)]]
    fl = plate(fl_pts, top * 0.93, hinge=(np.array([flap_hinge, 0.95, zw]), np.array([0.0, 1.0, 0.0]), 'ail', 1.0))
    parts += [fl, mirror(fl, hinge_sign=-1.0)]
    # strake (leading-edge root extension)
    lerx = [(4.90, 0.66), (3.70, 0.86), (2.60, 1.02), (1.60, 1.20), (LE(1.40), 1.40)]
    rows = [[(x, y, zw) for (x, y) in lerx], [(x, 0.70 if x > 3 else 0.86, zw) for (x, y) in lerx]]
    lx = plate(rows, top)
    parts += [lx, mirror(lx)]
    # wingtip launch rails with AIM-9s
    rail = loft([(-0.6, 0.05, 0.06, 0.06, zw, 6), (-3.1, 0.05, 0.06, 0.06, zw, 6)], 8, rgb('#7a8188'))
    for p in rail:
        p.V = p.V + np.array([0, 4.50, 0])
        parts += [p, mirror(p)]
    for p in aim9(4.62, zw + 0.02):
        parts += [p, mirror(p)]
    # stabilators (all moving, 10 deg anhedral): trailing edge down = +elevator
    anh = math.tan(math.radians(10))
    ys = np.linspace(0.75, 2.79, 4)
    sle = lambda y: -4.30 - (y - 0.75) * math.tan(math.radians(40))
    ste = lambda y: -6.95 + (y - 0.75) * 0.05
    rows = [[(sle(y), y, 0.05 + (y - 0.75) * anh) for y in ys], [(ste(y), y, 0.05 + (y - 0.75) * anh) for y in ys]]
    piv = np.array([-5.45, 0.75, 0.05])
    sax = np.array([0.0, 1.0, anh]) / math.hypot(1.0, anh)
    stab = plate(rows, top, hinge=(piv, sax, 'elev', 1.0))
    parts += [stab, mirror(stab)]
    # vertical tail with rudder (trailing edge left = +rudder) and a team-coloured tip
    hs = [0.0, 0.05, 0.25, 0.45, 0.62, 0.80, 1.0]
    vle = lambda h: -2.25 - 2.75 * h
    vte = lambda h: -6.00 - 0.15 * h
    vz = lambda h: -0.66 - 2.85 * h
    rud_c = 0.75
    for h0_, h1_ in zip(hs[:-1], hs[1:]):
        b0 = vte(h0_) + (rud_c if 0.05 <= h0_ < 0.62 else 0.0)
        b1 = vte(h1_) + (rud_c if 0.05 < h1_ <= 0.62 else 0.0)
        col = rgb(team_color) * 0.9 if h0_ >= 0.80 else top
        for c0, c1 in ((0.0, 0.5), (0.5, 1.0)):
            pa = lambda h, b, c: (vle(h) + (b - vle(h)) * c, 0.0, vz(h))
            parts.append(plate([[pa(h0_, b0, c0), pa(h1_, b1, c0)], [pa(h0_, b0, c1), pa(h1_, b1, c1)]], col))
    rh0 = np.array([vte(0.05) + rud_c, 0.0, vz(0.05)])
    rh1 = np.array([vte(0.62) + rud_c, 0.0, vz(0.62)])
    rax = (rh1 - rh0) / np.linalg.norm(rh1 - rh0)            # points up
    rud_rows = [[(vte(h) + rud_c, 0.0, vz(h)) for h in (0.05, 0.33, 0.62)], [(vte(h), 0.0, vz(h)) for h in (0.05, 0.33, 0.62)]]
    parts.append(plate(rud_rows, top * 0.94, hinge=(rh0, rax, 'rud', -1.0)))
    # dorsal fillet
    parts.append(plate([[(-0.6, 0.0, -0.70), (-2.25, 0.0, -0.69)], [(-2.25, 0.0, -0.70), (-2.25, 0.0, -1.05)]], top))
    # ventral fins (canted out 15 deg)
    cant = math.tan(math.radians(15))
    vf = plate([[(-3.4, 0.50, 0.58), (-5.0, 0.50, 0.58)], [(-4.3, 0.50 + 0.5 * cant, 1.08), (-5.05, 0.50 + 0.5 * cant, 1.08)]],
               low)
    parts += [vf, mirror(vf)]
    # under-wing AIM-120s on pylons (blue's missiles): tagged so a launched one can be hidden
    for i in range(under_wing_missiles):
        side = 1 if i % 2 == 0 else -1
        y = 2.9 * side
        py = plate([[(-0.5, y, zw), (-2.3, y, zw)], [(-0.7, y, zw + 0.30), (-2.2, y, zw + 0.30)]], low, tag=f'msl{i}')
        parts.append(py)
        for p in aim120():
            p.V = p.V + np.array([-0.62, y, zw + 0.42])
            p.tag = f'msl{i}'
            parts.append(p)
    return parts


def aim9(y, z):
    body = [(1.18, 0.001, 0.001, 0.001, 0, 2), (1.00, 0.045, 0.045, 0.045, 0, 2), (0.85, 0.064, 0.064, 0.064, 0, 2),
            (-1.70, 0.064, 0.064, 0.064, 0, 2)]
    ps = loft(body, 12, rgb('#e4e4de'), cap_back=rgb('#3a3a3a'))
    ps[0].C[ps[0].V[ps[0].F].mean(1)[:, 0] > 0.9] = rgb('#b8b2a2')    # seeker dome
    for ang in (0, 90, 180, 270):
        a = math.radians(ang + 45)
        d = np.array([0, math.cos(a), math.sin(a)])
        for (x0, x1, x2, span) in ((0.78, 0.50, 0.50, 0.20), (-1.30, -1.70, -1.70, 0.28)):
            r0 = 0.064 * d
            ps.append(plate([[(x0, *r0[1:]), (x1, *r0[1:])], [(x2, *(r0 + span * d)[1:]), (x1, *(r0 + span * d)[1:])]],
                            rgb('#d9d9d2')))
    for p in ps:
        p.V = p.V + np.array([0, y, z])
    return ps


def aim120():
    """AIM-120: 3.65 m, 0.178 m; origin at its middle, x forward."""
    L, r = 3.65, 0.089
    body = [(L / 2, 0.001, 0.001, 0.001, 0, 2), (L / 2 - 0.25, 0.060, 0.060, 0.060, 0, 2), (L / 2 - 0.55, r, r, r, 0, 2),
            (-L / 2, r, r, r, 0, 2)]
    ps = loft(body, 14, rgb('#e8e8e2'), cap_back=rgb('#2e2e2e'))
    ps[0].C[ps[0].V[ps[0].F].mean(1)[:, 0] > L / 2 - 0.55] = rgb('#d2ccbc')
    for ang in (45, 135, 225, 315):
        a = math.radians(ang)
        d = np.array([0, math.cos(a), math.sin(a)])
        for (xa, xb, xc, span) in ((0.55, 0.05, 0.25, 0.22), (-1.40, -1.82, -1.82, 0.20)):
            r0 = r * d
            ps.append(plate([[(xa, *r0[1:]), (xb, *r0[1:])], [(xc, *(r0 + span * d)[1:]), (xb, *(r0 + span * d)[1:])]],
                            rgb('#dcdcd5')))
    return ps


# ====================================================================== math helpers
def dcm(phi, theta, psi):
    """Body to NED."""
    cf, sf, ct, s_t, cp, sp = math.cos(phi), math.sin(phi), math.cos(theta), math.sin(theta), math.cos(psi), math.sin(psi)
    return np.array([[ct * cp, sf * s_t * cp - cf * sp, cf * s_t * cp + sf * sp],
                     [ct * sp, sf * s_t * sp + cf * cp, cf * s_t * sp - sf * cp],
                     [-s_t, sf * ct, cf * ct]])


def rotate(V, a, k, ang):
    v = V - a
    c, s = math.cos(ang), math.sin(ang)
    return a + v * c + np.cross(k, v) * s + np.outer(v @ k, k) * (1 - c)


def smooth0(x, tau, dt):
    """Zero-phase first-order smoothing along axis 0."""
    a = dt / (tau + dt)
    y = np.array(x, float)
    for i in range(1, len(y)):
        y[i] = y[i - 1] + a * (y[i] - y[i - 1])
    for i in range(len(y) - 2, -1, -1):
        y[i] = y[i + 1] + a * (y[i] - y[i + 1])
    return y


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


class Camera:
    def __init__(self, pos, look, w, h, hfov_deg):
        self.pos, self.w, self.h = np.asarray(pos, float), w, h
        f = unit(np.asarray(look, float) - self.pos)
        r = np.cross(DOWN, f)
        if np.linalg.norm(r) < 1e-6:
            r = np.array([0.0, 1.0, 0.0])
        r = unit(r)
        d = np.cross(f, r)
        self.R = np.stack([r, d, f])                # rows: right, down, forward
        self.focal = w / (2 * math.tan(math.radians(hfov_deg) / 2))

    def cam(self, P):
        return (np.asarray(P) - self.pos) @ self.R.T

    def proj(self, C):
        z = np.maximum(C[..., 2], 1e-6)
        return np.stack([self.w / 2 + self.focal * C[..., 0] / z, self.h / 2 + self.focal * C[..., 1] / z], -1)

    def ray(self, px, py):
        d = (px[..., None] - self.w / 2) / self.focal * self.R[0] + (py[..., None] - self.h / 2) / self.focal * self.R[1] + self.R[2]
        return d / np.linalg.norm(d, axis=-1, keepdims=True)


# ====================================================================== the fight data
class Fight:
    def __init__(self, path, k, t0=0.0, t1=1e9):
        d = np.load(path)
        self.info = str(d['info'])
        M, dt = int(d['M']), float(d['dt'])
        e = int(d['end_step'][k])
        self.dt, self.M, self.k = dt, M, k
        self.outcome = int(d['outcome'][k])
        rows = [2 * k, 2 * k + 1]
        s = d['s'][:e, rows].astype(float)                     # (T, 2, 12)
        self.T = e
        self.t = (np.arange(e) + 1) * dt
        self.pos = np.stack([s[..., 0] * FT, s[..., 1] * FT, -s[..., 2] * FT], -1)   # NED m
        ang = s[..., 3:6].copy()
        ang[..., 0] = np.unwrap(ang[..., 0], axis=0)
        ang[..., 2] = np.unwrap(ang[..., 2], axis=0)
        self.ang = ang
        self.s = s
        self.u = d['u'][:e, rows].astype(float)
        self.cmd = d['cmd'][:e, rows].astype(float)
        self.nz = d['nz'][:e, rows].astype(float)
        self.alive = d['alive'][:e, rows]
        self.act = d['act'][:e, rows]
        # behaviour-tree record: active leaf per step, traits per pilot, observation per decision
        self.bt = 'btnode' in d.files and len(d['btnodes']) > 0
        if self.bt:
            self.btnode = d['btnode'][:e, rows].astype(int)
            if len(d['learner']) < d['s'].shape[1]:      # policy vs tree: red follows the policy, not the tree
                self.btnode[:, 0] = -1
            self.btnames = [str(x) for x in d['btnodes']]
            self.traits = [{k[3:]: d[k][r] for k in d.files if k.startswith('bt_')} for r in rows]
            keep = d['dstep'] < e
            self.dstep, self.dobs = d['dstep'][keep], d['dobs'][keep][:, rows]
        sl = np.arange(2 * k * M, (2 * k + 2) * M)
        self.mpos = d['mpos'][:e, sl].astype(float) * np.array([1, 1, -1])            # NED m
        self.mvel = d['mvel'][:e, sl].astype(float) * np.array([1, 1, -1])
        self.mstat = d['mstat'][:e, sl]
        self.mt = d['mt'][:e, sl].astype(float)
        self.t_thrust = float(d['t_thrust'])
        self.hdg_opts, self.climb_opts, self.spd_opts = d['heading_offsets_deg'], d['climb_angles_deg'], d['speeds_fps']
        self.missiles_cfg = d['missiles']
        self.n_m = 2 * M
        self.m_owner = np.array([j // M for j in range(2 * M)])     # 0 red, 1 blue
        self.m_target = 1 - self.m_owner
        # events
        self.events = []
        for j in range(2 * M):
            st = self.mstat[:, j]
            fly = st == 0
            if fly.any():
                i0 = int(np.argmax(fly))
                i1 = i0 + int(np.argmax(~fly[i0:])) if (~fly[i0:]).any() else None
                tgt = self.pos[:, self.m_target[j]]
                dist = np.linalg.norm(self.mpos[:, j] - tgt, axis=1)
                dist[~fly] = np.inf
                icpa = int(np.argmin(dist))
                name = f"{'RED' if self.m_owner[j] == 0 else 'BLUE'} M{j % M + 1}"
                self.events.append((self.t[i0], 'launch', j, f'{name} LAUNCH  (AIM-120)'))
                if i1 is not None:
                    res = {1: 'HIT', 2: 'MISSED', 0: ''}.get(int(st[i1]), '?')
                    self.events.append((self.t[i1], 'end', j, f'{name} {res} - closest {dist[icpa]:.0f} m'))
                self.__dict__.setdefault('cpa', {})[j] = (self.t[icpa], dist[icpa])
        for a in range(2):
            lost = ~self.alive[:, a]
            if lost.any():
                self.events.append((self.t[int(np.argmax(lost))], 'lost', a, f"{'RED' if a == 0 else 'BLUE'} LOST"))
        self.events.sort()
        # wingtip positions for vapour trails
        tips = np.array([[-2.4, 4.75, 0.10], [-2.4, -4.75, 0.10]])
        self.tips = np.zeros((e, 2, 2, 3))
        for i in range(e):
            for a in range(2):
                R = dcm(*self.ang[i, a])
                self.tips[i, a] = self.pos[i, a] + tips @ R.T
        # chase camera track: smoothed flight-path direction
        vel = np.gradient(self.pos, dt, axis=0)
        self.cam_dir = smooth0(vel[:, 0] / np.linalg.norm(vel[:, 0], axis=-1, keepdims=True), 0.5, dt)
        # overview framing
        pts = [self.pos[:, 0], self.pos[:, 1]]
        cen = (self.pos[:, 0] + self.pos[:, 1]) / 2
        spread = np.linalg.norm(self.pos[:, 0] - self.pos[:, 1], axis=-1) / 2
        for j in range(2 * M):
            fl = self.mstat[:, j] == 0
            dj = np.linalg.norm(self.mpos[:, j] - cen, axis=-1)
            spread = np.where(fl, np.maximum(spread, dj), spread)
        self.ov_cen = smooth0(cen, 3.0, dt)
        self.ov_spread = smooth0(np.maximum(spread, 3000.0), 3.0, dt)
        # direction from each missile's target to the missile, smoothed (threat camera)
        self.m_dir = np.zeros_like(self.mpos)
        for j in range(2 * M):
            d = self.mpos[:, j] - self.pos[:, self.m_target[j]]
            self.m_dir[:, j] = smooth0(d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6), 0.35, dt)
        self.t0, self.t1 = max(t0, self.t[0]), min(t1, self.t[-1])

    # interpolation at sim time tau
    def idx(self, tau):
        x = (tau - self.t[0]) / self.dt
        i = int(np.clip(math.floor(x), 0, self.T - 2))
        return i, float(np.clip(x - i, 0.0, 1.0))

    def lerp(self, arr, tau):
        i, w = self.idx(tau)
        return arr[i] * (1 - w) + arr[i + 1] * w

    def nearest(self, tau):
        i, w = self.idx(tau)
        return i + (1 if w > 0.5 else 0)


def playback_times(F, realtime=False):
    """Sim time of each video frame."""
    if realtime:
        return np.arange(F.t0, F.t1, 1.0 / FPS)
    # rate per sim step: x4 by default; slower as an enemy missile closes on its target; x1 near launches
    rate = np.full(F.T, 4.0)
    for j in range(F.n_m):
        fl = F.mstat[:, j] == 0
        if not fl.any():
            continue
        d = np.linalg.norm(F.mpos[:, j] - F.pos[:, F.m_target[j]], axis=-1)
        r = np.clip(d / 2500.0, 0.1, 4.0)
        rate = np.where(fl, np.minimum(rate, r), rate)
        i0 = int(np.argmax(fl))
        w = int(2.0 / F.dt)
        rate[max(0, i0 - w // 2):i0 + w] = np.minimum(rate[max(0, i0 - w // 2):i0 + w], 1.0)
    for (te, kind, j, _) in F.events:
        if kind in ('end', 'lost'):
            i = int((te - F.t[0]) / F.dt)
            rate[max(0, i - 30):i + 60] = np.minimum(rate[max(0, i - 30):i + 60], 0.25)
    # make the slow parts a little wider, then smooth (in log) so the speed changes gently
    lr = np.log(rate)
    w = int(0.8 / F.dt)
    er = np.array([lr[max(0, i - w):i + w + 1].min() for i in range(F.T)])
    lr = smooth0(er, 0.5, F.dt)
    rate = np.exp(lr)
    taus, tau = [], F.t0
    while tau < F.t1:
        taus.append(tau)
        i, _ = F.idx(tau)
        tau += rate[i] / FPS
    return np.array(taus), rate


# ====================================================================== renderer
class Renderer:
    def __init__(self, F, label, G=None, mcam=False):
        self.F, self.label, self.G = F, label, G
        self.mcam = mcam                        # right half: missile camera (--missile-cam); with --ghost the LAG record
                                                # then shows only as white dashed lines in the charts and the overview
        self.split = G is not None or self.mcam
        F.vel = np.gradient(F.pos, F.dt, axis=0)
        self.models = [f16_model(RED, int(F.missiles_cfg[0])), f16_model(BLUE, int(F.missiles_cfg[1]))]
        self.msl_model = aim120()
        self.fig = plt.figure(figsize=(W_PX / 100, H_PX / 100), dpi=100, facecolor=BG)
        fx = lambda x0, y0, w, h: [x0 / W_PX, 1 - (y0 + h) / H_PX, w / W_PX, h / H_PX]
        if not self.split:
            self.ax_main = self._pix_axes(fx(0, 0, 1280, 720), 1280, 720)
        else:
            self.ax_main = self._pix_axes(fx(0, 0, 638, 720), 638, 720)
            self.ax_main2 = self._pix_axes(fx(642, 0, 638, 720), 638, 720)
        self.ax_ov = self._pix_axes(fx(1284, 0, 636, 540), 636, 540)
        self.ax_info = self._pix_axes(fx(1284, 544, 636, 176), 636, 176)
        self.charts = []
        specs = [('Attitude [deg]', [('roll φ', '#7aa6ff'), ('pitch θ', '#ffb35c')]),
                 ('Body rates [deg/s]', [('p roll', '#7aa6ff'), ('q pitch', '#ffb35c'), ('r yaw', '#78d07c')]),
                 ('AoA α / sideslip β [deg]', [('α', '#ffb35c'), ('β', '#78d07c')]),
                 ('Load factor nz [g]', [('nz', '#ff7b72')]),
                 ('Surface positions [deg]', [('stabilator', '#ffb35c'), ('flaperon', '#7aa6ff'), ('rudder', '#78d07c'), ('LEF', '#c7a5ff')]),
                 ('FCS stick / throttle out [-1..1]', [('pitch', '#ffb35c'), ('roll', '#7aa6ff'), ('yaw', '#78d07c'), ('throttle', '#c9ced6')])]
        if F.bt:
            specs[5] = ('Behaviour-tree leaf, whole fight (orange ticks: launches)', [('red', RED), ('blue', BLUE)])
        if G is not None:
            specs[5] = ('NeuralPlane − LAG difference  (linear, 0 = identical)', [('position red [m]', '#ff7b72'), ('position blue [m]', '#7aa6ff'),
                                                                  ('attitude [deg]', '#ffb35c'), ('surfaces [deg]', '#78d07c')])
        cw, ch = 640, 180
        for n, (title, series) in enumerate(specs):
            col, row = n % 3, n // 3
            x0, y0 = col * cw, 720 + row * ch
            ax = self.fig.add_axes([(x0 + 52) / W_PX, 1 - (y0 + ch - 22) / H_PX, (cw - 66) / W_PX, (ch - 48) / H_PX], facecolor='#151a22')
            ax.set_title(title + ('   solid NeuralPlane, white dashed LAG' if G is not None and n < 5 else ''), color=TXT,
                         fontsize=10, loc='left', pad=3)
            ax.tick_params(colors=TXT2, labelsize=8, length=2)
            for sp in ax.spines.values():
                sp.set_color('#2a313b')
            ax.grid(True, color='#2a313b', lw=0.6)
            lines = [ax.plot([], [], color=c, lw=1.1, label=l)[0] for l, c in series]
            ax.legend(loc='upper left', fontsize=7.5, ncol=len(series), frameon=False, labelcolor=TXT2, handlelength=1.2,
                      borderaxespad=0.2)
            glines = [ax.plot([], [], color='white', lw=1.0, ls=(0, (2.5, 2.5)), alpha=0.95)[0] for _ in series] \
                if G is not None and n < 5 else []
            self.charts.append((ax, lines, glines))
        self.fig.text((1284 + 8) / W_PX, 1 - 712 / H_PX, label.replace(' | ', '\n', 1), color=TXT2, fontsize=7.5, ha='left',
                      va='bottom')
        if F.bt:
            self.setup_bt()
        self.dyn = []
        if G is not None:
            self.setup_ghost()
        # fixed world scenery: clouds around the fight
        rng = np.random.default_rng(7)
        c0 = F.pos[:, :, :2].reshape(-1, 2).mean(0)
        puffs = []
        for _ in range(140):
            cxy = c0 + rng.uniform(-90e3, 90e3, 2)
            alt = rng.choice([rng.uniform(1500, 3500), rng.uniform(7500, 11000)], p=[0.7, 0.3])
            for _ in range(rng.integers(5, 14)):
                p = np.array([cxy[0] + rng.normal(0, 900), cxy[1] + rng.normal(0, 900), -(alt + rng.normal(0, 150))])
                puffs.append((*p, rng.uniform(250, 700)))
        self.puffs = np.array(puffs)
        self.ground_pal = np.array([to_rgb(c) for c in ('#5f7a45', '#6d8650', '#7b8b55', '#8a8f5c', '#58703f', '#6a7a4a',
                                                         '#7c7a50', '#4f6a3c', '#83865a', '#647a48')])

    BT_ORDER = ('intercept', 'shoot', 'support', 'skate', 'notch', 'drag', 'last_ditch', 'winchester_run', 'winchester_press')
    BT_SHORT = {'last_ditch': 'last-ditch', 'winchester_run': 'empty: run', 'winchester_press': 'empty: press'}

    def setup_bt(self):
        F = self.F
        used = set(np.unique(F.btnode[F.btnode >= 0]).tolist())
        names = [n for n in self.BT_ORDER if n in F.btnames and (n != 'skate' or F.btnames.index(n) in used)]
        self.bt_y = np.full(len(F.btnames) + 1, np.nan)          # leaf index -> row on the chart (index -1 -> nan)
        for k, n in enumerate(names):
            self.bt_y[F.btnames.index(n)] = len(names) - 1 - k
        if self.G is None:
            self._setup_bt_chart(names)
        self._bt_traits_text()

    def _setup_bt_chart(self, names):
        F = self.F
        ax, lines, _ = self.charts[5]
        pos = ax.get_position()
        ax.set_position([pos.x0 + 30 / W_PX, pos.y0, pos.width - 30 / W_PX, pos.height])
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([self.BT_SHORT.get(n, n) for n in names][::-1], fontsize=7)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.legend(loc='lower right', fontsize=7.5, ncol=2, frameon=True, facecolor='#151a22', edgecolor='#2a313b', labelcolor=TXT2)
        ax.set_xlim(0, max(F.t[-1], 1))
        for t_, kind, j, _ in F.events:
            if kind == 'launch':
                ax.axvline(t_, color=MSL if F.m_owner[j] == 0 else '#ffd27f', lw=0.8, alpha=0.6, ls='-' if F.m_owner[j] == 0 else ':')

    def _bt_traits_text(self):
        F = self.F

        def desc(T):
            l1 = (f"shoot ≤{T['launch_m'] / 1000:.0f} km ({'2nd shot inside 70%' if T['double'] else 'one missile at a time'}), "
                  f"crank {60 if T['crank60'] else 30}°, cruise {T['alt_ft'] / 1000:.0f}k ft")
            l2 = (f"defend: {'NOTCH (beam 90°)' if T['beamer'] else 'DRAG (turn 180°)'} when missile <{T['defend_m'] / 1000:.0f} km, "
                  f"last-ditch <{T['last_m'] / 1000:.1f} km, {'run' if T['runner'] else 'press on'} when empty"
                  + (f", skate at {T['mar_m'] / 1000:.0f} km" if T.get('skater', False) else ''))
            return l1 + '\n      ' + l2
        for a in range(2):
            # a trained policy flies red when red never had a tree leaf (2026-12-12, policy vs tree videos)
            txt = desc(F.traits[a]) if (F.btnode[:, a] >= 0).any() else 'trained policy (no behaviour tree): heading / climb / speed / launch chosen by the network'
            self.fig.text((1284 + 6) / W_PX, 1 - (462 + 36 * a) / H_PX, ('RED  ' if a == 0 else 'BLUE ') + txt,
                          color=RED if a == 0 else BLUE, fontsize=7.8, ha='left', va='top', zorder=30, family='DejaVu Sans Mono',
                          bbox=dict(boxstyle='square,pad=0.25', facecolor=BG, alpha=0.82, edgecolor='none'))

    def setup_ghost(self):
        F, G = self.F, self.G
        # wireframe of the flat parts only (wings, flaps, tails, moving surfaces): the solid model stays visible
        self.ghost_parts = [[p for p in f16_model('#3ee6ff', int(F.missiles_cfg[a])) if not p.closed] for a in range(2)]
        # JSBSim's surface properties after a step already hold the next step's value; lag_f16 reports the one just used.
        # Compare like with like: LAG's value one step earlier.
        G.u_al = np.concatenate([G.u[:1], G.u[:-1]], 0)
        G.u = G.u_al
        T = min(F.T, G.T)
        gaps = np.full((F.T, 4), np.nan)
        dp = np.linalg.norm(F.pos[:T] - G.pos[:T], axis=-1)
        da = np.degrees(np.abs(np.angle(np.exp(1j * (F.ang[:T] - G.ang[:T]))))).max(-1).max(-1)
        du = np.abs(F.u[:T, :, 1:4] - G.u_al[:T, :, 1:4]).max(-1).max(-1)
        du[0] = 0.0                 # no earlier LAG value to align the first step with
        gaps[:T] = np.stack([dp[:, 0], dp[:, 1], da, du], -1)
        dm = np.linalg.norm(F.mpos[:T] - G.mpos[:T], axis=-1)
        dm[(F.mstat[:T] != 0) & (G.mstat[:T] != 0)] = 0
        self.gaps, self.mgap = gaps, np.concatenate([dm.max(-1), np.full(F.T - T, np.nan)])
        self.gaps_max = np.fmax.accumulate(np.nan_to_num(gaps, nan=0.0), axis=0)       # largest gap so far

    def gap_now(self, i):
        g = self.gaps[min(i, len(self.gaps) - 1)]
        return max(g[0], g[1]), g[2], g[3], self.mgap[min(i, len(self.mgap) - 1)]

    def ghost_state(self, tau):
        G = self.G
        if G is None:
            return None
        i = G.nearest(tau)
        ac = []
        for a in range(2):
            ang = G.lerp(G.ang, tau)[a]
            u = G.lerp(G.u_al, tau)[a]
            ac.append(dict(p=G.lerp(G.pos, tau)[a], R=dcm(*ang), ctrl=dict(elev=u[1], ail=u[2], rud=u[3], lef=u[4])))
        msl = [G.mpos[i, j] for j in range(G.n_m) if G.mstat[i, j] == 0]
        return dict(ac=ac, msl=msl)

    def vel_red(self, tau):
        if not hasattr(self, '_vel'):
            self._vel = np.gradient(self.F.pos[:, 0], self.F.dt, axis=0)
        return self.F.lerp(self._vel, tau)

    def _pix_axes(self, rect, w, h):
        ax = self.fig.add_axes(rect)
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.axis('off')
        ax._wh = (w, h)
        return ax

    def _clear(self):
        for a in self.dyn:
            a.remove()
        self.dyn = []

    def _add(self, artist):
        self.dyn.append(artist)
        return artist

    # ---------------------------------------------------------------- scene pieces
    def sky(self, ax, cam):
        w, h = ax._wh
        gx, gy = np.meshgrid(np.linspace(0, w, 96), np.linspace(0, h, 54))
        d = cam.ray(gx, gy)
        el = np.arcsin(np.clip(-d[..., 2], -1, 1))
        t_up = np.clip(el / math.radians(55), 0, 1) ** 0.55
        t_dn = np.clip(-el / math.radians(14), 0, 1) ** 0.6
        hor, zen = rgb('#d3e1ee'), rgb('#2a5a9c')
        far = rgb('#7d8c70')
        col = np.where((el >= 0)[..., None], hor * (1 - t_up[..., None]) + zen * t_up[..., None],
                       HAZE * (1 - t_dn[..., None]) + far * t_dn[..., None])
        sd = np.clip(d @ SUN, 0, 1)
        col = col + np.array([1.0, 0.95, 0.82]) * (0.55 * sd ** 400 + 0.18 * sd ** 24)[..., None]
        self._add(ax.imshow(np.clip(col, 0, 1), extent=[0, w, h, 0], interpolation='bilinear', zorder=0, aspect='auto'))

    def ground(self, ax, cam, tile, radius, zorder=1, haze_km=45.0, grid=True):
        w, h = ax._wh
        c = cam.pos[:2]
        n = int(radius / tile)
        i0, j0 = np.floor(c / tile).astype(int)
        ii, jj = np.meshgrid(np.arange(i0 - n, i0 + n + 1), np.arange(j0 - n, j0 + n + 1), indexing='ij')
        ii, jj = ii.ravel(), jj.ravel()
        x0, y0 = ii * tile, jj * tile
        corners = np.stack([np.stack([x0, y0], -1), np.stack([x0 + tile, y0], -1), np.stack([x0 + tile, y0 + tile], -1),
                            np.stack([x0, y0 + tile], -1)], 1)
        P = np.concatenate([corners, np.zeros(corners.shape[:2] + (1,))], -1)
        C = cam.cam(P)
        near = 5.0
        front = C[..., 2] > near
        keep = front.any(1)
        polys, cols, depth = [], [], []
        hsh = (ii * 73856093 ^ jj * 19349663) & 0xffff
        base = self.ground_pal[hsh % len(self.ground_pal)] * (0.92 + 0.16 * ((hsh >> 4) % 16) / 15)[:, None]
        for q in np.nonzero(keep)[0]:
            cq = C[q]
            if not front[q].all():
                cq = clip_near(cq, near)
                if len(cq) < 3:
                    continue
            p2 = cam.proj(cq)
            if (p2[:, 0] < -50).all() or (p2[:, 0] > w + 50).all() or (p2[:, 1] < -50).all() or (p2[:, 1] > h + 50).all():
                continue
            dist = np.linalg.norm(P[q].mean(0) - cam.pos)
            f = 1 - math.exp(-dist / (haze_km * 1000))
            polys.append(p2)
            cols.append(base[q] * (1 - f) + HAZE * f)
            depth.append(dist)
        if polys:
            order = np.argsort(depth)[::-1]
            self._add(ax.add_collection(PolyCollection([polys[i] for i in order], facecolors=[cols[i] for i in order],
                                                       edgecolors=[cols[i] for i in order], linewidths=0.3, zorder=zorder)))
        if grid:
            segs, alphas = [], []
            for axis in (0, 1):
                for g in range(-n, n + 1, 2):
                    a = (np.array([i0, j0])[axis] + g) * tile
                    t = np.linspace(-n, n + 1, 2 * n + 2) * tile + c[1 - axis]
                    pts = np.zeros((len(t), 3))
                    pts[:, axis] = a
                    pts[:, 1 - axis] = t
                    Cp = cam.cam(pts)
                    for p0, p1 in zip(Cp[:-1], Cp[1:]):
                        if p0[2] < near and p1[2] < near:
                            continue
                        if p0[2] < near or p1[2] < near:
                            s_ = (near - p0[2]) / (p1[2] - p0[2])
                            pm = p0 + s_ * (p1 - p0)
                            p0, p1 = (pm, p1) if p0[2] < near else (p0, pm)
                        dist = np.linalg.norm((p0 + p1) / 2)
                        segs.append(cam.proj(np.stack([p0, p1])))
                        alphas.append(0.35 * math.exp(-dist / (haze_km * 600)))
            if segs:
                cols = np.zeros((len(segs), 4))
                cols[:, :3] = 0.92
                cols[:, 3] = alphas
                self._add(ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.5, zorder=zorder + 0.1)))

    def clouds(self, ax, cam, before_depth, zorder_far, zorder_near):
        C = cam.cam(self.puffs[:, :3])
        ok = C[:, 2] > 50
        if not ok.any():
            return
        C, r = C[ok], self.puffs[ok, 3]
        p2 = cam.proj(C)
        rp = cam.focal * r / C[:, 2]
        w, h = ax._wh
        vis = (p2[:, 0] > -rp) & (p2[:, 0] < w + rp) & (p2[:, 1] > -rp) & (p2[:, 1] < h + rp) & (rp > 0.8) & (rp < 1500)
        C, p2, rp = C[vis], p2[vis], rp[vis]
        if not len(C):
            return
        dist = np.linalg.norm(C, axis=1)
        f = 1 - np.exp(-dist / 60e3)
        col = np.array([1.0, 1.0, 1.0]) * (1 - f[:, None]) + HAZE * f[:, None]
        order = np.argsort(-C[:, 2])
        for grp, z in ((C[order, 2] >= before_depth, zorder_far), (C[order, 2] < before_depth, zorder_near)):
            o = order[grp]
            if not len(o):
                continue
            for scale, a in ((1.0, 0.22), (0.72, 0.30), (0.45, 0.35)):
                s = (2 * rp[o] * scale * 0.72) ** 2
                cc = np.concatenate([col[o], np.full((len(o), 1), a)], 1)
                self._add(ax.scatter(p2[o, 0], p2[o, 1], s=s, c=cc, linewidths=0, zorder=z))

    def mesh_polys(self, parts, R, p, cam, scale=1.0, ctrl=None, hide=()):
        """World polygons of a model: (polys2d, colors, depths)."""
        out_p, out_c, out_d = [], [], []
        for part in parts:
            if part.tag in hide:
                continue
            V = part.V
            if part.hinge is not None and ctrl is not None:
                a, k, key, sign = part.hinge
                V = rotate(V, a, np.asarray(k, float), math.radians(sign * ctrl.get(key, 0.0)))
            Wv = p + (V * scale) @ R.T
            Cv = cam.cam(Wv)
            Pf = Cv[part.F]                                   # (nf, 4, 3) camera space
            if (Pf[..., 2] < 0.5).any():
                okf = (Pf[..., 2] > 0.5).all(1)
            else:
                okf = np.ones(len(Pf), bool)
            Wf = Wv[part.F]
            n = np.cross(Wf[:, 2] - Wf[:, 0], Wf[:, 3] - Wf[:, 1])
            nn = np.linalg.norm(n, axis=1, keepdims=True)
            n = n / np.maximum(nn, 1e-12)
            cen = Wf.mean(1)
            view = cam.pos - cen
            view /= np.maximum(np.linalg.norm(view, axis=1, keepdims=True), 1e-9)
            facing = (n * view).sum(1)
            if part.closed:
                okf &= facing > 0
            else:
                n = np.where((facing < 0)[:, None], -n, n)
            okf &= nn[:, 0] > 1e-12
            if not okf.any():
                continue
            n, view, Pf, C = n[okf], view[okf], Pf[okf], part.C[okf]
            if part.emissive:
                col = C
            else:
                diff = np.clip(n @ SUN, 0, 1)
                fill = 0.10 * np.clip(-n[:, 2], 0, 1)        # skylight from above
                hv = view + SUN
                hv /= np.linalg.norm(hv, axis=1, keepdims=True)
                spec = part.spec * np.clip((n * hv).sum(1), 0, 1) ** 40
                col = C * (0.44 + 0.66 * diff + fill)[:, None] + spec[:, None] * 0.85
            col = np.clip(col, 0, 1)
            p2 = cam.proj(Pf)
            out_p.append(p2)
            out_c.append(np.concatenate([col, np.full((len(col), 1), part.alpha)], 1))
            out_d.append(Pf[..., 2].mean(1))
        if not out_p:
            return np.zeros((0, 4, 2)), np.zeros((0, 4)), np.zeros(0)
        return np.concatenate(out_p), np.concatenate(out_c), np.concatenate(out_d)

    def draw_polys(self, ax, polys, cols, depth, zorder):
        if not len(polys):
            return
        o = np.argsort(-depth)
        ec = cols[o].copy()
        self._add(ax.add_collection(PolyCollection(polys[o], facecolors=cols[o], edgecolors=ec, linewidths=0.35,
                                                   zorder=zorder, antialiased=True)))

    def flame(self, R, p, thrust, scale, cam, flick):
        """Afterburner plume as emissive cones behind the nozzle."""
        ab = np.clip((thrust - 14500.0) / 9000.0, 0, 1)
        if ab <= 0.02:
            return []
        L = (1.2 + 5.5 * ab) * flick
        out = []
        for (r0, Lf, col, a) in ((0.47, 1.0, (1.0, 0.50, 0.15), 0.28), (0.38, 0.72, (1.0, 0.72, 0.35), 0.45),
                                 (0.26, 0.42, (1.0, 0.92, 0.70), 0.75), (0.15, 0.22, (1.0, 1.0, 0.95), 0.95)):
            ang = np.linspace(0, 2 * math.pi, 17)[:-1]
            ring = np.stack([np.full_like(ang, -6.9), r0 * np.cos(ang), r0 * np.sin(ang)], -1)
            tip = np.array([-6.9 - L * Lf, 0, 0])
            V = np.vstack([ring, tip])
            F = np.array([(j, (j + 1) % 16, 16, 16) for j in range(16)])
            out.append(Part(V, F, np.array(col), closed=False, emissive=True, alpha=a))
        return out

    def missile_parts(self, j, tau, burning, flick):
        parts = list(self.msl_model)
        if burning:
            for (r0, L, col, a) in ((0.11, 3.2, (1.0, 0.62, 0.25), 0.6), (0.07, 1.8, (1.0, 0.95, 0.8), 0.95)):
                ang = np.linspace(0, 2 * math.pi, 11)[:-1]
                ring = np.stack([np.full_like(ang, -1.83), r0 * np.cos(ang), r0 * np.sin(ang)], -1)
                V = np.vstack([ring, [-1.83 - L * flick, 0, 0]])
                F = np.array([(q, (q + 1) % 10, 10, 10) for q in range(10)])
                parts.append(Part(V, F, np.array(col), closed=False, emissive=True, alpha=a))
        return parts

    @staticmethod
    def msl_R(v):
        f = unit(v)
        r = np.cross(DOWN, f)
        r = unit(r) if np.linalg.norm(r) > 1e-6 else np.array([0.0, 1.0, 0.0])
        return np.stack([f, r, np.cross(f, r)], 1)

    def smoke(self, ax, cam, j, tau, width_scale=1.0, zorder=5, max_px=80, min_alpha=0.0, after_burn=True, color=None, D=None):
        F = D or self.F
        i = F.nearest(tau)
        st, mt = F.mstat[:i + 1, j], F.mt[:i + 1, j]
        boost = (st == 0) & (mt <= F.t_thrust)
        segs, ws, cs = [], [], []
        if boost.any():
            idx = np.nonzero(boost)[0][::2]
            P = F.mpos[idx, j]
            age = tau - F.t[idx]
            C = cam.cam(P)
            for a in range(len(C) - 1):
                c0, c1 = C[a], C[a + 1]
                if c0[2] < 1 or c1[2] < 1:
                    continue
                dpx = cam.focal * (1.2 + 0.35 * age[a]) * width_scale / ((c0[2] + c1[2]) / 2)
                al = 0.55 * math.exp(-age[a] / 45.0)
                if al < 0.01:
                    continue
                dist = np.linalg.norm((c0 + c1) / 2)
                f = 1 - math.exp(-dist / 50e3)
                col = (1 - f) * np.array([0.97, 0.97, 0.96]) + f * HAZE
                segs.append(cam.proj(np.stack([c0, c1])))
                ws.append(min(max(dpx, 0.6), max_px) * 0.72)
                cs.append((*col, al))
        if after_burn:
            fly = (st == 0) & (mt > F.t_thrust)
            if fly.any():
                idx = np.nonzero(fly)[0][::4]
                C = cam.cam(F.mpos[idx, j])
                okp = C[:, 2] > 1
                for a in range(len(C) - 1):
                    if okp[a] and okp[a + 1]:
                        segs.append(cam.proj(C[a:a + 2]))
                        ws.append(0.9)
                        cs.append((*(to_rgb(color or MSL)), max(0.35, min_alpha)))
        if segs:
            self._add(ax.add_collection(LineCollection(segs, linewidths=ws, colors=cs, zorder=zorder, capstyle='round')))

    def vapour(self, ax, cam, a, tau, zorder, D=None):
        F = D or self.F
        i = F.nearest(tau)
        lo = max(0, i - int(1.6 / F.dt))
        idx = np.arange(lo, i + 1)
        if len(idx) < 2:
            return
        g = F.nz[idx, a]
        strength = np.clip((g - 4.0) / 4.0, 0, 1)
        if strength.max() <= 0:
            return
        segs, ws, cs = [], [], []
        for side in range(2):
            C = cam.cam(F.tips[idx, a, side])
            for q in range(len(idx) - 1):
                if strength[q] <= 0 or C[q, 2] < 1 or C[q + 1, 2] < 1:
                    continue
                age = tau - F.t[idx[q]]
                al = 0.42 * strength[q] * max(0.0, 1 - age / 1.6) ** 1.5
                segs.append(cam.proj(C[q:q + 2]))
                ws.append(min(cam.focal * (0.18 + 0.9 * age) / C[q, 2], 40) * 0.72)
                cs.append((1, 1, 1, al))
        if segs:
            self._add(ax.add_collection(LineCollection(segs, linewidths=ws, colors=cs, zorder=zorder, capstyle='round')))

    # ---------------------------------------------------------------- panels
    def scene(self, F, tau):
        """Aircraft and missiles of one simulator's record at sim time tau."""
        i = F.nearest(tau)
        ac = []
        for a in range(2):
            ang = F.lerp(F.ang, tau)[a]
            u = F.lerp(F.u, tau)[a]
            ac.append(dict(p=F.lerp(F.pos, tau)[a], R=dcm(*ang), ang=ang, u=u,
                           ctrl=dict(elev=u[1], ail=u[2], rud=u[3], lef=u[4]), alive=bool(F.alive[i, a]),
                           hide=tuple(f'msl{q}' for q in range(F.M) if (F.mstat[i, a * F.M + q] != -1))))
        msls = []
        for j in range(F.n_m):
            if F.mstat[i, j] == 0:
                i0, w = F.idx(tau)
                p = F.mpos[i0, j] * (1 - w) + F.mpos[i0 + 1, j] * w if F.mstat[min(i0 + 1, F.T - 1), j] == 0 else F.mpos[i, j]
                msls.append(dict(j=j, p=p, v=F.mvel[i, j], burning=F.mt[i, j] <= F.t_thrust))
        return ac, msls, i

    def main_view(self, ax, F, ac, msls, tau, rate, vid_t, flick, title=None, hfov=58, title_color='#f4f7fb', playback=True):
        """Chase / threat camera on the red aircraft, drawn only from F's record."""
        w, h = ax._wh
        me = ac[0]
        threat = [m for m in msls if F.m_target[m['j']] == 0 and np.linalg.norm(m['p'] - me['p']) < 4000]
        if threat:
            # threat cam: on the far side of the aircraft, looking back along the line the missile comes in on
            m = min(threat, key=lambda m: np.linalg.norm(m['p'] - me['p']))
            come = unit(F.lerp(F.m_dir[:, m['j']], tau))     # smoothed direction from the aircraft to the missile
            lvl = unit(np.array([come[0], come[1], 0.0]))
            come = unit(come * 0.6 + lvl * 0.4)
            side = unit(np.cross(DOWN, come))
            cpos = me['p'] - 46.0 * come + 9.0 * UP + 10.0 * side
            cam = Camera(cpos, me['p'] + 14.0 * come, w, h, hfov + 4)
            self.cam_mode = 'THREAT CAM  (looking back at the incoming missile, true scale, horizon level)'
        else:
            fwd = unit(F.lerp(F.cam_dir, tau))
            lvl = unit(np.array([fwd[0], fwd[1], 0.0]))
            fwd = unit(fwd * 0.6 + lvl * 0.4)                 # keep the camera nearer level in steep climbs and dives
            cpos = me['p'] - 40.0 * fwd + 8.0 * UP
            cam = Camera(cpos, me['p'] + 12.0 * fwd + 1.5 * UP, w, h, hfov)
            self.cam_mode = 'CHASE CAM  (true scale, horizon level; jitter = aircraft moving against the horizon)'
        self.sky(ax, cam)
        self.ground(ax, cam, tile=3000.0, radius=66000.0, zorder=1)
        self.clouds(ax, cam, before_depth=np.linalg.norm(me['p'] - cam.pos), zorder_far=2, zorder_near=9)
        for m in msls:
            self.smoke(ax, cam, m['j'], tau, zorder=3, D=F)
        self.vapour(ax, cam, 0, tau, zorder=7, D=F)
        polys, cols, depth = [], [], []
        for a, A in enumerate(ac):
            dist = np.linalg.norm(A['p'] - cam.pos)
            if dist > 15000:
                continue
            parts = self.models[a] + self.flame(A['R'], A['p'], A['u'][0], 1.0, cam, flick)
            pp, cc, dd = self.mesh_polys(parts, A['R'], A['p'], cam, ctrl=A['ctrl'], hide=A['hide'])
            polys.append(pp), cols.append(cc), depth.append(dd)
        for m in msls:
            if np.linalg.norm(m['p'] - cam.pos) > 8000:
                continue
            pp, cc, dd = self.mesh_polys(self.missile_parts(m['j'], tau, m['burning'], flick), self.msl_R(m['v']), m['p'], cam)
            polys.append(pp), cols.append(cc), depth.append(dd)
        if polys:
            self.draw_polys(ax, np.concatenate(polys), np.concatenate(cols), np.concatenate(depth), zorder=6)
        # markers for things too small to see
        self._mk_off = 0
        for a, A in enumerate(ac):
            if a == 0:
                continue
            self.marker(ax, cam, A['p'], BLUE, f"BLUE  {np.linalg.norm(A['p'] - me['p']) / 1000:.1f} km", 's')
        for m in msls:
            d = np.linalg.norm(m['p'] - me['p'])
            self.marker(ax, cam, m['p'], MSL, f"M{m['j'] % F.M + 1}  {d / 1000:.2f} km" if d < 10000 else f"M{m['j'] % F.M + 1}  {d / 1000:.1f} km", 'D',
                        min_px=14)
        self.hud(ax, ac, msls, tau, rate, vid_t, D=F, title=title, title_color=title_color, playback=playback)

    def missile_view(self, ax, F, ac, msls, tau, flick):
        """Camera riding just behind a missile, looking along its line of sight to the target (2026-12-12, --missile-cam).
        Red's missile in flight first (the closest to its target); else blue's missile coming at red; else red's view
        of blue. For 2 s after a missile ends the camera stays where it ended."""
        w, h = ax._wh
        i = F.nearest(tau)
        fly = [m for m in msls]
        hold = None
        if not fly:
            for (te, kind, j, text) in F.events:
                if kind == 'end' and te <= tau <= te + 2.0:
                    hold = (j, te, text)
        pick = None
        for owner in (0, 1):
            mine = [m for m in fly if F.m_owner[m['j']] == owner]
            if mine:
                pick = min(mine, key=lambda m: np.linalg.norm(m['p'] - ac[F.m_target[m['j']]]['p']))
                break
        if pick is None and hold is not None:
            j, te, text = hold
            ie = F.nearest(te) - 1
            pick = dict(j=j, p=F.mpos[ie, j], v=F.mvel[ie, j], burning=False, held=text)
        if pick is not None:
            j = pick['j']
            tgt = ac[F.m_target[j]]['p']
            los = unit(tgt - pick['p'])
            side = unit(np.cross(DOWN, los))
            up = unit(np.cross(los, side)) * -1.0
            cpos = pick['p'] - 9.0 * los + 1.6 * up + 0.8 * side
            cam = Camera(cpos, pick['p'] + 200.0 * los, w, h, 34)
            rng_m = float(np.linalg.norm(tgt - pick['p']))
        else:
            me, tg = ac[0]['p'], ac[1]['p']
            los = unit(tg - me)
            cpos = me + 12.0 * los + 1.0 * UP
            cam = Camera(cpos, me + 200.0 * los, w, h, 34)
            rng_m = float(np.linalg.norm(tg - me))
        self.sky(ax, cam)
        self.ground(ax, cam, tile=3000.0, radius=66000.0, zorder=1)
        self.clouds(ax, cam, before_depth=12.0, zorder_far=2, zorder_near=9)
        for m in msls:
            self.smoke(ax, cam, m['j'], tau, zorder=3, D=F)
        polys, cols, depth = [], [], []
        for a, A in enumerate(ac):
            if np.linalg.norm(A['p'] - cam.pos) > 15000 or (pick is None and a == 0):
                continue
            parts = self.models[a] + self.flame(A['R'], A['p'], A['u'][0], 1.0, cam, flick)
            pp, cc, dd = self.mesh_polys(parts, A['R'], A['p'], cam, ctrl=A['ctrl'], hide=A['hide'])
            polys.append(pp), cols.append(cc), depth.append(dd)
        for m in msls:
            if np.linalg.norm(m['p'] - cam.pos) > 8000:
                continue
            pp, cc, dd = self.mesh_polys(self.missile_parts(m['j'], tau, m['burning'], flick), self.msl_R(m['v']), m['p'], cam)
            polys.append(pp), cols.append(cc), depth.append(dd)
        if polys:
            self.draw_polys(ax, np.concatenate(polys), np.concatenate(cols), np.concatenate(depth), zorder=6)
        self._mk_off = 0
        if pick is not None:
            j = pick['j']
            ta = F.m_target[j]
            name = f"{'RED' if F.m_owner[j] == 0 else 'BLUE'} M{j % F.M + 1}"
            tcol = BLUE if ta == 1 else RED
            if rng_m > 400:
                self.marker(ax, cam, ac[ta]['p'], tcol, f"{'BLUE' if ta == 1 else 'RED'}  {rng_m / 1000:.2f} km", 's')
            vt = F.vel[i, ta]
            closing = float(np.dot(pick['v'], los) - np.dot(vt, los))
            alt = -pick['p'][2]
            lines = [f"{name} -> {'BLUE' if ta == 1 else 'RED'}",
                     f"t+     {F.mt[i, j]:6.1f} s" if 'held' not in pick else "ended",
                     f"Mach   {np.linalg.norm(pick['v']) / sound(alt):6.2f}  ({'BURN' if pick['burning'] else 'COAST'})",
                     f"range  {rng_m / 1000:6.2f} km",
                     f"close  {closing:6.0f} m/s",
                     f"tgo    {rng_m / closing:6.1f} s" if closing > 1 and 'held' not in pick else "tgo       -   "]
            title, tcol2 = (f'MISSILE CAM  {name}', MSL if F.m_owner[j] == 0 else '#ffd27f')
            if 'held' in pick:
                col = '#ff6b5e' if 'HIT' in pick['held'] else '#7ee787'
                self._add(ax.text(w / 2, h / 2 - 120, pick['held'], color=col, fontsize=15, fontweight='bold', ha='center',
                                  va='center', zorder=21, bbox=dict(boxstyle='round,pad=0.4', fc=(0.05, 0.07, 0.1, 0.75), ec=col, lw=1.2)))
            sub = ('behind the missile, looking down its line of sight to the target (true scale)' if F.m_owner[j] == 0
                   else 'enemy missile coming at red (true scale)')
        else:
            self.marker(ax, cam, ac[1]['p'], BLUE, f"BLUE  {rng_m / 1000:.1f} km", 's')
            lines = ['no missile in flight', f"red -> blue  {rng_m / 1000:6.2f} km"]
            title, tcol2 = ('RED  line of sight to BLUE', '#f4f7fb')
            sub = 'from the red nose toward blue; switches to the missile at launch'
        self._add(ax.text(10, 10, '\n'.join(lines), color='#f4f7fb', fontsize=9.5, family='DejaVu Sans Mono', va='top',
                          zorder=20, bbox=dict(boxstyle='round,pad=0.4', fc=(0.05, 0.07, 0.1, 0.55), ec='none')))
        self._add(ax.text(10, h - 30, title, color=tcol2, fontsize=14, fontweight='bold', va='bottom', zorder=20,
                          bbox=dict(boxstyle='round,pad=0.35', fc=(0.05, 0.07, 0.1, 0.6), ec=tcol2, lw=1.2)))
        self._add(ax.text(10, h - 8, sub, color='#f4f7fb', fontsize=8.5, va='bottom', zorder=20, alpha=0.85))

    def frame(self, tau, rate, vid_t):
        F = self.F
        self._clear()
        rng = np.random.default_rng(int(tau * 1000))
        flick = 0.9 + 0.2 * rng.random()
        ac, msls, i = self.scene(F, tau)
        if self.mcam:
            self.main_view(self.ax_main, F, ac, msls, tau, rate, vid_t, flick, hfov=40,
                           title='RED  trained policy', title_color=RED)
            self.missile_view(self.ax_main2, F, ac, msls, tau, flick)
        elif self.G is None:
            self.main_view(self.ax_main, F, ac, msls, tau, rate, vid_t, flick)
        else:
            # the same camera rule, each side computed only from its own simulator's record
            self.main_view(self.ax_main, F, ac, msls, tau, rate, vid_t, flick, hfov=36,
                           title='NeuralPlane  lag_f16  (GPU port)', title_color='#ffffff')
            acg, msg, _ = self.scene(self.G, tau)
            self.main_view(self.ax_main2, self.G, acg, msg, tau, rate, vid_t, flick, hfov=36,
                           title='LAG  (JSBSim 1.1.10, CPU)', title_color=GHOST, playback=False)

        # ---------------- overview
        ax = self.ax_ov
        w, h = ax._wh
        cen = F.lerp(F.ov_cen, tau)
        spread = F.lerp(F.ov_spread, tau)
        ex = 2.5                                           # altitude exaggeration
        to_v = lambda P: np.stack([P[..., 0], P[..., 1], P[..., 2] * ex], -1)
        az = math.radians(205 + 3.0 * vid_t)
        el = math.radians(24)
        vdir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        focal = w / (2 * math.tan(math.radians(25)))
        D = spread * 1.35 / (h / 2 / focal) + 2000
        c3 = to_v(cen)
        c3[2] = c3[2] * 0.6
        ocam = Camera(c3 - D * vdir, c3, w, h, 50)
        self.sky(ax, ocam)
        self.ground(ax, ocam, tile=max(4000.0, D / 14), radius=1.8 * D, zorder=1, haze_km=max(60.0, D / 400), grid=False)
        # tracks, their shadows on the ground, and drop lines
        for a, col in ((0, RED), (1, BLUE)):
            P = F.pos[:i + 1:6, a]
            if len(P) > 1:
                self.polyline(ax, ocam, to_v(P), col, 1.6, 0.95, zorder=4)
                Pg = P.copy()
                Pg[:, 2] = 0
                self.polyline(ax, ocam, Pg, '#1b2116', 1.2, 0.35, zorder=2)
            pa = to_v(ac[a]['p'])
            pg = pa.copy()
            pg[2] = 0
            self.polyline(ax, ocam, np.stack([pa, pg]), col, 0.8, 0.5, zorder=3, dashes=True)
        if self.G is not None:
            ig = min(i, self.G.T - 1)
            for a in range(2):
                P = self.G.pos[:ig + 1:6, a]
                if len(P) > 1:
                    self.polyline(ax, ocam, to_v(P), '#3ee6ff', 1.0, 0.9, zorder=4.5, dashes=True)
        for j in range(F.n_m):
            fl = F.mstat[:i + 1, j] == 0
            if fl.any():
                P = F.mpos[:i + 1, j][fl][::4]
                if len(P) > 1:
                    self.polyline(ax, ocam, to_v(P), MSL, 1.2, 0.9 if F.mstat[i, j] == 0 else 0.45, zorder=4)
        # enlarged models
        polys, cols, depth = [], [], []
        sc = 34 * D / (focal * 15)
        for a, A in enumerate(ac):
            R = np.diag([1, 1, ex]) @ A['R']
            R = R / np.linalg.norm(R, axis=0, keepdims=True)
            pp, cc, dd = self.mesh_polys(self.models[a], R, to_v(A['p']), ocam, scale=sc, ctrl=A['ctrl'], hide=A['hide'])
            polys.append(pp), cols.append(cc), depth.append(dd)
        for m in msls:
            pp, cc, dd = self.mesh_polys(self.msl_model, self.msl_R(m['v'] * np.array([1, 1, ex])), to_v(m['p']), ocam, scale=sc * 1.6)
            polys.append(pp), cols.append(cc), depth.append(dd)
        if polys:
            self.draw_polys(ax, np.concatenate(polys), np.concatenate(cols), np.concatenate(depth), zorder=6)
        for a, A in enumerate(ac):
            p2 = ocam.proj(ocam.cam(to_v(A['p'])))
            self._add(ax.text(p2[0] + 14, p2[1] - 12, f"{('RED (tree)' if a == 0 else 'BLUE (tree)') if F.bt and F.info.split(' pilot=')[1].startswith('bt ') else ('RED (policy)' if a == 0 else 'BLUE (scripted)' if not F.bt else 'BLUE (tree)')}\n{A['p'][2] / -FT / 1000:.1f}k ft",
                              color=RED if a == 0 else BLUE, fontsize=8, fontweight='bold', zorder=10))
        for m in msls:
            p2 = ocam.proj(ocam.cam(to_v(m['p'])))
            self._add(ax.text(p2[0] + 8, p2[1] + 12, f"M{m['j'] % F.M + 1}", color=MSL, fontsize=8, fontweight='bold', zorder=10))
        self._add(ax.text(8, 8, 'OVERVIEW', color=TXT, fontsize=10, fontweight='bold', va='top', zorder=11))
        self._add(ax.text(8, 26, f'models enlarged x{sc:.0f}, altitude x{ex:g}', color='#28303a', fontsize=8, va='top', zorder=11))
        self._add(ax.text(w - 8, 8, f'{2 * spread / 1000:.0f} km across', color='#28303a', fontsize=8, va='top', ha='right', zorder=11))

        # ---------------- info and charts
        self.info(ac, msls, tau, i)
        self.update_charts(tau)

        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())

    def polyline(self, ax, cam, P, color, lw, alpha, zorder, dashes=False):
        C = cam.cam(P)
        ok = C[:, 2] > 1
        segs = [cam.proj(C[q:q + 2]) for q in range(len(C) - 1) if ok[q] and ok[q + 1]]
        if segs:
            self._add(ax.add_collection(LineCollection(segs, colors=[(*to_rgb(color), alpha)], linewidths=lw, zorder=zorder,
                                                       linestyles='--' if dashes else '-')))

    def marker(self, ax, cam, P, color, text, mk, min_px=0):
        w, h = ax._wh
        C = cam.cam(P)
        if C[2] > 1:
            p2 = cam.proj(C)
            if 0 < p2[0] < w and 0 < p2[1] < h:
                self._add(ax.scatter([p2[0]], [p2[1]], s=70, marker=mk, facecolors='none', edgecolors=color, linewidths=1.4, zorder=12))
                self._add(ax.text(p2[0] + 10, p2[1] - 10, text, color=color, fontsize=9, fontweight='bold', zorder=12))
                return
        # off screen or behind: arrow at the edge pointing to it
        v = np.array([C[0], C[1]])
        if np.linalg.norm(v) < 1e-6:
            return
        v = v / np.linalg.norm(v)
        cx, cy = w / 2, h / 2
        s_ = min((w / 2 - 40) / max(abs(v[0]), 1e-6), (h / 2 - 40) / max(abs(v[1]), 1e-6))
        x, y = cx + v[0] * s_, cy + v[1] * s_
        self._add(ax.annotate('', xy=(x + v[0] * 22, y + v[1] * 22), xytext=(x, y),
                              arrowprops=dict(arrowstyle='-|>', color=color, lw=2), zorder=12))
        tx = float(np.clip(x - v[0] * 30, 110, w - 110))
        ty = float(np.clip(y - v[1] * 18 + self._mk_off, 20, h - 20))
        self._mk_off += 16
        if tx < 330 and ty < 175:                         # keep clear of the HUD box
            ty = 175 + self._mk_off
        self._add(ax.text(tx, ty, text + ('  (behind)' if C[2] <= 1 else ''), color=color, fontsize=9,
                          fontweight='bold', ha='center', va='center', zorder=12))

    def hud(self, ax, ac, msls, tau, rate, vid_t, D=None, title=None, title_color='#f4f7fb', playback=True):
        F, me = D or self.F, ac[0]
        w, h = ax._wh
        split = self.split
        i = F.nearest(tau)
        s = F.s[i, 0]
        vt = s[6]
        roll = math.degrees(me['ang'][0]) % 360
        roll = roll - 360 if roll > 180 else roll
        lines = ([] if split else [f"RED  {'tree' if self.label.split('|')[0].strip() == 'bt' else 'policy  ' + self.label.split('|')[0].strip()}"]) + [
                 f"t      {tau:7.2f} s",
                 f"speed  {vt / KT:8.2f} kt  M{vt * FT / sound(s[2] * FT):.3f}",
                 f"alt    {s[2]:8.1f} ft",
                 f"g      {F.nz[i, 0]:8.3f}",
                 f"AoA    {math.degrees(s[7]):8.3f}°",
                 f"roll   {roll:+8.3f}°",
                 f"pitch  {math.degrees(s[4]):+8.3f}°",
                 f"hdg    {math.degrees(s[5]) % 360:8.3f}°"]
        fs = 9.5 if split else 10.5
        self._add(ax.text(10, 10, '\n'.join(lines), color='#f4f7fb', fontsize=fs, family='DejaVu Sans Mono', va='top',
                          zorder=20, bbox=dict(boxstyle='round,pad=0.4', fc=(0.05, 0.07, 0.1, 0.55), ec='none')))
        if playback:
            rtxt = 'x1 (real time)' if abs(rate - 1) < 0.02 else (f'x{rate:.2f} SLOW MOTION' if rate < 1 else f'x{rate:.1f}')
            self._add(ax.text(w - 10, 10, f"playback {rtxt}\nvideo {vid_t:5.1f} s", color='#f4f7fb', fontsize=fs,
                              family='DejaVu Sans Mono', ha='right', va='top', zorder=20,
                              bbox=dict(boxstyle='round,pad=0.4', fc=(0.05, 0.07, 0.1, 0.55), ec='none')))
        warn = [m for m in msls if F.m_target[m['j']] == 0]
        if warn:
            d = min(np.linalg.norm(m['p'] - me['p']) for m in warn)
            self._add(ax.text(w / 2 if not split else w - 10, 14 if not split else 75, f"MISSILE WARNING  {d / 1000:.3f} km",
                              color='#ff6b5e', fontsize=12 if split else 13, fontweight='bold',
                              ha='center' if not split else 'right', va='top', zorder=20,
                              bbox=dict(boxstyle='round,pad=0.35', fc=(0.2, 0.02, 0.02, 0.55), ec='#ff6b5e', lw=1)))
        for (te, kind, j, text) in F.events:
            if te <= tau <= te + 3.0:
                col = MSL if kind == 'launch' else ('#7ee787' if 'MISSED' in text else '#ff6b5e')
                self._add(ax.text(w / 2, h - 80, text, color=col, fontsize=13 if split else 15, fontweight='bold', ha='center',
                                  va='center', zorder=20, bbox=dict(boxstyle='round,pad=0.4', fc=(0.05, 0.07, 0.1, 0.7), ec=col, lw=1.2)))
                break
        if title:
            self._add(ax.text(10, h - 30, title, color=title_color, fontsize=14, fontweight='bold', va='bottom', zorder=20,
                              bbox=dict(boxstyle='round,pad=0.35', fc=(0.05, 0.07, 0.1, 0.6), ec=title_color, lw=1.2)))
        self._add(ax.text(10, h - 8, self.cam_mode if not split else self.cam_mode.split('(')[0].strip(), color='#f4f7fb',
                          fontsize=8.5, va='bottom', zorder=20, alpha=0.85))

    def info(self, ac, msls, tau, i):
        F, ax = self.F, self.ax_info
        w, h = ax._wh
        rows = []
        for a, A in enumerate(ac):
            s = F.s[i, a]
            act = F.act[i, a]
            dec = ''
            if a == 0 and len(F.hdg_opts) > int(act[0]):
                dec = f"  cmd hdg {F.hdg_opts[int(act[0])]:+4.0f}° climb {F.climb_opts[int(act[1])]:+3.0f}° spd {F.spd_opts[int(act[2])]:.0f}"
            st = '' if A['alive'] else '  LOST'
            if F.bt:
                nd = int(F.btnode[i, a])
                leaf = self.BT_SHORT.get(F.btnames[nd], F.btnames[nd]) if nd >= 0 else '-'
                di = max(int(np.searchsorted(F.dstep, i, 'right')) - 1, 0)
                o = F.dobs[di, a]
                warn = f" WARN {o[24] * 20:4.1f}km" if o[21] > 0.5 else ''
                rows.append((RED if a == 0 else BLUE,
                             f"{'RED ' if a == 0 else 'BLUE'} {s[6] / KT:3.0f}kt {s[2] / 1000:4.1f}kft {F.nz[i, a]:3.1f}g [{leaf:12s}] "
                             f"hdg{F.hdg_opts[int(act[0])]:+4.0f} clb{F.climb_opts[int(act[1])]:+3.0f} v{F.spd_opts[int(act[2])]:.0f}"
                             f"{warn}{st}"))
                continue
            rows.append((RED if a == 0 else BLUE,
                         f"{'RED ' if a == 0 else 'BLUE'} {s[6] / KT:4.0f} kt {s[2] / 1000:5.1f}k ft {F.nz[i, a]:4.1f} g "
                         f"thr {F.u[i, a, 0] / 1000:4.1f}k lbf{dec}{st}"))
        for j in range(F.n_m):
            stv = F.mstat[i, j]
            if stv == -1 and not (F.mstat[:i + 1, j] != -1).any():
                continue
            name = f"{'RED' if F.m_owner[j] == 0 else 'BLUE'} M{j % F.M + 1}"
            tgt = F.pos[i, F.m_target[j]]
            if stv == 0:
                v = np.linalg.norm(F.mvel[i, j])
                ph = 'BOOST' if F.mt[i, j] <= F.t_thrust else 'COAST'
                rows.append((MSL, f"{name:8s} {ph}  M{v / sound(-F.mpos[i, j, 2]):.2f}  range {np.linalg.norm(F.mpos[i, j] - tgt) / 1000:6.2f} km"
                                  f"  t+{F.mt[i, j]:4.1f} s"))
            else:
                res = {1: 'HIT', 2: 'MISSED'}.get(int(stv), '-')
                rows.append(('#7ee787' if res == 'MISSED' else '#ff6b5e',
                             f"{name:8s} {res}  closest {F.cpa[j][1]:.0f} m at t={F.cpa[j][0]:.1f} s"))
        if self.G is not None:
            g = self.gap_now(i)
            rows.append(('#3ee6ff', f"LAG gap  pos {g[0] * 1000:7.3f} mm  att {g[1]:.1e}°  surf {g[2]:.1e}°  missiles {g[3] * 1000:6.2f} mm"))
        y = 10
        self._add(ax.text(8, y, 'STATE', color=TXT, fontsize=10, fontweight='bold', va='top'))
        y += 22
        for col, t in rows[:8]:
            self._add(ax.text(8, y, t, color=col, fontsize=9, family='DejaVu Sans Mono', va='top'))
            y += 18

    def update_charts(self, tau):
        F = self.F
        i = F.nearest(tau)
        lo = max(0, i - int(8.0 / F.dt))
        t = F.t[lo:i + 1] - tau
        s, u, c = F.s[lo:i + 1, 0], F.u[lo:i + 1, 0], F.cmd[lo:i + 1, 0]
        deg = np.degrees
        roll = (deg(F.ang[lo:i + 1, 0, 0]) + 180) % 360 - 180
        data = [[roll, deg(s[:, 4])], [deg(s[:, 9]), deg(s[:, 10]), deg(s[:, 11])], [deg(s[:, 7]), deg(s[:, 8])],
                [F.nz[lo:i + 1, 0]], [u[:, 1], u[:, 2], u[:, 3], u[:, 4]], [c[:, 1], c[:, 2], c[:, 3], c[:, 0]]]
        mins = [20, 10, 4, 1, 4, 0.2]
        charts = self.charts
        gdata = [[]] * 6
        if F.bt and self.G is None:
            ax, lines, _ = self.charts[5]
            tt = F.t[:i + 1]
            for a, ln in enumerate(lines[:2]):     # red, blue (a ghost adds lines after them)
                ln.set_data(tt[::3], self.bt_y[F.btnode[:i + 1:3, a]] + (0.12 if a == 0 else -0.12))
                ln.set_drawstyle('steps-post')
            self._add(ax.axvline(tau, color='white', lw=0.8, alpha=0.7))
            charts, data, mins = self.charts[:5], data[:5], mins[:5]
        if self.G is not None:
            G = self.G
            ig = min(i, G.T - 1)
            lg = max(0, min(lo, ig))
            tg = G.t[lg:ig + 1] - tau
            sg, ug = G.s[lg:ig + 1, 0], G.u[lg:ig + 1, 0]
            rg = (deg(G.ang[lg:ig + 1, 0, 0]) + 180) % 360 - 180
            gdata = [[rg, deg(sg[:, 4])], [deg(sg[:, 9]), deg(sg[:, 10]), deg(sg[:, 11])], [deg(sg[:, 7]), deg(sg[:, 8])],
                     [G.nz[lg:ig + 1, 0]], [ug[:, 1], ug[:, 2], ug[:, 3], ug[:, 4]]]
            ax, lines, _ = self.charts[5]
            gp = np.nan_to_num(self.gaps[:i + 1])
            tt = F.t[:i + 1]
            for q, ln in enumerate(lines):
                ln.set_data(tt[::2], gp[::2, q])
            ax.set_xlim(0, max(F.t[-1], 1))
            ax.set_ylim(-0.05, 1.0)
            mx = self.gaps_max[i]
            self._add(ax.text(0.99, 0.55, f"largest so far:  position {max(mx[0], mx[1]) * 1000:.3f} mm\n"
                                          f"attitude {mx[2]:.1e}°   surfaces {mx[3]:.1e}°\n(scale: top of chart = 1 m or 1°)",
                              transform=ax.transAxes, ha='right', va='center', color=GHOST, fontsize=9, family='DejaVu Sans Mono'))
            charts, data, mins = self.charts[:5], data[:5], mins[:5]
        for n_, ((ax, lines, glines), ys, mspan) in enumerate(zip(charts, data, mins)):
            lo_, hi_ = np.inf, -np.inf
            for q, (ln, y) in enumerate(zip(lines, ys)):
                if ln.get_label() == 'roll φ':
                    y = y.copy()
                    y[np.abs(np.diff(y, prepend=y[0])) > 180] = np.nan
                if glines:
                    yg = gdata[n_][q].copy()
                    if ln.get_label() == 'roll φ':
                        yg[np.abs(np.diff(yg, prepend=yg[0])) > 180] = np.nan
                    glines[q].set_data(tg, yg)
                ln.set_data(t, y)
                if len(y) and np.isfinite(y).any():
                    lo_, hi_ = min(lo_, np.nanmin(y)), max(hi_, np.nanmax(y))
            if not np.isfinite(lo_):
                lo_, hi_ = -1, 1
            mid, span = (lo_ + hi_) / 2, max(hi_ - lo_, mspan)
            ax.set_ylim(mid - 0.6 * span, mid + 0.6 * span)
            ax.set_xlim(-8, 0.05)


def sound(alt_m):
    T = 288.15 - 0.0065 * min(max(alt_m, 0.0), 11000.0)
    return math.sqrt(1.4 * 287.05 * T)


def clip_near(poly, near):
    out = []
    n = len(poly)
    for q in range(n):
        a, b = poly[q], poly[(q + 1) % n]
        ia, ib = a[2] > near, b[2] > near
        if ia:
            out.append(a)
        if ia != ib:
            s_ = (near - a[2]) / (b[2] - a[2])
            out.append(a + s_ * (b - a))
    return np.array(out) if out else np.zeros((0, 3))


# ====================================================================== parallel encoding
def _all_cpus():
    # numpy's BLAS can pin the process to one core when it loads; workers forked from it would all share that core
    try:
        os.sched_setaffinity(0, range(os.cpu_count() or 1))
    except (AttributeError, OSError):
        pass


def _worker(job):
    _all_cpus()
    path, k, t0, t1, realtime, label, taus, rates, vts, seg_path, ghost, mcam = job
    F = Fight(path, k, t0, t1)
    rd = Renderer(F, label, Fight(ghost, k) if ghost else None, mcam)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    p = subprocess.Popen([ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', f'{W_PX}x{H_PX}',
                          '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '17', '-pix_fmt', 'yuv420p',
                          '-threads', '2', seg_path], stdin=subprocess.PIPE)
    for tau, r, vt in zip(taus, rates, vts):
        img = rd.frame(tau, r, vt)
        p.stdin.write(img.tobytes())
    p.stdin.close()
    p.wait()
    return seg_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('rec')
    ap.add_argument('--fight', type=int, default=0)
    ap.add_argument('--t0', type=float, default=0.0)
    ap.add_argument('--t1', type=float, default=1e9)
    ap.add_argument('--realtime', action='store_true')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--still', type=float, default=None, help='render one PNG at this sim time and stop')
    ap.add_argument('--out', default=None)
    ap.add_argument('--missile-cam', action='store_true', help='right half of the main view: camera behind the missile in flight')
    ap.add_argument('--ghost', default=None, help='rec60 .npz of the same fights in the other simulator (LAG), drawn as a wireframe')
    args = ap.parse_args()
    _all_cpus()

    F = Fight(args.rec, args.fight, args.t0, args.t1)
    info = F.info
    label = f"{info.split(' pilot=')[1].split(' ')[0]} | {info} | fight {args.fight}"
    tag = os.path.basename(args.rec).replace('rec60_', '').replace('.npz', '')
    if args.missile_cam:
        tag += '_mslcam'
    if args.ghost:
        tag += '_vsLAG'
    if args.still is not None:
        rd = Renderer(F, label, Fight(args.ghost, args.fight) if args.ghost else None, args.missile_cam)
        taus, rate = playback_times(F, args.realtime)
        r = 1.0 if args.realtime else float(rate[F.idx(args.still)[0]])
        img = rd.frame(args.still, r, 0.0)
        out = args.out or os.path.join(OUT_DIR, f'still_fight{args.fight}_{args.still:.2f}s_{tag}.png')
        plt.imsave(out, img)
        print('saved', out)
        return
    if args.realtime:
        taus = playback_times(F, True)
        rates = np.ones(len(taus))
    else:
        taus, rate = playback_times(F)
        rates = np.array([rate[F.idx(t)[0]] for t in taus])
    vts = np.arange(len(taus)) / FPS
    print(f'{len(taus)} frames = {len(taus) / FPS:.1f} s of video for {F.t1 - F.t0:.1f} s of flight; {args.workers} workers', flush=True)
    base = args.out or os.path.join(OUT_DIR, f"fight{args.fight}_{tag}{'_realtime' if args.realtime else ''}.mp4")
    out, n = base, 1
    while os.path.exists(out):
        out = base.replace('.mp4', f'_v{n}.mp4')
        n += 1
    seg_dir = out.replace('.mp4', '_segments')
    os.makedirs(seg_dir, exist_ok=True)
    chunks = np.array_split(np.arange(len(taus)), args.workers)
    jobs = [(args.rec, args.fight, args.t0, args.t1, args.realtime, label, taus[c], rates[c], vts[c],
             os.path.join(seg_dir, f'seg{q:03d}.mp4'), args.ghost, args.missile_cam) for q, c in enumerate(chunks) if len(c)]
    t_start = time.time()
    with mproc.get_context('fork').Pool(len(jobs)) as pool:
        for q, sp in enumerate(pool.imap(_worker, jobs)):
            print(f'  segment {q + 1}/{len(jobs)} done ({time.time() - t_start:.0f} s)', flush=True)
    lst = os.path.join(seg_dir, 'list.txt')
    with open(lst, 'w') as f:
        for j in jobs:
            f.write(f"file '{j[-3]}'\n")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst,
                    '-c', 'copy', '-movflags', '+faststart', out], check=True)
    print('saved', out, f'({time.time() - t_start:.0f} s)')


if __name__ == '__main__':
    main()
