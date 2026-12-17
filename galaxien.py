"""Zwei Galaxien verschmelzen, als ASCII-Animation.

Technik: Partikel statt Raymarching. Einmal vorab wird eine Gezeitensimulation
gerechnet (zwei Kerne mit Gravitation und Reibung, rund 100 000 Sterne als
Testteilchen, Prinzip Toomre & Toomre). Jedes Bild verteilt die Teilchen auf das
Zellraster. Kernglanz, Staub, Schockring, Jets und Quasar kommen darueber.

Ablauf (24 s Schleife):
  0.0 -  3.0  Einblenden, zwei Spiralgalaxien treiben aufeinander zu
  3.0 -  7.0  Erster Vorbeiflug (naechster Abstand 4.7 s), Bruecke, Schweife reissen auf
  7.0 - 12.0  Galaxien entfernen sich, lange Gezeitenschweife, Kamera kreist
 12.0 - 16.5  Rueckfall, Kerne verschmelzen, Starburst (rosa Knoten)
 16.5         Schwarze Loecher verschmelzen: Blitz, blauer Schockring, Jets, Quasar
 17.0 - 22.5  Kamera steigt ueber die neue elliptische Galaxie
 22.5 - 24.0  Abblenden, Schleife

Aufruf:
  python galaxien.py --sim                         (Simulation neu rechnen, ~2 min)
  python galaxien.py --preview 2 4.7 8 12 16 16.7 19 22  (Standbilder + Kontaktbogen)
  python galaxien.py --out galaxien.mp4            (ganzes Video)
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from ascii_core import AsciiCanvas, VideoWriter, fsmooth, lerp, normalize

CYCLE = 24.0
FPS = 30
NFRAMES = int(CYCLE * FPS)
SIM_SCALE = 5.0          # Simulationszeit pro Videosekunde
SUBSTEPS = 12            # Integrationsschritte pro Bild
T_PERI1 = 4.7
T_BH = 16.5              # Schwarze Loecher verschmelzen
T_FADE = 22.6

# Zeitverzerrung (v2): Anfang schneller, ab der Verschmelzung Originaltempo
WARP_SPEED = 1.6
WARP_T0, WARP_T1 = 10.0, 12.5


def _build_warp():
    ts = np.linspace(0, CYCLE, 24001)
    speed = 1 + (WARP_SPEED - 1) * (1 - np.clip((ts - WARP_T0) / (WARP_T1 - WARP_T0), 0, 1) ** 2
                                    * (3 - 2 * np.clip((ts - WARP_T0) / (WARP_T1 - WARP_T0), 0, 1)))
    tv = np.concatenate([[0], np.cumsum((1 / speed[1:] + 1 / speed[:-1]) / 2 * np.diff(ts))])
    return ts, tv


_WARP_TS, _WARP_TV = _build_warp()
VIDEO_LEN = float(_WARP_TV[-1])


def scene_time(tv):
    """Videozeit -> Szenenzeit."""
    return float(np.interp(tv, _WARP_TV, _WARP_TS))

TEXT_A = "spiral galaxy "
TEXT_B = "tidal tails "
TEXT_C = "quasar "

MA, MB = 1.0, 0.55
EPS_A, EPS_B = 1.0, 0.8
EPS_AB = 1.07
NA, NB = 64000, 40000

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")

# Farben
C_BULGE_A = np.array([1.0, 0.82, 0.6], np.float32)
C_DISK_A = np.array([1.0, 0.36, 0.1], np.float32)
C_ARM_A = np.array([1.0, 0.62, 0.3], np.float32)
C_BULGE_B = np.array([1.0, 0.86, 0.72], np.float32)
C_DISK_B = np.array([0.5, 0.32, 1.0], np.float32)
C_ARM_B = np.array([0.45, 0.68, 1.0], np.float32)
C_HII = np.array([1.0, 0.25, 0.55], np.float32)
C_SHOCK = np.array([0.5, 0.75, 1.0], np.float32)
C_JET = np.array([0.6, 0.8, 1.0], np.float32)

SKY_BAND = normalize(np.array([0.3, 1.0, -0.4], np.float32))


# ================================================================ Simulation
def core_orbit():
    """Bahn der beiden Kerne, fein integriert. Liefert xa, xb je Teilschritt (Mitte)."""
    sep, b, vf = 13.0, 5.5, 1.05
    k1, k2, tk = 0.08, 1.0, 13.5
    M = MA + MB
    xa = np.array([-sep * MB / M, -b * MB / M, 0.0])
    xb = np.array([sep * MA / M, b * MA / M, 0.0])
    vpar = math.sqrt(2 * M / math.hypot(sep, b)) * vf
    v = np.array([-vpar, 0.0, 0.0])
    va, vb = -v * MB / M, v * MA / M
    dts = 1.0 / FPS * SIM_SCALE / SUBSTEPS
    fine = 10
    dt = dts / fine
    n = NFRAMES * SUBSTEPS
    A = np.zeros((n, 3))
    B = np.zeros((n, 3))
    for s in range(n):
        for f in range(fine):
            t = (s * fine + f) * dt / SIM_SCALE
            d = xb - xa
            r = np.linalg.norm(d)
            a = -M * d / (r * r + EPS_AB ** 2) ** 1.5
            vr = vb - va
            ramp = min(max((t - tk) / 2, 0), 1)
            k = k1 + k2 * ramp
            a = a - k * vr * math.exp(-(r / 2.5) ** 2) - 0.02 * k2 * ramp * vr
            va = va - a * dt * MB / M
            vb = vb + a * dt * MA / M
            xa = xa + va * dt
            xb = xb + vb * dt
            if f == fine // 2:
                A[s], B[s] = xa, xb
        # nach der Verschmelzung beide Kerne sanft ins Zentrum ziehen
        tv = s / SUBSTEPS / FPS
        if tv > T_BH - 0.4:
            mix = min((tv - (T_BH - 0.4)) / 0.4, 1)
            com = (xa * MA + xb * MB) / M
            xa = lerp(xa, com, 0.15 * mix)
            xb = lerp(xb, com, 0.15 * mix)
            if tv > T_BH:
                xa, xb = com.copy(), com.copy()
                va = vb = (va * MA + vb * MB) / M
            A[s], B[s] = xa, xb
    return A, B, dts


def disk_basis(axis):
    n = normalize(np.asarray(axis, np.float64))
    e1 = normalize(np.cross(n, [0.3, 0.1, 1.0]))
    e2 = np.cross(n, e1)
    return n, e1, e2


def make_galaxy(rng, N, M, eps, rd, rmax, axis, center, vel, arms, tag, t_arm):
    """Scheibe mit Spiralarmen plus Bulge. Gibt Positionen, Geschwindigkeiten und Attribute."""
    n, e1, e2 = disk_basis(axis)
    nb = int(N * 0.16)
    nd = N - nb
    # Scheibe: exponentiell, Arme als logarithmische Spiralen
    r = rng.gamma(2.0, rd, nd)
    r = np.where(r > rmax, rng.uniform(0.3, rmax, nd), r)
    r = np.maximum(r, 0.25)
    om = np.sqrt(M / (r * r + eps * eps) ** 1.5)
    pitch = math.radians(17)
    in_arm = rng.random(nd) < 0.72
    k = rng.integers(0, arms, nd)
    spread = rng.normal(0, 0.28, nd) * (0.6 + 0.4 * r / rmax)
    th_arm = k * 2 * math.pi / arms - np.log(r / 0.6) / math.tan(pitch) + spread
    th = np.where(in_arm, th_arm, rng.uniform(0, 2 * math.pi, nd))
    th = th - om * t_arm  # so dass die Arme zur Zeit t_arm sauber stehen
    h = rng.normal(0, 0.06 + 0.02 * r, nd)
    cx, sx = np.cos(th), np.sin(th)
    P = r[:, None] * (cx[:, None] * e1 + sx[:, None] * e2) + h[:, None] * n
    vc = om * r
    V = vc[:, None] * (-sx[:, None] * e1 + cx[:, None] * e2)
    V += rng.normal(0, 0.02, (nd, 3))
    # Bulge: kugelig, Kreisbahnen mit zufaelliger Ausrichtung
    rb = np.abs(rng.normal(0, 0.45, nb)) + 0.05
    u = normalize(rng.normal(size=(nb, 3)))
    w = normalize(np.cross(u, rng.normal(size=(nb, 3))))
    Pb = u * rb[:, None]
    vb = np.sqrt(M * rb * rb / (rb * rb + eps * eps) ** 1.5) * 0.9
    Vb = w * vb[:, None]
    pos = np.concatenate([P, Pb]) + center
    v = np.concatenate([V, Vb]) + vel
    kind = np.concatenate([np.where(in_arm, 1, 0), np.full(nb, 2)]).astype(np.int8)
    gal = np.full(N, tag, np.int8)
    rr = np.concatenate([r, rb])
    return pos, v, kind, gal, rr


def simulate():
    os.makedirs(CACHE, exist_ok=True)
    print("Kernbahn ...", file=sys.stderr, flush=True)
    A, B, dts = core_orbit()
    rng = np.random.default_rng(11)
    M = MA + MB
    # Anfangsgeschwindigkeiten der Kerne wie in core_orbit
    sep, b, vf = 13.0, 5.5, 1.05
    vpar = math.sqrt(2 * M / math.hypot(sep, b)) * vf
    v = np.array([-vpar, 0.0, 0.0])
    xa0 = np.array([-sep * MB / M, -b * MB / M, 0.0])
    xb0 = np.array([sep * MA / M, b * MA / M, 0.0])
    t_arm = 1.2 * SIM_SCALE
    ga = make_galaxy(rng, NA, MA, EPS_A, 1.05, 5.0, [0.15, -0.35, 1.0], xa0, -v * MB / M, 2, 0, t_arm)
    gb = make_galaxy(rng, NB, MB, EPS_B, 0.75, 3.6, [0.75, 0.55, -0.45], xb0, v * MA / M, 2, 1, t_arm * 0.8)
    pos = np.concatenate([ga[0], gb[0]]).astype(np.float64)
    vel = np.concatenate([ga[1], gb[1]]).astype(np.float64)
    kind = np.concatenate([ga[2], gb[2]])
    gal = np.concatenate([ga[3], gb[3]])
    r0 = np.concatenate([ga[4], gb[4]])
    N = len(pos)
    rng2 = np.random.default_rng(5)
    gas = (kind != 2) & (rng2.random(N) < 0.3)
    seed = rng2.random(N).astype(np.float32)

    out = np.lib.format.open_memmap(os.path.join(CACHE, "pos.npy"), "w+", np.float32, (NFRAMES, N, 3))
    heat_out = np.lib.format.open_memmap(os.path.join(CACHE, "heat.npy"), "w+", np.float16, (NFRAMES, N))
    cores = np.zeros((NFRAMES, 2, 3), np.float32)
    heat = np.zeros(N, np.float64)
    other_is_a = gal == 1
    tau = 0.8 * SIM_SCALE

    def accel(p, xa, xb):
        da = p - xa
        db = p - xb
        ra2 = (da * da).sum(1, keepdims=True)
        rb2 = (db * db).sum(1, keepdims=True)
        return -MA * da / (ra2 + EPS_A ** 2) ** 1.5 - MB * db / (rb2 + EPS_B ** 2) ** 1.5, ra2[:, 0], rb2[:, 0]

    s = 0
    for fr in range(NFRAMES):
        out[fr] = pos
        heat_out[fr] = np.minimum(heat, 60).astype(np.float16)
        cores[fr, 0] = A[min(s, len(A) - 1)]
        cores[fr, 1] = B[min(s, len(B) - 1)]
        for _ in range(SUBSTEPS):
            xa, xb = A[s], B[s]
            pos += vel * (dts / 2)
            a, ra2, rb2 = accel(pos, xa, xb)
            vel += a * dts
            pos += vel * (dts / 2)
            # Gas heizt sich auf, wenn die andere Galaxie nahe kommt (Gezeitenkompression)
            d_other = np.where(other_is_a, ra2, rb2)
            tv = s / SUBSTEPS / FPS
            core_sep = float(np.linalg.norm(xa - xb))
            trig = np.exp(-d_other / 5.0) * (core_sep < 7.5)
            if T_BH - 3.5 < tv < T_BH + 2.5:
                rc2 = (pos * pos).sum(1)
                trig = trig + 0.6 * np.exp(-rc2 / 6.0) * fsmooth((tv - (T_BH - 3.5)) / 1.5)
            heat += gas * trig * dts * 1.2 - heat * dts / tau
            s += 1
        if fr % 60 == 0:
            print(f"Sim {fr}/{NFRAMES}", file=sys.stderr, flush=True)
    out.flush()
    heat_out.flush()
    np.savez(os.path.join(CACHE, "meta.npz"), cores=cores, kind=kind, gal=gal, gas=gas, seed=seed, r0=r0)
    print("fertig", file=sys.stderr)


# ================================================================ Darstellung
CANVAS = None
DATA = None


def canvas():
    global CANVAS
    if CANVAS is None:
        CANVAS = AsciiCanvas(1920, 1080, 6, 10, font_size=10, fps=FPS)
        CANVAS.build_glyphs([TEXT_A, TEXT_B, TEXT_C])
    return CANVAS


def data():
    global DATA
    if DATA is None:
        meta = np.load(os.path.join(CACHE, "meta.npz"))
        DATA = {k: meta[k] for k in meta.files}
        DATA["pos"] = np.load(os.path.join(CACHE, "pos.npy"), mmap_mode="r")
        DATA["heat"] = np.load(os.path.join(CACHE, "heat.npy"), mmap_mode="r")
        kind, gal = DATA["kind"], DATA["gal"]
        N = len(kind)
        col = np.zeros((N, 3), np.float32)
        lum = np.zeros(N, np.float32)
        for g, (cb, cd, ca) in enumerate(((C_BULGE_A, C_DISK_A, C_ARM_A), (C_BULGE_B, C_DISK_B, C_ARM_B))):
            sel = gal == g
            col[sel & (kind == 0)] = cd
            col[sel & (kind == 1)] = ca
            col[sel & (kind == 2)] = cb
        r0 = DATA["r0"]
        seed = DATA["seed"]
        lum[kind == 0] = 0.55
        lum[kind == 1] = 1.0
        lum[kind == 2] = 1.3
        # einzelne helle Sterne fuer Funkeln
        lum *= 0.55 + 0.9 * seed ** 6 * 3
        # Arme nach aussen blauer und heller in den Knoten
        lum *= 1.0 / (1.0 + 0.08 * r0)
        DATA["col"] = col
        DATA["lum"] = lum
        # Schockring und Jet als feste Teilchenwolken
        rng = np.random.default_rng(21)
        nr = 24000
        DATA["ring_phi"] = rng.uniform(0, 2 * math.pi, nr).astype(np.float32)
        DATA["ring_jit"] = rng.normal(0, 1, (nr, 2)).astype(np.float32)
        nj = 9000
        DATA["jet_s"] = rng.random(nj).astype(np.float32)
        DATA["jet_side"] = np.where(rng.random(nj) < 0.5, -1.0, 1.0).astype(np.float32)
        DATA["jet_jit"] = rng.normal(0, 1, (nj, 2)).astype(np.float32)
    return DATA


REMNANT_AXIS = None  # wird nach camera() aus der Blickrichtung um 19 s bestimmt


def camera(t):
    az = -1.95 + 0.045 * t
    el = 0.42
    dist = 23.5
    fov = math.radians(52)
    # langsamer Zug ins Geschehen
    dist = lerp(dist, 27.0, fsmooth((t - 5) / 5))
    el = lerp(el, 0.55, fsmooth((t - 5) / 6))
    dist = lerp(dist, 18.5, fsmooth((t - 11.5) / 5.0))
    # nach dem Quasar aufsteigen
    up = fsmooth((t - 17.0) / 5.5)
    el = lerp(el, 0.85, up)
    dist = lerp(dist, 25.0, up)
    az += 0.35 * up
    target = np.array([0.0, 0.0, 0.0], np.float32)
    # Ziel folgt anfangs leicht der Mitte zwischen den Galaxien
    # Kameraraum: z der Bahnebene ist "oben"
    pos = np.array([dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az),
                    dist * math.sin(el)], np.float32)
    roll = 0.0
    shake = 0.0
    if t > T_BH:
        shake = 0.05 * math.exp(-(t - T_BH) / 0.35)
    if shake > 0:
        j = np.array([math.sin(t * 91.0), math.sin(t * 73.0 + 1.3), math.sin(t * 57.0 + 2.1)], np.float32)
        pos = pos + j * shake
    return pos, target, fov, roll


def _remnant_axis():
    """Jets stehen im Bild etwa senkrecht, Ring erscheint als Ellipse (30 Grad zur Kamera gekippt)."""
    pos, target, fov, roll = camera(19.5)
    fwd, right, up = cam_basis(pos, target, roll)
    a = math.radians(30)
    return normalize(up * math.cos(a) - fwd * math.sin(a) + right * 0.12).astype(np.float32)


def cam_basis(pos, target, roll):
    fwd = normalize(target - pos)
    up0 = np.array([0.0, 0.0, 1.0], np.float32)
    right = normalize(np.cross(fwd, up0))
    up = np.cross(right, fwd)
    cr, sr = math.cos(roll), math.sin(roll)
    right, up = right * cr + up * sr, up * cr - right * sr
    return fwd, right, up


def ray_dirs(cv, pos, target, fov, roll):
    fwd, right, up = cam_basis(pos, target, roll)
    f = (cv.W / 2) / math.tan(fov / 2)
    d = fwd[None] * f + right[None] * cv.pix_u[:, None] + up[None] * cv.pix_v[:, None]
    return normalize(d).astype(np.float32)


def project(cv, P, pos, target, fov, roll):
    fwd, right, up = cam_basis(pos, target, roll)
    rel = P - pos[None]
    z = rel @ fwd
    x = rel @ right
    y = rel @ up
    f = (cv.W / 2) / math.tan(fov / 2)
    zz = np.maximum(z, 1e-3)
    u = f * x / zz / cv.cw + cv.cols / 2 - 0.5
    v = cv.rows / 2 - f * y / zz / cv.ch - 0.5
    return u, v, z


def splat(cv, u, v, z, w3):
    """Bilinear auf das Zellraster verteilen. w3 (n,3) Farbe*Helligkeit."""
    ok = (z > 0.3) & (u > -1) & (u < cv.cols) & (v > -1) & (v < cv.rows)
    u, v, w3 = u[ok], v[ok], w3[ok]
    i0 = np.floor(u).astype(np.int64)
    j0 = np.floor(v).astype(np.int64)
    fu = (u - i0).astype(np.float32)
    fv = (v - j0).astype(np.float32)
    n = cv.rows * cv.cols
    out = np.zeros((n, 3), np.float32)
    for di, dj, wt in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)),
                       (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
        ii = i0 + di
        jj = j0 + dj
        m = (ii >= 0) & (ii < cv.cols) & (jj >= 0) & (jj < cv.rows)
        idx = jj[m] * cv.cols + ii[m]
        for c in range(3):
            out[:, c] += np.bincount(idx, weights=w3[m, c] * wt[m], minlength=n)
    return out.reshape(cv.rows, cv.cols, 3)


def sky(d, t):
    theta = np.arctan2(d[:, 1], d[:, 0])
    phi = np.arcsin(np.clip(d[:, 2], -1, 1))
    bd = d @ SKY_BAND
    band = np.exp(-(bd / 0.22) ** 2)
    wisps = 0.5 + 0.5 * np.sin(theta * 7 + np.sin(phi * 9) * 2) * np.sin(phi * 13 + theta * 3)
    col = np.array([60, 40, 95.0], np.float32)[None] / 255.0 * 0.3 * (band * wisps)[:, None]
    gi = np.floor(theta * 170)
    gj = np.floor(phi * 170)
    h = np.sin(gi * 127.1 + gj * 311.7) * 43758.5453
    h -= np.floor(h)
    h2 = np.sin(gi * 269.5 + gj * 183.3) * 43758.5453
    h2 -= np.floor(h2)
    star = (h > 0.96) * (h2 ** 3) * (0.7 + 0.3 * np.sin(t * 3 + h * 50))
    tint = np.where((h2 > 0.6)[:, None], np.array([0.75, 0.85, 1.0], np.float32),
                    np.array([1.0, 0.88, 0.75], np.float32))
    col += tint * (star * (1.2 + 1.5 * band))[:, None]
    return col.astype(np.float32)


def glow_point(cv, u, v, z, size, color, amp, halo=0.15):
    """Weicher Leuchtfleck um einen projizierten Punkt (Zellkoordinaten)."""
    if z <= 0.3:
        return 0.0
    du = (cv.CC - u) * cv.cw
    dv = (cv.RR - v) * cv.ch
    d = np.sqrt(du * du + dv * dv)
    g = amp * (np.exp(-d / size) + halo * np.exp(-d / (size * 6)))
    return g[..., None] * color[None, None]


def render_color(i):
    cv = canvas()
    D = data()
    nv = int(round(VIDEO_LEN * FPS))
    t = scene_time((i % nv) / FPS)
    ff = min(t * FPS, NFRAMES - 1.0)
    f0 = int(math.floor(ff))
    f1 = min(f0 + 1, NFRAMES - 1)
    a = ff - f0
    fr = f0 if a < 0.5 else f1
    pos, target, fov, roll = camera(t)
    P = np.asarray(D["pos"][f0], np.float32)
    heat = np.asarray(D["heat"][f0], np.float32)
    if a > 1e-4 and f1 != f0:
        P = P * (1 - a) + np.asarray(D["pos"][f1], np.float32) * a
        heat = heat * (1 - a) + np.asarray(D["heat"][f1], np.float32) * a
    zoom = 27.0 / max(float(np.linalg.norm(pos)), 1.0)

    # Sterne
    u, v, z = project(cv, P, pos, target, fov, roll)
    seed = D["seed"]
    tw = 0.8 + 0.2 * np.sin(t * (3 + 5 * seed) + seed * 40)
    w = D["lum"] * tw * 0.085 * zoom ** 2
    w3 = D["col"] * w[:, None]
    # Starburst: aufgeheizte Gaswolken leuchten rosa und blau-weiss
    hk = np.clip(heat, 0, 6)
    burst = (hk ** 1.5) * 0.03 * zoom ** 2
    w3 = w3 + C_HII[None] * burst[:, None] * (seed > 0.35)[:, None] \
        + np.array([0.7, 0.85, 1.0], np.float32)[None] * burst[:, None] * 0.6 * (seed <= 0.35)[:, None]
    stars = splat(cv, u, v, z, w3)

    # Diffuser Schein der Scheiben (unscharf), Staubbaender als Abdunklung
    haze = gaussian_filter(stars, sigma=(1.2, 2.0, 0)) * 0.3
    dust_sel = (D["kind"] == 1) & (seed < 0.25) & (D["r0"] > 1.2)
    dw = np.full(int(dust_sel.sum()), 0.05 * zoom ** 2, np.float32)
    dust = splat(cv, u[dust_sel] + 0.0, v[dust_sel], z[dust_sel], np.repeat(dw[:, None], 3, 1))[..., 0]
    dust = gaussian_filter(dust, sigma=(0.7, 1.1))
    color = (stars + haze) * np.exp(-dust * 1.4)[..., None]
    # dichte Kerne zusammendruecken, damit sie farbig bleiben statt weiss
    L = color.max(-1, keepdims=True)
    color = color / (1.0 + L / 1.6)

    # Kerne
    cores = D["cores"][f0] * (1 - a) + D["cores"][f1] * a
    if t >= T_BH:
        cores = D["cores"][f1]
    merged = t >= T_BH
    for k, (cc, amp, size) in enumerate(((C_BULGE_A, 2.2, 7.0), (C_BULGE_B, 1.6, 5.5))):
        if merged and k == 1:
            continue
        cu, cvv, cz = project(cv, cores[k][None].astype(np.float32), pos, target, fov, roll)
        a = amp * (1.4 if merged else 1.0)
        color = color + glow_point(cv, cu[0], cvv[0], cz[0], size * zoom, cc, a)

    # Quasar: Blitz, Schockring, Jets
    if t >= T_BH - 0.15:
        tq = t - T_BH
        cu, cvv, cz = project(cv, np.zeros((1, 3), np.float32), pos, target, fov, roll)
        flash = 22.0 * math.exp(-max(tq, 0) / 0.18) * fsmooth((tq + 0.15) / 0.15)
        color = color + glow_point(cv, cu[0], cvv[0], cz[0], 10.0 * zoom, np.array([0.85, 0.92, 1.0], np.float32), flash, 0.06)
        color = color + 1.0 * math.exp(-max(tq, 0) / 0.05) * fsmooth((tq + 0.05) / 0.05)
        if tq > 0:
            # Schockring in der Ebene des Ueberrests
            n = _remnant_axis()
            e1 = normalize(np.cross(n, np.array([1.0, 0, 0], np.float32)))
            e2 = np.cross(n, e1)
            R = 13.0 * (1 - math.exp(-tq / 1.6))
            ph = D["ring_phi"]
            jit = D["ring_jit"]
            rr = R + jit[:, 0] * (0.08 + 0.04 * R)
            RP = rr[:, None] * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2) + jit[:, 1:2] * 0.05 * n
            ru, rv, rz = project(cv, RP.astype(np.float32), pos, target, fov, roll)
            ri = 0.22 * math.exp(-tq / 1.8) * zoom ** 2 * (0.6 + 0.4 * np.sin(ph * 9 + tq * 3))
            color = color + splat(cv, ru, rv, rz, C_SHOCK[None] * ri[:, None])
            # zweiter, schwacher Ring
            if tq > 0.25:
                R2 = 9.0 * (1 - math.exp(-(tq - 0.25) / 1.6))
                RP2 = (R2 + jit[:, 0] * 0.15)[:, None] * (np.cos(ph)[:, None] * e1 + np.sin(ph)[:, None] * e2)
                ru, rv, rz = project(cv, RP2.astype(np.float32), pos, target, fov, roll)
                ri2 = 0.05 * math.exp(-(tq - 0.25) / 1.5) * zoom ** 2
                color = color + splat(cv, ru, rv, rz, np.tile(np.array([0.8, 0.6, 1.0], np.float32) * ri2, (len(ph), 1)))
            # Jets entlang der Achse, Material stroemt nach aussen
            grow = fsmooth(tq / 0.8)
            L = 11.0 * grow
            s = (D["jet_s"] + tq * 0.35) % 1.0
            sl = s ** 1.4 * L
            jj = D["jet_jit"]
            width = 0.05 + 0.07 * sl
            JP = (D["jet_side"] * sl)[:, None] * n + (jj[:, 0] * width)[:, None] * e1 + (jj[:, 1] * width)[:, None] * e2
            ju, jv, jz = project(cv, JP.astype(np.float32), pos, target, fov, roll)
            knot = 0.6 + 0.4 * np.sin(sl * 3.0 - tq * 8.0)
            ji = 0.3 * zoom ** 2 * knot * (1 - s) ** 0.5 * grow * (0.55 + 0.45 * math.exp(-tq / 3.0))
            color = color + splat(cv, ju, jv, jz, C_JET[None] * ji[:, None])
            # Quasar-Kern bleibt hell
            q = 2.6 * (0.85 + 0.15 * math.sin(tq * 9))
            color = color + glow_point(cv, cu[0], cvv[0], cz[0], 4.0 * zoom, np.array([0.8, 0.9, 1.0], np.float32), q)

    # Hintergrund
    Dd = ray_dirs(cv, pos, target, fov, roll)
    bg = sky(Dd, t).reshape(cv.rows, cv.cols, 3) * 0.8
    if t >= T_BH:
        bg *= 1 - 0.8 * math.exp(-(t - T_BH) / 0.5)
    color = color + bg * np.exp(-dust * 3)[..., None]

    fade = fsmooth(t / 1.4) * (1 - fsmooth((t - T_FADE) / (CYCLE - 0.15 - T_FADE)))
    return color * fade, t


def render_frame(i):
    cv = canvas()
    color, t = render_color(i)
    if t < T_BH:
        mix = fsmooth((t - 3.6) / 2.4)
        chars = cv.char_grid(i, TEXT_A, TEXT_B, mix)
    else:
        mix = fsmooth((t - T_BH) / 1.2)
        chars = cv.char_grid(i, TEXT_B, TEXT_C, mix)
    return cv.compose(color, chars, exposure=1.0, bloom=0.22, cutoff=0.05, grain_seed=i, saturation=1.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--preview", nargs="*", type=float)
    ap.add_argument("--out", default="galaxien.mp4")
    # --preview, --start, --end in Videozeit
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=VIDEO_LEN)
    ap.add_argument("--jobs", type=int, default=max(os.cpu_count() - 1, 1))
    ap.add_argument("--outdir", default="preview_galaxien")
    args = ap.parse_args()

    if args.sim or not os.path.exists(os.path.join(CACHE, "meta.npz")):
        simulate()
        if args.sim and args.preview is None:
            return

    if args.preview is not None:
        os.makedirs(args.outdir, exist_ok=True)
        times = args.preview or [2, 4.7, 8, 12, 16, 16.7, 19, 22]
        frames = [int(round(tt * FPS)) for tt in times]
        with Pool(min(args.jobs, len(frames))) as pool:
            imgs = pool.map(render_frame, frames)
        thumbs = []
        for tt, img in zip(times, imgs):
            Image.fromarray(img).save(f"{args.outdir}/t{tt:05.2f}.png")
            thumbs.append(Image.fromarray(img).resize((960, 540), Image.LANCZOS))
        cols = 2
        rows = math.ceil(len(thumbs) / cols)
        sheet = Image.new("RGB", (960 * cols, 540 * rows))
        for k, th in enumerate(thumbs):
            sheet.paste(th, ((k % cols) * 960, (k // cols) * 540))
        sheet.save(f"{args.outdir}/kontaktbogen.jpg", quality=88)
        print(f"{args.outdir}/kontaktbogen.jpg")
        return

    f0, f1 = int(args.start * FPS), int(args.end * FPS)
    cv = canvas()
    writer = VideoWriter(args.out, cv.W, cv.H, FPS)
    with Pool(args.jobs) as pool:
        for k, img in enumerate(pool.imap(render_frame, range(f0, f1), chunksize=2)):
            writer.write(img)
            if k % 30 == 0:
                print(f"Bild {f0 + k}/{f1}", file=sys.stderr, flush=True)
    writer.close()
    print(args.out)


if __name__ == "__main__":
    main()
