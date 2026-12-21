"""Flug durch die Saturnringe, nahtloser Loop.

Eine einzige Kamerafahrt ueber fuenf Groessenordnungen. Die Entfernung zum Zielpunkt
im A-Ring schrumpft exponentiell, die Ringebene bekommt auf jeder Stufe neue Struktur
(Rausch-Oktaven, die erscheinen, sobald eine Zelle sie aufloesen kann). Unten wird aus
der Ebene eine Schicht aus einzelnen Eisbrocken (Gitter-Durchlauf, ein Brocken je
Gitterzelle, exakter Schnitt Strahl/Polyeder).

Ablauf (24 s Schleife):
  0.0 -  4.0  Ganzer Saturn, Ringschatten auf der Kugel, Planetenschatten auf den Ringen
  4.0 - 11.0  Sturz auf den A-Ring, Baender werden zu Rillen, Rillen zu Klumpen
 11.0 - 13.5  Aus der Flaeche loesen sich einzelne Brocken, Kamera taucht ein
 13.5 - 21.5  Gleiten zwischen Eisbrocken, Saturn steht riesig am Horizont
 21.5 - 24.0  Ein grosser Brocken zieht vor der Kamera vorbei, dahinter steht wieder
              der ganze Saturn (Szenenwechsel, waehrend er das Bild voll verdeckt)

Laengen: Welt in Saturnradien, nah in Einheiten von U Saturnradien relativ zum Zielpunkt G.

Aufruf:
  python saturn.py --preview 0 3 6 8 10 12 14 18 22 23  (Standbilder + Kontaktbogen)
  python saturn.py --out saturn_v1.mp4 --jobs 5          (ganzes Video)
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator

from ascii_core import (AsciiCanvas, VideoWriter, fbm, fsmooth, lerp, normalize,
                        smoothstep, vnoise)

CYCLE = 24.0
FPS = 30
T_SWITCH = 22.75             # der grosse Brocken steht in der Bildmitte
T_CUT = 22.69                # Szenenwechsel, Bild 680 und 681 sind zu 100 % verdeckt (gemessen)
SS = 2                       # Strahlen je Zelle und Richtung

U = 1e-5                     # eine Naheinheit in Saturnradien
R_G = 2.10                   # Zielpunkt im A-Ring
G = np.array([0.0, 0.0, -R_G])
OBLATE = 0.90
SUN = normalize(np.array([-0.88, 0.32, -0.30]))

TEXT_A = "saturn ring "
TEXT_B = "encke gap "
TEXT_C = "water ice "

C_ICE = np.array([0.56, 0.77, 1.0], np.float32)
C_SUN = np.array([1.0, 0.95, 0.86], np.float32)
C_SHINE = np.array([1.0, 0.58, 0.20], np.float32)   # Widerschein des Planeten

CANVAS = None


def canvas():
    global CANVAS
    if CANVAS is None:
        CANVAS = AsciiCanvas(1920, 1080, 6, 10, font_size=10, fps=FPS)
        CANVAS.build_glyphs([TEXT_A, TEXT_B, TEXT_C])
    return CANVAS


# ---------------------------------------------------------------- Kamera
D0 = 6.6 / U
_ts = np.linspace(-3, CYCLE + 2, 5001)
_rate = 0.035 + 1.47 * smoothstep(2.6, 6.4, _ts)
_lnd = math.log(D0) - np.concatenate([[0], np.cumsum((_rate[1:] + _rate[:-1]) / 2 * np.diff(_ts))])
_lnd += math.log(D0) - np.interp(0, _ts, _lnd)
_v = 5.0 * smoothstep(10.5, 14.5, _ts)
_drift = np.concatenate([[0], np.cumsum((_v[1:] + _v[:-1]) / 2 * np.diff(_ts))])

FLY = normalize(np.array([0.22, 0.0, 1.0]))          # Flugrichtung in der Schicht
_ELEV = PchipInterpolator([-3, 0, 4, 8, 11, 27], [9.5, 11.0, 15.0, 24.0, 22.0, 20.0])
_AZ = PchipInterpolator([-3, 0, 5, 10, 27], [17.0, 11.0, 0.0, 0.0, 0.0])
_PITCH = PchipInterpolator([-3, 5, 8, 10.5, 13, 16, 21, 27], [-10, -10, -11, -9, -4, 1.0, 2.5, 2.5])
_YAW = PchipInterpolator([-3, 5, 9, 13, 17, 22, 27], [0, 0, 3, 8, 11, 7, 6])
_FOV = PchipInterpolator([-3, 0, 4, 10, 14, 27], [40, 41, 46, 70, 78, 78])
_Y = PchipInterpolator([-3, 13, 17, 20, 23, 27], [6.0, 5.0, 1.0, 2.2, 0.5, 0.5])


def cam_local(t):
    """Kameraposition relativ zu G in Naheinheiten."""
    d = math.exp(float(np.interp(t, _ts, _lnd)))
    el, az = math.radians(float(_ELEV(t))), math.radians(float(_AZ(t)))
    out = np.array([math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el)])
    p = out * d + FLY * float(np.interp(t, _ts, _drift))
    p[1] += float(_Y(t))
    return p, d


def camera(t):
    p, d = cam_local(t)
    pitch, yaw = math.radians(float(_PITCH(t))), math.radians(float(_YAW(t)))
    near = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)])
    # weit draussen auf den Planeten schauen, beim Sturz auf die freie Blickrichtung
    to_c = normalize(np.array([0.0, -0.05, 0.0]) - (G + p * U))
    fwd = normalize(lerp(to_c, near, fsmooth((t - 3.5) / 5.0)))
    roll = -0.10 + 0.07 * fsmooth((t - 3.0) / 8.0) + 0.012 * math.sin(t * 0.5)
    right = normalize(np.cross(fwd, np.array([0.0, 1.0, 0.0])))
    up = np.cross(right, fwd)
    cr, sr = math.cos(roll), math.sin(roll)
    right, up = right * cr + up * sr, up * cr - right * sr
    return p, d, (fwd, right, up), math.radians(float(_FOV(t)))


def pixel_dirs(basis, fov, ss):
    """Strahlen (rows*ss, cols*ss) als (N,3) float64, dazu Winkel einer Zelle."""
    cv = canvas()
    f = (cv.W / 2) / math.tan(fov / 2)
    u = ((np.arange(cv.cols * ss) + 0.5) / ss - cv.cols / 2) * cv.cw
    v = (cv.rows / 2 - (np.arange(cv.rows * ss) + 0.5) / ss) * cv.ch
    uu, vv = np.meshgrid(u, v)
    fwd, right, up = basis
    D = fwd[None] * f + right[None] * uu.reshape(-1, 1) + up[None] * vv.reshape(-1, 1)
    return normalize(D), cv.ch / f / ss


# ---------------------------------------------------------------- Himmel
def sky(D):
    """Sterne und ein schwaches violettes Milchstrassenband (ohne Supersampling)."""
    d = D.astype(np.float32)
    band_n = normalize(np.array([0.52, 0.80, -0.30], np.float32))
    b = d @ band_n - 0.12
    n = fbm(d * 3.1 + 5.0, 4)
    band = np.exp(-(b / 0.20) ** 2) * smoothstep(0.35, 0.85, n)
    col = np.array([0.30, 0.17, 0.50], np.float32)[None] * (band * 0.12)[:, None]
    return col


_rst = np.random.default_rng(41)
N_STAR = 8000
STAR_D = normalize(_rst.normal(0, 1, (N_STAR, 3)))
STAR_C = (0.14 + 3.6 * _rst.random(N_STAR) ** 5)[:, None] * np.where(
    _rst.random(N_STAR)[:, None] < 0.6, np.array([0.75, 0.86, 1.0]), np.array([1.0, 0.86, 0.70]))


def stars(basis, fov):
    """Sterne als Punkte, bilinear aufs Raster, damit sie bei Schwenks nicht flackern."""
    cv = canvas()
    grid = np.zeros((cv.rows, cv.cols, 3))
    f = (cv.W / 2) / math.tan(fov / 2)
    x, y, z = STAR_D @ basis[1], STAR_D @ basis[2], STAR_D @ basis[0]
    m = z > 0.1
    c = x[m] / z[m] * f / cv.cw + cv.cols / 2 - 0.5
    r = cv.rows / 2 - y[m] / z[m] * f / cv.ch - 0.5
    c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
    fc, fr = c - c0, r - r0
    for dc, dr, w in ((0, 0, (1 - fc) * (1 - fr)), (1, 0, fc * (1 - fr)), (0, 1, (1 - fc) * fr), (1, 1, fc * fr)):
        cc, rr = c0 + dc, r0 + dr
        ok = (cc >= 0) & (cc < cv.cols) & (rr >= 0) & (rr < cv.rows)
        np.add.at(grid, (rr[ok], cc[ok]), STAR_C[m][ok] * w[ok, None])
    return grid


# ---------------------------------------------------------------- Ringe
# r_innen, r_aussen, optische Tiefe, Helligkeit, Farbe
_SEG = [
    (1.110, 1.239, 0.015, 0.20, (0.55, 0.48, 0.42)),
    (1.239, 1.527, 0.14, 0.42, (0.80, 0.60, 0.42)),    # C
    (1.527, 1.640, 1.00, 0.82, (1.00, 0.76, 0.48)),    # B innen
    (1.640, 1.951, 2.20, 1.12, (1.00, 0.84, 0.62)),    # B
    (1.951, 2.027, 0.10, 0.36, (0.62, 0.60, 0.62)),    # Cassini-Teilung
    (2.027, 2.269, 0.75, 0.86, (0.86, 0.84, 0.84)),    # A
    (2.322, 2.330, 0.10, 0.60, (0.90, 0.90, 0.95)),    # F
]
_TR = np.linspace(1.0, 2.4, 28001)


def _tables():
    tau = np.zeros_like(_TR)
    lum = np.zeros((len(_TR), 3))
    for a, b, tt, br, c in _SEG:
        m = smoothstep(a - 0.002, a + 0.002, _TR) * (1 - smoothstep(b - 0.002, b + 0.002, _TR))
        tau += m * tt
        lum += (m * br)[:, None] * np.array(c)
    for c, w in ((2.214, 0.0035), (2.262, 0.0016), (1.990, 0.004), (1.470, 0.003)):
        g = 1 - np.exp(-((_TR - c) / w) ** 4)
        tau *= g
        lum *= g[:, None]
    # feste grobe Ringel, damit auch der Schatten auf dem Planeten Baender hat
    q = np.stack([_TR * 26, _TR * 0, _TR * 0], -1)
    mod = np.exp(1.5 * (fbm(q, 5, 0.75) - 0.5) * 2)
    return tau * mod, lum * mod[:, None] ** 0.55


_TAU, _LUM = _tables()


def planet_block(P, sun):
    """1 im Licht, 0 im Planetenschatten. P in Saturnradien."""
    k = np.array([1.0, 1.0 / OBLATE, 1.0])
    p, s = P * k, sun * k
    s2 = float(s @ s)
    b = p @ s
    dmin = np.sqrt(np.maximum((p * p).sum(1) - b * b / s2, 0))
    return np.where(b < 0, smoothstep(0.994, 1.012, dmin), 1.0)


def ring_plane(local, D, tp, pix, spoke_t):
    """Ringebene als Flaeche. Liefert RGB und Deckkraft."""
    P = local[None] + D * tp[:, None]                 # Naheinheiten
    W = G[None] + P * U
    r = np.hypot(W[:, 0], W[:, 2])
    mu = np.maximum(np.abs(D[:, 1]), 1e-6)
    er = np.stack([W[:, 0], W[:, 2]], 1) / r[:, None]
    cosr = np.abs(D[:, 0] * er[:, 0] + D[:, 2] * er[:, 1])
    across = tp * pix
    along = across / mu
    fr = np.hypot(along * cosr, across)               # Zellgroesse radial
    fs = np.hypot(along * np.sqrt(np.maximum(1 - cosr ** 2, 0)), across)

    x = np.interp(r, _TR, np.arange(len(_TR)), left=0, right=len(_TR) - 1)
    lum = np.stack([np.interp(r, _TR, _LUM[:, k], left=0, right=0) for k in range(3)], 1)
    tau = np.interp(r, _TR, _TAU, left=0, right=0)
    del x

    rl = (r - R_G) / U
    sl = np.arctan2(W[:, 0], -W[:, 2]) * R_G / U
    det = np.zeros(len(r))
    for k in range(13, -2, -1):
        lam = 2.0 ** k
        # grosse Skalen: reine Rillen. Kleine: Klumpen, schraeg wie Schwerkraftwellen
        lin = float(np.clip((k - 3.5) / 6.0, 0, 1))
        aniso = lerp(1.6, 60.0, lin ** 1.5)
        shear = 0.45 * (1 - lin)
        w = 1 - smoothstep(0.35, 1.05, fr / lam)
        w = w * (1 - smoothstep(0.35, 1.05, fs / (lam * aniso)) * (1 - lin))
        idx = np.flatnonzero(w > 0.01)
        if len(idx) == 0:
            continue
        rs = rl[idx] + shear * sl[idx]
        ss = sl[idx] / aniso * (1.0 if k < 10 else 0.0)
        q = np.stack([rs / lam + 13.7 * k, ss / lam + 5.1 * k, np.full(len(idx), 3.3 * k)], 1)
        det[idx] += w[idx] * (vnoise(q) - 0.5) * 2 * lerp(0.62, 0.55, lin)
    mod = np.exp(np.clip(1.45 * det - 0.22, -3.2, 0.75))
    hue = np.clip(0.5 + 0.9 * det, 0, 1)[:, None]        # helle Rillen warm, dunkle blau

    # Speichen im B-Ring
    ph = np.arctan2(W[:, 0], W[:, 2])
    inb = smoothstep(1.62, 1.70, r) * (1 - smoothstep(1.86, 1.93, r))
    q = np.stack([np.cos(ph + 0.05 * spoke_t) * 7, np.sin(ph + 0.05 * spoke_t) * 7, r * 1.2], 1)
    spoke = 1 - 0.35 * inb * smoothstep(0.56, 0.74, vnoise(q))

    alpha = 1 - np.exp(-tau * 1.5 * (0.5 + 0.5 * mod) / np.maximum(mu, 0.10))
    light = planet_block(W, SUN) * 0.98 + 0.02
    # aus Creme wird beim Naeherkommen Eisblau
    near = (1 - smoothstep(1.5, 4.6, np.log10(tp)))[:, None]
    tint = lerp(np.ones(3), np.array([0.62, 0.86, 1.15]), near)
    tint = tint * lerp(np.array([0.72, 0.88, 1.18]), np.array([1.12, 0.98, 0.80]), hue)
    col = lum * tint * (mod * spoke * light)[:, None]
    return col.astype(np.float32), alpha.astype(np.float32), light


# ---------------------------------------------------------------- Planet
_LAT = np.radians([-90, -72, -55, -42, -30, -18, -7, 5, 14, 24, 36, 48, 60, 74, 90])
_LATC = np.array([
    (0.45, 0.38, 0.32), (0.62, 0.44, 0.27), (0.85, 0.60, 0.33), (0.68, 0.42, 0.20),
    (0.95, 0.68, 0.36), (0.80, 0.50, 0.23), (1.00, 0.78, 0.45), (1.05, 0.86, 0.55),
    (0.86, 0.55, 0.26), (1.00, 0.72, 0.38), (0.74, 0.46, 0.23), (0.88, 0.64, 0.38),
    (0.60, 0.48, 0.38), (0.42, 0.44, 0.48), (0.28, 0.38, 0.55)])
_LATC = _LATC * np.array([1.06, 0.92, 0.84])
_LATF = PchipInterpolator(_LAT, _LATC)


def planet(o, D, t, pix):
    """Kugel mit Wolkenbaendern und Ringschatten. o in Saturnradien."""
    k = np.array([1.0, 1.0 / OBLATE, 1.0])
    os_, Ds = o * k, D * k
    a = (Ds * Ds).sum(1)
    b = Ds @ os_
    c = float(os_ @ os_) - 1.0
    disc = b * b - a * c
    hit = (disc > 0) & (b < 0)
    th = np.where(hit, (-b - np.sqrt(np.maximum(disc, 0))) / a, np.inf)
    col = np.zeros((len(D), 3), np.float32)

    idx = np.flatnonzero(hit)
    if len(idx):
        p = o[None] + D[idx] * th[idx, None]
        n = normalize(p * k * k)
        q0 = p * k
        lat = np.arcsin(np.clip(q0[:, 1], -1, 1))
        lon = np.arctan2(q0[:, 0], q0[:, 2]) + t * 0.012
        cl = np.cos(lat)
        s3 = np.stack([np.cos(lon) * cl, q0[:, 1], np.sin(lon) * cl], 1)
        warp = fbm(s3 * np.array([5.0, 16.0, 5.0]), 4) - 0.5
        lw = lat + warp * 0.045
        base = _LATF(np.clip(lw, -1.5, 1.5))
        fine = vnoise(np.stack([lw * 34, lw * 0, lw * 0 + 2], 1)) - 0.5
        finer = vnoise(np.stack([lw * 95, lw * 0, lw * 0 + 8], 1)) - 0.5
        storm = fbm(s3 * np.array([9.0, 42.0, 9.0]) + 4.0, 3) - 0.5
        base = base * np.exp(0.75 * fine + 0.45 * finer + 0.8 * storm)[:, None]
        ndl = n @ SUN
        lam = smoothstep(-0.06, 0.10, ndl) * np.maximum(ndl, 0) ** 0.75
        mu = np.clip(-(n * D[idx]).sum(1), 0, 1)
        lam = lam * (0.35 + 0.65 * mu ** 0.5)
        # Ringschatten: von der Oberflaeche zur Sonne durch die Ringebene
        s = -p[:, 1] / SUN[1]
        q = p + s[:, None] * SUN[None]
        rr = np.hypot(q[:, 0], q[:, 2])
        tau = np.interp(rr, _TR, _TAU, left=0, right=0)
        sh = np.where(p[:, 1] < 0, np.exp(-tau * 2.2 / SUN[1]), 1.0)
        shade = lam * (0.045 + 0.955 * sh)
        cc = base * (shade * 1.45)[:, None] * C_SUN
        # Ringschein auf der Nachtseite und duenner Dunstsaum
        cc += np.array([0.10, 0.13, 0.22]) * (0.62 * np.exp(-(lat / 1.25) ** 2) * (1 - lam) * mu)[:, None]
        cc += np.array([1.0, 0.72, 0.42]) * ((1 - mu) ** 4 * 0.5 * smoothstep(-0.15, 0.5, ndl) * (0.3 + 0.7 * sh))[:, None]
        col[idx] = cc
    return col, th


def moon(o, D, c, R, tint):
    v = c - o
    b = D @ v
    d2 = float(v @ v) - b * b
    idx = np.flatnonzero((d2 < R * R) & (b > 0))
    col = np.zeros((len(D), 3), np.float32)
    if len(idx):
        p = o[None] + D[idx] * (b[idx] - np.sqrt(R * R - d2[idx]))[:, None]
        n = (p - c) / R
        lam = np.maximum(n @ SUN, 0) ** 0.8
        col[idx] = tint * (lam * (0.7 + 0.8 * fbm(n * 4.0, 3)) + 0.01)[:, None]
    return col, idx


# ---------------------------------------------------------------- Eisbrocken
def ihash(ix, iy, iz, seed):
    """Ganzzahl-Hash -> (N,) uint32."""
    h = (ix.astype(np.int64) * 73856093) ^ (iy.astype(np.int64) * 19349663) \
        ^ (iz.astype(np.int64) * 83492791) ^ (seed * 2654435761)
    h = (h & 0xFFFFFFFF).astype(np.uint32)
    for m in (0x45D9F3B, 0x119DE1F3):
        h = ((h >> np.uint32(16)) ^ h) * np.uint32(m)
    return (h >> np.uint32(16)) ^ h


def frand(h, k):
    """k-te Zufallszahl in [0,1) aus einem Hash."""
    x = (h ^ np.uint32((k * 0x9E3779B9) & 0xFFFFFFFF)) * np.uint32(0x45D9F3B)
    x = ((x >> np.uint32(15)) ^ x) * np.uint32(0x2C1B3C6D)
    return ((x >> np.uint32(8)) & np.uint32(0xFFFF)).astype(np.float64) / 65536.0


_rg = np.random.default_rng(5)
N_SHAPE, N_FACE = 14, 17


def _shapes():
    out_n, out_h = [], []
    for _ in range(N_SHAPE):
        # gleichmaessig verteilte Flaechen, dann verrauscht, damit nichts nach Diamant aussieht
        i = np.arange(N_FACE) + 0.5
        phi, th = np.arccos(1 - 2 * i / N_FACE), math.pi * (1 + 5 ** 0.5) * i
        n = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
        n = normalize(n + _rg.normal(0, 0.28, n.shape))
        stretch = _rg.uniform(0.62, 1.0, 3)
        stretch /= stretch.max()
        h = np.linalg.norm(n * stretch, axis=1) * _rg.uniform(0.66, 0.92, N_FACE)
        out_n.append(n)
        out_h.append(h)
    return np.array(out_n), np.array(out_h)


SHAPE_N, SHAPE_H = _shapes()

# Gitter: Kantenlaenge, groesster Radius, Belegung in der Mitte, Reichweite, Schichthoehe, Hash
GRIDS = [
    dict(cell=11.0, rmin=1.8, rmax=4.4, p=0.36, far=620.0, sig=7.0, seed=1),
    dict(cell=4.4, rmin=0.5, rmax=1.7, p=0.34, far=250.0, sig=7.5, seed=2),
    dict(cell=1.7, rmin=0.10, rmax=0.55, p=0.32, far=70.0, sig=8.0, seed=3),
]
Y_MAX = 16.5

# freier Korridor um die Flugbahn
_PATH = np.array([cam_local(x)[0] for x in np.linspace(11.0, CYCLE, 90)])


def chunk_props(g, ix, iy, iz):
    """Belegte Zellen: Index, Belegungsmass, Mittelpunkt, Radius, Hash."""
    h = ihash(ix, iy, iz, g["seed"])
    cell = g["cell"]
    # Vorauswahl mit der hoechsten Dichte, die in dieser Zellschicht moeglich ist
    ymin = np.maximum(np.abs((iy + 0.5) * cell) - cell / 2, 0)
    use = np.flatnonzero(frand(h, 5) < 1.6 * g["p"] * np.exp(-(ymin / g["sig"]) ** 2))
    h, ix, iy, iz = h[use], ix[use], iy[use], iz[use]
    rad = g["rmin"] + (g["rmax"] - g["rmin"]) * frand(h, 1) ** 2.2
    room = cell / 2 - rad
    c = np.stack([(ix + 0.5) * cell + (frand(h, 2) * 2 - 1) * room,
                  (iy + 0.5) * cell + (frand(h, 3) * 2 - 1) * room,
                  (iz + 0.5) * cell + (frand(h, 4) * 2 - 1) * room], 1)
    # nach oben und unten duenner, je Zelle uebriges Mass fuer clump_ok
    need = frand(h, 5) / (g["p"] * np.exp(-(c[:, 1] / g["sig"]) ** 2))
    return use, need, c, rad, h


def clump_ok(need, c):
    """Klumpen in der Flaeche. Rauschen ist teuer, deshalb nur fuer getroffene Zellen."""
    clump = vnoise(np.stack([c[:, 0] / 34 + c[:, 2] / 60, c[:, 2] / 26, c[:, 0] * 0], 1))
    return need < 0.40 + 1.2 * clump


def corridor_ok(c, rad):
    ok = np.ones(len(c), bool)
    m = np.flatnonzero((np.abs(c[:, 1]) < 40) & (np.abs(c[:, 0]) < 90) & (np.abs(c[:, 2]) < 120))
    if len(m):
        d2 = ((c[m, None, :] - _PATH[None]) ** 2).sum(2).min(1)
        ok[m] = d2 > (rad[m] * 1.0 + 1.1) ** 2
    return ok


def rotate(v, axis, ang):
    """Rodrigues, je Zeile eigene Achse und eigener Winkel."""
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    return v * c + np.cross(axis, v) * s + axis * ((axis * v).sum(1, keepdims=True) * (1 - c))


def chunk_axes(h, t):
    z = frand(h, 6) * 2 - 1
    a = frand(h, 7) * 2 * math.pi
    q = np.sqrt(np.maximum(1 - z * z, 0))
    axis = np.stack([q * np.cos(a), z, q * np.sin(a)], 1)
    ang = frand(h, 8) * 6.283 + t * (frand(h, 9) - 0.5) * 0.9
    return axis, ang


def hit_poly(o, d, h, rad, t):
    """Schnitt mit konvexem Polyeder. o relativ zum Mittelpunkt. -> t, Normale, lokaler Punkt."""
    axis, ang = chunk_axes(h, t)
    ol, dl = rotate(o, axis, -ang) / rad[:, None], rotate(d, axis, -ang) / rad[:, None]
    sh = (h >> np.uint32(3)) % N_SHAPE
    n, hh = SHAPE_N[sh], SHAPE_H[sh]
    dn = np.einsum("ijk,ik->ij", n, dl)
    on = np.einsum("ijk,ik->ij", n, ol)
    safe = np.where(np.abs(dn) < 1e-9, 1e-9, dn)
    tt = (hh - on) / safe
    tin = np.where(dn < 0, tt, -np.inf)
    tout = np.where(dn >= 0, tt, np.inf).min(1)
    k = tin.argmax(1)
    ti = tin[np.arange(len(k)), k]
    ok = (ti < tout) & (ti > 0.02)
    nl = n[np.arange(len(k)), k]
    return ok, ti, nl, ol + dl * ti[:, None], axis, ang


def walk(g, o, D, tmin, tmax, t, shadow=False, max_steps=90):
    """Strahlen durchs Gitter. o (N,3). Liefert Trefferindex, t und Oberflaechendaten."""
    N = len(D)
    best = np.full(N, np.inf)
    store = {k: np.zeros((N, 3)) for k in ("n", "q", "c")}
    seedv = np.zeros(N, np.uint32)
    radv = np.ones(N)
    cell = g["cell"]
    inv = 1.0 / np.where(np.abs(D) < 1e-9, 1e-9, D)
    act = np.flatnonzero(tmax > tmin)
    if len(act) == 0:
        return best, store, seedv, radv
    p0 = o[act] + D[act] * (tmin[act] + 1e-6)[:, None]
    ic = np.floor(p0 / cell).astype(np.int64)
    step = np.where(D[act] >= 0, 1, -1)
    tnext = ((ic + (step > 0)) * cell - o[act]) * inv[act]
    tdel = np.abs(cell * inv[act])
    for _ in range(max_steps):
        use, need, c, rad, h = chunk_props(g, ic[:, 0], ic[:, 1], ic[:, 2])
        v = c - o[act[use]]
        b = (v * D[act[use]]).sum(1)
        d2 = (v * v).sum(1) - b * b
        cand = np.flatnonzero((need < 1.6) & (d2 < rad * rad) & (b > -rad))
        if len(cand):
            cand = cand[clump_ok(need[cand], c[cand])]
        if len(cand):
            cand = cand[corridor_ok(c[cand], rad[cand])]
        done = np.zeros(len(act), bool)
        if len(cand):
            gi = act[use[cand]]
            if shadow:
                ok = d2[cand] < (rad[cand] * 0.78) ** 2
                ok &= b[cand] > 0
                best[gi[ok]] = b[cand][ok]
                done[use[cand[ok]]] = True
            else:
                ok, ti, nl, ql, axis, ang = hit_poly(o[gi] - c[cand], D[gi], h[cand], rad[cand], t)
                w = np.flatnonzero(ok)
                gw = gi[w]
                best[gw] = ti[w]
                store["n"][gw] = rotate(nl[w], axis[w], ang[w])
                store["q"][gw] = ql[w]
                store["c"][gw] = c[cand[w]]
                seedv[gw] = h[cand[w]]
                radv[gw] = rad[cand[w]]
                done[use[cand[w]]] = True
        ax = tnext.argmin(1)
        rows = np.arange(len(act))
        tcur = tnext[rows, ax]
        ic[rows, ax] += step[rows, ax]
        tnext[rows, ax] += tdel[rows, ax]
        keep = ~done & (tcur < tmax[act])
        if not keep.any():
            break
        act, ic, step, tnext, tdel = act[keep], ic[keep], step[keep], tnext[keep], tdel[keep]
    return best, store, seedv, radv


def ice_light(n, D, q, seed, rad, lit, y, bump_px):
    """Farbe einer Eisoberflaeche. lit: direktes Sonnenlicht 0..1."""
    off = (seed % 997).astype(np.float64)[:, None] * 0.37
    qq = q * np.maximum(rad, 0.35)[:, None]
    f1 = fbm(qq * 2.6 + off, 3)
    f2 = fbm(qq * 7.0 + off + 9.0, 2)
    # Relief: Normale verwackeln, in der Ferne weniger
    g = np.stack([vnoise(qq * 5.0 + off + k * 31.0) - 0.5 for k in range(3)], 1)
    nn = normalize(n + g * (1.15 * bump_px)[:, None])
    ndl = nn @ SUN
    dif = np.maximum(ndl, 0)
    pits = smoothstep(0.30, 0.52, f1)
    alb = (0.45 + 0.55 * pits) * (0.65 + 0.7 * f2)
    warm = frand(seed, 11)[:, None] ** 3
    base = lerp(C_ICE, np.array([1.0, 0.82, 0.62]), warm * 0.55)
    col = base * C_SUN * (alb * dif * lit * 2.3)[:, None]
    # Widerschein des Planeten aus Blickrichtung +z, blaues Streulicht der Schicht
    shine = np.clip(nn @ normalize(np.array([0.05, 0.30, 1.0])) * 0.6 + 0.4, 0, 1) ** 2
    rim = np.clip(1 + (nn * D).sum(1), 0, 1) ** 2.5
    col += C_SHINE * (alb * shine * (0.10 + 0.75 * rim))[:, None]
    depth = np.exp(-np.maximum(6.0 - y, 0) / 9.0)
    col += np.array([0.025, 0.065, 0.15]) * (alb * depth * (0.55 + 0.45 * nn[:, 1]))[:, None]
    # Glitzern
    hv = normalize(SUN[None] - D)
    spec = np.clip((nn * hv).sum(1), 0, 1) ** 42
    col += np.array([0.95, 1.0, 1.0]) * (spec * lit * (0.5 + 2.2 * (f2 > 0.6)))[:, None]
    return col


def chunks(o, D, t, pix):
    """Alle Brocken der Schicht. -> Farbe, Trefferabstand."""
    N = len(D)
    inv = 1.0 / np.where(np.abs(D[:, 1]) < 1e-9, 1e-9, D[:, 1])
    ta, tb = (-Y_MAX - o[1]) * inv, (Y_MAX - o[1]) * inv
    t0 = np.maximum(np.minimum(ta, tb), 0.05)
    t1 = np.maximum(ta, tb)
    O = np.broadcast_to(o, (N, 3))
    best = np.full(N, np.inf)
    data = {k: np.zeros((N, 3)) for k in ("n", "q", "c")}
    seed = np.zeros(N, np.uint32)
    rad = np.ones(N)
    for g in GRIDS:
        far = np.minimum(np.minimum(t1, g["far"]), best)
        b, s, sd, rd = walk(g, O, D, t0, far, t)
        w = b < best
        best[w] = b[w]
        for k in data:
            data[k][w] = s[k][w]
        seed[w], rad[w] = sd[w], rd[w]
    col = np.zeros((N, 3), np.float32)
    idx = np.flatnonzero(np.isfinite(best))
    if len(idx):
        P = o[None] + D[idx] * best[idx, None]
        n = data["n"][idx]
        # Schatten der Brocken aufeinander (grosse und mittlere)
        lit = np.exp(-np.maximum(4.0 - P[:, 1], 0) / 13.0)
        face = np.flatnonzero((n @ SUN > -0.2) & (best[idx] < 260))
        if len(face):
            po = P[face] + n[face] * 0.05
            Ds = np.broadcast_to(SUN, (len(face), 3))
            dark = np.zeros(len(face), bool)
            for g, reach in ((GRIDS[0], 34.0), (GRIDS[1], 17.0)):
                b, _, _, _ = walk(g, po, Ds, np.full(len(face), 0.0), np.full(len(face), reach), t,
                                  shadow=True, max_steps=10)
                # der eigene Brocken zaehlt nicht
                dark |= np.isfinite(b) & (b > rad[idx][face] * 0.9)
            lit[face] *= np.where(dark, 0.07, 1.0)
        size = rad[idx] / (best[idx] * pix * SS)
        c = ice_light(n, D[idx], data["q"][idx], seed[idx], rad[idx], lit, P[:, 1],
                      smoothstep(1.0, 6.0, size))
        col[idx] = c
    return col, best


# ---------------------------------------------------------------- Der grosse Brocken (Szenenwechsel)
W_R = 3.75
W_Z = 4.15


def wipe_center(t):
    """Mittelpunkt im Kameraraum (rechts, hoch, vorn)."""
    s = (t - T_SWITCH) / 1.25
    return np.array([-10.5 * s - 1.2 * s ** 3, 0.5 * s + 0.15, W_Z + 0.9 * s * s])


def wipe_sdf(q):
    r = np.linalg.norm(q, axis=1)
    pl = np.einsum("jk,ik->ij", SHAPE_N[3], q / W_R) - SHAPE_H[3] / 0.80
    k = 9.0
    face = np.log(np.exp(np.clip(pl * k, -30, 30)).sum(1)) / k * W_R
    d = np.maximum(face, r - W_R * 1.06)
    n1 = fbm(q * 0.9 + 3.0, 5) - 0.5
    crat = np.exp(-((vnoise(q * 1.35 + 8.0) - 0.5) / 0.07) ** 2)
    return d + n1 * 0.36 + crat * 0.05 + (fbm(q * 4.5, 4, 0.6) - 0.5) * 0.15


def wipe(cam_dirs, basis, t):
    """cam_dirs: Strahlen im Kameraraum. -> Farbe, Maske."""
    N = len(cam_dirs)
    col = np.zeros((N, 3), np.float32)
    mask = np.zeros(N, bool)
    if abs(t - T_SWITCH) > 1.9:
        return col, mask
    c = wipe_center(t)
    b = cam_dirs @ c
    d2 = float(c @ c) - b * b
    Rb = W_R * 1.12
    idx = np.flatnonzero((d2 < Rb * Rb) & (b > 0))
    if len(idx) == 0:
        return col, mask
    ang = 0.35 * (t - T_SWITCH)
    Ry = np.array([[math.cos(ang), 0, math.sin(ang)], [0, 1, 0], [-math.sin(ang), 0, math.cos(ang)]])
    d = cam_dirs[idx] @ Ry.T
    o = Ry @ (-c)
    tt = np.maximum(b[idx] - np.sqrt(Rb * Rb - d2[idx]), 0.05)
    tend = b[idx] + np.sqrt(Rb * Rb - d2[idx])
    act = np.arange(len(idx))
    ok = np.zeros(len(idx), bool)
    for _ in range(46):
        s = wipe_sdf(o[None] + d[act] * tt[act, None])
        h = s < 0.006
        ok[act[h]] = True
        tt[act[~h]] += np.maximum(s[~h] * 0.72, 0.005)
        act = act[~h & (tt[act] < tend[act])]
        if len(act) == 0:
            break
    w = np.flatnonzero(ok)
    if len(w) == 0:
        return col, mask
    q = o[None] + d[w] * tt[w, None]
    e = 0.025
    n = np.stack([wipe_sdf(q + np.eye(3)[k] * e) - wipe_sdf(q - np.eye(3)[k] * e) for k in range(3)], 1)
    n = normalize(n) @ Ry                                   # zurueck in den Kameraraum
    fwd, right, up = basis
    M = np.stack([right, up, fwd])                          # Kameraraum -> Welt
    nw = n @ M
    Dw = cam_dirs[idx[w]] @ M
    # grob zur Sonne tasten: Kuhlen und Grate werfen Schatten
    sq = Ry @ (M @ SUN)
    occ = np.ones(len(w))
    for s in (0.12, 0.3, 0.6, 1.1):
        occ = np.minimum(occ, np.clip(0.72 + 1.7 * wipe_sdf(q + n @ Ry.T * 0.03 + sq * s) / s, 0, 1))
    seed = np.full(len(w), 12345, np.uint32)
    lit = 0.45 + 0.55 * occ
    c3 = ice_light(nw, Dw, q * 2.6, seed, np.ones(len(w)), lit, np.full(len(w), 6.0), np.full(len(w), 0.9))
    # weiches Streulicht im Eis, damit die Schattenseite nicht absaeuft
    grain = 0.35 + 1.3 * fbm(q * 9.0 + 4.0, 3) ** 1.5
    c3 += np.array([0.10, 0.20, 0.34]) * (grain * (0.55 + 0.45 * np.clip(nw @ SUN + 0.5, 0, 1)))[:, None]
    vein = np.exp(-((fbm(q * 0.8 + 21.0, 4) - 0.5) / 0.016) ** 2)
    c3 += np.array([0.10, 0.34, 0.62]) * (vein * (0.25 + 0.75 * lit * np.maximum(nw @ SUN, 0)))[:, None]
    col[idx[w]] = c3 * 0.8
    mask[idx[w]] = True
    return col, mask


# ---------------------------------------------------------------- Bild
def down(a):
    """Supersampling mitteln -> (rows, cols, ...)."""
    cv = canvas()
    a = a.reshape(cv.rows, SS, cv.cols, SS, -1)
    return a.mean((1, 3))


MOONS = [
    (np.array([-3.05, 0.42, 0.9]), 0.040, np.array([0.95, 0.95, 1.0])),
    (np.array([2.75, -0.30, -1.7]), 0.026, np.array([1.0, 0.92, 0.80])),
]


def render_scene(t):
    """Szene ohne den grossen Brocken, t darf negativ sein. -> (rows, cols, 3)"""
    cv = canvas()
    p, d, basis, fov = camera(t)
    o = G + p * U
    D1, _ = pixel_dirs(basis, fov, 1)
    bg = sky(D1).reshape(cv.rows, cv.cols, 3) + stars(basis, fov)

    D, pix = pixel_dirs(basis, fov, SS)
    N = len(D)
    col = np.zeros((N, 3), np.float32)
    cover = np.zeros(N, np.float32)                         # wie viel Himmel verdeckt ist
    pc, th = planet(o, D, t, pix)
    hit = np.isfinite(th)
    col[hit] = pc[hit]
    cover[hit] = 1
    for c, R, tint in MOONS:
        mc, mi = moon(o, D, c, R, tint)
        far = mi[~hit[mi]] if len(mi) else mi
        col[far] = mc[far]
        cover[far] = 1

    # Ringebene
    tp = np.where(np.abs(D[:, 1]) > 1e-9, -p[1] / np.where(np.abs(D[:, 1]) > 1e-9, D[:, 1], 1), -1)
    ridx = np.flatnonzero((tp > 0) & (tp * U < th) & (tp * U < 40))
    use_chunks = p[1] < 1500
    if len(ridx):
        rc, ra, _ = ring_plane(p, D[ridx], tp[ridx], pix * 1.15, t)
        if use_chunks:
            # nah uebernehmen die Brocken, die Ebene bleibt als dunkler Grund
            k = smoothstep(150, 560, tp[ridx])
            rc *= ((0.22 + 0.78 * k))[:, None]
            ground = fsmooth((p[1] - 7) / 40)              # in der Schicht: freier Blick nach unten
            ra = lerp(np.maximum(ra, 0.9) * ground, ra, k)
        col[ridx] = col[ridx] * (1 - ra)[:, None] + rc * ra[:, None]
        cover[ridx] = 1 - (1 - cover[ridx]) * (1 - ra)

    if use_chunks:
        cc, tc = chunks(p, D, t, pix)
        # weich ausblenden, wo die Ebene uebernimmt, und beim Anflug einblenden
        fade = 1 - smoothstep(330, 610, tc)
        fade = np.where(np.isfinite(tc), fade, 0)
        col = col * (1 - fade)[:, None] + cc * fade[:, None]
        cover = 1 - (1 - cover) * (1 - fade)

    out = down(col) + bg * (1 - down(cover))
    return out, basis, fov


def render_color(t):
    """-> Farbe, Maske der Eis-Seite des Szenenwechsels (rows, cols)."""
    after = t >= T_CUT
    ts = t - CYCLE if after else t
    color, basis, fov = render_scene(ts)
    ice = np.zeros(color.shape[:2])
    if abs(t - T_SWITCH) < 1.9:
        # Licht auf dem Brocken blendet von der alten auf die neue Kamera
        _, _, ba, fa = camera(t)
        _, _, bb, _ = camera(t - CYCLE)
        m = fsmooth((t - T_SWITCH + 0.8) / 1.6)
        fwd = normalize(lerp(ba[0], bb[0], m))
        right = normalize(lerp(ba[1], bb[1], m))
        right = normalize(right - fwd * float(right @ fwd))
        eye = (np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
        C, _ = pixel_dirs(eye, math.radians(78), SS)
        wc, wm = wipe(C, (fwd, right, np.cross(right, fwd)), t)
        ice = down(wm.astype(np.float32))[..., 0]
        color = color * (1 - ice[..., None]) + down(wc)
    return color.astype(np.float32), ice


def render_frame(i):
    cv = canvas()
    t = (i / FPS) % CYCLE
    color, ice = render_color(t)
    # weiche Begrenzung, damit helle Flaechen Farbe behalten
    L = color.max(-1, keepdims=True)
    color = color / (1 + L / 2.6)
    if t < T_CUT:
        if t < 10:
            chars = cv.char_grid(i, TEXT_A, TEXT_B, fsmooth((t - 5.0) / 2.5))
        else:
            chars = cv.char_grid(i, TEXT_B, TEXT_C, fsmooth((t - 11.0) / 2.0))
    else:
        chars = cv.char_grid(i, TEXT_A)
    chars = np.where(ice > 0.5, cv.char_grid(i, TEXT_C), chars)
    return cv.compose(color, chars, exposure=1.25, bloom=0.22, cutoff=0.03, grain_seed=i, saturation=1.35)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", nargs="*", type=float)
    ap.add_argument("--out", default="saturn.mp4")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=CYCLE)
    ap.add_argument("--jobs", type=int, default=max(os.cpu_count() - 1, 1))
    ap.add_argument("--outdir", default="preview_saturn")
    args = ap.parse_args()

    if args.preview is not None:
        os.makedirs(args.outdir, exist_ok=True)
        times = args.preview or [0, 3, 6, 8, 10, 12, 14, 18, 22, 23.2]
        frames = [int(round(tt * FPS)) for tt in times]
        with Pool(min(args.jobs, len(frames))) as pool:
            imgs = pool.map(render_frame, frames, chunksize=1)
        thumbs = []
        for tt, img in zip(times, imgs):
            Image.fromarray(img).save(f"{args.outdir}/t{tt:05.2f}.png")
            thumbs.append(Image.fromarray(img).resize((960, 540), Image.LANCZOS))
        rows = math.ceil(len(thumbs) / 2)
        sheet = Image.new("RGB", (1920, 540 * rows))
        for k, th in enumerate(thumbs):
            sheet.paste(th, ((k % 2) * 960, (k // 2) * 540))
        sheet.save(f"{args.outdir}/kontaktbogen.jpg", quality=88)
        print(f"{args.outdir}/kontaktbogen.jpg")
        return

    f0, f1 = int(round(args.start * FPS)), int(round(args.end * FPS))
    cv = canvas()
    writer = VideoWriter(args.out, cv.W, cv.H, FPS)
    with Pool(args.jobs) as pool:
        for k, img in enumerate(pool.imap(render_frame, range(f0, f1), chunksize=1)):
            writer.write(img)
            if k % 30 == 0:
                print(f"Bild {f0 + k}/{f1}", file=sys.stderr, flush=True)
    writer.close()
    print(args.out)


if __name__ == "__main__":
    main()
