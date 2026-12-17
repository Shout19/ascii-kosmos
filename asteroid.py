"""Asteroid verglueht in der Erdatmosphaere, nahtloser Loop.

Blick aus der Umlaufbahn auf die Nachtseite der Erde. Jedes Bild ist die Summe
aus drei Durchgaengen desselben Asteroiden (Alter a - CYCLE, a, a + CYCLE). Alles haengt
nur vom Alter ab, die Kamera nur von Perioden der Laenge CYCLE, daher ist Bild
CYCLE gleich Bild 0.

Ablauf (Alter a = t + A0, 12 s Schleife):
  t 0.0        Brocken schon im Bild, vorne rot gluehend, alter Leuchtschweif treibt
  t 0.0 - 5.9  Eintritt: Bugstosswelle, Plasmakopf, Schweif, Funken, Wolken leuchten
  t ~5.9       Brocken zerbricht, Bruchstuecke mit eigenen Spuren
  t ~6.6       Airburst: Blitz, Truemmerwolke, Ring auf der Wolkendecke
  t 7 - 11     Bruchstuecke verloeschen, Spur wird gruener Leuchtschweif, Wind verdrillt
  t ~11.8      Naechster Asteroid erscheint oben links

Aufruf:
  python asteroid.py --preview 0 3 5.5 6.65 8.5 11  (Standbilder + Kontaktbogen)
  python asteroid.py --out asteroid_v1.mp4            (ganzes Video)
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

from ascii_core import (AsciiCanvas, VideoWriter, blackbody, fbm, fsmooth, lerp,
                        normalize, smooth, smoothstep, vnoise)

CYCLE = 12.0
FPS = 30
A0 = 2.7                     # Alter des aktuellen Asteroiden bei t = 0

# Erde
R_E = 100.0
E_C = np.array([0.0, -R_E, 0.0], np.float32)
SUN = normalize(np.array([0.55, -0.32, 1.0], np.float32))   # hinter dem Horizont rechts

# Bahn (Weltkoordinaten, Kamera schaut grob nach +z)
P0 = np.array([8.5, 9.4, 7.5], np.float32)
DIR = normalize(np.array([-1.0, -0.62, 0.10], np.float32))
V0 = 1.95
A_IGN = 0.6
A_BREAK = 8.6
A_BURST = 9.3
ROCK_R = 0.45
H_RHO = 2.2

TEXT_A = "meteor "
TEXT_B = "fireball "
TEXT_C = "airburst "

C_TRAIN = np.array([0.20, 1.0, 0.62], np.float32)
C_PLASMA = np.array([0.70, 0.85, 1.0], np.float32)
C_CITY = np.array([1.0, 0.62, 0.25], np.float32)
C_AIRGLOW = np.array([0.25, 1.0, 0.35], np.float32)
C_LIMB = np.array([0.22, 0.45, 1.0], np.float32)
C_DAWN = np.array([1.0, 0.55, 0.20], np.float32)

CANVAS = None


def canvas():
    global CANVAS
    if CANVAS is None:
        CANVAS = AsciiCanvas(1920, 1080, 6, 10, font_size=10, fps=FPS)
        CANVAS.build_glyphs([TEXT_A, TEXT_B, TEXT_C])
    return CANVAS


def altitude(p):
    return np.linalg.norm(p - E_C, axis=-1) - R_E


# ---------------------------------------------------------------- Bahn und Helligkeit
def head(a):
    return P0 + DIR * (V0 * a)


P_BREAK = head(A_BREAK)
P_BURST = head(A_BURST)


def fb_intensity(a):
    """Helligkeit des Hauptkoerpers beim Alter a (folgt der Luftdichte)."""
    if a < A_IGN - 0.3 or a > A_BURST + 0.05:
        return 0.0
    alt = float(altitude(head(a)))
    rho = math.exp(-(alt - 1.0) / H_RHO)
    ign = fsmooth((a - (A_IGN - 0.3)) / 1.2)
    out = 1.0 - fsmooth((a - A_BURST) / 0.05)
    return 1.6 * rho * ign * out


_rng = np.random.default_rng(11)
N_FRAG = 6
FRAGS = []
for _k in range(N_FRAG):
    jit = _rng.normal(0, 1, 3).astype(np.float32)
    jit -= DIR * float(jit @ DIR)
    jit[1] = abs(jit[1]) * 0.5          # eher seitlich und nach oben auffaechern
    d = normalize(DIR + 0.55 * normalize(jit))
    FRAGS.append(dict(
        dir=d,
        v=V0 * float(_rng.uniform(1.0, 1.4)),
        tau=float(_rng.uniform(1.4, 2.4)),
        life=float(_rng.uniform(1.2, 3.4)),
        m=float(_rng.uniform(0.25, 0.6)),
    ))


def frag_s(f, aa):
    return f["v"] * f["tau"] * (1 - math.exp(-aa / f["tau"]))


def frag_pos(f, aa):
    return P_BREAK + f["dir"] * frag_s(f, aa)


def frag_intensity(f, aa):
    if aa < 0 or aa > f["life"] + 0.2:
        return 0.0
    base = fb_intensity(A_BREAK) * f["m"]
    fade = 1.0 - fsmooth((aa - f["life"] + 0.35) / 0.35)
    flare = 2.5 * math.exp(-((aa - f["life"] + 0.12) / 0.07) ** 2)
    rise = fsmooth(aa / 0.15)
    return base * (rise * fade * (0.8 + 0.3 * math.sin(aa * 23 + f["tau"] * 9)) + flare)


def burst_flash(ab):
    if ab < 0:
        return 0.0
    return 40.0 * math.exp(-ab / 0.12) + 4.0 * math.exp(-ab / 0.6)


# ---------------------------------------------------------------- Kamera
def camera(t):
    w = 2 * math.pi * t / CYCLE
    pos = np.array([0.5 + 0.30 * math.sin(w), 7.5 + 0.10 * math.sin(w + 1.0),
                    -3.0 + 0.4 * math.sin(w - 0.6)], np.float32)
    # Blick folgt dem Geschehen sanft, periodisch
    target = np.array([0.0 - 0.8 * math.sin(w - 1.2), -0.5 - 0.4 * math.sin(w - 1.6), 14.0], np.float32)
    fov = math.radians(74)
    roll = 0.08 + 0.012 * math.sin(w)
    # minimales Wackeln beim Airburst (aktueller Durchgang)
    ab = t + A0 - A_BURST
    if 0 <= ab < 0.4:
        s = 0.03 * math.exp(-ab / 0.12)
        target = target + np.array([math.sin(t * 91), math.sin(t * 73 + 1.3), 0], np.float32) * s
        roll += 0.002 * math.sin(t * 57)
    return pos, target, fov, roll


# ---------------------------------------------------------------- Hintergrund
def stars(D):
    theta = np.arctan2(D[:, 2], D[:, 0])
    phi = np.arcsin(np.clip(D[:, 1], -1, 1))
    gi = np.floor(theta * 170)
    gj = np.floor(phi * 170)
    h = np.sin(gi * 127.1 + gj * 311.7) * 43758.5453
    h -= np.floor(h)
    h2 = np.sin(gi * 269.5 + gj * 183.3) * 43758.5453
    h2 -= np.floor(h2)
    star = (h > 0.972) * (h2 ** 3) * 1.6
    tint = np.where((h2 > 0.6)[:, None], np.array([0.75, 0.85, 1.0], np.float32),
                    np.array([1.0, 0.9, 0.78], np.float32))
    return tint * star[:, None]


def earth(pos, D, lights):
    """Erde, Wolken, Stadtlichter, Atmosphaerensaum. lights: Liste (Punkt, RGB-Intensitaet)."""
    N = len(D)
    col = np.zeros((N, 3), np.float32)
    oc = pos - E_C
    b = D @ oc
    c = float(oc @ oc) - R_E * R_E
    disc = b * b - c
    hit = (disc > 0) & (-b > 0)
    tq = np.maximum(-b, 0)
    q = pos[None] + D * tq[:, None]
    qn = q - E_C
    hq = np.linalg.norm(qn, axis=1) - R_E
    qn = qn / (hq + R_E)[:, None]
    sun_side = np.clip(qn @ SUN * 2.5 + 0.35, 0, 1) ** 2

    # Saum fuer Strahlen am Planeten vorbei
    miss = ~hit
    h = np.maximum(hq, 0)
    limb = np.exp(-h / 0.32) * 0.9 + np.exp(-h / 1.2) * 0.12
    airglow = np.exp(-((hq - 0.75) / 0.07) ** 2) * 0.28
    lc = C_LIMB[None] * (limb * (0.35 + 0.4 * sun_side))[:, None] \
        + C_DAWN[None] * (limb * 2.4 * sun_side)[:, None] \
        + C_AIRGLOW[None] * airglow[:, None]
    col += lc * miss[:, None]
    col += stars(D) * (miss * (1 - np.clip(limb * 3, 0, 1)))[:, None]

    hi = np.flatnonzero(hit)
    if len(hi):
        th = -b[hi] - np.sqrt(disc[hi])
        P = pos[None] + D[hi] * th[:, None]
        n = (P - E_C) / R_E
        mu = np.clip(-(n * D[hi]).sum(1), 0, 1)
        sp = P * np.array([0.11, 0.0, 0.11], np.float32) + n * 9.0
        land = smoothstep(0.47, 0.53, fbm(sp * 0.55 + 3.1, 4))
        cloud = smoothstep(0.5, 0.75, fbm(sp * 1.6 + np.array([0, 0, 5.0], np.float32), 5))
        cloud *= 0.6 + 0.4 * fbm(sp * 4.0, 2)
        # Stadtlichter
        g = np.floor(P[:, [0, 2]] * 22.0)
        hh = np.sin(g[:, 0] * 127.1 + g[:, 1] * 311.7) * 43758.5453
        hh -= np.floor(hh)
        dens = smoothstep(0.55, 0.8, fbm(sp * 3.5 + 11.0, 3))
        roads = np.exp(-((fbm(sp * 1.3 + 5.0, 3) - 0.5) / 0.012) ** 2) * 0.5
        city = (hh > 0.96 - 0.22 * dens - 0.12 * roads) * land * (0.5 + 0.6 * dens) * (0.6 + 2.0 * (hh - 0.75))
        city *= (1 - 0.85 * cloud) * smoothstep(0.02, 0.25, mu)
        base = np.array([0.004, 0.008, 0.02], np.float32)[None] * (1 + land)[:, None]
        cc = base + C_CITY[None] * (city * 1.1)[:, None]
        # Mondlicht auf Wolken (kuehl, schwach)
        cc += np.array([0.10, 0.14, 0.26], np.float32)[None] * (cloud ** 1.5 * 0.13)[:, None]
        # Morgenrot nahe dem Horizont auf der Sonnenseite
        dawn = np.clip(n @ SUN * 6 + 0.4, 0, 1) ** 2
        cc += C_DAWN[None] * (dawn * (0.25 + 0.9 * cloud))[:, None]
        # Licht vom Feuerball
        for lp, lc_ in lights:
            L = lp[None] - P
            d2 = (L * L).sum(1)
            lam = np.clip((n * L).sum(1) / np.sqrt(d2), 0, 1)
            cc += lc_[None] * ((0.04 + 1.6 * cloud) * lam / (d2 + 0.6))[:, None]
        # Dunst zum Rand hin
        haze = (1 - mu) ** 5
        cc = cc * (1 - 0.5 * haze)[:, None] + C_LIMB[None] * (haze * 0.14)[:, None] \
            + C_DAWN[None] * (haze * 1.0 * sun_side[hi])[:, None]
        col[hi] = cc
    return col, hit, P_hits(pos, D, hit, b, disc)


def P_hits(pos, D, hit, b, disc):
    th = np.where(hit, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
    return th.astype(np.float32)


# ---------------------------------------------------------------- Leuchtlinien und Punkte
def ray_point(pos, D, p):
    """Abstand Strahl-Punkt und Strahlparameter."""
    v = p - pos
    tp = D @ v
    d2 = float(v @ v) - tp * tp
    return np.sqrt(np.maximum(d2, 0)), tp


def ray_line(pos, D, o, u):
    """Naechste Annaeherung Strahl (pos, D) und Gerade (o, u). Liefert dist, s, t_ray, sin."""
    w0 = pos - o
    bb = D @ u
    d = D @ w0
    e = float(u @ w0)
    den = np.maximum(1 - bb * bb, 1e-5)
    tr = (bb * e - d) / den
    s = (e - bb * d) / den
    pc = pos[None] + D * tr[:, None]
    lc = o[None] + u[None] * s[:, None]
    dist = np.linalg.norm(pc - lc, axis=1)
    return dist, s, tr, np.sqrt(den)


def glow_line(pos, D, o, u, s_from, s_to, emis, t_limit):
    """Leuchtende Linie. emis(s) -> (I, Breite, RGB)."""
    dist, s, tr, sn = ray_line(pos, D, o, u)
    ok = (s > s_from) & (s < s_to) & (tr > 0) & (tr < t_limit)
    idx = np.flatnonzero(ok & (dist < 1.2))
    out = np.zeros((len(D), 3), np.float32)
    if len(idx) == 0:
        return out
    I, w, rgb = emis(s[idx])
    edge = smoothstep(s_from, s_from + 0.4, s[idx]) * (1 - smoothstep(s_to - 0.05, s_to + 1e-3, s[idx]))
    prof = np.exp(-(dist[idx] / w) ** 2) * w * 1.77 / np.maximum(sn[idx], 0.15)
    out[idx] = rgb * (I * prof * edge)[:, None] * 18.0
    return out


def tail_color(age):
    T = 1700.0 + 9000.0 * np.exp(-age / 0.35)
    return blackbody(T) ** 1.6


# ---------------------------------------------------------------- Volumen (Leuchtschweif, Truemmerwolke)
def wind(p):
    alt = altitude(p)
    return np.stack([0.32 * np.sin(alt * 3.4 + 0.5) + 0.06,
                     -0.03 + 0.05 * np.sin(alt * 5.0),
                     0.30 * np.cos(alt * 2.9 + 1.2)], -1).astype(np.float32)


def train_field(p, a):
    """Emission (N,3) des Leuchtschweifs und der Truemmerwolke beim Alter a."""
    em = np.zeros((len(p), 3), np.float32)
    if a < A_IGN:
        return em
    s_head = min(a, A_BURST) * V0
    # zweimal: Alter schaetzen, Wind zurueckrechnen
    pe = p
    for _ in range(2):
        rel = pe - P0
        s = rel @ DIR
        age = a - s / V0
        age = np.maximum(age, 0)
        pe = p - wind(p) * age[:, None]
    rel = pe - P0
    s = rel @ DIR
    r = np.linalg.norm(rel - s[:, None] * DIR[None], axis=1)
    age = np.maximum(a - s / V0, 0)
    a_pass = s / V0
    valid = (s > A_IGN * V0) & (s < s_head)
    heat = np.sqrt(np.interp(s / V0, *_fb_table()) / 1.6) * 0.8
    width = 0.12 + 0.17 * np.sqrt(age) + 0.02 * age
    q = pe * np.array([2.2, 2.6, 2.2], np.float32) + np.array([0, 0.06, 0], np.float32) * age[:, None]
    n1 = fbm(q, 4)
    fil = np.exp(-((fbm(q * 1.7 + 4.0 + n1[:, None] * 0.8, 3) - 0.5) / 0.035) ** 2)
    rr = r / width * (0.75 + 0.5 * n1)
    core = np.exp(-rr ** 2)
    life = np.exp(-age / 3.2) * (1 - np.exp(-age / 0.5))
    hot = np.exp(-age / 0.55)
    dens = core * (0.12 + 1.8 * fil) * valid
    em += C_TRAIN[None] * (dens * heat * life * 4.0)[:, None]
    em += np.array([1.0, 0.42, 0.12], np.float32)[None] * (dens * heat * hot * 2.5)[:, None]

    # Truemmerwolke am Airburst
    ab = a - A_BURST
    if ab > 0:
        c = P_BURST + wind(P_BURST[None])[0] * ab
        rel = p - c[None]
        dd = np.linalg.norm(rel, axis=1)
        Rb = 0.15 + 0.85 * (1 - math.exp(-ab / 0.6)) + 0.04 * ab
        qb = rel * 1.6 + np.array([0, 0.1 * ab, 0], np.float32)
        nb = fbm(qb + 7.0, 4)
        filb = np.exp(-((fbm(qb * 1.9 + 2.0 + nb[:, None], 3) - 0.5) / 0.035) ** 2)
        x = dd / Rb * (0.7 + 0.6 * nb)
        shell = np.exp(-((x - 0.75) / 0.3) ** 2) + 0.4 * np.exp(-(x / 0.6) ** 2)
        hotb = 6.0 * math.exp(-ab / 0.35) + 0.6 * math.exp(-ab / 1.5)
        lifeb = math.exp(-ab / 3.5) * (1 - math.exp(-ab / 0.4))
        db = shell * (0.08 + 1.6 * filb)
        Tb = 1500 + 7000 * math.exp(-ab / 0.4)
        em += blackbody(np.full(len(p), Tb))[:, :] ** 1.5 * (db * hotb)[:, None] * 0.6
        em += C_TRAIN[None] * (db * lifeb * 0.8)[:, None]
    return em


def aabb_span(pos, D, lo, hi):
    inv = 1.0 / np.where(np.abs(D) < 1e-6, 1e-6, D)
    t0 = (lo[None] - pos[None]) * inv
    t1 = (hi[None] - pos[None]) * inv
    tmin = np.minimum(t0, t1).max(1)
    tmax = np.maximum(t0, t1).min(1)
    tmin = np.maximum(tmin, 0)
    return tmax > tmin, tmin, tmax


def train_bounds(a):
    pts = [head(A_IGN), head(min(max(a, A_IGN), A_BURST))]
    lo = np.minimum(pts[0], pts[1])
    hi = np.maximum(pts[0], pts[1])
    pad = 1.0 + 0.3 * max(a - A_IGN, 0)
    drift = wind(np.stack(pts))
    dmax = np.abs(drift).max(0) * max(a - A_IGN, 0)
    lo = lo - pad - dmax
    hi = hi + pad + dmax
    if a > A_BURST:
        lo = np.minimum(lo, P_BURST - 3.0 - dmax)
        hi = np.maximum(hi, P_BURST + 3.0 + dmax)
    return lo.astype(np.float32), hi.astype(np.float32)


def march_train(pos, D, a, t_limit, jitter, steps=96):
    N = len(D)
    out = np.zeros((N, 3), np.float32)
    if a < A_IGN or a > 30:
        return out
    lo, hi = train_bounds(a)
    hit, t0, t1 = aabb_span(pos, D, lo, hi)
    t1 = np.minimum(t1, t_limit)
    hit &= t1 > t0
    idx = np.flatnonzero(hit)
    if len(idx) == 0:
        return out
    Di = D[idx]
    ta, tb = t0[idx], t1[idx]
    dt = (tb - ta) / steps
    ji = jitter[idx]
    c = np.zeros((len(idx), 3), np.float32)
    for i in range(steps):
        tt = ta + (i + ji) * dt
        pts = pos[None] + Di * tt[:, None]
        c += train_field(pts, a) * dt[:, None]
    out[idx] = c
    return out


# ---------------------------------------------------------------- Gesteinsbrocken
def rock_sdf(p, rot):
    q = p @ rot.T
    d = np.linalg.norm(q * np.array([1.0, 1.25, 0.9], np.float32), axis=1) - ROCK_R
    d += (fbm(q * 9.0 + 2.0, 3) - 0.5) * 0.10
    return d


def rot_matrix(a):
    ax, ay = a * 0.9, a * 0.55
    cx, sx, cy, sy = math.cos(ax), math.sin(ax), math.cos(ay), math.sin(ay)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    return Ry @ Rx


def render_rock(pos, D, a):
    """Liefert Farbe und Treffer-Abstand fuer den Brocken."""
    N = len(D)
    col = np.zeros((N, 3), np.float32)
    tl = np.full(N, np.inf, np.float32)
    if a > A_BREAK + 0.02:
        return col, tl
    c = head(a)
    dist, tp = ray_point(pos, D, c)
    idx = np.flatnonzero((dist < ROCK_R * 1.6) & (tp > 0))
    if len(idx) == 0:
        return col, tl
    rot = rot_matrix(a)
    Di = D[idx]
    tt = tp[idx] - ROCK_R * 1.6
    done = np.zeros(len(idx), bool)
    for _ in range(40):
        p = pos[None] + Di * tt[:, None] - c[None]
        d = rock_sdf(p, rot)
        done |= d < 0.002
        tt = np.where(done, tt, tt + np.maximum(d, 0.003) * 0.8)
    p = pos[None] + Di * tt[:, None] - c[None]
    ok = done & (np.linalg.norm(p, axis=1) < ROCK_R * 1.6)
    e = 0.01
    n = np.stack([rock_sdf(p + np.array([e, 0, 0], np.float32), rot) - rock_sdf(p - np.array([e, 0, 0], np.float32), rot),
                  rock_sdf(p + np.array([0, e, 0], np.float32), rot) - rock_sdf(p - np.array([0, e, 0], np.float32), rot),
                  rock_sdf(p + np.array([0, 0, e], np.float32), rot) - rock_sdf(p - np.array([0, 0, e], np.float32), rot)], 1)
    n = normalize(n)
    moon = normalize(np.array([-0.6, 0.7, -0.4], np.float32))
    lam = np.clip(n @ moon, 0, 1)
    I = fb_intensity(a)
    front = np.clip(n @ DIR, 0, 1)
    heat = front ** 2 * min(I, 4.0) * 0.7 + 0.04
    cracks = np.exp(-((fbm(p @ rot.T * 14.0, 3) - 0.5) / 0.035) ** 2)
    T = 1200 + 2500 * np.clip(heat * (0.6 + 0.8 * cracks), 0, 3)
    glow = blackbody(T) ** 2 * (heat * (0.5 + 2.0 * cracks))[:, None]
    base = np.array([0.30, 0.27, 0.25], np.float32)[None] * (0.03 + 0.5 * lam)[:, None]
    cc = base + glow
    col[idx] = cc * ok[:, None]
    tl[idx] = np.where(ok, tt, np.inf)
    return col, tl


# ---------------------------------------------------------------- Funken (Partikel)
_rs = np.random.default_rng(23)
N_SPARK = 2600
SP_AE = np.sort(_rs.uniform(A_IGN + 0.6, A_BURST, N_SPARK)).astype(np.float32)
SP_V = _rs.normal(0, 1, (N_SPARK, 3)).astype(np.float32)
SP_V -= DIR[None] * (SP_V @ DIR)[:, None] * 0.6
SP_V = SP_V * _rs.uniform(0.3, 1.4, N_SPARK)[:, None].astype(np.float32)
SP_LIFE = _rs.uniform(0.25, 1.1, N_SPARK).astype(np.float32)
SP_TAU = _rs.uniform(0.15, 0.4, N_SPARK).astype(np.float32)
SP_SIZE = _rs.uniform(0.5, 1.5, N_SPARK).astype(np.float32)


def spark_pos(age, ae):
    """Position der Funken im Alter age seit Ausstoss bei ae."""
    base = P0[None] + DIR[None] * (V0 * ae)[:, None]
    # Funken behalten kurz einen Teil der Bahngeschwindigkeit
    keep = V0 * 0.35 * SP_TAU_SEL * (1 - np.exp(-age / SP_TAU_SEL))
    return base + DIR[None] * keep[:, None] + SP_V_SEL * (SP_TAU_SEL * (1 - np.exp(-age / SP_TAU_SEL)))[:, None] * 2.0


SP_TAU_SEL = None
SP_V_SEL = None


def project(cv, pos, fwd, right, up, f, P):
    v = P - pos[None]
    z = v @ fwd
    x = (v @ right) * f / np.maximum(z, 1e-3)
    y = (v @ up) * f / np.maximum(z, 1e-3)
    col = x / cv.cw + cv.cols / 2 - 0.5
    row = cv.rows / 2 - y / cv.ch - 0.5
    return col, row, z


def splat(grid, col, row, val):
    cv = canvas()
    c0 = np.floor(col).astype(np.int32)
    r0 = np.floor(row).astype(np.int32)
    fc = (col - c0).astype(np.float32)
    fr = (row - r0).astype(np.float32)
    for dc, dr, w in ((0, 0, (1 - fc) * (1 - fr)), (1, 0, fc * (1 - fr)), (0, 1, (1 - fc) * fr), (1, 1, fc * fr)):
        cc = c0 + dc
        rr = r0 + dr
        ok = (cc >= 0) & (cc < cv.cols) & (rr >= 0) & (rr < cv.rows)
        np.add.at(grid, (rr[ok], cc[ok]), val[ok] * w[ok, None])


def cam_basis(pos, target, roll):
    fwd = normalize(np.asarray(target, np.float32) - pos)
    right = normalize(np.cross(fwd, np.array([0, 1, 0], np.float32)))
    up = np.cross(right, fwd)
    cr, sr = math.cos(roll), math.sin(roll)
    right, up = right * cr + up * sr, up * cr - right * sr
    return fwd, right, up


def render_particles(cv, pos, target, fov, roll, a, grid):
    global SP_TAU_SEL, SP_V_SEL
    fwd, right, up = cam_basis(pos, target, roll)
    f = (cv.W / 2) / math.tan(fov / 2)
    # Funken
    age = a - SP_AE
    sel = (age > 0) & (age < SP_LIFE)
    if sel.any():
        ae = SP_AE[sel]
        ag = age[sel]
        SP_TAU_SEL = SP_TAU[sel]
        SP_V_SEL = SP_V[sel]
        heat = np.array([fb_intensity(float(x)) for x in ae], np.float32)
        br = heat * np.exp(-ag / (SP_LIFE[sel] * 0.45)) * SP_SIZE[sel] * 3.5
        T = 1600 + 5500 * np.exp(-ag / 0.25)
        rgb = blackbody(T) ** 1.5 * br[:, None]
        nseg = 5
        for k in range(nseg):
            agk = np.maximum(ag - k * 0.012, 0)
            P = spark_pos(agk, ae)
            col, row, z = project(cv, pos, fwd, right, up, f, P)
            ok = z > 0.1
            splat(grid, col[ok], row[ok], rgb[ok] / nseg * 3.0)
    # Bruchstuecke als helle Koepfe mit Schliere
    aa = a - A_BREAK
    if aa > 0:
        for fr in FRAGS:
            I = frag_intensity(fr, aa)
            if I <= 0.005:
                continue
            nseg = 12
            for k in range(nseg):
                ak = max(aa - k * 0.008, 0)
                P = frag_pos(fr, ak)[None]
                col, row, z = project(cv, pos, fwd, right, up, f, P)
                w = (1 - k / nseg)
                splat(grid, col, row, (C_PLASMA * 0.6 + 0.4)[None] * I * w * 1.6 / nseg * 4)


# ---------------------------------------------------------------- Bild
def instance_layers(cv, pos, target, fov, roll, D, a, t_limit, jitter, grid):
    """Alle Beitraege eines Asteroiden-Durchgangs mit Alter a."""
    col = np.zeros((len(D), 3), np.float32)
    lights = []
    if a < -0.5 or a > A_BURST + 16:
        return col, lights, t_limit

    rock_col, rock_t = render_rock(pos, D, a)
    t_lim = np.minimum(t_limit, rock_t)
    occluded = np.isfinite(rock_t)

    I = fb_intensity(a)
    # Kopf: Bugstosswelle und Plasma
    if I > 0.003:
        c = head(a)
        dist, tp = ray_point(pos, D, c)
        front = (tp > 0)
        dl, sl, _, _ = ray_line(pos, D, c, DIR)
        along = np.where(sl > 0, (sl / 0.16) ** 2, (sl / 0.9) ** 2)
        drop = np.exp(-(dl / (0.20 + 0.06 * np.clip(-sl, 0, 2))) ** 2 - along)
        core = drop * 2.6 + np.exp(-(dist / 0.13) ** 2) * 2.0 + np.exp(-(dist / 0.6) ** 2) * 0.8 \
            + 0.12 / (1 + (dist / 1.3) ** 2)
        g = core * front * I
        col += (C_PLASMA * 0.5 + np.array([0.5, 0.5, 0.45], np.float32))[None] * g[:, None]
        lights.append((c, np.array([1.0, 0.6, 0.3], np.float32) * I * 0.35))
        # heisser Schweif als Leuchtlinie
        s_head = V0 * a
        def emis(s):
            age = a - s / V0
            ia = np.array([fb_intensity(float(x)) for x in (s / V0)], np.float32) if len(s) < 4000 else \
                np.interp(s / V0, *_fb_table())
            I_s = ia * (np.exp(-age / 0.45) * 1.0 + 0.3 * np.exp(-age / 1.6))
            w = 0.09 + 0.22 * np.sqrt(np.maximum(age, 0))
            return I_s, w, tail_color(age)
        col += glow_line(pos, D, P0, DIR, A_IGN * V0 - 1.0, min(s_head, A_BURST * V0), emis, t_lim)
    # Bruchstuecke: kurze heisse Spuren
    aa = a - A_BREAK
    if aa > 0:
        for fr in FRAGS:
            If = frag_intensity(fr, aa)
            if If > 0.003:
                lights.append((frag_pos(fr, aa), np.array([1.0, 0.6, 0.3], np.float32) * If * 0.25))
            if aa > fr["life"] + 1.2:
                continue
            s_now = frag_s(fr, min(aa, fr["life"]))
            def emis_f(s, fr=fr, aa=aa):
                x = np.clip(s / (fr["v"] * fr["tau"]), 0, 0.999)
                ap = -fr["tau"] * np.log(1 - x)
                age = aa - ap
                base = fb_intensity(A_BREAK) * fr["m"] * (ap < fr["life"])
                I_s = base * np.exp(-age / 0.35) * 0.8
                w = 0.05 + 0.14 * np.sqrt(np.maximum(age, 0))
                return I_s, w, tail_color(age)
            col += glow_line(pos, D, P_BREAK, fr["dir"], 0.0, s_now, emis_f, t_lim)

    # Airburst
    ab = a - A_BURST
    if 0 <= ab < 3.0:
        dist, tp = ray_point(pos, D, P_BURST)
        F = burst_flash(ab)
        g = F * (np.exp(-(dist / (0.12 + 0.5 * ab)) ** 2) + 0.06 / (1 + (dist / 1.5) ** 2)) * (tp > 0)
        col += np.array([0.95, 0.9, 1.0], np.float32)[None] * g[:, None] * 0.6
        lights.append((P_BURST, np.array([1.0, 0.75, 0.5], np.float32) * F * 0.4))
        # Stosswellen-Schale
        Rs = 2.2 * ab
        if ab > 0.05 and ab < 1.6:
            shell = np.exp(-((dist - Rs) / (0.05 + 0.08 * ab)) ** 2) * math.exp(-ab / 0.5) * 0.9
            col += np.array([0.6, 0.75, 1.0], np.float32)[None] * (shell * (tp > 0))[:, None]

    # Leuchtschweif und Truemmerwolke (Volumen)
    col += march_train(pos, D, a, t_lim, jitter)

    # Partikel
    render_particles(cv, pos, target, fov, roll, a, grid)

    col[occluded] = 0
    col += rock_col
    return col, lights, t_lim


_FB_T = None


def _fb_table():
    global _FB_T
    if _FB_T is None:
        xs = np.linspace(0, A_BURST + 0.2, 600)
        _FB_T = (xs, np.array([fb_intensity(float(x)) for x in xs]))
    return _FB_T


def render_color(t):
    cv = canvas()
    pos, target, fov, roll = camera(t)
    D = cv.ray_dirs(pos, target, fov, roll)
    N = len(D)
    jitter = np.random.default_rng(3).random(N).astype(np.float32)
    grid = np.zeros((cv.rows, cv.cols, 3), np.float32)

    color = np.zeros((N, 3), np.float32)
    lights = []
    # Erde vorab: Trefferabstand fuer Verdeckung
    oc = pos - E_C
    b = D @ oc
    disc = b * b - (float(oc @ oc) - R_E * R_E)
    t_earth = np.where((disc > 0) & (-b > 0), -b - np.sqrt(np.maximum(disc, 0)), np.inf).astype(np.float32)

    for k in (-1, 0, 1):
        a = t + A0 + k * CYCLE
        c, l, _ = instance_layers(cv, pos, target, fov, roll, D, a, t_earth, jitter, grid)
        color += c
        lights += l

    bg, _, _ = earth(pos, D, lights)
    color += bg
    color = color.reshape(cv.rows, cv.cols, 3) + grid
    return color


def render_frame(i):
    cv = canvas()
    t = (i / FPS) % CYCLE
    color = render_color(t)
    a = t + A0
    m1 = fsmooth((a - 4.0) / 1.5)
    m2 = fsmooth((a - A_BURST) / 0.8)
    m3 = fsmooth((t - CYCLE + 1.4) / 1.2)
    if m3 > 0:
        chars = cv.char_grid(i, TEXT_C, TEXT_A, m3)
    elif m2 > 0:
        chars = cv.char_grid(i, TEXT_B, TEXT_C, m2)
    else:
        chars = cv.char_grid(i, TEXT_A, TEXT_B, m1)
    return cv.compose(color, chars, exposure=1.0, bloom=0.22, cutoff=0.045, grain_seed=i, saturation=1.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", nargs="*", type=float)
    ap.add_argument("--out", default="asteroid.mp4")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=CYCLE)
    ap.add_argument("--jobs", type=int, default=max(os.cpu_count() - 1, 1))
    ap.add_argument("--outdir", default="preview_asteroid")
    args = ap.parse_args()

    if args.preview is not None:
        os.makedirs(args.outdir, exist_ok=True)
        times = args.preview or [0, 2, 4, 6, 6.8, 7.5, 9, 12]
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
        for k, img in enumerate(pool.imap(render_frame, range(f0, f1), chunksize=1)):
            writer.write(img)
            if k % 30 == 0:
                print(f"Bild {f0 + k}/{f1}", file=sys.stderr, flush=True)
    writer.close()
    print(args.out)


if __name__ == "__main__":
    main()
