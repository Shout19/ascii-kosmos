"""Schwarzes Loch zerreisst einen Stern (Tidal Disruption Event), als ASCII-Animation.

Technik: Die Sternmaterie sind Testteilchen auf Schwarzschild-Bahnen (M = 1, Horizont
bei r = 2). Bis zum Gezeitenradius haelt der Stern zusammen, danach faellt jedes Teilchen
fuer sich, der Faden entsteht von selbst. Rueckkehrendes Gas wird abgebremst und bildet
die Scheibe.

Lichtkruemmung ohne Raymarching: In Schwarzschild liegt jeder Lichtstrahl in einer Ebene
durch das Loch. Pro Bild wird einmal u(alpha, phi) = 1/r tabelliert (alpha Blickwinkel zum
Loch, phi Winkel um das Loch). Zellen lesen daraus Scheibe, Himmel, Stern und Jets ab,
Teilchen nutzen die umgekehrte Tabelle alpha(r, phi) fuer ihr erstes und zweites Bild.

Aufruf:
  python sternriss.py --sim                    (Teilchenbahnen rechnen)
  python sternriss.py --preview 1 4 6 9 12     (Standbilder + Kontaktbogen)
  python sternriss.py --out sternriss.mp4      (ganzes Video)
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from ascii_core import (AsciiCanvas, VideoWriter, fbm, fsmooth, lerp,
                        normalize, ridged, smoothstep)

CYCLE = 24.0
FPS = 30
NFRAMES = int(CYCLE * FPS)
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")

# ---- Bahn (per Umgebungsvariable aenderbar, zum Ausprobieren)
def _env(name, default):
    return type(default)(os.environ.get("RISS_" + name, default))


NP = _env("NP", 200000)
R_STAR = _env("R_STAR", 2.0)
R_PERI = _env("R_PERI", 8.5)
ECC = _env("ECC", 0.5)
T_PERI = _env("T_PERI", 5.0)          # Videosekunde der groessten Annaeherung
TIME_SCALE = _env("TIME_SCALE", 50.0) # Zeit in M pro Videosekunde
R_FREE = _env("R_FREE", 15.0)         # ab hier haelt die Eigengravitation nicht mehr
DRAG = _env("DRAG", 0.011)
SUB = _env("SUB", 6)
CACHE = _env("CACHE", CACHE)
POS_SCALE = 32767 / 160.0


def rate(t):
    """Zeit in M pro Videosekunde: Zeitlupe beim Zerreissen, danach etwas schneller."""
    slow = smoothstep(3.6, 4.6, t) * (1 - smoothstep(5.8, 7.4, t))
    fast = smoothstep(7.0, 8.5, t) * (1 - smoothstep(10.5, 12.0, t))
    return TIME_SCALE * (1 - 0.62 * slow + 0.35 * fast)


RATES = np.array([float(rate(i / FPS)) for i in range(NFRAMES)])
TAU = np.concatenate([[0], np.cumsum(RATES / FPS)])   # vergangene Zeit in M


def accel(p, v):
    r2 = (p * p).sum(1)
    h = np.cross(p, v)
    h2 = (h * h).sum(1)
    r = np.sqrt(r2)
    return -p * ((1 + 3 * h2 / r2) / (r2 * r))[:, None]


def rk4(p, v, dt):
    a1 = accel(p, v)
    p2, v2 = p + v * dt / 2, v + a1 * dt / 2
    a2 = accel(p2, v2)
    p3, v3 = p + v2 * dt / 2, v + a2 * dt / 2
    a3 = accel(p3, v3)
    p4, v4 = p + v3 * dt, v + a3 * dt
    a4 = accel(p4, v4)
    return p + dt / 6 * (v + 2 * v2 + 2 * v3 + v4), v + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)


def _sim_chunk(args):
    """Freier Fall eines Teilchenpakets ab Bild fr0. Pakete sind voneinander unabhaengig."""
    p, vel, kpart, drift, fr0, sub0 = args
    n = len(p)
    out = np.zeros((NFRAMES - fr0, n, 3), np.int16)
    ho = np.zeros((NFRAMES - fr0, n), np.uint8)
    heat = np.zeros(n)
    stage = np.zeros(n, np.int8)    # 0 vor dem Perizentrum, 1 auf dem Weg nach aussen, 2 zurueck
    dead = np.zeros(n, bool)
    for fr in range(fr0, NFRAMES):
        if fr > fr0:
            out[fr - fr0] = np.clip(p * POS_SCALE, -32767, 32767).astype(np.int16)
            ho[fr - fr0] = np.clip(heat * 100, 0, 255).astype(np.uint8)
        dt = RATES[fr] / FPS / SUB
        for _ in range(sub0 if fr == fr0 else 0, SUB):
            p, vel = rk4(p, vel, dt)
            r = np.linalg.norm(p, axis=1)
            vr = (p * vel).sum(1) / r
            stage[(stage == 0) & (vr > 0) & (r > R_PERI * 1.25)] = 1
            back = (stage == 1) & (vr < 0) & (r < 17)
            heat[back] = np.maximum(heat[back], 0.8)
            stage[back] = 2
            # Stossfront: Gas, das zurueckkehrt, wird auf Kreisbahnen gebremst
            k = DRAG * kpart * (stage == 2) * np.clip((30 - r) / 10, 0, 1)
            er = p / r[:, None]
            et = np.stack([-er[:, 2], np.zeros(n), er[:, 0]], 1)
            vc = np.sqrt(1 / r / np.maximum(1 - 3 / r, 0.25)) * drift
            dv = et * vc[:, None] - vel
            vel += dv * (k * dt)[:, None]
            heat += k * dt * (dv * dv).sum(1) * 14
            heat += (stage == 0) * np.exp(-((r - R_PERI) / 3.0) ** 2) * dt * 0.012
            heat -= heat * dt / 75
            dead |= r < 2.3
            p[dead] = [0.0, 0.0, 0.5]
            vel[dead] = 0
    return out, ho


def simulate():
    os.makedirs(CACHE, exist_ok=True)
    rng = np.random.default_rng(4)
    # Drehimpuls aus Perizentrum und Apozentrum (Schwarzschild, effektives Potential)
    ra = R_PERI * (1 + ECC) / (1 - ECC)
    f = lambda r: 1 - 2 / r
    h2 = (f(ra) - f(R_PERI)) / (f(R_PERI) / R_PERI ** 2 - f(ra) / ra ** 2)
    az0 = math.radians(200)
    c = np.array([[R_PERI * math.cos(az0), 0, R_PERI * math.sin(az0)]])
    v = np.array([[-math.sin(az0), 0, math.cos(az0)]]) * math.sqrt(h2) / R_PERI
    for fr in reversed(range(int(T_PERI * FPS))):
        for _ in range(SUB):
            c, v = rk4(c, v, -RATES[fr] / FPS / SUB)
    x0 = normalize(rng.normal(size=(NP, 3))) * (rng.random(NP) ** (1 / 3))[:, None]
    kpart = rng.uniform(0.6, 1.4, NP)
    drift = rng.uniform(0.90, 0.995, NP)
    out = np.lib.format.open_memmap(os.path.join(CACHE, "sternriss_pos.npy"), "w+", np.int16, (NFRAMES, NP, 3))
    ho = np.lib.format.open_memmap(os.path.join(CACHE, "sternriss_heat.npy"), "w+", np.uint8, (NFRAMES, NP))

    # Anflug: der Stern faellt als Ganzes, bis die Gezeiten ihn loesen
    fr0, sub0 = 0, 0
    inbound = False
    for fr in range(NFRAMES):
        out[fr] = ((c + x0 * R_STAR) * POS_SCALE).astype(np.int16)
        for s in range(SUB):
            c, v = rk4(c, v, RATES[fr] / FPS / SUB)
            if np.linalg.norm(c) < R_FREE:
                fr0, sub0, inbound = fr, s + 1, True
                break
        if inbound:
            break
    p = c + x0 * R_STAR
    vel = np.repeat(v, NP, 0)
    jobs = _env("JOBS", 6)
    parts = np.array_split(np.arange(NP), jobs * 4)
    tasks = [(p[i], vel[i], kpart[i], drift[i], fr0, sub0) for i in parts]
    with Pool(jobs) as pool:
        for i, (o, h) in zip(parts, pool.imap(_sim_chunk, tasks)):
            out[fr0 + 1:, i] = o[1:]
            ho[fr0 + 1:, i] = h[1:]
    out.flush()
    ho.flush()
    np.savez(os.path.join(CACHE, "sternriss_meta.npz"), x0=x0.astype(np.float32),
             seed=rng.random(NP).astype(np.float32), t_free=fr0 / FPS)


# ================================================================ Lichtkruemmung
NPHI = 540
PHI_MAX = 3 * math.pi
PHI = np.linspace(0, PHI_MAX, NPHI + 1)
DPHI = PHI[1] - PHI[0]
NLR = 300
LR0, LR1 = math.log(2.02), math.log(260.0)
LRGRID = np.linspace(LR0, LR1, NLR)


class Lens:
    """Lichtstrahlen fuer einen ruhenden Beobachter im Abstand D."""

    def __init__(self, D):
        self.D = D
        g = math.sqrt(1 - 2 / D)
        sa = min(math.sqrt(27.0) * g / D, 1.0)
        self.ac = math.asin(sa) if D > 3 else math.pi - math.asin(sa)
        ins = self.ac * (1 - np.geomspace(1e-5, 1, 90))[::-1]
        out = self.ac + (math.pi - self.ac) * np.geomspace(1e-6, 1, 420)
        a = np.concatenate([ins, out])
        a[0], a[-1] = 1e-5, math.pi - 1e-5
        self.a = a
        u = np.full(len(a), 1 / D)
        w = g / D / np.tan(a)
        U = np.empty((NPHI + 1, len(a)))
        U[0] = u
        f = lambda x: -x + 3 * x * x
        h = DPHI
        for i in range(NPHI):
            k1u, k1w = w, f(u)
            k2u, k2w = w + h / 2 * k1w, f(u + h / 2 * k1u)
            k3u, k3w = w + h / 2 * k2w, f(u + h / 2 * k2u)
            k4u, k4w = w + h * k3w, f(u + h * k3u)
            un = u + h / 6 * (k1u + 2 * k2u + 2 * k3u + k4u)
            wn = w + h / 6 * (k1w + 2 * k2w + 2 * k3w + k4w)
            stop = (un > 0.6) | (u >= 0.6) | (un < -0.6) | (u <= -0.6)
            u = np.where(stop, np.where(un > 0, 0.6, -0.6), un)
            w = np.where(stop, 0.0, wn)
            U[i + 1] = u
        self.U = U
        # Winkel, bei dem der Strahl ins Unendliche entkommt
        neg = U <= 0
        k = np.argmax(neg, 0)
        esc = neg.any(0)
        # erst eingefangen, dann nie wieder raus
        esc &= ~((U >= 0.5).any(0))
        cols = np.arange(len(a))
        k = np.maximum(k, 1)
        u0, u1 = U[k - 1, cols], U[k, cols]
        self.phi_inf = np.where(esc, PHI[k - 1] + DPHI * u0 / np.maximum(u0 - u1, 1e-9), np.nan)
        self.inv = None

    def frac(self, alpha):
        """Index und Anteil in der (ungleichmaessigen) alpha-Achse."""
        i = np.clip(np.searchsorted(self.a, alpha) - 1, 0, len(self.a) - 2)
        fa = np.clip((alpha - self.a[i]) / (self.a[i + 1] - self.a[i]), 0, 1)
        return i, fa

    def u_at(self, ia, fa, phi):
        """u = 1/r des Strahls beim Winkel phi. Hinter dem Entkommen negativ."""
        x = np.clip(phi / DPHI, 0, NPHI - 1e-3)
        j = x.astype(np.int64)
        fp = x - j
        U = self.U
        return ((U[j, ia] * (1 - fa) + U[j, ia + 1] * fa) * (1 - fp)
                + (U[j + 1, ia] * (1 - fa) + U[j + 1, ia + 1] * fa) * fp)

    def build_inverse(self):
        """alpha(phi, r): fuer festes phi faellt u streng mit alpha."""
        inv = np.empty((NPHI + 1, NLR))
        ug = np.exp(-LRGRID)
        order = np.argsort(ug)
        for j in range(NPHI + 1):
            row = self.U[j]
            inv[j, order] = np.interp(ug[order], row[::-1], self.a[::-1])
        self.inv = inv
        # |grad alpha| * r: alpha ist laengs des Strahls konstant, der Gradient steht also
        # senkrecht darauf und gibt direkt die Vergroesserung quer zum Strahl
        self.dinv = np.hypot(np.gradient(inv, DPHI, axis=0),
                             np.gradient(inv, LRGRID[1] - LRGRID[0], axis=1))

    def alpha(self, r, phi):
        x = np.clip(phi / DPHI, 0, NPHI - 1e-3)
        j = x.astype(np.int64)
        fp = x - j
        y = np.clip((np.log(r) - LR0) / (LR1 - LR0) * (NLR - 1), 0, NLR - 1.001)
        k = y.astype(np.int64)
        fr = y - k
        w = ((1 - fp) * (1 - fr), (1 - fp) * fr, fp * (1 - fr), fp * fr)
        out = []
        for A in (self.inv, self.dinv):
            out.append(A[j, k] * w[0] + A[j, k + 1] * w[1] + A[j + 1, k] * w[2] + A[j + 1, k + 1] * w[3])
        return out


# ================================================================ Darstellung
TEXT_A = "blue giant "
TEXT_B = "spaghettification "
TEXT_C = "accretion disk "

T_DISK0, T_DISK1 = 10.5, 15.5
T_JET = 14.6
T_DIVE0, T_DIVE1 = 18.3, 23.4
SKY_BAND = normalize(np.array([0.3, 1.0, 0.33], np.float32))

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
        m = np.load(os.path.join(CACHE, "sternriss_meta.npz"))
        DATA = {k: m[k] for k in m.files}
        DATA["pos"] = np.load(os.path.join(CACHE, "sternriss_pos.npy"), mmap_mode="r")
        DATA["heat"] = np.load(os.path.join(CACHE, "sternriss_heat.npy"), mmap_mode="r")
        x0, seed = DATA["x0"], DATA["seed"]
        # Faeden: Helligkeit haengt am Ort im frueheren Stern und wird mit ihm langgezogen
        n = fbm(x0 * np.array([5.0, 0.6, 5.0], np.float32) + 9.0, 3)
        fil = np.exp(-((n - 0.5) / 0.04) ** 2)
        DATA["lum"] = ((0.10 + 2.8 * fil) * (0.6 + 1.6 * seed ** 5)).astype(np.float32)
    return DATA


def camera(t):
    """Abstand, Azimut, Hoehe, Blickwinkel, Rollen und Versatz des Blickziels."""
    az = 4.0 + 0.028 * t
    el = lerp(0.36, 0.80, fsmooth((t - 4.6) / 4.4))
    el = lerp(el, 0.17, fsmooth((t - 10.0) / 6.0))
    D = lerp(54.0, 43.0, fsmooth(t / 4.8))
    D = lerp(D, 76.0, fsmooth((t - 5.6) / 3.8))
    D = lerp(D, 40.0, fsmooth((t - 10.8) / 5.4))
    fov = 52.0
    dive = float(np.clip((t - T_DIVE0) / (T_DIVE1 - T_DIVE0), 0, 1))
    D = D * (5.2 / 40.0) ** (dive ** 1.6 * (1.6 - 0.6 * dive))
    az += 1.1 * fsmooth(dive)
    el = lerp(el, 0.36, fsmooth(dive * 1.3))
    fov = lerp(fov, 86.0, fsmooth(dive))
    roll = 0.10 * fsmooth((t - 10) / 6) * (1 - dive) + 0.30 * math.sin(dive * math.pi) * dive
    return D, az, el, math.radians(fov), roll


def cam_frame(t):
    D, az, el, fov, roll = camera(t)
    chat = np.array([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)])
    # Anfangs den Stern mit im Bild halten, ab dem Zerreissen aufs Loch
    fwd = -chat
    right = normalize(np.cross(fwd, [0, 1.0, 0]))
    up = np.cross(right, fwd)
    if t > T_PERI:
        sh = 0.0025 * math.exp(-(t - T_PERI) / 0.4)
        fwd = normalize(fwd + sh * (right * math.sin(t * 71) + up * math.sin(t * 57 + 1)))
        right = normalize(np.cross(fwd, [0, 1.0, 0]))
        up = np.cross(right, fwd)
    cr, sr = math.cos(roll), math.sin(roll)
    right, up = right * cr + up * sr, up * cr - right * sr
    return D, chat, fwd, right, up, fov


def splat(cv, u, v, w3):
    ok = (u > -1) & (u < cv.cols) & (v > -1) & (v < cv.rows)
    u, v, w3 = u[ok], v[ok], w3[ok]
    i0, j0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fu, fv = u - i0, v - j0
    n = cv.rows * cv.cols
    out = np.zeros((n, 3), np.float32)
    for di, dj, wt in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)),
                       (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
        ii, jj = i0 + di, j0 + dj
        m = (ii >= 0) & (ii < cv.cols) & (jj >= 0) & (jj < cv.rows)
        idx = jj[m] * cv.cols + ii[m]
        for c in range(3):
            out[:, c] += np.bincount(idx, weights=w3[m, c] * wt[m], minlength=n)
    return out


def sky(d, t):
    d = d.astype(np.float32)
    theta = np.arctan2(d[:, 2], d[:, 0])
    phi = np.arcsin(np.clip(d[:, 1], -1, 1))
    band = np.exp(-((d @ SKY_BAND) / 0.24) ** 2)
    w = fbm(d * 3.5 + 5.0, 4)
    dust = smoothstep(0.42, 0.62, w)
    col = np.array([0.24, 0.13, 0.42], np.float32) * (0.42 * band * dust)[:, None]
    col += np.array([0.10, 0.20, 0.42], np.float32) * (0.15 * band ** 2 * smoothstep(0.5, 0.7, fbm(d * 6 + 40, 3)))[:, None]
    gi, gj = np.floor(theta * 150), np.floor(phi * 150)
    h = np.sin(gi * 127.1 + gj * 311.7) * 43758.5453
    h -= np.floor(h)
    h2 = np.sin(gi * 269.5 + gj * 183.3) * 43758.5453
    h2 -= np.floor(h2)
    star = (h > 0.965) * h2 ** 3 * (0.75 + 0.25 * np.sin(t * 3 + h * 50))
    tint = np.where((h2 > 0.6)[:, None], np.array([0.75, 0.85, 1.0], np.float32),
                    np.array([1.0, 0.88, 0.75], np.float32))
    return col + tint * (star * (1.3 + 1.4 * band))[:, None]


HEAT_X = np.array([0, 0.25, 0.5, 0.85, 1.2, 1.7, 2.4])
HEAT_C = np.array([[25, 2, 4], [140, 12, 6], [235, 48, 10], [255, 104, 26],
                   [255, 178, 92], [255, 245, 225], [205, 225, 255]]) / 255.0


def heat_color(x):
    return np.stack([np.interp(x, HEAT_X, HEAT_C[:, k]) for k in range(3)], -1).astype(np.float32)


def disk_shade(P, r, lam, tau, k_t, r_front):
    """Farbe und Deckkraft der Scheibe. P Punkte in der Ebene, lam Drehimpuls des Lichts."""
    om = r ** -1.5
    ang = np.arctan2(P[:, 2], P[:, 0])
    pat = np.zeros(len(r), np.float32)
    # Muster dreht sich differentiell. Zwei versetzte Phasen, damit es sich nicht aufwickelt
    T = 230.0
    for s in (0.0, 0.5):
        ph = (tau / T + s) % 1.0
        wgt = 1 - abs(2 * ph - 1)
        a = ang - om * (ph - 0.5) * T - 1.5 * np.log(r)
        q = np.stack([np.cos(a) * 1.7, np.sin(a) * 1.7, r * 1.15 + 50 * s], -1).astype(np.float32)
        n = 0.6 * fbm(q + 7.0, 3) + 0.4 * ridged(q * np.array([1.4, 1.4, 2.2], np.float32) + 3.0, 2)
        pat += wgt * n
    streak = 0.12 + 2.6 * np.clip((pat - 0.30) / 0.42, 0, 1.3) ** 2.2
    edge = smoothstep(4.6, 6.6, r) * (1 - smoothstep(0.72, 1.0, r / r_front))
    g = np.sqrt(np.maximum(1 - 3 / np.maximum(r, 3.3), 0.05)) / np.clip(1 - om * lam, 0.35, 3)
    base = (7.0 / r) ** 1.15
    inten = base * streak * np.clip(g, 0.2, 1.7) ** 3
    col = heat_color(1.25 * (base * streak) ** 0.45 * g ** 1.6)
    dens = np.clip(edge * k_t * (0.25 + 0.75 * streak), 0, 1)
    return col * (inten * edge * k_t * 1.9)[:, None], dens * 0.8


def render_color(i):
    cv, dat = canvas(), data()
    i = i % NFRAMES
    t = i / FPS
    tau = TAU[i]
    D, chat, fwd, right, up, fov = cam_frame(t)
    lens = Lens(D)
    f = (cv.W / 2) / math.tan(fov / 2)
    N = cv.rows * cv.cols

    # ---- Strahlen der Zellen
    d = normalize(fwd[None] * f + right[None] * cv.pix_u[:, None] + up[None] * cv.pix_v[:, None])
    ca = -(d @ chat)
    alpha = np.arccos(np.clip(ca, -1, 1))
    e = normalize(d + ca[:, None] * chat[None])
    ia, fa = lens.frac(alpha)

    # Himmel
    pinf = lens.phi_inf[ia] * (1 - fa) + lens.phi_inf[ia + 1] * fa
    esc = np.isfinite(pinf)
    color = np.zeros((N, 3), np.float32)
    ds = chat[None] * np.cos(pinf[esc])[:, None] + e[esc] * np.sin(pinf[esc])[:, None]
    dim = 1 - 0.55 * fsmooth((t - T_DISK0) / 4)
    color[esc] = sky(ds, t) * dim

    # ---- Jets (Volumen entlang der gekruemmten Strahlen)
    jet = fsmooth((t - T_JET) / 0.9)
    trans_jet = np.zeros((N, 3), np.float32)
    if jet > 0:
        phs = np.linspace(0.02, 1.35 * math.pi, 110)
        prev = None
        reach = 60.0 * (1 - math.exp(-(t - T_JET) / 0.8))
        for ph in phs:
            uu = lens.u_at(ia, fa, np.full(N, ph))
            ok = (uu > 1 / 120.0) & (uu < 0.49)
            r = 1 / np.where(ok, uu, 1.0)
            P = r[:, None] * (chat[None] * math.cos(ph) + e * math.sin(ph))
            if prev is not None:
                m = np.flatnonzero(ok & prev[1])
                Pm = 0.5 * (P[m] + prev[0][m])
                seg = np.linalg.norm(P[m] - prev[0][m], axis=1)
                y = np.abs(Pm[:, 1])
                rho = np.hypot(Pm[:, 0], Pm[:, 2])
                wd = 0.35 + 0.10 * y ** 0.85
                near = (rho < 3.2 * wd) & (y > 1.6) & (y < reach)
                mm = m[near]
                if len(mm):
                    y, rho, wd, Pn = y[near], rho[near], wd[near], Pm[near]
                    a = np.arctan2(Pn[:, 2], Pn[:, 0])
                    helix = np.exp(-((np.cos(a - y * 0.55 + t * 5.0) - 1) / 0.35) ** 2) * np.exp(-((rho / wd - 0.9) / 0.4) ** 2)
                    knots = 0.55 + 0.45 * np.sin(y * 0.9 - t * 9.0)
                    core = np.exp(-(rho / (0.45 * wd)) ** 2)
                    sheath = np.exp(-(rho / (1.2 * wd)) ** 2)
                    em = (core * knots * 0.55 + sheath * 0.07 + helix * 0.5) / wd ** 0.8
                    em = em * smoothstep(1.6, 4, y) * np.exp(-y / 26.0) * (1 - smoothstep(0.75, 1, y / reach))
                    em = em * np.minimum(seg[near], 3 * wd)
                    c = np.array([0.36, 0.55, 1.0], np.float32)[None] * em[:, None]
                    c += np.array([0.5, 0.2, 0.9], np.float32)[None] * (0.4 * sheath * em)[:, None]
                    trans_jet[mm] += (c * (1.9 * jet)).astype(np.float32)
            prev = (P, ok)
    color += trans_jet

    # ---- Teilchen: erstes und zweites Bild durch die Linse
    P = np.asarray(dat["pos"][i], np.float64) / POS_SCALE
    heat = np.asarray(dat["heat"][i], np.float32) / 100.0
    i1, i0 = min(i + 1, NFRAMES - 1), max(i - 1, 0)
    V = (np.asarray(dat["pos"][i1], np.float64) - np.asarray(dat["pos"][i0], np.float64)) / POS_SCALE
    V /= max(TAU[i1] - TAU[i0], 1e-6)
    r = np.linalg.norm(P, axis=1)
    alive = r > 2.05
    free = fsmooth((t - float(dat["t_free"])) / 0.45)

    disk_k = fsmooth((t - T_DISK0) / (T_DISK1 - T_DISK0))
    part = np.zeros((N, 3), np.float32)
    if free > 0:
        lens.build_inverse()
        al = np.flatnonzero(alive)
        p, rr, ht = P[al], r[al], heat[al]
        cpsi = np.clip(p @ chat / rr, -1, 1)
        psi = np.arccos(cpsi)
        eh = normalize(p - (cpsi * rr)[:, None] * chat[None])
        # Dopplereffekt und Rotverschiebung
        cd = normalize(chat[None] * D - p)
        vv = V[al]
        v2 = np.clip((vv * vv).sum(1), 0, 0.6)
        g = np.sqrt(np.maximum(1 - 2 / rr, 0.02)) * np.sqrt(1 - v2) / np.clip(1 - (vv * cd).sum(1), 0.4, 2)
        # frisches Sterngas blau-weiss, der Faden kuehlt ueber Rosa nach Rot, Stoesse heizen auf
        age = max(t - float(dat["t_free"]), 0)
        hot = np.clip(ht, 0, 2.0)
        warm = heat_color((0.40 + 0.75 * hot ** 0.7) * g ** 1.3)
        fresh = math.exp(-max(age - 1.6, 0) / 2.4)
        cool = (fresh * smoothstep(30.0, 9.0, rr) ** 0.8)[:, None]
        late = fsmooth((age - 5.0) / 4.0)
        outer = np.array([0.86, 0.16, 0.62], np.float32) * (1 - late) + np.array([1.0, 0.20, 0.16], np.float32) * late
        gas = outer[None] * (1 - np.clip(hot * 1.3, 0, 1))[:, None] + warm * np.clip(hot * 1.3, 0, 1)[:, None]
        base = gas * (1 - cool) + np.array([0.34, 0.62, 1.0], np.float32)[None] * cool
        boost = 1 + 2.6 * fsmooth((age - 2.0) / 3.5)   # der Faden wird duenner, soll aber sichtbar bleiben
        I = dat["lum"][al] * (0.45 * boost + 1.3 * hot + 0.9 * cool[:, 0]) * np.clip(g, 0.3, 1.6) ** 2.5
        # Scheibenteilchen gehen in die gerechnete Scheibe ueber
        I *= 1 - 0.8 * disk_k * smoothstep(19.0, 13.0, rr)
        for phi, sg in ((psi, 1.0), (2 * math.pi - psi, -1.0)):
            a, da = lens.alpha(rr, phi)
            sa = np.sin(a)
            mag = sa * da / (rr ** 2 * np.maximum(np.sin(psi), 0.02))
            mag = np.minimum(mag, 14.0 / np.maximum((chat[None] * D - p) ** 2 @ np.ones(3), 9.0))
            dirs = -chat[None] * np.cos(a)[:, None] + eh * (sg * sa)[:, None]
            z = dirs @ fwd
            ok = z > 0.05
            uu = f * (dirs[ok] @ right) / z[ok] / cv.cw + cv.cols / 2 - 0.5
            vv2 = cv.rows / 2 - f * (dirs[ok] @ up) / z[ok] / cv.ch - 0.5
            w = I[ok] * mag[ok] * (f / 1968.0) ** 2 * PGAIN
            part += splat(cv, uu, vv2, base[ok] * w[:, None])
        pg = part.reshape(cv.rows, cv.cols, 3)
        pg = pg + 0.25 * gaussian_filter(pg, sigma=(1.0, 1.7, 0))
        L = pg.max(-1, keepdims=True)
        part = (pg / (1 + L / 1.5)).reshape(N, 3) * free * (1 - fsmooth((t - 21.6) / 1.2))

    # ---- Scheibe: Schnittpunkte der Strahlen mit der Ebene y = 0
    if disk_k > 0:
        r_front = lerp(8.0, 19.0, fsmooth((t - T_DISK0) / 5.5))
        acc = np.zeros((N, 3), np.float32)
        T = np.zeros(N, np.float32)
        for ou, ov in ((-0.375, -0.125), (0.125, -0.375), (0.375, 0.125), (-0.125, 0.375)):
            dd = normalize(fwd[None] * f + right[None] * (cv.pix_u + ou * cv.cw)[:, None]
                           + up[None] * (cv.pix_v + ov * cv.ch)[:, None])
            cs = -(dd @ chat)
            als = np.arccos(np.clip(cs, -1, 1))
            es = normalize(dd + cs[:, None] * chat[None])
            ias, fas = lens.frac(als)
            phi0 = np.arctan2(-chat[1], es[:, 1]) % math.pi
            b = D * np.sin(als) / math.sqrt(1 - 2 / D)
            # Drehsinn der Teilchen: x -> z, also um -y
            lam = b * (chat[2] * es[:, 0] - chat[0] * es[:, 2])
            Ts = np.ones(N, np.float32)
            for k in range(3):
                ph = phi0 + k * math.pi
                uu = lens.u_at(ias, fas, ph)
                m = np.flatnonzero((uu > 1 / r_front) & (uu < 1 / 4.5))
                if not len(m):
                    continue
                rd = 1 / uu[m]
                Pd = rd[:, None] * (chat[None] * np.cos(ph[m])[:, None] + es[m] * np.sin(ph[m])[:, None])
                c, o = disk_shade(Pd, rd, lam[m], tau, disk_k, r_front)
                acc[m] += 0.25 * c * Ts[m, None]
                Ts[m] *= 1 - o.astype(np.float32)
            T += 0.25 * Ts
        acc *= 1 + 0.9 * math.exp(-((t - T_JET - 0.1) / 0.3) ** 2)
        # helle Seite zusammendruecken, damit die Zeichen lesbar bleiben
        acc = acc / (1 + acc.max(-1, keepdims=True) / 3.2)
        color = color * T[:, None] + acc
    color = color + part

    # ---- Stern als leuchtende Oberflaeche, vom Gezeitenfeld verformt
    solid = 1 - fsmooth((t - float(dat["t_free"]) - 0.05) / 0.5)
    if solid > 0:
        c0 = P.mean(0)
        q = P[::20] - c0
        ev, R3 = np.linalg.eigh(q.T @ q / len(q))
        ax = np.sqrt(5 * ev)
        best = np.full(N, np.inf)
        nrm = np.zeros((N, 3))
        halo = np.full(N, 9.0)
        phs = np.linspace(0, 1.25 * math.pi, 200)
        prev = None
        for ph in phs:
            uu = lens.u_at(ia, fa, np.full(N, ph))
            ok = (uu > 1 / 200.0) & (uu < 0.49)
            X = (1 / np.where(ok, uu, 1.0))[:, None] * (chat[None] * math.cos(ph) + e * math.sin(ph))
            X = ((X - c0) @ R3) / ax
            if prev is not None:
                m = np.flatnonzero(ok & prev[1] & ~np.isfinite(best))
                A, B = prev[0][m], X[m]
                dd = B - A
                aa = (dd * dd).sum(1) + 1e-12
                s = np.clip(-(A * dd).sum(1) / aa, 0, 1)
                near = np.linalg.norm(A + dd * s[:, None], axis=1)
                halo[m] = np.minimum(halo[m], near)
                bb = (A * dd).sum(1)
                disc = bb * bb - aa * ((A * A).sum(1) - 1)
                s0 = (-bb - np.sqrt(np.maximum(disc, 0))) / aa
                h = (disc > 0) & (s0 >= 0) & (s0 <= 1)
                hm = m[h]
                best[hm] = ph
                nrm[hm] = A[h] + dd[h] * s0[h, None]
            prev = (X, ok)
        hit = np.isfinite(best)
        st = np.zeros((N, 3), np.float32)
        if hit.any():
            n = nrm[hit]
            conv = 0.55 * fbm(n * 3.0 + np.array([0, t * 0.25, 0]), 4) + 0.45 * ridged(n * 7.0 + t * 0.25, 3)
            view = -d[hit] @ R3
            mu = np.clip((normalize(n / ax) * view).sum(1), 0, 1)
            I = (0.22 + 2.8 * conv ** 2.6) * (0.35 + 0.65 * mu ** 0.7) * 1.7
            c = np.array([0.34, 0.58, 1.0], np.float32) * (1 - conv[:, None]) + np.array([0.80, 0.92, 1.0], np.float32) * conv[:, None]
            st[hit] = c * I[:, None]
        gl = np.where(hit, 0, 0.55 * np.exp(-(halo - 1) / 0.13) + 0.10 * np.exp(-(halo - 1) / 0.6))
        color = np.where(hit[:, None], color * (1 - solid) + st * solid, color)
        color += np.array([0.35, 0.58, 1.0], np.float32) * (gl * solid)[:, None].astype(np.float32)

    # Einblenden am Anfang, am Ende verschluckt der Horizont das Bild von selbst
    color *= fsmooth(t / 1.3) * (1 - fsmooth((t - 23.3) / 0.4))
    return color.reshape(cv.rows, cv.cols, 3).astype(np.float32), t


PGAIN = _env("PGAIN", 150.0) * 200000 / NP


def render_frame(i):
    cv = canvas()
    color, t = render_color(i)
    if t < 9:
        chars = cv.char_grid(i, TEXT_A, TEXT_B, fsmooth((t - 4.2) / 1.6))
    else:
        chars = cv.char_grid(i, TEXT_B, TEXT_C, fsmooth((t - T_DISK0) / 3.0))
    return cv.compose(color, chars, exposure=1.0, bloom=0.22, cutoff=0.05, grain_seed=i, saturation=1.3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--preview", nargs="*", type=float)
    ap.add_argument("--out", default="sternriss.mp4")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=CYCLE)
    ap.add_argument("--jobs", type=int, default=max(os.cpu_count() - 1, 1))
    ap.add_argument("--outdir", default="preview_sternriss")
    args = ap.parse_args()

    if args.sim or not os.path.exists(os.path.join(CACHE, "sternriss_meta.npz")):
        simulate()
        if args.sim:
            return

    if args.preview is not None:
        os.makedirs(args.outdir, exist_ok=True)
        times = args.preview or [1.5, 4, 4.8, 5.6, 7, 10, 12.5, 15, 17.5, 21]
        with Pool(min(args.jobs, len(times))) as pool:
            imgs = pool.map(render_frame, [int(round(tt * FPS)) for tt in times], chunksize=1)
        rows = math.ceil(len(times) / 2)
        sheet = Image.new("RGB", (1920, 540 * rows))
        for k, (tt, img) in enumerate(zip(times, imgs)):
            Image.fromarray(img).save(f"{args.outdir}/t{tt:05.2f}.png")
            sheet.paste(Image.fromarray(img).resize((960, 540), Image.LANCZOS), ((k % 2) * 960, (k // 2) * 540))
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
