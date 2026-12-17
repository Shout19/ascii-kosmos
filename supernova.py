"""Supernova -> Neutronenstern als ASCII-Animation.

Ablauf (24 s Schleife):
  0.0 -  5.4  Roter Ueberriese brodelt, pulsiert immer instabiler
  5.4 -  6.5  Kern kollabiert, der Stern stuerzt in sich zusammen
  6.5         Blitz, Lichtfront rast nach aussen, Staubschalen leuchten auf
  6.5 - 13    Ausgeworfene Huelle mit Filamenten, kuehlt von blau-weiss nach rot
 11   - 24    Pulsar mit Magnetfeldlinien und rotierenden Strahlen im Nebel
 19   - 23    Kamera taucht durch den Nebel auf den Pulsar zu, Strahl trifft
 23   - 24    Weiss, dann Schwarz, Schleife beginnt von vorn

Aufruf:
  python supernova.py --preview 2 6 7 9 13 18 21 22.5   (Standbilder + Kontaktbogen)
  python supernova.py --out supernova.mp4               (ganzes Video)
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

from ascii_core import (AsciiCanvas, VideoWriter, blackbody, fbm, fsmooth, lerp,
                        normalize, ridged, smooth, smoothstep, vnoise)

CYCLE = 24.0
FPS = 30
T_COLLAPSE0, T_COLLAPSE1 = 5.4, 6.42
T_BANG = 6.5
T_PULSAR = 10.0
T_DIVE0, T_DIVE1 = 18.5, 22.9
T_END = 23.15

TEXT_STAR = "red supergiant "
TEXT_NOVA = "supernova "
TEXT_PULSAR = "neutron star "

SPIN_AXIS = normalize(np.array([0.25, 1.0, 0.15], np.float32))
SKY_BAND = normalize(np.array([0.35, 1.0, -0.25], np.float32))

CANVAS = None


def canvas():
    global CANVAS
    if CANVAS is None:
        CANVAS = AsciiCanvas(1920, 1080, 6, 10, font_size=10, fps=FPS)
        CANVAS.build_glyphs([TEXT_STAR, TEXT_NOVA, TEXT_PULSAR])
    return CANVAS


# ---------------------------------------------------------------- Zustand pro Zeit
def state(t):
    S = {"t": t}
    tb = t - T_BANG
    S["tb"] = tb
    S["bang"] = tb >= 0

    # Stern
    k = float(np.clip((t - T_COLLAPSE0) / (T_COLLAPSE1 - T_COLLAPSE0), 0, 1))
    S["collapse"] = k
    amp = 0.012 + 0.05 * fsmooth((t - 2.0) / 3.4)
    wob = amp * math.sin(2 * math.pi * 0.9 * t) + 0.5 * amp * math.sin(2 * math.pi * 2.3 * t + 1.0)
    S["R_star"] = (1.0 + wob) * (1 - 0.95 * k ** 2.4)
    S["T_star"] = lerp(3300.0, 16000.0, k ** 1.6)
    S["I_star"] = 1.0 + 2.5 * k ** 2 if t < T_COLLAPSE1 else 0.0
    S["star_on"] = t < T_COLLAPSE1 + 0.03

    # Blitz und Lichtfront
    if S["bang"]:
        S["flash"] = 60.0 * math.exp(-tb / 0.22) + 2.0 * math.exp(-tb / 0.8)
        S["white"] = 2.5 * math.exp(-tb / 0.09)
        S["R_front"] = 7.5 * tb
        S["I_front"] = 1.6 * math.exp(-tb / 1.6)
        S["R_ej"] = 7.2 * (1 - math.exp(-tb / 3.6)) + 0.12 * tb + 0.05
        S["T_ej"] = 2400.0 + 18000.0 * math.exp(-tb / 0.6)
        S["I_ej"] = 0.32 + 2.2 * math.exp(-tb / 0.8)
        S["neb"] = fsmooth((tb - 0.35) / 1.9)
    else:
        S.update(flash=0.0, white=0.0, R_front=0.0, I_front=0.0, R_ej=0.0,
                 T_ej=0.0, I_ej=0.0, neb=0.0)

    # Pulsar
    S["pulsar"] = fsmooth((t - T_PULSAR) / 2.0)
    omega = 2 * math.pi / 1.7
    phase = omega * max(t - T_BANG, 0) + 0.002 * max(t - 17, 0) ** 3 * omega
    e1 = normalize(np.cross(SPIN_AXIS, np.array([1.0, 0, 0], np.float32)))
    e2 = np.cross(SPIN_AXIS, e1)
    tilt = math.radians(38)
    m = SPIN_AXIS * math.cos(tilt) + math.sin(tilt) * (e1 * math.cos(phase) + e2 * math.sin(phase))
    S["m_axis"] = normalize(m).astype(np.float32)

    # Ende: Weiss, dann Schwarz
    S["end_white"] = 3.0 * fsmooth((t - (T_END - 0.35)) / 0.35) * (t < T_END + 0.05)
    S["fade"] = fsmooth(t / 1.2) * (1 - fsmooth((t - T_END) / 0.12))
    return S


def camera(t, S):
    """Liefert Position, Ziel, Blickwinkel und Rollwinkel."""
    tb = S["tb"]
    az = 0.35 + 0.035 * t
    el = 0.10
    dist = lerp(8.5, 5.6, fsmooth(t / 6.2))
    fov = math.radians(46)
    roll = 0.0

    if S["bang"]:
        back = fsmooth(tb / 6.5)
        dist = lerp(dist, 21.0, back)
        fov = math.radians(lerp(46, 52, back))
        el = lerp(0.10, 0.28, fsmooth((t - 9) / 8))
        az += 0.25 * fsmooth((t - 9) / 10)
        # Anflug durch den Nebel
        d = fsmooth((t - 12.5) / (T_DIVE0 - 12.5))
        dist = lerp(dist, 11.0, d)
        dive = fsmooth((t - T_DIVE0) / (T_DIVE1 - T_DIVE0))
        dist = lerp(dist, 0.9, dive ** 1.3)
        fov = math.radians(lerp(math.degrees(fov), 88, dive))
        roll = 0.35 * math.sin(dive * 2.2) * dive
        az += 0.9 * dive
        el = lerp(el, 0.55, dive)

    pos = np.array([dist * math.cos(el) * math.cos(az), dist * math.sin(el),
                    dist * math.cos(el) * math.sin(az)], np.float32)
    target = np.zeros(3, np.float32)

    # Wackeln beim Kollaps und beim Blitz
    shake = 0.012 * S["collapse"] ** 2
    if S["bang"]:
        shake += 0.08 * math.exp(-tb / 0.45)
    if shake > 0:
        j = np.array([math.sin(t * 91.0), math.sin(t * 73.0 + 1.3), math.sin(t * 57.0 + 2.1)], np.float32)
        pos = pos + j * shake * dist * 0.06
        roll += 0.3 * shake * math.sin(t * 47.0)
    return pos, target, fov, roll


# ---------------------------------------------------------------- Hintergrund
def sky(d, t):
    theta = np.arctan2(d[:, 2], d[:, 0])
    phi = np.arcsin(np.clip(d[:, 1], -1, 1))
    bd = d @ SKY_BAND
    band = np.exp(-(bd / 0.2) ** 2)
    wisps = 0.5 + 0.5 * np.sin(theta * 7 + np.sin(phi * 9) * 2) * np.sin(phi * 13 + theta * 3)
    col = np.array([60, 40, 95.0], np.float32)[None] / 255.0 * 0.35 * (band * wisps)[:, None]
    col += np.array([120, 70, 50.0], np.float32)[None] / 255.0 * 0.25 * (band ** 3 * wisps)[:, None]
    gi = np.floor(theta * 170)
    gj = np.floor(phi * 170)
    h = np.sin(gi * 127.1 + gj * 311.7) * 43758.5453
    h -= np.floor(h)
    h2 = np.sin(gi * 269.5 + gj * 183.3) * 43758.5453
    h2 -= np.floor(h2)
    star = (h > 0.955) * (h2 ** 3) * (0.7 + 0.3 * np.sin(t * 3 + h * 50))
    tint = np.where((h2 > 0.6)[:, None], np.array([0.75, 0.85, 1.0], np.float32),
                    np.array([1.0, 0.88, 0.75], np.float32))
    col += tint * (star * (1.4 + 2.0 * band))[:, None]
    return col.astype(np.float32)


# ---------------------------------------------------------------- Volumen
def sphere_span(o, D, R):
    b = D @ o
    c = float(o @ o) - R * R
    disc = b * b - c
    hit = disc > 0
    sq = np.sqrt(np.maximum(disc, 0))
    t0 = np.maximum(-b - sq, 0)
    t1 = -b + sq
    hit &= t1 > 0
    return hit, t0, t1


DUST_SHELLS = ((2.25, 0.16), (3.05, 0.24))
C_HA = np.array([1.0, 0.12, 0.22], np.float32)
C_ORANGE = np.array([1.0, 0.52, 0.18], np.float32)
C_OIII = np.array([0.15, 0.75, 0.75], np.float32)
C_SYNC = np.array([0.38, 0.42, 1.0], np.float32)
C_BEAM = np.array([0.55, 0.75, 1.0], np.float32)


def field(p, S):
    """Emission (n,3) und Absorption (n,) an Punkten p (n,3)."""
    n = len(p)
    em = np.zeros((n, 3), np.float32)
    sig = np.zeros(n, np.float32)
    r = np.linalg.norm(p, axis=1) + 1e-6
    q = p / r[:, None]
    t, tb = S["t"], S["tb"]

    # Staubschalen aus frueherem Massenverlust
    g = np.zeros(n, np.float32)
    for R0, w in DUST_SHELLS:
        g += np.exp(-((r - R0) / w) ** 2)
    sel = g > 0.02
    if sel.any():
        ps = p[sel]
        dn = g[sel] * (0.15 + 1.4 * ridged(ps * 1.6 + 3.0, 3) ** 3)
        rs = r[sel]
        light = np.zeros((len(ps), 3), np.float32)
        if S["star_on"]:
            light += blackbody(S["T_star"])[None] * (0.25 * S["I_star"] / rs ** 2)[:, None]
        if S["bang"]:
            echo = np.exp(-((rs - S["R_front"]) / 0.35) ** 2) * 9.0 * math.exp(-tb / 2.5)
            light += np.array([0.7, 0.85, 1.0], np.float32)[None] * echo[:, None]
            # Huelle trifft die Schale: Staub wird aufgeheizt
            hit = smoothstep(-0.2, 0.15, S["R_ej"] - rs) * np.exp(-np.maximum(S["R_ej"] - rs, 0) / 1.5)
            light += C_ORANGE[None] * (2.5 * hit)[:, None]
            gone = 1 - 0.85 * smoothstep(0.0, 2.5, S["R_ej"] - rs)
            dn = dn * gone
        em[sel] += light * (dn * 0.18)[:, None]
        sig[sel] += dn * 0.5

    # Ausgeworfene Huelle
    if S["bang"] and S["R_ej"] > 0.02:
        Rs = S["R_ej"]
        x = r / Rs
        cand = x < 1.5
        if cand.any():
            qc = q[cand]
            lump = fbm(qc * 2.1 + 5.0, 3)
            r_out = 0.78 + 0.45 * lump
            xx = x[cand] / r_out
            prof = smoothstep(0.35, 0.78, xx) * (1 - smoothstep(0.93, 1.04, xx))
            ok = prof > 0.01
            if ok.any():
                idx = np.flatnonzero(cand)[ok]
                pq = p[idx] / Rs
                warp = fbm(pq * 1.4 + 3.0, 2) - 0.5
                w = pq + warp[:, None] * np.array([0.9, 0.7, -0.8], np.float32)
                n1 = fbm(w * 2.6 + 11.0, 3)
                n2 = fbm(w * 5.0 + 23.0, 2)
                fil = np.exp(-((n1 - 0.5) / 0.017) ** 2) + 0.55 * np.exp(-((n2 - 0.5) / 0.014) ** 2)
                knots = vnoise(pq * 23.0)
                pr = prof[ok]
                early = math.exp(-tb / 0.6)
                dens = pr * (0.004 + 0.6 * early + 3.6 * fil)
                spark = (knots > 0.9) * pr * 2.5
                neb = S["neb"]
                hot = blackbody(S["T_ej"])
                patch = smoothstep(0.62, 0.8, fbm(pq * 1.7 + 40.0, 2))
                mixc = smoothstep(0.3, 0.7, fbm(pq * 2.2 + 60.0, 2))[:, None]
                line_col = C_HA[None] * (1 - mixc) + C_ORANGE[None] * mixc
                line_col = line_col * (1 - patch[:, None]) + C_OIII[None] * patch[:, None]
                col = hot[None] * (1 - neb) + line_col * neb
                I = S["I_ej"]
                # Pulsarstrahl beleuchtet den Nebel
                if S["pulsar"] > 0:
                    cb = np.abs(q[idx] @ S["m_axis"])
                    beam_w = np.exp(-(1 - cb) / 0.03) * S["pulsar"]
                    col = col + C_BEAM[None] * (beam_w * 2.0)[:, None]
                e = col * (dens * I)[:, None] + np.array([1.0, 0.9, 0.7], np.float32)[None] * (spark * I)[:, None]
                em[idx] += e
                sig[idx] += pr * 0.25 + dens * 0.4

    # Synchrotron-Leuchten im Inneren und Pulsarstrahlen
    if S["pulsar"] > 0:
        Rs = max(S["R_ej"], 1.0)
        syn = np.exp(-(r / (0.42 * Rs)) ** 2) * S["pulsar"]
        sel = syn > 0.02
        if sel.any():
            wisp = fbm(p[sel] / Rs * 4.0 + 70.0, 3)
            em[sel] += C_SYNC[None] * (syn[sel] * (0.03 + 0.5 * wisp ** 3))[:, None]
        cb = np.abs(q @ S["m_axis"])
        beam = np.exp(-(1 - cb) / 0.0022) * np.exp(-r / 9.0) * S["pulsar"]
        beam *= smoothstep(0.08, 0.5, r)
        em += C_BEAM[None] * (beam * 5.0)[:, None]
    return em, sig


def field_lines(p, S):
    """Dipol-Feldlinien um den Pulsar, r = L sin^2(theta)."""
    m = S["m_axis"]
    r = np.linalg.norm(p, axis=1) + 1e-6
    ct = (p @ m) / r
    s2 = np.maximum(1 - ct * ct, 1e-4)
    L = r / s2
    e1 = normalize(SPIN_AXIS - (SPIN_AXIS @ m) * m)
    e2 = np.cross(m, e1)
    phi = np.arctan2(p @ e2, p @ e1)
    planes = np.exp(-((np.cos(6 * phi) - 1) / 0.06) ** 2)
    shells = np.zeros_like(r)
    for Lk in (0.45, 0.8, 1.3, 2.0):
        shells += np.exp(-((L - Lk) / (0.035 * Lk)) ** 2)
    k = shells * planes * smoothstep(0.07, 0.15, r) * S["pulsar"]
    flow = 0.6 + 0.4 * np.sin(L * 9 - S["t"] * 6 + phi * 2)
    return np.array([0.45, 0.7, 1.0], np.float32)[None] * (k * flow * 1.4)[:, None]


def march(o, D, R, steps, fn, jitter, t_stop=None):
    N = len(D)
    col = np.zeros((N, 3), np.float32)
    trans = np.ones(N, np.float32)
    hit, t0, t1 = sphere_span(o, D, R)
    if t_stop is not None:
        t1 = np.minimum(t1, t_stop)
        hit &= t1 > t0
    idx = np.flatnonzero(hit)
    if len(idx) == 0:
        return col, trans
    Di = D[idx]
    a, b = t0[idx], t1[idx]
    dt = (b - a) / steps
    ji = jitter[idx]
    c = np.zeros((len(idx), 3), np.float32)
    T = np.ones(len(idx), np.float32)
    for i in range(steps):
        tt = a + (i + ji) * dt
        pts = o[None] + Di * tt[:, None]
        em, sg = fn(pts)
        c += T[:, None] * em * dt[:, None]
        T *= np.exp(-sg * dt)
    col[idx] = c
    trans[idx] = T
    return col, trans


# ---------------------------------------------------------------- Bild
def render_color(t):
    cv = canvas()
    S = state(t)
    pos, target, fov, roll = camera(t, S)
    D = cv.ray_dirs(pos, target, fov, roll)
    N = len(D)
    jitter = np.random.default_rng(3).random(N).astype(np.float32)

    b = D @ pos
    perp2 = np.maximum(float(pos @ pos) - b * b, 0)
    perp = np.sqrt(perp2)
    ahead = (-b) > 0  # Mittelpunkt liegt vor der Kamera

    color = np.zeros((N, 3), np.float32)

    # Stern als Oberflaeche
    t_stop = None
    surf = np.zeros((N, 3), np.float32)
    if S["star_on"]:
        R = S["R_star"]
        hit, t0, _ = sphere_span(pos, D, R)
        hit &= t0 > 0
        t_stop = np.where(hit, t0, np.inf).astype(np.float32)
        hi = np.flatnonzero(hit)
        if len(hi):
            P = pos[None] + D[hi] * t0[hi, None]
            nrm = P / R
            mu = np.clip(-(nrm * D[hi]).sum(1), 0, 1)
            limb = 0.35 + 0.65 * mu ** 0.6
            rot = t * 0.05
            cr, sr = math.cos(rot), math.sin(rot)
            nr = np.stack([nrm[:, 0] * cr - nrm[:, 2] * sr, nrm[:, 1], nrm[:, 0] * sr + nrm[:, 2] * cr], 1)
            big = fbm(nr * 2.6 + np.array([0, t * 0.12, 0], np.float32), 4)
            gran = ridged(nr * 7.5 + np.array([t * 0.2, 0, t * 0.1], np.float32), 3)
            conv = 0.55 * big + 0.45 * gran
            k = S["collapse"]
            Tm = S["T_star"] * (0.78 + 0.42 * conv + 0.25 * k * (vnoise(nr * 14 + t * 3) - 0.5))
            heat = (Tm / 3300.0) ** 1.5
            bbc = blackbody(Tm) ** 1.8
            surf[hi] = bbc * (limb * heat * (0.3 + 2.6 * conv ** 2.5) * S["I_star"] * 1.5)[:, None]

    # Volumen (Staub, Huelle, Strahlen)
    RB = 3.6
    if S["bang"]:
        RB = max(RB, S["R_ej"] * 1.55 + 0.5, 3.6)
        if S["pulsar"] > 0:
            RB = max(RB, 14.0)
    steps = 72
    vol, trans = march(pos, D, RB, steps, lambda P: field(P, S), jitter, t_stop)
    color += vol

    if S["pulsar"] > 0:
        fl, _ = march(pos, D, 2.3, 56, lambda P: (field_lines(P, S), np.zeros(len(P), np.float32)),
                      jitter, None)
        color += fl

    background = sky(D, t) * 0.9
    if S["bang"]:
        background *= 1 - 0.85 * math.exp(-S["tb"] / 0.5)
    color += trans[:, None] * (surf + np.where(np.isfinite(t_stop)[:, None], 0, background)
                               if t_stop is not None else background)

    # Leuchthuelle um den Stern
    if S["star_on"]:
        R = S["R_star"]
        outside = np.maximum(perp - R, 0)
        glow = np.exp(-outside / (0.12 * R + 0.02)) * 0.45 + np.exp(-outside / (0.6 * R)) * 0.05
        glow *= ahead * (S["I_star"] ** 1.3)
        color += (blackbody(S["T_star"] * 0.9) ** 1.8)[None] * glow[:, None] * (perp > R * 0.98)[:, None]

    # Blitz und Lichtfront
    if S["bang"]:
        tb = S["tb"]
        g = S["flash"] * (np.exp(-perp / (0.05 + 0.6 * tb)) + 0.05 * np.exp(-perp / (1.5 + 3 * tb))) * ahead
        color += np.array([0.8, 0.9, 1.0], np.float32)[None] * g[:, None]
        Rf = S["R_front"]
        if S["I_front"] > 0.01 and Rf > 0.05:
            hit, t0, t1 = sphere_span(pos, D, Rf)
            chord = np.sqrt(np.maximum(Rf * Rf - perp2, 1e-6))
            shell = S["I_front"] * np.minimum((Rf / chord) ** 3, 3000.0) * 0.0035
            n_hits = (t0 > 0).astype(np.float32) + 0.15
            color += np.array([0.55, 0.75, 1.0], np.float32)[None] * (shell * hit * n_hits)[:, None]
        color += S["white"]

    # Neutronenstern selbst und Leuchtturm-Effekt
    if S["pulsar"] > 0:
        ns = (np.exp(-perp / 0.035) * 6.0 + np.exp(-perp / 0.25) * 0.8) * ahead * S["pulsar"]
        color += np.array([0.7, 0.85, 1.0], np.float32)[None] * ns[:, None]
        to_cam = pos / (np.linalg.norm(pos) + 1e-6)
        lh = math.exp(-(1 - abs(float(to_cam @ S["m_axis"]))) / 0.012) * S["pulsar"]
        color += C_BEAM[None] * lh * (0.25 + 4.0 * np.exp(-perp / 0.6) * ahead)[:, None]

    color += S["end_white"]
    color *= S["fade"]
    return color.reshape(cv.rows, cv.cols, 3), S


def render_frame(i):
    cv = canvas()
    t = (i / FPS) % CYCLE
    color, S = render_color(t)
    if t < T_BANG:
        chars = cv.char_grid(i, TEXT_STAR)
    else:
        mix = fsmooth((t - T_PULSAR - 1.0) / 2.5)
        chars = cv.char_grid(i, TEXT_NOVA, TEXT_PULSAR, mix)
    exposure = 1.0
    return cv.compose(color, chars, exposure=exposure, bloom=0.22, cutoff=0.05, grain_seed=i, saturation=1.35)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", nargs="*", type=float)
    ap.add_argument("--out", default="supernova.mp4")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=CYCLE)
    ap.add_argument("--jobs", type=int, default=max(os.cpu_count() - 1, 1))
    ap.add_argument("--outdir", default="preview")
    args = ap.parse_args()

    if args.preview is not None:
        os.makedirs(args.outdir, exist_ok=True)
        times = args.preview or [2, 6, 7, 9, 13, 18, 21, 22.5]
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
