"""Gemeinsamer Kern fuer ASCII-Weltraum-Animationen.

Jede Textzelle bekommt einen eigenen Lichtstrahl. Die Szene liefert pro Zelle
eine HDR-Farbe, dieser Kern legt sie auf farbige Schriftzeichen, rechnet Glow,
Tonemapping, Scanlines und schreibt das Video ueber ffmpeg.
"""
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

# Erste Schrift, die Pillow findet. Eigene Schrift per Umgebungsvariable ASCII_KOSMOS_FONT.
# Dateinamen ohne Pfad sucht Pillow selbst in den Schriftordnern von Linux, Windows und macOS.
FONT_CANDIDATES = (
    "/usr/share/fonts/liberation/LiberationMono-Bold.ttf",
    "LiberationMono-Bold.ttf",
    "DejaVuSansMono-Bold.ttf",
    "consolab.ttf",
    "Menlo.ttc",
    "courbd.ttf",
)


def load_font(size, path=None):
    candidates = [p for p in (path, os.environ.get("ASCII_KOSMOS_FONT")) if p]
    for candidate in candidates + list(FONT_CANDIDATES):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    print("Keine Monospace-Schrift gefunden, nehme Pillows Standardschrift.", file=sys.stderr)
    return ImageFont.load_default(size)


# ---------------------------------------------------------------- Mathe
def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def smoothstep(a, b, x):
    return smooth((x - a) / (b - a))


def lerp(a, b, t):
    return a + (b - a) * t


def normalize(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def fsmooth(x):
    """smooth() fuer einfache floats."""
    return float(smooth(x))


# ---------------------------------------------------------------- Rauschen
_rng = np.random.default_rng(7)
_PERM = _rng.permutation(256).astype(np.int32)
_PERM = np.concatenate([_PERM, _PERM])
_VALS = _rng.random(256).astype(np.float32)
_ROT = np.array([[0.00, 0.80, 0.60],
                 [-0.80, 0.36, -0.48],
                 [-0.60, -0.48, 0.64]], dtype=np.float32)


def vnoise(p):
    """3D-Value-Noise, p (...,3) -> (...) in [0,1]."""
    pf = np.floor(p)
    f = (p - pf).astype(np.float32)
    i = pf.astype(np.int32) & 255
    u = f * f * (3 - 2 * f)
    x0, y0, z0 = i[..., 0], i[..., 1], i[..., 2]
    x1, y1, z1 = (x0 + 1) & 255, (y0 + 1) & 255, (z0 + 1) & 255
    P, V = _PERM, _VALS
    px0, px1 = P[x0], P[x1]
    a00, a01 = P[px0 + y0], P[px0 + y1]
    a10, a11 = P[px1 + y0], P[px1 + y1]
    c000, c001 = V[P[a00 + z0]], V[P[a00 + z1]]
    c010, c011 = V[P[a01 + z0]], V[P[a01 + z1]]
    c100, c101 = V[P[a10 + z0]], V[P[a10 + z1]]
    c110, c111 = V[P[a11 + z0]], V[P[a11 + z1]]
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]
    c00 = c000 + (c100 - c000) * ux
    c01 = c001 + (c101 - c001) * ux
    c10 = c010 + (c110 - c010) * ux
    c11 = c011 + (c111 - c011) * ux
    c0 = c00 + (c10 - c00) * uy
    c1 = c01 + (c11 - c01) * uy
    return c0 + (c1 - c0) * uz


def fbm(p, octaves=4, gain=0.5):
    p = p.astype(np.float32)
    total = np.zeros(p.shape[:-1], np.float32)
    amp, norm = 1.0, 0.0
    for _ in range(octaves):
        total += amp * vnoise(p)
        norm += amp
        amp *= gain
        p = (p @ _ROT) * 2.03 + 17.3
    return total / norm


def ridged(p, octaves=4, gain=0.55):
    """Fadenartiges Rauschen, Werte nahe 1 auf duennen Graten."""
    p = p.astype(np.float32)
    total = np.zeros(p.shape[:-1], np.float32)
    amp, norm = 1.0, 0.0
    for _ in range(octaves):
        n = 1.0 - np.abs(2.0 * vnoise(p) - 1.0)
        total += amp * n * n
        norm += amp
        amp *= gain
        p = (p @ _ROT) * 2.11 + 31.7
    return total / norm


def blackbody(T):
    """Temperatur in Kelvin -> RGB (0..1), Naeherung nach Tanner Helland."""
    t = np.asarray(T, np.float32) / 100.0
    tt = np.maximum(t - 60.0, 1e-3)
    r = np.where(t <= 66, 255.0, 329.698727446 * tt ** -0.1332047592)
    g = np.where(t <= 66, 99.4708025861 * np.log(np.maximum(t, 1.0)) - 161.1195681661,
                 288.1221695283 * tt ** -0.0755148492)
    b = np.where(t >= 66, 255.0,
                 np.where(t <= 19, 0.0,
                          138.5177312231 * np.log(np.maximum(t - 10, 1e-3)) - 305.0447927307))
    return np.clip(np.stack([r, g, b], -1) / 255.0, 0, 1).astype(np.float32)


def cell_hash(a, b, seed=0.0):
    h = np.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453
    return h - np.floor(h)


# ---------------------------------------------------------------- Raster
class AsciiCanvas:
    def __init__(self, width=1920, height=1080, cell_w=6, cell_h=10,
                 font_size=10, font_path=None, fps=30):
        self.W, self.H = width, height
        self.cw, self.ch = cell_w, cell_h
        self.cols, self.rows = width // cell_w, height // cell_h
        self.fps = fps
        self.font_size = font_size
        self.font_path = font_path
        cc, rr = np.meshgrid(np.arange(self.cols), np.arange(self.rows))
        self.CC, self.RR = cc, rr
        self.pix_u = (((cc + 0.5) - self.cols / 2) * cell_w).reshape(-1).astype(np.float32)
        self.pix_v = ((self.rows / 2 - (rr + 0.5)) * cell_h).reshape(-1).astype(np.float32)
        self.chars = []
        self.char_index = {}
        self.masks = None
        self._digit_share = cell_hash(cc.astype(np.float32), rr.astype(np.float32), 3.1)
        self._digit_rate = cell_hash(cc.astype(np.float32), rr.astype(np.float32), 8.3)
        self._dissolve = cell_hash(cc.astype(np.float32), rr.astype(np.float32), 5.9)
        yy = np.arange(height, dtype=np.float32)[:, None]
        xx = np.arange(width, dtype=np.float32)[None, :]
        nx = (xx / width - 0.5) * 2
        ny = (yy / height - 0.5) * 2
        self.vignette = (1.0 - 0.35 * np.clip(nx * nx * 0.6 + ny * ny * 0.9, 0, 1.5))[..., None]
        self.scan = (1.0 - 0.16 * (np.arange(height) % 2 == 1)).astype(np.float32)[:, None, None]

    # -- Zeichen
    def build_glyphs(self, texts):
        chars = sorted(set("".join(texts)) | set("0123456789"))
        font = load_font(self.font_size, self.font_path)
        masks = np.zeros((len(chars), self.ch, self.cw), np.float32)
        for k, c in enumerate(chars):
            img = Image.new("L", (self.cw, self.ch), 0)
            ImageDraw.Draw(img).text((self.cw / 2, self.ch / 2), c, fill=255,
                                     font=font, anchor="mm")
            masks[k] = np.asarray(img, np.float32) / 255.0
        masks = np.clip(masks * 1.25, 0, 1) ** 0.8
        self.chars = chars
        self.char_index = {c: k for k, c in enumerate(chars)}
        self.masks = masks

    def text_layer(self, text, shift=0):
        idx = np.array([self.char_index[c] for c in text], np.int32)
        pos = (self.CC + self.RR * 7 + shift) % len(text)
        return idx[pos]

    def char_grid(self, frame, text_a, text_b=None, mix=0.0,
                  digit_share=0.14, digit_swap=0.12):
        """Zellen zeigen den Text, ein Teil davon flackernde Ziffern.
        mix blendet per Zufallsmuster von text_a auf text_b ueber."""
        grid = self.text_layer(text_a)
        if text_b is not None and mix > 0:
            grid = np.where(self._dissolve < mix, self.text_layer(text_b), grid)
        counter = np.floor(frame * digit_swap * (0.5 + self._digit_rate) + self._digit_rate * 50)
        dval = (cell_hash(self.CC.astype(np.float32), counter, 1.7) * 10).astype(np.int32)
        digit_idx = np.array([self.char_index[str(d)] for d in range(10)], np.int32)[dval]
        return np.where(self._digit_share < digit_share, digit_idx, grid)

    # -- Kamera
    def ray_dirs(self, pos, target, fov, roll=0.0):
        pos = np.asarray(pos, np.float32)
        fwd = normalize(np.asarray(target, np.float32) - pos)
        up0 = np.array([0.0, 1.0, 0.0], np.float32)
        right = normalize(np.cross(fwd, up0))
        up = np.cross(right, fwd)
        cr, sr = math.cos(roll), math.sin(roll)
        right, up = right * cr + up * sr, up * cr - right * sr
        f = (self.W / 2) / math.tan(fov / 2)
        d = (fwd[None, :] * f + right[None, :] * self.pix_u[:, None]
             + up[None, :] * self.pix_v[:, None])
        return normalize(d).astype(np.float32)

    # -- Bild
    def compose(self, color, chars, exposure=1.0, bloom=0.55, fill=0.45,
                cutoff=0.02, grain_seed=0, aberration=1, saturation=1.0):
        """color: (rows, cols, 3) HDR linear. chars: (rows, cols) Glyph-Index."""
        C = np.maximum(color.astype(np.float32), 0)
        lum = C.max(-1)
        C = C * smoothstep(cutoff, cutoff * 3, lum)[..., None]
        fillk = fill * smoothstep(0.35, 2.2, lum)
        M = self.masks[chars]  # rows, cols, ch, cw
        pix = C[:, :, None, None, :] * (M[..., None] + fillk[:, :, None, None, None])
        pix = pix.transpose(0, 2, 1, 3, 4).reshape(self.H, self.W, 3)

        # Glow: mehrere Gauss-Stufen im Zellraster, in Pixeln isotrop
        B = np.zeros_like(C)
        for s, w in ((4, 0.6), (10, 0.35), (24, 0.2), (60, 0.1), (140, 0.05)):
            B += w * gaussian_filter(C, sigma=(s / self.ch, s / self.cw, 0), mode="constant")
        up = np.empty((self.H, self.W, 3), np.float32)
        for k in range(3):
            up[..., k] = np.asarray(Image.fromarray(B[..., k]).resize((self.W, self.H), Image.BILINEAR))
        img = pix + bloom * up

        if saturation != 1.0:
            l = img.mean(-1, keepdims=True)
            img = np.maximum(l + (img - l) * saturation, 0)
        img = 1.0 - np.exp(-img * exposure)
        if aberration:
            img[..., 0] = np.roll(img[..., 0], aberration, axis=1)
            img[..., 2] = np.roll(img[..., 2], -aberration, axis=1)
        img = img * self.scan * self.vignette
        img = np.clip(img, 0, 1) ** (1 / 1.9)
        rng = np.random.default_rng(grain_seed)
        img = img * 255.0 + rng.normal(0, 1.6, (self.H, self.W, 1)).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)


class VideoWriter:
    def __init__(self, path, width, height, fps, crf=14):
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
             "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
            stdin=subprocess.PIPE)

    def write(self, frame):
        self.proc.stdin.write(frame.tobytes())

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
