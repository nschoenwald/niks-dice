"""Candidate sets: built for the review page (tools/viewer), not part of the module until they are picked."""
from dicelib import *


class Look:
    """Colour, height, metalness, roughness and glow of all texels, painted layer by layer."""

    def __init__(self, n, base, rough=.5, metal=0.0, h=None):
        z = np.zeros_like(n)
        self.n, self.base, self.h = n, base if isinstance(base, np.ndarray) else cmix(base, base, z), z if h is None else h
        self.metal, self.rough, self.emis = z + metal, z + rough, np.zeros((len(n), 3), F)
        self.calm = smooth(1.2, 4.0, -n)  # 0 at the numerals: keep details away from them

    def paint(self, m, color, metal=None, rough=None, lift=0.0, glow=None):
        self.base = cmix(self.base, color, m)
        if metal is not None:
            self.metal = mix(self.metal, metal, m)
        if rough is not None:
            self.rough = mix(self.rough, rough, m)
        self.h = self.h + lift * m
        self.emis = self.emis * (1 - m)[:, None] + (0 if glow is None else (rgb(glow) if isinstance(glow, str) else glow) * m[:, None])
        return self

    def light(self, m, color):
        self.emis = self.emis + cmix("#000000", color, m)
        return self

    def frame(self, S, w, color, metal=1.0, rough=.36, lift=.8, line=True):
        w = w * (1 if S.inr > 34 else .75)
        self.paint(1 - smooth(w - .35, w + .35, S.e), color, metal, rough, lift, rgb(color) * .18 if metal else None)
        if line:
            self.paint(rim(S.e, w + 1.2, w + 2.1, .3), color, metal, rough, lift * .5, rgb(color) * .18 if metal else None)
        return self

    def number(self, color, metal=0.0, rough=.4, lift=.8, glow=None, outline=None, flat=0.0):
        n = self.n
        self.h = mix(self.h, flat, smooth(-2.2, -.2, n))
        if outline:
            self.paint(smooth(-1.7, -.9, n), outline, 0, .6)
        if glow is None and metal:
            glow = (rgb(color) if isinstance(color, str) else color) * .33
        self.paint(smooth(-.3, .3, n), color, metal, rough, 0, glow)
        self.h = self.h + lift * smooth(-.5, 1.1, n)
        return self

    def out(self):
        # faces smoother than .28 flash white under the lamp
        return np.clip(self.base, 0, 1), self.h, np.clip(self.metal, 0, 1), np.clip(self.rough, .28, 1), np.clip(self.emis, 0, 1)


def hue(h, s=.7, v=.9):
    k = (np.asarray(h)[..., None] * 6 + np.array([5, 3, 1])) % 6
    return (v - v * s * np.clip(np.minimum(k, 4 - k), 0, 1)).astype(F)


def pick(i, seed, size=60000):
    return np.random.default_rng(seed).uniform(0, 1, size).astype(F)[i % size]


def spots(S, n, pitch, seed, rmin=.25, rmax=.45, chance=.8, edge=1.0, gap=1.0):
    """Round places for motifs, one per lattice cell, only where the whole disc misses numerals and edges."""
    q = S.xy + (pick(S.face, seed)[:, None] * 50)
    c = np.floor(q / pitch)
    key = ((c[:, 0] + 200) * 1000 + (c[:, 1] + 200) + S.face * 1000003).astype(np.int64)
    _, i = np.unique(key, return_inverse=True)
    i = i.ravel()
    m = i.max() + 1
    best, ctr, rad = np.zeros(m, bool), np.zeros((m, 2)), np.ones(m)
    for k in range(8):  # several tries per cell, the last ones smaller
        R = (rmin + (rmax - rmin) * pick(np.arange(m), seed + 1 + k * 10)) * pitch * (1 if k < 5 else .75)
        off = np.stack([pick(np.arange(m), seed + 2 + a + k * 10) * 2 - 1 for a in (0, 1)], 1) * (pitch / 2 - R)[:, None]
        d = q - (c + .5) * pitch - off[i]
        inside = np.hypot(*d.T) < R[i]
        top = np.full(m, -99.0)
        np.maximum.at(top, i[inside], np.maximum(n + gap, edge - S.e)[inside])
        new = ~best & (top < 0) & (top > -99)
        ctr[new], rad[new] = off[new], R[new]
        best |= new
    d = q - (c + .5) * pitch - ctr[i]
    return d, np.hypot(*d.T), rad[i], i, best[i] & (pick(i, seed + 5) < chance)


taken = lambda n, r, R, on: np.maximum(n, np.where(on, R - r, -99))  # keeps the next layer of spots off this one


def contour(S, f, step, w):
    """Lines of equal height of the field f."""
    gy, gx = np.gradient(S.image(f) * S.s)
    g = np.hypot(gx, gy).ravel()[S.idx] + 1e-5
    d = np.abs((f / step + .5) % 1 - .5) * step / g
    return 1 - smooth(w * .5, w * 1.2, d)


def scales(S, a, seed=1):
    """Overlapping scales: position in the scale, distance to its rim, id."""
    x, y = (S.xy + pick(S.face, seed)[:, None] * 40).T
    b, R = a * .5, a * .62
    j0 = np.floor(y / b)
    lx, ly, rim_, id_ = (np.zeros(len(x)) for _ in range(4))
    for o in (-1, 0, 1, 2):
        j = j0 + o
        sh = (j % 2) * a / 2
        i = np.floor((x - sh) / a + .5)
        dx, dy = x - sh - i * a, y - j * b
        r = np.sqrt(dx ** 2 + dy ** 2)
        m = r < R
        lx, ly, rim_, id_ = (np.where(m, new, old) for new, old in ((dx, lx), (dy, ly), (R - r, rim_), (np.abs(i * 131 + j * 17 + S.face * 977), id_)))
    return lx / R, ly / R, rim_, id_.astype(int)


def vines(P, freq, seed, amp=10):
    q = warp(P, amp, .03, seed)
    return np.abs(noise(q * freq, seed + 11)) + .9 * np.abs(noise(q * freq, seed + 47))


big = lambda S: S.inr > 34


# ---------------------------------------------------------------- elements and magic
def crimsonpact(S, n, die):
    """Black lacquer, veined with blood that beats like a heart."""
    P = S.P
    a = fbm(warp(P, 18, .02, 5) * .03, 5, 3)
    v = np.abs(a)
    L = Look(n, cmix("#0b0506", "#3a060c", smooth(-.2, .7, fbm(P * .02, 3, 8))), .3)
    L.paint((1 - smooth(.0, .16, v)) * L.calm, "#7a0712")
    L.light((1 - smooth(.0, .06, v)) * L.calm, "#e0101c").light((1 - smooth(0, .2, v)) ** 2 * L.calm, "#5a0208")
    L.frame(S, 2.2, "#5b1218", 1, .3, line=False)
    return L.number("#ff3b36", 0, .4, -.9, "#ff2a22", "#050202").out()


def tidecaller(S, n, die):
    """Sunlit sea with moving light nets and pearl numerals."""
    P = S.P
    q = warp(P, 9, .04, 2)
    b1, b2 = cells(q, 24, 5)[0], cells(warp(P, 7, .05, 9), 17, 8)[0]
    deep = fbm(P * .018, 4, 6)
    L = Look(n, cmix("#033a5c", "#12a0a8", np.clip(.45 + deep * .9, 0, 1)), .2)
    net = np.clip((1 - smooth(.1, 2.6, b1)) ** 2 + .6 * (1 - smooth(.1, 1.8, b2)) ** 2, 0, 1)
    L.paint(net * .75 * mix(.2, 1, L.calm), "#a8fff0").light(net * L.calm, "#2fbfae")
    foam = (1 - smooth(1.5, 6.5, S.e + 6 * fbm(P * .16, 4, 3)))
    L.paint(foam * .85, "#eafcff", rough=.6, lift=.4)
    L.h = L.h + .5 * noise(P * .07, 4)
    return L.number("#fdf7ee", 0, .22, .9, "#4c5c5a", "#04283f").out()


def stormcaller(S, n, die):
    """Thunderclouds torn by flickering lightning."""
    P = S.P
    c = fbm(warp(P, 14, .03, 3) * .035, 5, 2)
    L = Look(n, cmix("#141a28", "#5d6b84", smooth(-.5, .6, c)), .55, h=c * 1.2)
    f = np.abs(noise(warp(warp(P, 14, .035, 7), 3.2, .16, 12) * .02, 31))
    g = np.abs(noise(warp(warp(P, 12, .05, 17), 2.6, .2, 22) * .033, 41))
    on = smooth(-.05, .25, noise(P * .018, 50))
    bolt = np.maximum(1 - smooth(.004, .02, f), (1 - smooth(.004, .02, g)) * on * .7) * L.calm
    halo = np.maximum((1 - smooth(0, .12, f)) ** 2, (1 - smooth(0, .09, g)) ** 2 * on * .7) * L.calm
    L.paint(bolt, "#f2f7ff").light(halo * .55, "#3f6cff").light(bolt, "#dfe9ff")
    return L.number("#f4f8ff", 0, .4, .7, "#7f9be0", "#080b14").out()


def arcanum(S, n, die):
    """Violet spellbook magic: glowing circles of invented signs on every face."""
    P = S.P
    L = Look(n, cmix("#150a2e", "#3b1c70", np.clip(.45 + fbm(warp(P, 12, .03, 4) * .03, 4, 9), 0, 1)), .3)
    ctr = np.array([f.center for f in S.faces])[S.face]
    d = S.xy - ctr
    r, th = np.hypot(*d.T), np.arctan2(d[:, 1], d[:, 0])
    R = min(S.inr, 80) * (.92 if big(S) else .86) - 2
    w = .55 if big(S) else .42
    line = lambda x: 1 - smooth(w * .6, w * 1.3, np.abs(x))
    gl = np.maximum(line(r - R), line(r - R * .74))
    gh = R * .26 - 3 * w - 1.2
    k = max(6, int(2 * np.pi * R * .87 / (gh * 1.35)))
    gw = 2 * np.pi * R * .87 / k / 1.45
    s = glyph_band(th * R * .87, r - R * .74 - 1.5 * w - .6, gw, gh, 2)[0]
    gl = np.maximum(gl, (1 - smooth(w * .55, w * 1.2, s)) * (r > R * .74) * (r < R))
    for o in (0, np.pi / 3):  # hexagram inside the circle
        t = (th + o) % (2 * np.pi / 3) - np.pi / 3
        gl = np.maximum(gl, line(r * np.cos(t) - R * .37) * (r < R * .74))
    gl = gl * (1 if big(S) else r > R * .7) * smooth(1.0, 2.2, -n) * smooth(.5, 1.5, S.e)
    L.paint(gl, "#e6b8ff", lift=-.5).light(gl, "#c46bff").light(np.exp(-np.maximum(R - r, 0) / 6) * (r < R + 3) * .22 * L.calm, "#6a2bd8")
    L.frame(S, 1.6, "#8f6ad0", 1, .3, line=False)
    return L.number("#fff2d8", 0, .35, .7, "#c9a4ff", "#0b0419").out()


def aurora(S, n, die):
    """Polar night with curtains of northern light."""
    P = S.P
    q = warp(P, 20, .016, 3)
    f = noise(q * [.028, .006, .028], 4) + .4 * noise(q * [.06, .012, .06], 9)
    ray = .6 + .55 * noise(P * [.28, .015, .28], 14)
    a = np.exp(-np.maximum(f, 0) / .22) * smooth(-.07, .02, f) * np.clip(ray, .1, 1.2)
    g = noise(q * [.024, .006, .024], 33)
    b = np.exp(-np.maximum(g, 0) / .26) * smooth(-.07, .02, g) * np.clip(ray, .1, 1.2)
    L = Look(n, cmix("#030713", "#0d2036", np.clip(.5 + .01 * P[:, 1], 0, 1)), .22)
    tone = np.clip(.5 + P[:, 1] / 130, 0, 1)
    ca, cb = cmix("#1fe08a", "#23b8c8", tone), cmix("#7c3cf0", "#e0409c", tone)
    m = mix(.45, 1, L.calm)
    L.base = np.clip(L.base + ca * (a * m)[:, None] * .95 + cb * (b * m)[:, None] * .9, 0, 1)
    L.emis = np.clip(ca * (a * m)[:, None] * .8 + cb * (b * m)[:, None] * .7, 0, 1)
    d, r, R, i, on = spots(S, n, 6, 3, .05, .09, .5, .5, 1.5)
    st = np.exp(-(r / (R * .7)) ** 2) * on
    L.base, L.emis = np.clip(L.base + st[:, None], 0, 1), np.clip(L.emis + st[:, None] * .7, 0, 1)
    return L.number("#f2fffb", 0, .35, .7, "#6fa89a", "#02060f").out()


def gravemist(S, n, die):
    """Cemetery slate with ghostly cold mist."""
    P = S.P
    sl = fbm(P * [.05, .25, .05], 5, 3)
    L = Look(n, cmix("#15191c", "#3d464a", smooth(-.4, .6, sl)), .75, h=np.round(sl * 5) / 5 * 1.1 + sl * .4)
    mist = smooth(-.05, .75, fbm(warp(P, 22, .02, 8) * .025, 5, 12))
    cr = 1 - smooth(.1, .6, cells(warp(P, 5, .06, 2), 33, 5)[0])
    L.paint(cr * L.calm, "#050708", lift=-1)
    L.paint(mist * .55, "#8fd8d0").light(mist * mix(.35, .75, L.calm), "#1f8f8a").light(cr * mist * L.calm, "#5ff0de")
    return L.number("#dffcf6", 0, .5, -.8, "#58d8c8", "#04090a").out()


def ooze(S, n, die):
    """Acid slime full of rising bubbles."""
    P = S.P
    f = fbm(warp(P, 10, .04, 2) * .03, 4, 7)
    L = Look(n, cmix("#1d5a0c", "#8fd420", np.clip(.5 + f * .9, 0, 1)), .15, h=noise(P * .05, 3) * 1.2)
    L.light(np.clip(.25 + f * .5, 0, .6), "#4c9a08")
    for k, (p, a, b) in enumerate(((19, .2, .46), (9, .15, .42))):
        d, r, R, i, on = spots(S, n, p, 20 + k * 7, a, b, .8, 0, .6)
        t = r / R
        shell = np.exp(-((t - .88) / .11) ** 2) * on
        L.paint(on * (t < 1) * .35, "#245f0a").paint(shell * .85, "#e2ff8a").light(shell * .5, "#a8f02a")
        gleam = np.exp(-(np.hypot(d[:, 0] + R * .35, d[:, 1] - R * .4) / (R * .16)) ** 2) * on
        L.paint(gleam, "#ffffff").light(gleam * .6, "#ffffff")
        L.h = L.h + np.sqrt(np.clip(1 - t ** 2, 0, 1)) * on * R * .16
    return L.number("#12210a", 0, .3, -.9, None, "#c9f25a").out()


def voidglass(S, n, die):
    """Black glass, shattered, with violet light in the breaks."""
    P = S.P
    b1, c1, _ = cells(P, 33, 15)
    b2 = cells(P, 15, 18)[0]
    t = pick(c1, 4)
    L = Look(n, cmix("#08070c", "#2a2638", t * .8), .12 , h=(t - .5) * 2.2 * smooth(0, 1, b1))
    cr = np.maximum(1 - smooth(.15, .7, b1), (1 - smooth(.05, .35, b2)) * .5 * (t > .45)) * L.calm
    L.paint(cr, "#c9a0ff", lift=-.6).light(cr, "#9a4dff").light((1 - smooth(0, 4.5, b1)) ** 2 * .5 * L.calm, "#4a18a8")
    return L.number("#f0e6ff", 0, .3, -.6, "#a070f0", "#030206").out()


# ---------------------------------------------------------------- dragons and monsters
def dragon(dark, light, gap, number, glow=None, metal=0.0, num_metal=1.0, frame=None):
    def look(S, n, die):
        P = S.P
        x, y, e, i = scales(S, 15 if big(S) else 11)
        t = pick(i, 3)
        tip = smooth(.6, -.9, y)
        L = Look(n, cmix(dark, light, np.clip(tip * .75 + (t - .5) * .35 + fbm(P * .2, 3, 5) * .2, 0, 1)), .38 if not metal else .34, metal)
        L.h = (-y * 1.4 + np.sqrt(np.clip(1 - x ** 2, 0, 1)) * .8 + smooth(0, 1.2, e) * .8 - .35 * np.exp(-(x / .06) ** 2) * (y < .5)) * mix(.35, 1, L.calm)
        g = (1 - smooth(.15, .9, e)) * L.calm
        L.paint(g, gap, 0, .8)
        if glow:
            L.light(g * (.6 + .5 * noise(P * .03, 8)), glow)
        if frame:
            L.frame(S, 2.4, frame, 1, .35, line=False)
        return L.number(number, num_metal, .34, .9, None, gap, 1.2).out()
    return look


def thousandeyes(S, n, die):
    """Something is looking back: wet flesh covered in eyes."""
    P = S.P
    f = fbm(warp(P, 8, .05, 3) * .06, 4, 2)
    L = Look(n, cmix("#4a1f3a", "#a3597a", np.clip(.5 + f, 0, 1)), .3, h=f * 1.6)
    v = np.abs(noise(warp(P, 8, .06, 14) * .05, 9))
    L.paint((1 - smooth(.01, .06, v)) * .6 * L.calm, "#5c0f2a", lift=.3)
    for k, (p, a, b, c) in enumerate(((25 if big(S) else 16, .36, .48, 1), (12, .34, .48, .9))):
        d, r, R, i, on = spots(S, n, p, 31 + k * 9, a, b, c, .3, .4)
        n = taken(n, r, R, on)
        ang = pick(i, 6) * 6.28
        u, w = d[:, 0] * np.cos(ang) + d[:, 1] * np.sin(ang), -d[:, 0] * np.sin(ang) + d[:, 1] * np.cos(ang)
        lid = .62 * (1 - (u / R) ** 2) * R - np.abs(w)
        eye = smooth(-.15, .25, lid) * on * (r < R)
        L.paint(np.exp(-((lid + .5) / .7) ** 2) * on * (r < R * 1.0), "#2e0d20", lift=1.1)
        L.paint(eye, "#efe6cf", 0, .1)
        iris = smooth(0, .25, R * .43 - r) * eye
        col = hue(pick(i, 8) * .5 + .05, .85, .85)
        L.paint(iris, col * (.55 + .6 * np.clip(r / R / .43, 0, 1) * (.8 + .3 * np.sin(np.arctan2(w, u) * 24)))[:, None], 0, .08, glow=col * .3)
        L.paint(smooth(-.1, .15, .1 * R * (1 - np.clip(np.abs(w) / (R * .36), 0, 1)) - np.abs(u)) * iris, "#050305")
        L.paint(np.exp(-(np.hypot(u + R * .13, w - R * .17) / (R * .07)) ** 2) * eye, "#ffffff", glow="#bbbbbb")
        L.h = L.h + np.sqrt(np.clip(1 - (r / R) ** 2, 0, 1)) * eye * R * .22
    return L.number("#fbeed2", 0, .4, .8, "#4a3a2c", "#1d0713", .6).out()


def mindmaze(S, n, die):
    """Pulsing violet folds, like the thoughts of an alien mind."""
    P = S.P
    f = np.abs(noise(warp(P, 5, .05, 6) * .085, 21))
    fold = smooth(.0, .34, f)
    L = Look(n, cmix("#2c0d45", "#b46ac4", fold), .25, h=fold * 2.2 * mix(.2, 1, smooth(1, 4, -n)))
    L.light((1 - smooth(0, .13, f)) * L.calm, "#1fc8d8").light(fold * .12, "#8030a0")
    return L.number("#eafcff", 0, .3, .6, "#49b8c8", "#16042a", .8).out()


# ---------------------------------------------------------------- stone, gems and glass
def geode(S, n, die):
    """Cut geode: grey rind, pale bands and an amethyst heart."""
    P = S.P
    f = fbm(warp(P, 10, .03, 4) * .02, 3, 26) * 1.4
    b, c, _ = cells(P, 7, 5)
    t = pick(c, 2)
    L = Look(n, cmix("#4d4a52", "#77727c", np.clip(.5 + fbm(P * .2, 4, 8), 0, 1)), .5)
    band = smooth(-.28, -.24, f)
    ph = .5 + .5 * np.sin(f * 75)
    L.paint(band, cmix(cmix("#eef0f6", "#8fa3c4", ph), "#d9b8e8", smooth(-.1, .06, f)), rough=.25)
    cr = smooth(.06, .09, f)
    L.paint(cr, cmix(cmix("#3a0f6b", "#9a55dc", t), "#e8c8ff", (1 - smooth(0, .9, b)) * .6), rough=.1, glow=hue(.76 + t * 0, .75, .3) * 1.0)
    L.h = L.h + cr * ((t - .5) * 2.4 * L.calm - 1) + .3 * np.exp(-((f - .07) / .015) ** 2)
    L.frame(S, 2.4, "#e9d9a8", 1, .33)
    return L.number("#220a3d", 0, .35, .7, None, "#fff6e0").out()


def opal(S, n, die):
    """Milky fire opal with flakes of every colour."""
    P = S.P
    q = warp(P, 6, .05, 2)
    b1, c1, _ = cells(q, 12, 3)
    b2, c2, _ = cells(q, 6.5, 9)
    L = Look(n, cmix("#b9cdd8", "#e6d3cf", np.clip(.5 + fbm(P * .02, 3, 4), 0, 1)), .16)
    for c, b, s, a in ((c1, b1, 5, .75), (c2, b2, 6, .55)):
        t = pick(c, s)
        m = smooth(.35, .9, pick(c, s + 10)) * smooth(0, 1.4, b) * a * mix(.35, 1, L.calm)
        L.paint(m, hue(t + .15 * noise(P * .02, 5), .82, .95)).light(m * .35, "#ffffff")
    L.emis = L.emis * L.base
    L.frame(S, 2.0, "#e8b7a0", 1, .33, line=False)
    return L.number("#3a2a4a", 0, .3, -.8, None, "#fffaf2").out()


def sunkentemple(S, n, die):
    """Weathered sandstone with carved signs and turquoise inlay."""
    P = S.P
    g = fbm(P * .3, 4, 2)
    lay = fbm(warp(P, 4, .04, 3) * [.01, .09, .01], 4, 6)
    L = Look(n, cmix(cmix("#b98d52", "#e6c88f", np.clip(.5 + lay, 0, 1)), "#8d6536", smooth(.1, .8, -g) * .5), .85, h=g * .6)
    L.paint(1 - smooth(0, 7, S.e + g * 6), "#f0dcae", lift=-.5)
    if S.inr > 39 and die not in ("d10", "d100"):
        d, far = glyph_band(S.u, S.e - 5.2, 5, 7, 3)
        room = (far < S.halfedge - 16) if die != "d2" else (np.abs(S.u) < np.pi * 90 - 5)
        cut = np.maximum((1 - smooth(.45, 1.0, d)) * room, np.maximum(rim(S.e, 3.2, 3.9, .25), rim(S.e, 13.4, 14.1, .25))) * (S.e > 3) * (S.e < 14.5) * smooth(.6, 1.6, -n)
        L.paint(cut * .85, "#5a3c1d", lift=-1.1)
    cr = (1 - smooth(.1, .5, cells(warp(P, 6, .07, 9), 36, 4)[0])) * L.calm * smooth(-.1, .2, noise(P * .03, 5))
    L.paint(cr, "#4b3116", lift=-1.2)
    tq = cmix("#12958c", "#4fd6c2", np.clip(.5 + fbm(P * .15, 3, 9), 0, 1))
    return L.number(tq, 0, .3, -.5, tq * .22, "#4a3014").out()


def kintsugi(S, n, die):
    """Broken white porcelain, mended with gold."""
    P = S.P
    b, c, _ = cells(warp(P, 6, .05, 4), 40, 7)
    L = Look(n, cmix("#f3f1ea", "#dfe3e6", np.clip(.5 + fbm(P * .02, 3, 2), 0, 1)), .22, h=(pick(c, 3) - .5) * .4)
    w = .9 + .6 * noise(P * .08, 6)
    g = (1 - smooth(w * .7, w * 1.2, b)) * smooth(.8, 1.8, -n)
    L.paint((1 - smooth(w, w + 2, b)) * .25, "#b8a98c")
    L.paint(g, "#f0c050", 1, .3, .8, rgb("#f0c050") * .2)
    L.paint((1 - smooth(1.2, 1.8, S.e)), "#f0c050", 1, .3, .3, rgb("#f0c050") * .2)
    return L.number("#173a86", 0, .2, -.35).out()


def nightmarble(S, n, die):
    """Black marble with white and golden veins."""
    P = S.P
    q = warp(warp(P, 24, .018, 3), 6, .07, 8)
    a, b = np.abs(noise(q * .022, 4)), np.abs(noise(q * .03, 19))
    L = Look(n, cmix("#0c0d10", "#2a2c33", smooth(-.4, .8, fbm(q * .03, 5, 6))), .3)
    L.paint(((1 - smooth(0, .05, a)) * .7 + (1 - smooth(0, .22, a)) * .18) * mix(.2, 1, L.calm), "#e8e6e0")
    L.paint((1 - smooth(.008, .03, b)) * L.calm, "#e3b04e", 1, .3, .2, rgb("#e3b04e") * .2)
    L.frame(S, 2.2, "#e8bd62", 1, .34)
    return L.number("#f2cf7c", 1, .34, .8, None, "#050506").out()


def amberlight(S, n, die):
    """Warm amber with trapped bubbles and flecks of an ancient forest."""
    P = S.P
    f = fbm(warp(P, 20, .02, 5) * .02, 4, 3)
    L = Look(n, cmix("#8a3404", "#f7ab26", np.clip(.5 + f * 1.1, 0, 1)), .18)
    L.light(np.clip(.28 + f * .5, 0, .6), "#b85a08")
    fl = smooth(.5, .7, noise(warp(P, 6, .08, 3) * [.35, .12, .35], 13)) * smooth(.05, .3, noise(P * .035, 22)) * L.calm
    L.paint(fl * .8, "#3a1503")
    d, r, R, i, on = spots(S, n, 8, 12, .08, .3, .45, 0, .6)
    t = r / R
    L.paint(np.exp(-((t - .85) / .13) ** 2) * on * .8, "#ffe39a", glow="#a06a18")
    L.frame(S, 1.8, "#7a4a1c", 1, .4, line=False)
    return L.number("#2d0f02", 0, .35, -.9, None, "#ffc95a").out()


def cathedral(S, n, die):
    """Stained glass in lead, lit from within."""
    P = S.P
    b, c, _ = cells(P, 21, 6, .9)
    pal = np.stack([rgb(x) for x in ("#b3122a", "#1746a8", "#e0a01c", "#157a4a", "#6a2596", "#1a8fb0", "#c9501a")])
    t = (pick(c, 9) * len(pal)).astype(int) % len(pal)
    col = pal[t] * (.8 + .35 * fbm(P * .07, 3, 2) + .25 * pick(c, 4))[:, None]
    L = Look(n, np.clip(col, 0, 1), .18, h=noise(P * .12, 3) * .35)
    L.emis = np.clip(col, 0, 1) * (.32 * smooth(0, 5, b) + .12)[:, None]
    lead = np.maximum(1 - smooth(.75, 1.15, b), 1 - smooth(1.9, 2.4, S.e))
    L.paint(lead * smooth(1.2, 1.8, -n), "#3b3d42", .9, .45, 1.2)
    return L.number("#fff6dc", 0, .35, .6, "#8f8468", "#17181b").out()


# ---------------------------------------------------------------- metal and craft
def clockwork(S, n, die):
    """Brass gears behind a dark enamel plate."""
    P = S.P
    br = fbm(P * [.5, .04, .5], 3, 3)
    L = Look(n, cmix("#1c2a30", "#30474f", np.clip(.5 + br, 0, 1)), .4, .6)
    free = n
    for k, (p, a, b) in enumerate(((27 if big(S) else 17, .36, .48), (13, .34, .47))):
        d, r, R, i, on = spots(S, free, p, 41 + k * 5, a, b, .95, 2.5, -1.2 if k == 0 else .3)
        free = taken(free, r, R, on)
        teeth = np.maximum(8, np.round(R * 1.5))
        th = np.arctan2(d[:, 1], d[:, 0]) + pick(i, 7) * 6
        Ro = R * (.88 + .1 * np.clip(np.sin(th * teeth) * 3, -1, 1))
        body = smooth(-.2, .2, Ro - r)
        spoke = np.abs(((th * 5 / (2 * np.pi)) % 1 - .5)) * 2 * np.pi / 5 * r
        hole = smooth(-.2, .2, r - R * .3) * smooth(-.2, .2, R * .66 - r) * smooth(R * .05, R * .05 + .5, np.abs(spoke) - .1)
        axle = smooth(-.2, .2, R * .12 - r)
        m = body * (1 - hole) * (1 - axle) * on * smooth(.8, 1.6, -n)
        tone = cmix("#c98d3c", "#e9bd70", np.clip(.5 + br, 0, 1)) if k == 0 else cmix("#a9683f", "#d79a6c", np.clip(.5 + br, 0, 1))
        L.paint(np.exp(-((r - Ro) / .7) ** 2) * on * .7, "#0a0f11")
        L.paint(m, tone, 1, .36, 1.1, tone * .14)
        L.paint(axle * on, "#e8e2d4", 1, .3, 1.6)
    L.frame(S, 2.6, "#c48a3e", 1, .36)
    return L.number("#ffe3a3", 1, .35, 1.2, None, "#0a0f11", .4).out()


def damascus(S, n, die):
    """Folded blade steel with flowing bands."""
    P = S.P
    q = warp(warp(P, 14, .03, 5), 3, .12, 9)
    t = .5 + .5 * np.sin(q[:, 1] * .95 + 2.2 * noise(q * .05, 3))
    t = smooth(.15, .85, t)
    L = Look(n, cmix("#3c4047", "#c4c9d0", t), .36, 1.0, h=t * .25)
    L.light(t * .05, "#ffffff")
    L.frame(S, 1.8, "#d9b26a", 1, .33, .6, False)
    return L.number("#f3cf86", 1, .33, .8, None, "#0c0d0f").out()


def chainmail(S, n, die):
    """A knight's riveted rings over dark cloth."""
    a = 13 if big(S) else 10
    best = np.full(len(n), -9.0)
    for k in (0, 1):
        x = S.xy[:, 0] + k * a / 2
        y = S.xy[:, 1] + k * a * .42
        dx, dy = (x / a + .5) % 1 * a - a / 2, (y / (a * .84) + .5) % 1 * a * .84 - a * .42
        r = np.hypot(dx, dy)
        z = np.sqrt(np.clip(1 - ((r - a * .43) / (a * .12)) ** 2, 0, 1)) * a * .12
        best = np.maximum(best, np.where(z > 0, z + dx / a * (1.6 if k else -1.6), -9))
    m = (best > -5).astype(F)
    L = Look(n, cmix("#1a0e10", "#33161a", np.clip(.5 + fbm(S.P * .3, 3, 2), 0, 1)), .95)
    q = smooth(1.2, 2.4, -n)
    L.paint(m * q, cmix("#9aa1ab", "#d3d8de", np.clip(.5 + fbm(S.P * .08, 3, 5), 0, 1)), 1, .36, glow="#14161a")
    L.h = np.where(m > 0, best, -1.2) * q
    L.paint(1 - smooth(-3.1, -2.2, -n - 5 + 2.9), "#2a0f13", 0, .9)
    L.frame(S, 2.4, "#aab0ba", 1, .36, 1.2, False)
    return L.number("#f3d489", 1, .34, 1.0, None, "#1a0e10").out()


def rustbound(S, n, die):
    """Iron from a drowned dungeon, flaking with rust."""
    P = S.P
    f, g = fbm(warp(P, 8, .05, 3) * .045, 5, 5), fbm(P * .3, 4, 8)
    m = smooth(-.12, .12, f + .25 * g)
    L = Look(n, cmix("#34383c", "#656b70", np.clip(.5 + g, 0, 1)), .45, .9)
    rust = cmix(cmix("#5a2410", "#b4571c", np.clip(.5 + g * 1.2, 0, 1)), "#e08a3a", smooth(.3, .8, f + g * .6) * .7)
    L.paint(m, rust, .05, .92, .7)
    L.h = L.h + g * .9 * m + .5 * np.exp(-((f + .25 * g) / .04) ** 2)
    L.frame(S, 2.0, "#4c4f52", .9, .5, .9, False)
    return L.number("#e6e2d6", .6, .45, -.6, "#3a3834", "#1c0c05").out()


def verdigris(S, n, die):
    """Hammered copper, turned green with age."""
    P = S.P
    ham = cells(P, 9, 6)[2]
    dome = smooth(0, 7.5, ham)
    f = fbm(warp(P, 6, .05, 3) * .05, 5, 7)
    L = Look(n, cmix("#a9552b", "#e79a68", np.clip(.5 + fbm(P * .1, 3, 2), 0, 1)), .36, 1.0, h=-dome * .9)
    m = np.clip(smooth(-.05, .4, f + dome * .25) + (1 - smooth(0, 8, S.e)) * .4, 0, 1) * mix(.7, 1, L.calm)
    L.paint(m, cmix("#2a8f7d", "#8fdcc0", np.clip(.5 + fbm(P * .2, 4, 9), 0, 1)), .05, .85, .25)
    return L.number("#fff1df", 0, .4, 1.0, "#4a4038", "#0d2a24").out()


def saddler(S, n, die):
    """Tooled leather, stitched along every edge."""
    P = S.P
    b, c, _ = cells(warp(P, 2, .2, 3), 3.4, 5)
    g = fbm(P * .04, 4, 2)
    L = Look(n, cmix("#5a2d14", "#a35f2c", np.clip(.5 + g, 0, 1)), .62, h=smooth(0, .9, b) * .55)
    L.paint((1 - smooth(0, 7, S.e)) * .6, "#34170a")
    o = 4.6 if big(S) else 3.4
    L.paint(rim(S.e, o - .9, o + .9, .3) * .6, "#2c1307", lift=-.8)
    p = 5.2 if big(S) else 4.0
    s = np.abs((S.u / p) % 1 - .5) * p
    st = smooth(-.2, .2, p * .33 - s) * smooth(-.2, .25, .62 - np.abs(S.e - o)) * (S.corner > o * 1.6)
    L.paint(st, "#ecd9ae", 0, .8, 1.5)
    L.number("#e9bd68", 1, .4, -1.0, None, "#2c1307")
    return L.out()


def cartographer(S, n, die):
    """An old map: coasts, hills and sea on yellowed parchment."""
    P = S.P
    f = fbm(warp(P, 10, .03, 6) * .021, 4, 11)
    g = fbm(P * .25, 4, 2)
    L = Look(n, cmix("#e3cd9b", "#f1e2bb", np.clip(.5 + g * .8, 0, 1)), .9, h=g * .25)
    sea = smooth(.02, -.02, f)
    L.paint(sea * .55, "#7fa39a")
    L.paint((1 - smooth(0, .16, -f)) * sea * .45, "#3f7a78")
    L.paint(contour(S, f, .07, .32) * (1 - sea) * .8 * L.calm, "#8a5a2b")
    L.paint(contour(S, np.clip(f, -.2, .2) * .5, 10, .42) * mix(.2, 1, L.calm), "#4a2a12")
    wave = contour(S, S.xy[:, 1] + 1.1 * np.sin(S.xy[:, 0] * 1.1), 6.5, .22) * smooth(.2, .5, noise(P * .1, 8)) * smooth(-.1, -.2, f) * L.calm
    L.paint(wave * .7, "#2f5c5c")
    L.paint((1 - smooth(0, 8, S.e + g * 8)) * .65, "#7d4f22")
    return L.number("#3a1608", 0, .8, -.2, None, "#f1e2bb").out()


# ---------------------------------------------------------------- nature and fey
def elderwood(S, n, die):
    """Ancient oak with moss creeping in from the edges."""
    P = S.P
    q = warp(P, 7, .02, 3) + [38, 0, 21]
    r = np.hypot(q[:, 0], q[:, 2])
    ring = (r * .23 + .35 * noise(P * .05, 4)) % 1
    fib = fbm(P * [.5, .025, .5], 4, 6)
    L = Look(n, cmix(cmix("#8a5a30", "#c08a52", np.clip(.5 + fib, 0, 1)), "#4d2c14", smooth(.5, 1, ring) * .75), .7, h=-smooth(.6, 1, ring) * .5 + fib * .5)
    g = fbm(P * .35, 4, 8)
    moss = smooth(1.5, -1.5, S.e - 5.5 + 7 * fbm(P * .06, 3, 9)) * L.calm
    L.paint(moss, cmix("#2f4a14", "#8aa83a", np.clip(.5 + g * 1.2, 0, 1)), 0, .98, .9)
    L.h = L.h + moss * g * 1.8
    return L.number("#f6dfa6", 0, .5, -1.0, "#3a3018", "#2a1507").out()


def thornwood(S, n, die):
    """Silver briars and dark roses on midnight velvet."""
    P = S.P
    L = Look(n, cmix("#130d22", "#2a1c42", np.clip(.5 + fbm(P * .03, 3, 4), 0, 1)), .85, h=noise(P * .9, 3) * .1)
    for s, f in ((5, .03), (23, .038)):
        t = vines(P, f, s, 12)
        thorn = .05 * np.clip(noise(P * .35, s + 2) - .35, 0, 1) * 3
        m = (1 - smooth(.095 + thorn, .13 + thorn, t)) * smooth(1.2, 2.4, -n)
        L.paint(m, "#b9c0cf", 1, .36, 1.2, "#1e2230")
    d, r, R, i, on = spots(S, n, 21 if big(S) else 14, 9, .3, .44, .7, 2.5, .6)
    th = np.arctan2(d[:, 1], d[:, 0])
    t = np.clip(r / R, 0, 1.2)
    edge = .86 + .1 * np.cos(th * 5 + pick(i, 3) * 6)
    sp = (t * 3.2 + th / (2 * np.pi)) % 1
    m = smooth(-.04, .04, edge - t) * on
    L.paint(m, cmix("#4d0718", "#c41e42", np.clip(sp * .9 + .1, 0, 1)), 0, .6, 1.0)
    L.h = L.h + m * sp * .9
    L.frame(S, 1.8, "#aeb6c6", 1, .34, .8, False)
    return L.number("#eef2fb", 1, .36, .9, "#6f7890", "#080512").out()


def moonpetal(S, n, die):
    """Pearl from the fey courts, strewn with blossoms."""
    P = S.P
    f = fbm(warp(P, 16, .02, 3) * .02, 3, 5)
    L = Look(n, cmix(cmix("#f6dbe9", "#cfe6f2", np.clip(.5 + f * 1.3, 0, 1)), "#fffaf4", smooth(.1, .7, fbm(P * .05, 3, 9)) * .6), .22)
    free = n
    for k, (p, c1, c2) in enumerate(((22 if big(S) else 14, "#e0509a", "#ffd0e6"), (12, "#7a5cd6", "#dcd0ff"))):
        d, r, R, i, on = spots(S, free, p, 51 + k * 6, .3, .46, .85, 1.5, .5)
        free = taken(free, r, R, on)
        th = np.arctan2(d[:, 1], d[:, 0]) + pick(i, 2) * 6.28
        t = r / R
        pet = np.abs(np.cos(th * 2.5)) ** .45
        m = smooth(-.05, .03, pet * .95 - t) * on
        L.paint(m, cmix(c1, c2, np.clip(t * 1.1 - .05, 0, 1)), 0, .4, .6)
        L.h = L.h + m * (t * .6 - .5 * np.exp(-((1 - pet) / .12) ** 2) * 0)
        L.paint(smooth(.2, .14, t) * on, "#ffd65a", 0, .5, .5, "#5a4410")
    L.frame(S, 1.8, "#e9c7a4", 1, .33, .6, False)
    return L.number("#4a2470", 0, .35, .6, None, "#fff6fb").out()


def carnival(S, n, die):
    """Sugar swirls from a goblin sweet shop."""
    P = S.P
    ctr = np.array([f.center for f in S.faces])[S.face]
    d = S.xy - ctr
    r, th = np.hypot(*d.T), np.arctan2(d[:, 1], d[:, 0])
    a = (th / (2 * np.pi) * 6 + r * .035) % 3
    w = np.minimum(np.abs(a - np.round(a)), .5) * (r + 4) * 1.05
    k = np.floor(a).astype(int)
    col = np.stack([rgb("#ff5a7c"), rgb("#fff4ea"), rgb("#37c8c0")])[k]
    L = Look(n, col, .16, h=smooth(0, 3, w) * .7)
    L.paint(1 - smooth(.15, .45, w), "#fffdf8")
    d2, r2, R2, i2, on2 = spots(S, n, 5, 4, .1, .2, .25, 2, 2.2)
    L.paint(smooth(-.1, .1, R2 - r2) * on2, hue(pick(i2, 6), .7, 1), 0, .4, .5)
    L.paint(1 - smooth(1.4, 2.0, S.e), "#fffdf8", lift=.3)
    L.paint(smooth(-2.4, -1.9, n), "#fffdf8")
    return L.number("#4a1a5e", 0, .2, .7).out()


_ = "-latin-700-normal"
CANDIDATES = {
    "crimsonpact": dict(fn=crimsonpact, font="almendra" + _, animated=True, ext={**clear(.3, .32), **strength(1.3)}),
    "tidecaller": dict(fn=tidecaller, font="alegreya" + _, animated=True, ext=clear(.3, .32)),
    "stormcaller": dict(fn=stormcaller, font="cinzel-latin-800-normal", scale=.92, animated=True, ext=strength(1.3)),
    "arcanum": dict(fn=arcanum, font="cinzel" + _, scale=.8, animated=True, ext=strength(1.3)),
    "aurora": dict(fn=aurora, font="marcellus-latin-400-normal", scale=1.05, animated=True, ext=clear(.3, .32)),
    "gravemist": dict(fn=gravemist, font="almendra" + _, animated=True),
    "ooze": dict(fn=ooze, font="almendra" + _, animated=True, ext=clear(.3, .32)),
    "voidglass": dict(fn=voidglass, font="cinzel" + _, scale=.92, animated=True, ext={**clear(.3, .32), **strength(1.4)}),
    "reddragon": dict(fn=dragon("#4a0606", "#d42a14", "#1a0302", "#ffd27a", "#ff5a10", frame="#c98a34"), font="almendra" + _, animated=True),
    "greendragon": dict(fn=dragon("#0c2a12", "#3f9a3c", "#061006", "#e9e2b4", "#9aff2a", num_metal=0), font="almendra" + _, animated=True),
    "bluedragon": dict(fn=dragon("#0a1a4a", "#2f7fe0", "#040a1c", "#e4eefc", "#5ac8ff", frame="#b6c2d6"), font="almendra" + _, animated=True),
    "golddragon": dict(fn=dragon("#a8701c", "#ffd878", "#3a2206", "#5a0c10", metal=1.0, num_metal=0), font="almendra" + _),
    "thousandeyes": dict(fn=thousandeyes, font="almendra" + _, animated=True, ext=clear(.3, .32)),
    "mindmaze": dict(fn=mindmaze, font="alegreya" + _, animated=True, ext=clear(.3, .32)),
    "geode": dict(fn=geode, font="cinzel-latin-800-normal", scale=.9, ext=clear(.3, .32)),
    "opal": dict(fn=opal, font="marcellus-latin-400-normal", scale=1.05,
                 ext={**clear(.3, .32), "KHR_materials_iridescence": dict(iridescenceFactor=.7, iridescenceIor=1.35, iridescenceThicknessMaximum=460)}),
    "sunkentemple": dict(fn=sunkentemple, font="cinzel-latin-800-normal", scale=.88),
    "kintsugi": dict(fn=kintsugi, font="marcellus-latin-400-normal", scale=1.05, ext=clear(.3, .32)),
    "nightmarble": dict(fn=nightmarble, font="cinzel" + _, scale=.92, ext=clear(.3, .32)),
    "amberlight": dict(fn=amberlight, font="alegreya" + _, ext=clear(.3, .32)),
    "cathedral": dict(fn=cathedral, font="cinzel-latin-800-normal", scale=.95, ext=clear(.3, .32)),
    "clockwork": dict(fn=clockwork, font="cinzel-latin-800-normal", scale=.9),
    "damascus": dict(fn=damascus, font="cinzel" + _, scale=.95),
    "chainmail": dict(fn=chainmail, font="cinzel-latin-800-normal", scale=.95),
    "rustbound": dict(fn=rustbound, font="oswald-latin-600-normal", scale=1.0),
    "verdigris": dict(fn=verdigris, font="cinzel-latin-800-normal", scale=.95),
    "saddler": dict(fn=saddler, font="almendra" + _),
    "cartographer": dict(fn=cartographer, font="crimson-text" + _, scale=1.08),
    "elderwood": dict(fn=elderwood, font="almendra" + _, scale=1.05),
    "thornwood": dict(fn=thornwood, font="cinzel" + _, scale=.92),
    "moonpetal": dict(fn=moonpetal, font="alegreya" + _, ext=clear(.3, .32)),
    "carnival": dict(fn=carnival, font="alegreya" + _, scale=1.0, ext=clear(.3, .32)),
}
for c in CANDIDATES.values():
    c.setdefault("scale", 1.0)
    c.setdefault("emissive", [1, 1, 1])
