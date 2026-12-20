"""Second round of candidate sets (2026-12-20). Same building blocks as candidates.py, plus drawn motifs and overlapping shapes."""
from types import SimpleNamespace
from candidates import *
from candidates import _
from dicelib import _edge


# ---------------------------------------------------------------- motifs, drawn once as distance fields
class Pen:
    """Draws in a square from -1 to 1, y up."""
    Q = 320

    def __init__(self):
        self.im = Image.new("L", (self.Q, self.Q), 0)
        self.d = ImageDraw.Draw(self.im)

    def p(self, pts):
        return [((x * .9 + 1) * self.Q / 2, (1 - y * .9) * self.Q / 2) for x, y in pts]

    def poly(self, *pts, ink=255):
        self.d.polygon(self.p(pts), fill=ink)
        return self

    def line(self, *pts, w=.08, ink=255):
        q = self.p(pts)
        k = w * .9 * self.Q / 2
        self.d.line(q, fill=ink, width=max(1, int(k)), joint="curve")
        for x, y in (q[0], q[-1]):
            self.d.ellipse((x - k / 2, y - k / 2, x + k / 2, y + k / 2), fill=ink)
        return self

    def disc(self, x, y, r, r2=None, ink=255):
        (a, b), (c, d) = self.p([(x - r, y + (r2 or r)), (x + r, y - (r2 or r))])
        self.d.ellipse((a, b, c, d), fill=ink)
        return self

    def curve(self, f, a, b, w=.08, ink=255, k=40):
        return self.line(*[f(t) for t in np.linspace(a, b, k)], w=w, ink=ink)

    def sdf(self):
        m = np.asarray(self.im) > 127
        return ((ndimage.distance_transform_edt(m) - ndimage.distance_transform_edt(~m)) * 2 / self.Q / .9).astype(F)


def stamp(atlas, which, x, y):
    """Distance to the motif `which` of the atlas at x, y (the motif spans -1 to 1), positive inside."""
    Q = Pen.Q
    cx, cy = (x * .9 + 1) * Q / 2 - .5, (1 - y * .9) * Q / 2 - .5
    qx, qy = np.clip(cx, 0, Q - 1), np.clip(cy, 0, Q - 1)
    v = np.zeros(len(x), F)
    for k in np.unique(which):
        m = which == k
        v[m] = ndimage.map_coordinates(atlas[k], [qy[m], qx[m]], order=1)
    return v - np.hypot(cx - qx, cy - qy) * 2 / Q


def turn(d, a):
    c, s = np.cos(a), np.sin(a)
    return d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c


def place(S, n, atlas, pitch, seed, rmin, rmax, chance=1.0, edge=1.5, gap=1.2, tilt=.25):
    """Motifs in free places. Returns the distance in units, the motif number, the id, x, y (in radii) and the numerals plus motifs."""
    d, r, R, i, on = spots(S, n, pitch, seed, rmin, rmax, chance, edge, gap)
    x, y = turn(d, (pick(i, seed + 3) * 2 - 1) * tilt)
    k = (pick(i, seed + 4) * len(atlas)).astype(int)
    v = np.full(len(n), -99.0, F)
    m = on & (r < R * 1.6)
    v[m] = stamp(atlas, k[m], (x / R)[m], (y / R)[m]) * R[m]
    return v, k, i, x / R, y / R, taken(n, r, R, on)


def scatter(S, pitch, seed, shape, reach=1, jitter=.9):
    """Overlapping shapes. shape(x, y, id) gives the distance to the outline, positive inside. The highest shape wins.

    Returns x, y, distance, id and height (0 to 1) of the shape on top; the id is -1 in gaps.
    """
    q = S.xy + pick(S.face, seed)[:, None] * 50
    c = np.floor(q / pitch)
    top = np.full(len(q), -1.0, F)
    X, Y, D = (np.zeros(len(q), F) for _ in range(3))
    I = np.full(len(q), -1)
    for a, b in itertools.product(range(-reach, reach + 1), repeat=2):
        k = c + [a, b]
        i = (((k[:, 0] + 200) * 409 + (k[:, 1] + 200)) * 7 + S.face * 10007).astype(np.int64) % 59999
        off = np.stack([pick(i, seed + 1), pick(i, seed + 2)], 1) - .5
        d = q - (k + .5 + off * jitter) * pitch
        x, y = turn(d, pick(i, seed + 3) * 2 * np.pi)
        z = pick(i, seed + 4)
        near = np.nonzero((z > top) & (np.hypot(*d.T) < pitch * (reach + .5)))[0]
        v = shape(x[near], y[near], i[near])
        s = v > 0
        w = near[s]
        top[w], X[w], Y[w], D[w], I[w] = z[w], x[w], y[w], v[s], i[w]
    return X, Y, D, I, top


def sides(S):
    """Nearest side of the face: its number, the distance to the next nearest one (minus the nearest) and the distance along it."""
    e1, e2, k, u = np.full(len(S.xy), 1e3, F), np.full(len(S.xy), 1e3, F), np.zeros(len(S.xy), int), S.u.copy()
    for fi, f in enumerate(S.faces):
        m = S.face == fi
        p = S.xy[m]
        if f.circle:
            e1[m] = 90 - np.hypot(*p.T)
            continue
        E = np.stack([_edge(p, f.sharp[i], f.sharp[(i + 1) % len(f.sharp)]) for i in range(len(f.sharp))])
        k[m] = E.argmin(0)
        T = np.sort(E, 0)
        e1[m], e2[m] = T[0], T[1]
    return k, e2 - e1, u


def spiral(x, y, b=.17):
    """Logarithmic spiral of radius 1: distance to the middle of the arm, radius of the arm there, angle along it."""
    r, th = np.hypot(x, y) + 1e-4, np.arctan2(y, x)
    a = th + 2 * np.pi * np.round((np.log(1 / r) / b - th) / (2 * np.pi))
    rc = np.exp(-b * a)
    return np.where(a > -.2, r - rc, 9), rc, a


def center(S):
    d = S.xy - np.array([f.center for f in S.faces])[S.face]
    return d, np.hypot(*d.T), np.arctan2(d[:, 1], d[:, 0])


dome = lambda t: np.sqrt(np.clip(1 - t ** 2, 0, 1))


# ---------------------------------------------------------------- magic
def sunforged(S, n, die):
    """White gold with sun rays spreading from each number."""
    P, (d, r, th) = S.P, center(S)
    R = min(S.inr, 80)
    br = fbm(P * [.4, .05, .4], 3, 3)
    L = Look(n, cmix("#e9d3a0", "#fff6dd", np.clip(.5 + br, 0, 1)), .42, .55)
    K = 24 if big(S) else 16
    a = (th * K / (2 * np.pi)) % 2
    k = np.floor(a)
    w = np.abs(a % 1 - .5) * 2 + np.where(k > 0, .12 * np.sin(r * .42), 0)  # every second ray is wavy
    ray = smooth(.06, -.06, w - .8 * (1 - np.clip(r / (R * np.where(k > 0, 1.1, 1.55)), 0, 1)) - .08)
    core = np.maximum(1 - smooth(R * .5, R * .62, r) if die != "d4" else 1 - smooth(R * .3, R * .36, r), smooth(-5, -3, n))
    L.paint(ray, "#e09a24", 1, .34, .9, "#5a3305")
    L.light(ray * (1 - smooth(R * .3, R * 1.1, r)), "#a85a08")
    L.paint(core, "#fff3cf", .1, .45, .5, "#5c4216")
    L.light(np.exp(-np.abs(r - R * (.56 if die != "d4" else .33)) / 2.2) * (n < -1), "#b46a10")
    L.frame(S, 2.0, "#d8932a", 1, .33)
    return L.number("#7a2606", 0, .4, -.8, "#1c0500", "#ffe9ad").out()


def hourglass(S, n, die):
    """Golden sand behind smoky glass."""
    P, (d, r, th) = S.P, center(S)
    x, y = d.T
    R = min(S.inr, 80)
    f = np.stack([x * .035 + S.face * 9.7, x * 0, x * 0], 1)
    level = -R * .12 + R * .3 * noise(f, 3) + R * .05 * noise(f * 5, 9) + .12 * R * np.exp(-(x / (R * .22)) ** 2) * 2
    sand = smooth(.5, -.5, y - level)
    g1, g2 = noise(P * 1.25, 5), noise(P * .5, 8)
    L = Look(n, cmix("#1c1512", "#4a382c", np.clip(.45 + fbm(warp(P, 10, .03, 2) * .03, 4, 4), 0, 1)), .2)
    lay = .5 + .5 * np.sin((level - y) * .55 + 1.5 * g2)
    L.paint(sand, np.clip(cmix("#b8731d", "#f4c766", np.clip(.35 + lay * .4 + g1 * .5, 0, 1)), 0, 1), .15, .7)
    L.h = L.h + sand * (g1 * .45 + .5)
    L.light(sand * np.clip(.4 + g1 * .6, 0, 1), "#5a3204")
    fall = smooth(.9, .2, np.abs(x + .5 * noise(P * .1, 4)) - .2) * (y > level)
    L.paint(fall * L.calm, "#f7cf72", .1, .6, .3, "#8a5410")
    dd, rr, RR, i, on = spots(S, n, 6, 13, .07, .13, .7, 3, 1.5)
    gr = np.exp(-(rr / (RR * .75)) ** 2) * on
    L.paint(gr, "#ffe7a8").light(gr, "#ffcc55")
    L.frame(S, 2.6, "#c9943f", 1, .34, 1.0)
    return L.number("#fff4d6", 0, .4, .8, "#7a6a48", "#1a0e05").out()


def script_atlas(c={}):
    """Invented handwriting: 22 letters, each a soft random stroke on a common baseline."""
    if not c:
        rng = np.random.default_rng(12)
        for k in range(22):
            a, b, f, g = rng.uniform(-.5, .5), rng.uniform(.3, .62), rng.uniform(4, 9), rng.uniform(0, 6)
            pen = Pen().curve(lambda t: (-.75 + 1.5 * t + .22 * np.sin(t * f + g), a * .4 + b * np.sin(t * f * 1.1 + g) * (1 - .3 * t)), 0, 1, .15)
            if k % 3 == 0:
                pen.line((rng.uniform(-.4, .4), .2), (rng.uniform(-.4, .4), .95), w=.14)
            if k % 4 == 1:
                pen.line((rng.uniform(-.4, .4), -.2), (rng.uniform(-.5, .5), -.95), w=.14)
            if k % 5 == 2:
                pen.disc(rng.uniform(-.4, .4), .85, .11)
            c[k] = pen.sdf()
    return list(c.values())


def spellbook(S, n, die):
    """Dense lines of invented script on dark pages."""
    P, (d, r, th) = S.P, center(S)
    g = fbm(P * .22, 4, 2)
    L = Look(n, cmix("#231420", "#4a3040", np.clip(.45 + g * .7 + fbm(P * .03, 3, 7) * .6, 0, 1)), .85, h=g * .3)
    H = 8.2 if big(S) else 6.2
    y = d[:, 1] / H
    row = np.floor(y)
    x = d[:, 0] / (H * .62) + row * .37
    k = np.floor(x)
    i = ((k + 300) * 613 + (row + 300) * 89 + S.face * 5003).astype(int)
    v = stamp(script_atlas(), (pick(i, 3) * 22).astype(int), (x - k - .5) * 2 / 1.08, (y - row - .5) * 2 / .95) * H * .5
    ink = smooth(-.16, .16, v) * (pick(i, 8) > .13) * smooth(1.8, 2.6, -n) * smooth(5.2, 6.2, S.e)
    red = pick(i, 9) > .94
    L.paint(ink, np.where(red[:, None], rgb("#ff6a55"), rgb("#f0d090")), 0, .6, -.2)
    L.light(ink * ~red, "#6a4c1c").light(ink * red, "#8a1408")
    L.frame(S, 2.4, "#e2b04a", 1, .34)
    return L.number("#ffe9b0", .3, .38, .9, "#8a6420", "#14080f").out()


def feywilddusk(S, n, die):
    """Teal and magenta twilight full of fireflies."""
    P = S.P
    f = fbm(warp(P, 24, .016, 5) * .016, 4, 3)
    t = np.clip(.5 + P[:, 1] / 130 + f * .9, 0, 1)
    L = Look(n, cmix(cmix("#06393f", "#14808a", t), cmix("#4a1150", "#d0438f", t), smooth(-.18, .25, noise(warp(P, 20, .02, 8) * .017, 22))), .3)
    L.emis = L.base * .22
    s = 1.0 if big(S) else .68
    free = n
    for k, p in enumerate((34 * s, 22 * s)):  # ferns in front of the sky
        v, w, i, x, y, free2 = place(S, n, [fern(), leaves()[0][2]], p, 71 + k * 9, .4, .5, .8, -4, .8, 1.2)
        L.paint(smooth(-.2, .25, v) * mix(0, 1, smooth(.6, 1.6, -n)), cmix("#06202c", "#0f4a50", pick(i, 4)), rough=.7, lift=.4)
    for k, (p, a, b) in enumerate(((21 * s, .36, .49), (12 * s, .34, .48), (7 * s, .2, .4))):
        dd, r, R, i, on = spots(S, free, p, 61 + k * 9, a, b, .6, .5, -1.5 if k == 0 else 0)
        free = taken(free, r, R * .6, on)
        t = r / R
        L.light(np.exp(-(t / .42) ** 2) * on * smooth(.2, 1.2, -n) * .6, "#ffa800")
        c = np.exp(-(t / .17) ** 2) * on * smooth(.2, 1.2, -n)
        L.paint(c, "#fff6b8").light(c, "#ffe070")
    return L.number("#f4fff4", 0, .35, .7, "#7fb0a0", "#071a2a").out()


def hexfire(S, n, die):
    """Charcoal, licked by cold green and violet flames."""
    P, (d, r, th) = S.P, center(S)
    R = min(S.inr, 80)
    b = cells(P, 11, 3)[0]
    ch = fbm(P * .12, 4, 4)
    L = Look(n, cmix("#0c0d0f", "#2b2d30", np.clip(.45 + ch, 0, 1)), .8, h=smooth(0, 1.2, b) * .9 + ch)
    y = d[:, 1] / R
    q = P * [.06, .022, .06]
    q = q + .45 * np.stack([noise(P * .045, 3), 0 * y, noise(P * .045, 13)], 1) + S.face[:, None] * 3.1
    f = np.stack([d[:, 0] * .085, d[:, 1] * .03, S.face * 7.7], 1) + .5 * np.stack([noise(q * 1.2, 5), 0 * y, 0 * y], 1)
    v = noise(f, 8) + .45 * noise(f * 2.1, 18) - y * .55 - .12
    body, hot = smooth(-.12, .5, v), smooth(.25, .85, v)
    rim_ = np.exp(-(v / .1) ** 2)
    m = mix(.3, 1, L.calm)
    col = cmix("#19e07a", "#8a3cff", smooth(-.75, .15, y + .35 * noise(P * .05, 30)))
    L.paint(body * .6 * m, col * .8)
    L.emis = L.emis + col * ((body * .55 + rim_ * .5) * m)[:, None]
    L.paint(hot * m * .8, "#d8ffe6", glow=cmix("#8dffc0", "#c79aff", smooth(-.6, .2, y)) * .85)
    L.light((1 - smooth(0, .8, b)) * (1 - body) * L.calm * .6, "#1f8a50")
    return L.number("#f3ffe9", 0, .4, .8, "#9adfb0", "#040806").out()


def wildsurge(S, n, die):
    """Clashing colours, swirled like wet paint."""
    P = S.P
    q = warp(warp(P, 24, .014, 3), 7, .035, 8)
    f = fbm(q * .016, 2, 5)
    pal = np.stack([rgb(x) for x in ("#ff2f7e", "#ffb01f", "#19c9b7", "#5a33e0", "#b8f02a", "#ff6a1a", "#1f7cf0")])
    k = np.floor((f + 2) * 6.3).astype(int)
    w = (f + 2) * 6.3 % 1
    L = Look(n, pal[(k * 3 + (k // 4)) % 7] * (.82 + .25 * np.sin(w * 18))[:, None], .24, h=np.sin(w * np.pi) * 1.1)
    line = 1 - smooth(.015, .045, np.minimum(w, 1 - w))
    L.paint(line * L.calm, "#ffffff").light(line * L.calm, "#e8e8e8")
    st = spots(S, n, 9, 71, .16, .3, .45, 1, 1)
    star = smooth(-.12, .12, .38 * np.abs(np.cos(np.arctan2(st[0][:, 1], st[0][:, 0]) * 2)) ** 6 + .16 - st[1] / st[2]) * st[4]
    L.paint(star, "#ffffff").light(star, "#ffffff")
    return L.number("#ffffff", 0, .3, .9, "#5a5a5a", "#180a30").out()


def eclipse(S, n, die):
    """A black sun with a burning corona on every face."""
    P, (d, r, th) = S.P, center(S)
    R = min(S.inr, 80) * (.8 if die != "d4" else .42)
    if die in ("d20", "d8"):
        R *= 1.06
    c = np.stack([np.cos(th), np.sin(th), S.face * 3.3], 1)
    ray = .55 + .6 * noise(c * [3.2, 3.2, 1], 4) + .4 * noise(c * [9, 9, 1], 9)
    sky = fbm(warp(P, 14, .03, 3) * .03, 4, 6)
    L = Look(n, cmix("#07060d", "#2a1630", np.clip(.4 + sky, 0, 1)), .35)
    o = np.maximum(r - R, 0)
    halo = np.exp(-o / (R * .13 * np.clip(.4 + ray, .25, 2))) * (r > R - .5)
    ring = np.exp(-((r - R) / (.018 * R + .35)) ** 2)
    L.paint(halo * .9, cmix("#ff7a1c", "#ffe2a0", halo)).light(halo * .9, "#ff7414").light(halo ** 3, "#8a6a40")
    L.paint(ring, "#fff6dd").light(ring, "#fff0c0")
    L.paint(smooth(R - .2, R - .8, r), "#050407", rough=.5, lift=-.5, glow="#000000")
    bead = np.exp(-(np.hypot(d[:, 0] - R * np.cos(.75), d[:, 1] - R * np.sin(.75)) / (R * .075 + .3)) ** 2)
    L.paint(bead, "#ffffff").light(bead, "#ffffff")
    dd, rr, RR, i, on = spots(S, np.maximum(n, (R * 1.3 - r)), 6, 3, .05, .09, .6, .5, 1)
    st = np.exp(-(rr / (RR * .7)) ** 2) * on
    L.paint(st, "#ffffff").light(st * .7, "#ffffff")
    return L.number("#ffe9bd", 0, .4, .7, "#c98a3a", "#020103").out()


# ---------------------------------------------------------------- creatures
def mimic(S, n, die):
    """A treasure chest whose seams are full of teeth."""
    P, (d, r, th) = S.P, center(S)
    W = 13 if big(S) else 9
    x = d[:, 0] / W + .5
    k = np.floor(x)
    gr = fbm(np.stack([d[:, 0] * .5, d[:, 1] * .035, k * 3.7 + S.face], 1), 4, 5)
    t = pick((k + 50).astype(int) * 31 + S.face, 4)
    L = Look(n, cmix("#5a3014", "#a8672f", np.clip(.45 + gr * .9 + (t - .5) * .4, 0, 1)), .65, h=gr * .7)
    s = np.minimum(x - k, k + 1 - x) * W
    L.paint(1 - smooth(.15, .6, s), "#1d0d05", lift=-1.2)
    s1 = 1.0 if big(S) else .74
    cr = 25 if big(S) else 14.5  # iron corners
    if die != "d2":
        ir = smooth(.25, -.25, S.corner - cr) * smooth(-1.5, -2.3, n)
        L.paint(np.exp(-((S.corner - cr - .5) / .6) ** 2) * .7 * L.calm, "#140a05")
        L.paint(ir, cmix("#3a3d42", "#6d7178", np.clip(.5 + fbm(P * .25, 3, 9), 0, 1)), .9, .46, 1.3)
        L.paint(rim(S.corner, cr - 2.2, cr - 1.0, .3) * ir, "#8f949c", .9, .4, .5)
    # the seam between two faces is a mouth: gums, then teeth that point at the edge
    h, p = 8.6 * s1, 6.0 * s1
    f = np.floor(S.u / p)
    v = pick((f + 400).astype(int) * 13 + S.face * 17, 6)
    H = h * (.62 + .38 * v)
    mouth = smooth(h + .9, h + .2, S.e + .7 * noise(P * .25, 3))
    L.paint(np.exp(-((S.e - h - .8) / .9) ** 2) * L.calm, "#2a0a06", lift=.2)
    L.paint(mouth, cmix("#3c040c", "#b52a3c", smooth(1, h, S.e)), 0, .3, -.4)
    half = p * .47 * np.sqrt(np.clip((S.e - h + H) / H, 0, 1)) * (S.e < h + .3)
    tooth = smooth(-.18, .22, half - np.abs(S.u - (f + .5) * p))
    L.paint(tooth * (S.e < h), cmix("#fff6da", "#c9a868", smooth(h * .55, h, S.e)), 0, .3, 0)
    L.h = L.h + tooth * (S.e < h) * 1.8
    if die != "d2":  # a tongue on every other face
        k1 = sides(S)[0]
        z = h + (13 if big(S) else 7.5)
        tu = S.u - S.halfedge * (.42 if big(S) else .34) * np.where(S.face % 4 == 0, 1, -1)
        tw = (4.6 if big(S) else 2.9) * np.sqrt(np.clip(1 - np.clip((S.e - z + 5) / 5, 0, 1) ** 2, 0, 1)) + .4 * np.sin(S.e * .5)
        m = smooth(-.2, .3, tw - np.abs(tu)) * (S.face % 2 == 0) * (k1 == (S.face // 2) % 3) * (S.e < z) * smooth(.8, 1.6, -n)
        L.paint(m, cmix("#e8566e", "#8a1830", np.exp(-(tu / .6) ** 2) * .8 + smooth(3, 0, S.e) * .6), 0, .28, 0)
        L.h = mix(L.h, 2.6 + dome(np.clip(tu / np.maximum(tw, .3), -1, 1)) * 1.4 - np.exp(-(tu / .6) ** 2) * .8, m)
        n = np.maximum(n, np.where(m > .1, 2.0, -99))
    # watching eyes
    dd, rr, R, i, on = spots(S, n, 22 if big(S) else 14, 23, .34, .46, .3 if big(S) else .34, h + 1.0, .8)
    lid = .6 * (1 - (dd[:, 0] / R) ** 2) * R - np.abs(dd[:, 1])
    L.paint(np.exp(-((lid + .4) / .8) ** 2) * on * (rr < R * 1.05), "#1d0d05", lift=1.0)
    eye = smooth(-.15, .25, lid) * on * (rr < R)
    L.paint(eye, cmix("#ffe04a", "#e07a10", np.clip(rr / R * 1.3, 0, 1)), 0, .28, .7, "#6a4208")
    L.paint(smooth(-.1, .15, .14 * R * (1 - np.clip(np.abs(dd[:, 1]) / (R * .55), 0, 1)) - np.abs(dd[:, 0])) * eye, "#050305")
    return L.number("#ffe2a0", .4, .4, .9, "#5a3c10", "#1a0a04").out()


def whitedragon(S, n, die):
    """Ivory scales, rimmed with frost."""
    P = S.P
    b, h, m, r, g = dragon("#7f9fb8", "#f6fbff", "#0c4a74", "#0f2f55", "#59d0ff", num_metal=0)(S, n, die)
    L = Look(n, b, r, m, h)
    L.emis = g
    fr = smooth(2.5, -2.5, S.e - 4 + 7 * fbm(P * .16, 4, 3)) * L.calm
    sp = np.abs(noise(warp(P, 2, .2, 5) * .5, 8))
    L.paint(fr * .85, cmix("#ffffff", "#bfe6f7", smooth(0, .4, sp)), 0, .55)
    L.h = L.h + fr * (1.2 - sp * 1.6)
    return L.out()


def kraken(S, n, die):
    """Deep purple skin, curling tentacles and rows of suckers."""
    P = S.P
    g = fbm(P * .16, 4, 4)
    L = Look(n, cmix("#1b0d33", "#3d2060", np.clip(.5 + fbm(warp(P, 10, .03, 3) * .03, 4, 9) + g * .3, 0, 1)), .4, h=g * .9)
    skin = lambda t: cmix("#3c1560", "#a8448a", np.clip(t, 0, 1))
    s1 = 1.0 if big(S) else .68

    def sucker(x, y, R, m):
        t = np.hypot(x, y) / R
        L.paint((t < 1.12) * m, cmix("#e89cae", "#7a2c64", smooth(.62, .3, t)), 0, .35)
        L.h = L.h + m * (1.1 * np.exp(-((t - .75) / .24) ** 2) - .5 * (t < .45)) * s1

    # one arm along every edge, its suckers in two rows
    w = 4.6 * s1
    c = 5.6 * s1 + .9 * s1 * np.sin(S.u / (7 * s1))
    t = (S.e - c) / w
    arm = smooth(1.04, .96, np.abs(t)) * smooth(1.2, 2.0, -n)
    L.paint(np.exp(-((np.abs(t) - 1.08) / .12) ** 2) * L.calm, "#0a0418")
    L.paint(arm, skin(.55 + g * .6 - t * .35), 0, .35)
    L.h = L.h + arm * dome(t) * 2.4 * s1
    for row, sh in ((-.42, 0), (.42, .5)):
        p = 4.7 * s1
        sucker(((S.u / p + sh) % 1 - .5) * p, S.e - c - row * w, 1.7 * s1, arm)
    # curled tips
    d, r, R, i, on = spots(S, n, 31 if big(S) else 18, 37, .4, .5, 1, w * 1.1, .3)
    x, y = turn(d, pick(i, 2) * 6.28)
    x, y = x / R / .8, np.where(pick(i, 7) > .5, y, -y) / R / .8
    o, rc, a = spiral(x, y, .2)
    wd = .27 * rc
    tip = on * smooth(1.06, .94, np.abs(o) / wd) * (a > 0) * (rc > .06)
    L.paint(tip, skin(.75 + g * .5 - o / wd * .3), 0, .35)
    L.h = L.h + tip * dome(o / wd) * 2.2 * s1
    v = (a * 2.1) % 1 - .5
    sucker(v / 2.1 * rc, o - .35 * wd, .5 * wd, tip * (rc > .2))
    return L.number("#ffe9d6", 0, .4, .9, "#5c4048", "#0c0418").out()


def spider():
    p = Pen().disc(0, -.3, .37, .46).disc(0, .3, .24).line((-.08, .5), (-.1, .66), w=.07).line((.08, .5), (.1, .66), w=.07)
    for s in (-1, 1):
        for a, b, c, d in ((.62, .62, .5, 1), (.75, .42, .95, .62), (.75, .08, .95, -.2), (.62, -.1, .72, -.95)):
            p.line((s * .1, .28), (s * a, b), (s * c, d), w=.075)
    return p.sdf()


def spiderqueen(S, n, die):
    """Black chitin under silver webs, and spiders with a red hourglass."""
    P = S.P
    g = fbm(warp(P, 6, .05, 3) * .05, 4, 4)
    L = Look(n, cmix("#060508", "#2b2430", np.clip(.45 + g, 0, 1)), .3, h=g * .8)
    org = np.array([f.sharp[0] * .93 if not f.circle else [0, 62.] for f in S.faces])[S.face]
    d = S.xy - org
    r, th = np.hypot(*d.T), np.arctan2(d[:, 1], d[:, 0]) + .13
    K = 18
    a = th * K / (2 * np.pi) + .22 * noise(np.stack([np.floor(th * K / (2 * np.pi)), S.face * 1.7, 0 * r], 1) * 5.3, 4) * 0
    sp = np.abs(a % 1 - .5)
    sag = r * (1 + .1 * (1 - (sp * 2) ** 2) * -1 + .1)
    step = 7.4 if big(S) else 5.4
    ring = np.abs((sag / step + .5) % 1 - .5) * step
    spoke = (.5 - np.abs(a % 1 - .5)) * 2 * np.pi / K * r
    web = np.maximum(1 - smooth(.22, .5, spoke), 1 - smooth(.18, .42, ring)) * smooth(1.5, 2.6, -n)
    L.paint(web, "#dfe4ee", .5, .4, .7, "#3a3e48")
    dew = np.exp(-((ring ** 2 + spoke ** 2) / .5)) * L.calm
    L.paint(dew, "#ffffff", 0, .28, .6, "#8a94a8")
    hg = Pen().poly((-.24, -.02), (.24, -.02), (.05, -.31), (.24, -.6), (-.24, -.6), (-.05, -.31)).sdf()
    v, k, i, x, y, free = place(S, n, [spider()], 30 if big(S) else 18, 43, .4, .49, .8, 1.5, .6, .5)
    L.paint(np.exp(-(np.minimum(v, 0) / .9) ** 2) * (v > -3), "#aeb4c6", .3, .4, .3, "#2a2c34")
    L.paint(smooth(-.12, .2, v), "#08060a", 0, .3, 1.0, "#000000")
    L.h = L.h + np.clip(v, 0, 3) * .6
    m = v > -9
    h = np.full(len(n), -9.0, F)
    h[m] = stamp([hg], np.zeros(m.sum(), int), x[m], y[m]) * (13 if big(S) else 8)
    L.paint(smooth(-.15, .2, h), "#ff1c30", 0, .3, .2, "#b80a1a")
    L.frame(S, 1.8, "#8e94a4", 1, .36, .7, False)
    return L.number("#f4f2fa", .3, .36, .9, "#6a6878", "#040306").out()


def feather(S, a, stretch, seed, n):
    q = SimpleNamespace(xy=S.xy * [1, stretch], face=S.face)
    x, y, e, i = scales(q, a, seed)
    shaft = np.exp(-(x / .045) ** 2)
    barb = np.sin((y * .9 - np.abs(x) * 1.1) * a * 2.6)
    split = smooth(.82, 1, np.sin((y - np.abs(x) * .8) * 5 + pick(i, seed + 1) * 9)) * smooth(.25, .5, np.abs(x))
    h = -y * 1.2 + dome(x) * 1.1 + smooth(0, 1, e) * .7 + shaft * .5 + barb * .16 - split * .5
    return x, y, e, i, shaft, barb, split, h * mix(.3, 1, smooth(1.2, 4, -n))


def phoenix(S, n, die):
    """Layered feathers from crimson to gold, embers at the tips."""
    P = S.P
    x, y, e, i, shaft, barb, split, h = feather(S, 14 if big(S) else 10, .62, 3, n)
    t = np.clip(.42 - y * .5 + (pick(i, 4) - .5) * .25 + fbm(P * .02, 2, 4) * 1.3, 0, 1)
    col = np.where((t < .55)[:, None], cmix("#5a0410", "#d8230f", t / .55), cmix("#d8230f", "#ffb42a", (t - .55) / .45))
    L = Look(n, col * (1 + barb * .14)[:, None], .5, h=h)
    L.paint(shaft * .8 * L.calm, "#ffd98a")
    L.paint((1 - smooth(.1, .9, e)) * L.calm * .85, "#3a0206")
    L.paint(split * .4 * L.calm, "#3a0206")
    tip = smooth(.1, -.95, y) * smooth(.4, 1.6, e) * (1 - smooth(1.8, 4.5, e)) * L.calm
    L.paint(tip * .6, "#ffd24a").light(tip, "#ff7a10")
    L.light(t * .25, "#c03004")
    dd, r, R, k, on = spots(S, n, 7, 15, .08, .16, .4, .8, .8)
    sp = np.exp(-(r / R / .6) ** 2) * on
    L.paint(sp, "#fff0b0").light(sp, "#ffc040")
    return L.number("#fff2c4", .2, .36, .9, "#b87a20", "#2c0206", .8).out()


def owlbear(S, n, die):
    """Brown and cream feathers that run into shaggy fur."""
    P = S.P
    x, y, e, i, shaft, barb, split, h = feather(S, 15 if big(S) else 11, .7, 5, n)
    t = np.clip(.5 - y * .25 + (pick(i, 4) - .5) * .3, 0, 1)
    col = cmix("#5c3a1e", "#a87c4c", t)
    bar = smooth(.1, .5, np.sin(y * 7.5 + np.abs(x) * 2)) * .8
    col = cmix(col, "#ecd9b4", bar)
    L = Look(n, col * (1 + barb * .12)[:, None], .8, h=h)
    L.paint(shaft * .7 * L.calm, "#f6ead0")
    L.paint((1 - smooth(.1, 1.0, e)) * L.calm * .85, "#24130a")
    # fur: thin strands that run down the face in soft waves
    q = S.xy + S.face[:, None] * 31.7
    z = np.stack([q[:, 0] * .045, q[:, 1] * .03, 0 * x], 1)
    u = q[:, 1] + 3 * noise(z * 1.7, 14)
    v = q[:, 0] + 7 * noise(z, 4) + .12 * q[:, 1]
    z = np.stack([u * .075, v * .95, 0 * x], 1)
    f1, f2 = noise(z, 3), noise(z * [1.6, 2.1, 1] + 9, 5)
    tuft = noise(np.stack([u * .06, v * .22, 0 * x], 1), 7)
    fur = np.clip(.5 + f1 * .5 + f2 * .3 + tuft * .5, 0, 1)
    m = smooth(-.1, .1, fbm(P * .03, 3, 12) + f1 * .22 + (6 - S.e) * .035)
    L.paint(m, cmix(cmix("#24140b", "#6b4424", fur), "#c79a64", smooth(.7, 1, fur)), 0, .9)
    L.h = mix(L.h, fur * 2.4 * mix(.3, 1, L.calm), m)
    claw = np.full(len(n), -9.0)  # three gashes
    d, r, R, k, on = spots(S, n, 30 if big(S) else 19, 19, .4, .49, .3, 1, .4)
    cx, cy = turn(d / R[:, None], .35 + pick(k, 2) * .5)
    for o in (-.5, 0, .5):
        claw = np.maximum(claw, .13 * (1 - np.clip(np.abs(cy + o * .25), 0, 1) ** 2) - np.abs(cx - o - .08 * cy ** 2))
    cl = smooth(-.05, .03, claw) * on * (r < R)
    L.paint(cl, "#1c0805", 0, .6, -1.6)
    L.n = n = n + .45 * noise(P * .55, 6) * smooth(-4, -1, n)  # ragged, like scratched in
    return L.number("#fff1d2", 0, .6, -.9, "#4a4232", "#1c0d06", .6).out()


def swarm(S, n, die):
    """Beetles upon beetles, shimmering green and violet."""
    P = S.P
    L = Look(n, "#07060c", .6, h=np.zeros_like(n) - 1)
    free = np.full(len(n), 0.0)
    a = 11 if big(S) else 8.5

    def body(x, y, i):
        R = a * (.5 + .2 * pick(i, 9))
        s = 1 - np.hypot(x / (R * .62), (y + R * .12) / (R * .8))
        hd = 1 - np.hypot(x / (R * .34), (y - R * .78) / (R * .26))
        return np.maximum(s * R * .62, hd * R * .28)

    x, y, D, i, z = scatter(S, a * .62, 5, body, 2, .8)
    on = i >= 0
    R = a * (.5 + .2 * pick(i, 9))
    u, w = x / R, y / R
    c = pick(i, 12)
    iri = hue((.3 + c * .5 + u * .16 + w * .08) % 1, .82, 1.0)
    shell = np.clip(dome(np.clip(u / .62, -1, 1)), 0, 1)
    L.paint(on * 1.0, iri * (.25 + .7 * shell)[:, None], .55, .3, 0, iri * .1)
    L.h = np.where(on, z * 2.5 + dome(1 - np.clip(D / (R * .62), 0, 1)) * 1.6, L.h) * mix(.35, 1, L.calm)
    seam = np.maximum(np.exp(-(u / .035) ** 2) * (w < .28), np.exp(-((w - .3 + u ** 2 * .3) / .04) ** 2))
    L.paint(seam * on, "#050409", lift=-.6)
    L.paint(on * smooth(.5, .62, w), "#15101c", .3, .4)
    stri = smooth(.55, 1, np.sin(np.abs(u) * 42)) * (w < .25) * on
    L.paint(stri * .35, "#06050a", lift=-.15)
    L.paint((1 - smooth(.05, .5, D)) * on, "#040308")
    return L.number("#f6ffe6", 0, .36, 1.0, "#5c6a50", "#060509", .8).out()


# ---------------------------------------------------------------- stone and glass
def lapis(S, n, die):
    """Deep blue lapis with gold flecks and fine gold inlay."""
    P = S.P
    f = fbm(warp(P, 12, .03, 3) * .035, 5, 4)
    L = Look(n, cmix("#0a1a6a", "#2f55c8", np.clip(.45 + f * 1.1, 0, 1)), .3)
    L.paint(smooth(.25, .6, fbm(warp(P, 9, .05, 8) * .03, 4, 15)) * .4 * L.calm, "#a9bce8")
    fl = smooth(.42, .56, noise(P * .55, 6)) * smooth(.0, .35, noise(P * .06, 9)) * L.calm
    L.paint(fl, "#f0c65a", 1, .34, .15, "#4a3608")
    s = 1.0 if big(S) else .7
    p = 11 * s  # row of arches along the edges, with a drop in each
    if die != "d2":
        p = 2 * S.halfedge / np.round(2 * S.halfedge / p)
    x = (S.u / p + (.5 if die == "d2" or round(2 * S.halfedge / p) % 2 else 0)) % 1 * p - p / 2
    y = S.e - 4.2 * s
    w = .42 * s
    arch = np.abs(np.hypot(x, y / 1.25) - p * .46)
    drop = np.hypot(x, (y - p * .24) / 1.6) - p * .1
    tip = np.hypot(np.abs(x) - p / 2, y - p * .5) - p * .085
    room = smooth(1.2, 2.0, -n) * (y > 0) * (np.maximum(y, 0) < p)
    ok = S.corner > 9 * s if die != "d2" else True
    g = np.maximum(np.maximum(1 - smooth(w * .6, w * 1.4, arch) * 1.0, smooth(.2, -.2, drop)), smooth(.2, -.2, tip)) * room * ok
    L.paint(g, "#f0c65a", 1, .34, .5, "#4a3608")
    L.frame(S, 2.2 * s if not big(S) else 2.2, "#eec25a", 1, .34)
    return L.number("#ffdf8e", 1, .34, .8, None, "#050c3a").out()


def bloodstone(S, n, die):
    """Dark green jasper, spattered with red."""
    P = S.P
    f = fbm(warp(P, 14, .03, 3) * .035, 5, 4)
    L = Look(n, cmix("#0a2018", "#2c5f44", np.clip(.42 + f, 0, 1)), .3)
    L.paint(smooth(.3, .7, fbm(P * .07, 4, 12)) * .35, "#7f9a6a")
    b = noise(warp(P, 3, .12, 5) * .085, 21) + .35 * noise(P * .25, 25)
    c = noise(warp(P, 2, .2, 9) * .24, 33) * smooth(-.2, .3, noise(P * .035, 37))
    sp = np.maximum(smooth(.42, .52, b), smooth(.4, .5, c)) * mix(.12, 1, L.calm)
    L.paint(sp, cmix("#8a0a12", "#d8261e", np.clip(.5 + noise(P * .3, 41), 0, 1)), glow="#240204")
    L.frame(S, 2.2, "#aeb2b6", 1, .42)
    return L.number("#e6e8ea", 1, .4, .9, None, "#04100b").out()


def fern():
    p = Pen().curve(lambda t: (.12 * np.sin(t * 2), -1 + 2 * t), 0, 1, .07)
    for t in np.linspace(.12, .95, 10):
        x, y, l = .12 * np.sin(t * 2), -1 + 2 * t, .62 * (1 - t) ** .6 + .08
        for s in (-1, 1):
            p.poly((x, y - .06), (x + s * l * .6, y + l * .22), (x + s * l, y + l * .62), (x + s * l * .45, y + l * .46), (x, y + .07))
    return p.sdf()


def bone():
    p = Pen().line((-.6, 0), (.6, 0), w=.24)
    for s in (-1, 1):
        p.disc(s * .68, .17, .2).disc(s * .68, -.17, .2)
    return p.sdf()


def fish():
    p = Pen().line((-.7, 0), (.45, 0), w=.07).poly((.35, .3), (.95, 0), (.35, -.3)).poly((-.65, 0), (-1, .42), (-.88, 0), (-1, -.42))
    for k, x in enumerate(np.linspace(-.5, .25, 7)):
        l = .18 + .035 * k
        p.line((x, 0), (x - .1, l), w=.055).line((x, 0), (x - .1, -l), w=.055)
    return p.disc(.62, .08, .06, ink=0).sdf()


def fossilbed(S, n, die):
    """Pale limestone with ammonites, ferns and small bones."""
    P = S.P
    g, lay = fbm(P * .28, 4, 3), fbm(warp(P, 5, .04, 3) * [.015, .1, .015], 4, 6)
    L = Look(n, cmix("#a8946f", "#dccba6", np.clip(.5 + lay * .9 + g * .3, 0, 1)), .88, h=g * .7 + lay * .5)
    L.paint(smooth(.3, .6, g) * .3, "#8a775a")
    s = 1.0 if big(S) else .66
    free = n
    for k, (p, c, e) in enumerate(((34 * s, 1, 1), (20 * s, .7, 1))):  # ammonites
        d, r, R, i, on = spots(S, free, p, 11 + k * 4, .34, .47, c * .85, e, .8)
        x, y = turn(d / R[:, None] / .78, pick(i, 2) * 6.28)
        o, rc, a = spiral(x, y, .155)
        w = .33 * rc
        m = on * smooth(1.05, .92, np.abs(o) / w) * (a > 0) * (rc > .03)
        free = taken(free, r, R * .95, on)
        rib = np.sin(a * 11 - np.abs(o / w) * 1.2)
        L.paint(np.exp(-((np.abs(o) / w - 1.05) / .16) ** 2) * on * (a > 0) * .7, "#5a4630")
        L.paint(m, cmix("#7a5c3a", "#c9a878", np.clip(.5 + rib * .4 + pick(i, 5) * .2, 0, 1)), 0, .6)
        L.h = L.h + m * (dome(o / w) * 2.4 + rib * .4) * (.75 if k else 1) * s ** .5
    A = [fern(), bone(), fish(), fern()]
    for k, (p, c) in enumerate(((25 * s, 1), (15 * s, .75))):
        v, w, i, x, y, free = place(S, free, A, p, 31 + k * 9, .36, .48, c, 1.2, .6, 3.1)
        m = smooth(-.12, .18, v)
        L.paint(np.exp(-(v / .7) ** 2) * (v < 0) * .6, "#6a5438")
        L.paint(m, cmix("#6e5638", "#8d7048", pick(i, 4)), 0, .7, 1.1)
        L.h = L.h + m * np.clip(v, 0, 1.5) * .5
    return L.number("#33200f", 0, .7, -1.0, None, "#f2e8d0").out()


def mosaic(S, n, die):
    """Small glazed tiles in sea colours, golden grout."""
    P, (d, r, th) = S.P, center(S)
    k, e2, u = sides(S)
    W = 4.4 if big(S) else 3.3
    j = np.floor(S.e / W)
    if die == "d2":
        rj = np.maximum(91 - (j + .5) * W, 2)
        cnt = np.maximum(np.round(2 * np.pi * rj / W), 3)
        a = (th / (2 * np.pi) + .5) * cnt + (j % 2) * .5
        i, fx, w = np.floor(a), a % 1, 2 * np.pi * rj / cnt
        e2 = e2 * 0 + 99
    else:
        a = S.u / W + (j % 2) * .5
        i, fx, w = np.floor(a), a % 1, W
    g = np.minimum(np.minimum(fx, 1 - fx) * w, np.minimum(S.e / W % 1, 1 - S.e / W % 1) * W)
    g = np.minimum(g, e2 * .6 + .02)
    tid = ((i + 300) * 211 + j * 37 + k * 7907 + S.face * 1303).astype(int)
    f = fbm(warp(P, 14, .025, 3) * .025, 3, 5) + (pick(tid, 3) - .5) * .28
    t = np.clip(.5 + f * 1.2, 0, 1) * 4.999
    pal = np.stack([rgb(x) for x in ("#0b2f6a", "#1668a8", "#18a0ae", "#5fd0b8", "#eaf3e2")])
    col = pal[t.astype(int)] * (.85 + .3 * pick(tid, 8))[:, None]
    coral = pick(tid, 12) > .965
    L = Look(n, np.where(coral[:, None], rgb("#f0704a"), col), .25, h=smooth(.25, .9, g) * 1.2 + (pick(tid, 5) - .5) * .5)
    L.paint(1 - smooth(.25, .48, g), "#d9a640", .9, .42, 0, "#3a2806")
    L.paint(smooth(-1.9, -1.3, n), "#f6f1df", 0, .4)
    return L.number("#0a2350", 0, .28, .6, None, "#f6f1df", .6).out()


def ship():
    p = Pen().poly((-.85, -.35), (.9, -.28), (.65, -.75), (-.6, -.75)).line((-.1, -.35), (-.1, .95), w=.06).line((.5, -.3), (.5, .6), w=.05)
    p.poly((-.05, .85), (-.05, .28), (.38, .3), (.3, .6)).poly((-.15, .8), (-.15, .25), (-.7, .2), (-.45, .55)).poly((-.15, .15), (-.15, -.22), (-.75, -.22), (-.55, 0))
    p.poly((-.05, .18), (-.05, -.2), (.42, -.2), (.36, 0)).poly((.55, .5), (.55, -.15), (.95, -.1))
    return p.line((-.95, -.9), (-.6, -.83), (-.2, -.93), (.2, -.83), (.6, -.93), (.95, -.86), w=.05).line((-.5, -.52), (.6, -.5), w=.05, ink=0).sdf()


def mill():
    p = Pen().poly((-.3, -.9), (.3, -.9), (.17, .15), (-.17, .15)).poly((-.2, .15), (.2, .15), (0, .42)).poly((-.08, -.9), (.08, -.9), (.08, -.6), (-.08, -.6), ink=0)
    for a in (.5, .5 + np.pi / 2, .5 + np.pi, .5 + 3 * np.pi / 2):
        c, s = np.cos(a), np.sin(a)
        f = lambda u, v: (u * c - v * s, .22 + u * s + v * c)
        p.line(f(0, 0), f(.78, 0), w=.05).poly(f(.2, 0), f(.78, 0), f(.78, .2), f(.2, .2)).line(f(.35, .1), f(.7, .1), w=.04, ink=0)
    return p.line((-.9, -.9), (.9, -.9), w=.06).sdf()


def tower():
    p = Pen().poly((-.3, -.9), (.3, -.9), (.24, .2), (-.24, .2)).poly((-.36, .2), (.36, .2), (.36, .34), (-.36, .34)).poly((-.2, .34), (.2, .34), (0, .95))
    p.poly((.3, -.9), (.85, -.9), (.85, -.35), (.58, -.1), (.3, -.35))
    for y in (-.5, -.1):
        p.poly((-.07, y), (.07, y), (.07, y + .2), (-.07, y + .2), ink=0)
    return p.poly((.5, -.6), (.66, -.6), (.66, -.4), (.5, -.4), ink=0).line((-.9, -.9), (.95, -.9), w=.06).sdf()


def flower(k=6, w=.1):
    p = Pen()
    for a in np.arange(k) * 2 * np.pi / k:
        c, s = np.cos(a), np.sin(a)
        f = lambda u, v: (u * c - v * s, u * s + v * c)
        p.poly(*[f(.22 + .7 * np.sin(t / 2) ** 1.4, .25 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 24)])
        p.line(f(.4, 0), f(.72, 0), w=w * .6, ink=0)
    return p.disc(0, 0, .15).sdf()


def delft(S, n, die):
    """White glazed ceramic, painted by hand in blue."""
    P = S.P
    f = fbm(P * .03, 3, 2)
    L = Look(n, cmix("#e9eff4", "#fdfdfa", np.clip(.5 + f, 0, 1)), .28, h=f * .4)
    blue = cmix("#123a94", "#3f74cf", np.clip(.45 + fbm(P * .12, 4, 8) * 1.2, 0, 1))
    s = 1.0 if big(S) else .68
    L.paint(rim(S.e, 1.2, 1.9, .25), blue)
    L.paint(rim(S.e, 6.6 * s, 7.1 * s, .25) * L.calm, blue)
    p = 5.2 * s  # wave border
    y = (S.e - 1.9) / (4.7 * s)
    x = (S.u / p) % 1 - .5
    o, rc, a = spiral(x * 2.1, (y - .5) * 2.1, .24)
    L.paint(smooth(.1, -.02, np.abs(o) - .2 * rc) * (a > 0) * (y > 0) * (y < 1) * L.calm, blue)
    free = n
    A = [ship(), mill(), tower(), flower()] if big(S) else [flower(), ship(), flower(5), tower()]
    for k, (pt, c) in enumerate(((25, 1), (20 * s, 1), (12 * s, .9))):
        if k == 0 and not big(S):
            continue
        v, w, i, x, y, free = place(S, free, A if k < 2 else [flower(), flower(5)], pt, 17 + k * 8, .4, .49, c, 8.2 * s, .9, .06 if k < 2 else 3)
        m = smooth(-.16, .16, v)
        L.paint(m, cmix(blue, "#7fa6e6", .55 * (pick(i, 6) > .6) * (v > .7)))
        L.paint(np.exp(-(v / 1.2) ** 2) * (v < 0) * .25, "#7fa6e6")
    v = vines(P, .075, 6, 6)  # tendrils in the space that is left
    L.paint((1 - smooth(.1, .17, v)) * smooth(.4, 1.6, -free) * smooth(7.6 * s, 8.6 * s, S.e) * .9, "#4a7bd0")
    return L.number("#0c2a78", 0, .28, .3, None, "#fdfdfa").out()


# ---------------------------------------------------------------- craft
def dragonhoard(S, n, die):
    """Every face is a heap of gold coins with a few gems."""
    P = S.P
    a = 13 if big(S) else 10
    L = Look(n, "#2a1404", .7, .5, np.zeros_like(n) - 1)
    rad = lambda i: a * (.46 + .1 * pick(i, 9))
    gem = lambda i: pick(i, 11) > .9

    def coin(x, y, i):
        R, g = rad(i), gem(i)
        th = np.arctan2(y, x)
        s = np.pi / 8
        oct_ = np.hypot(x, y) * np.cos((th + s) % (2 * s) - s) / np.cos(s)
        return np.where(g, R * .78 - oct_, R - np.hypot(x / (.75 + .25 * pick(i, 14)), y))

    x, y, D, i, z = scatter(S, a * .62, 7, coin, 2, .9)
    on, R, g = i >= 0, rad(i), gem(i)
    z = np.where(g, 1, z)
    r = np.hypot(x / np.where(g, 1, .75 + .25 * pick(i, 14)), y) / R
    th = np.arctan2(y, x)
    t = pick(i, 12)
    gold = cmix(cmix("#b06a14", "#f2b93a", np.clip(.4 + t * .6 + fbm(P * .3, 3, 4) * .4, 0, 1)), "#fff0b0", smooth(.15, .45, D) * smooth(1.1, .7, D) * .5)
    L.paint(on * ~g, gold, .85, .36, 0, gold * .3)
    star = .34 + .16 * np.cos(th * (5 + np.floor(pick(i, 15) * 3)))
    rel = rim(r, .74, .82, .02) * .0 + smooth(.03, -.03, r - star) * .7 + smooth(.86, .92, r) * .9 + .35 * (np.sin(th * 34) > .3) * rim(r, .68, .78, .02)
    L.h = np.where(on, z * 3.2 + rel, L.h)
    L.paint(on * ~g * (1 - smooth(.0, .07, np.abs(r - star))) * .45, "#6a3a08")
    L.paint(on * ~g * (1 - smooth(.0, .05, np.abs(r - .86))) * .45, "#6a3a08")
    k = np.floor(th / (np.pi / 4) + .5)
    face = np.where(r < .3, .9, .45 + .5 * ((k * 3 + 1) % 4) / 4)
    col = np.stack([rgb(c) for c in ("#e0102c", "#0c9a52", "#1c4be0", "#8a2ad0")])[(t * 4).astype(int) % 4]
    L.paint(on * g, np.clip(col * face[:, None] * 1.5, 0, 1), 0, .28, 0, col * .3)
    L.h = L.h + on * g * np.where(r < .3, 1.6, 1.6 - (r - .3) * 3)
    L.paint((1 - smooth(.05, .5, D)) * on, "#2a1000", lift=-.3)
    L.h = L.h * mix(.3, 1, L.calm)
    L.paint(smooth(-2.6, -1.9, n), "#2a0808", 0, .6, 0, "#000000")
    return L.number("#fff2cc", 0, .4, 1.0, "#6a5a38", "#2a0808", 1.2).out()


def rings(S, n, seed, pitch, R0, R1, chance):
    """Circles that may run under the numerals and off the face: x, y, radius and distance to the circle, strongest first."""
    q = S.xy + pick(S.face, seed)[:, None] * 70
    best, Rb = np.full(len(q), 99.0, F), np.ones(len(q), F)
    tb = np.zeros(len(q), F)
    c = np.floor(q / pitch)
    for a, b in itertools.product((-1, 0, 1), repeat=2):
        k = c + [a, b]
        i = ((k[:, 0] + 200) * 409 + (k[:, 1] + 200) + S.face * 10007).astype(int)
        d = q - (k + .5 + (np.stack([pick(i, seed + 1), pick(i, seed + 2)], 1) - .5) * .8) * pitch
        R = R0 + (R1 - R0) * pick(i, seed + 3)
        o = np.where(pick(i, seed + 4) < chance, np.hypot(*d.T) - R, 99)
        m = np.abs(o) < np.abs(best)
        best, Rb, tb = np.where(m, o, best), np.where(m, R, Rb), np.where(m, np.arctan2(d[:, 1], d[:, 0]), tb)
    return best, Rb, tb


def carvings():
    tally = Pen()
    for x in (-.6, -.25, .1, .45):
        tally.line((x, -.6), (x + .06, .6), w=.11)
    tally.line((-.85, -.35), (.75, .4), w=.11)
    heart = Pen().curve(lambda t: (.8 * np.sin(t) ** 3, .62 * np.cos(t) - .27 * np.cos(2 * t) - .1 * np.cos(3 * t) + .05), 0, 6.283, .12).line((-.2, -.15), (.2, .25), w=.09).line((.2, -.15), (-.2, .25), w=.09)
    sword = Pen().line((0, -.35), (0, .95), w=.15).line((-.42, -.35), (.42, -.35), w=.13).line((0, -.35), (0, -.85), w=.1).disc(0, -.85, .12)
    skull = Pen().disc(0, .2, .6, .55).poly((-.32, -.2), (.32, -.2), (.28, -.7), (-.28, -.7)).disc(-.24, .15, .16, ink=0).disc(.24, .15, .16, ink=0).poly((0, -.02), (-.09, -.22), (.09, -.22), ink=0).line((-.1, -.45), (-.1, -.75), w=.06, ink=0).line((.1, -.45), (.1, -.75), w=.06, ink=0)
    return [p.sdf() for p in (tally, heart, sword, skull)]


def taverntable(S, n, die):
    """Scarred, beer-stained wood with mug rings and candle wax."""
    P, (d, r, th) = S.P, center(S)
    W = 21 if big(S) else 14
    y = d[:, 1] / W + .5
    k = np.floor(y)
    t = pick((k + 50).astype(int) * 29 + S.face * 3, 4)
    z = np.stack([d[:, 0] * .03 + k * 9.1, d[:, 1] * .42, S.face * 4.4 + k], 1)
    g = fbm(z + .5 * np.stack([0 * y, noise(z * [1, .3, 1], 4), 0 * y], 1), 4, 5)
    L = Look(n, cmix("#4a2a12", "#95602f", np.clip(.45 + g * .9 + (t - .5) * .45, 0, 1)), .5, h=g * .8)
    s = np.minimum(y - k, k + 1 - y) * W
    L.paint(1 - smooth(.15, .55, s), "#150a04", lift=-1.2)
    q = turn(S.xy + S.face[:, None] * 17.3, .5)  # knife scratches
    sc = smooth(.5, .62, noise(np.stack([q[0] * .05, q[1] * 1.3, 0 * y], 1), 12)) * L.calm
    L.paint(sc * .55, "#c8965a", lift=-.4)
    o, R, a = rings(S, n, 5, 34 if big(S) else 24, 9 if big(S) else 6, 14 if big(S) else 9, .75)
    w = .95 + .5 * noise(np.stack([np.cos(a) * 2, np.sin(a) * 2, R], 1), 8)
    ring = np.exp(-(o / (w + .25)) ** 2) * smooth(-.5, .1, noise(P * .09, 9)) * mix(.25, 1, L.calm)
    L.paint(ring * .95, "#120602", rough=.3).paint((o < 0) * (o > -90) * .22, "#2a1206")
    wx = noise(warp(P, 5, .06, 4) * .035, 44) - .47 + .05 * noise(P * .2, 3)
    A = carvings()
    v, kk, i, x2, y2, free = place(S, np.maximum(n, np.where(wx > -.06, 1, -99)), A, 23 if big(S) else 14, 27, .38, .49, .5, 2.2, 1, .5)
    c = smooth(-.18, .15, v)
    L.paint(c, "#1a0b04", 0, .8, -1.5).paint(np.exp(-((v + .45) / .3) ** 2) * .5, "#c8965a")
    wax = smooth(0, .03, wx) * L.calm
    L.paint(np.exp(-(wx / .03) ** 2) * (wx < 0) * L.calm * .6, "#1a0b04")
    L.paint(wax, cmix("#a8803c", "#eccb84", smooth(0, .16, wx)), 0, .32)
    L.h = mix(L.h, 1.6 + smooth(0, .12, wx) * 1.6, wax)
    return L.number("#ffe6b0", 0, .5, -.9, "#5c4a2a", "#150803").out()


def fleur():
    p = Pen().poly((0, .95), (.2, .5), (.12, .1), (0, -.1), (-.12, .1), (-.2, .5)).line((-.42, -.2), (.42, -.2), w=.13)
    for s in (-1, 1):
        p.curve(lambda t: (s * (.12 + .42 * np.sin(t)), -.15 + .55 * t - .16 * t ** 2 * (t > 1)), 0, 2.2, .17)
        p.disc(s * .55, .18, .14).line((0, -.2), (s * .3, -.8), w=.12)
    return p.line((0, -.2), (0, -.9), w=.14).sdf()


def tapestry(S, n, die):
    """Woven burgundy and gold with heraldic borders."""
    P, (d, r, th) = S.P, center(S)
    p = 1.15 if big(S) else .95
    q = d / p
    c = np.floor(q)
    f = q - c - .5
    over = (c[:, 0] + c[:, 1]) % 2 == 0
    bump = np.where(over, np.cos(f[:, 0] * np.pi) ** .6, np.cos(f[:, 1] * np.pi) ** .6) * .9
    back = SimpleNamespace(e=S.e - 0 * r)
    i = ((c[:, 0] + 300) * 601 + c[:, 1] + 300 + S.face * 7).astype(int)
    jit = pick(i, 3) - .5
    e = np.floor((S.e + .0) / p) * p + p / 2 + jit * 0
    s = 1.0 if big(S) else .72
    gold = np.zeros(len(n), bool)
    gold |= (e > 2.6 * s) & (e < 4.2 * s)
    pt = 9.2 * s
    if die != "d2":
        pt = 2 * S.halfedge / np.round(2 * S.halfedge / pt)
    u = np.abs((S.u / pt) % 1 - .5) * pt  # diamonds
    dia = np.abs(u) + np.abs(S.e - 8.4 * s) * .95
    band = (S.e > 2.6 * s) & (S.e < 13.4 * s)
    inner = (e > 12.2 * s) & (e < 13.6 * s)
    gold |= ((dia < 3.1 * s) | inner) & band
    blue = band & (dia >= 3.1 * s) & ~gold
    fp = 15 * s  # lilies in the middle, on a fixed grid
    row = np.floor(d[:, 1] / fp + .5)
    x = (d[:, 0] / fp + (row % 2) * .5 + .5) % 1 - .5
    y = d[:, 1] / fp + .5 - row - .5
    v = stamp([fleur()], np.zeros(len(n), int), x * 2.5, y * 2.5)
    gold |= (v > 0) & (S.e > 14.4 * s)
    base = np.where(blue[:, None], rgb("#16305c"), rgb("#7d1226"))
    base = np.where(gold[:, None], rgb("#dcae4c"), base) * (.82 + .3 * bump + .22 * jit)[:, None]
    L = Look(n, base, .85, h=bump)
    L.metal = np.where(gold, .35, 0).astype(F)
    L.emis = np.where(gold[:, None], rgb("#2a1c06"), 0).astype(F)
    L.paint(smooth(2.0 * s, 1.2 * s, S.e), cmix("#7a5416", "#f0c868", .5 + .5 * np.sin(S.u * 3.4 + S.e * 2)), .5, .5, 1.1, "#3a2808")
    L.h = L.h + smooth(2.0 * s, 1.2 * s, S.e) * np.sin(S.u * 3.4 + S.e * 2) * .4
    L.paint(smooth(-2.3, -1.7, n), "#3c0610", 0, .9, 0, "#000000")
    st = .5 + .5 * np.sin(d[:, 1] * 5.2 + d[:, 0] * .8)
    L.number("#fff0c2", 0, .6, 1.5, "#5a4a28", "#3c0610", .6)
    ins = smooth(-.2, .5, n)
    L.base = L.base * (1 - .28 * ins * (1 - st))[:, None]
    L.h = L.h + ins * st * .35
    return L.out()


def locks():
    key = Pen().disc(0, 0, .85).disc(0, 0, .68, ink=0).disc(0, 0, .58)
    lock = Pen().curve(lambda t: (.42 * np.cos(t), .15 + .62 * np.sin(t)), 0, np.pi, .19).poly((-.72, .22), (.72, .22), (.72, -.85), (-.72, -.85))
    hole = Pen().disc(0, .17, .22).poly((-.1, .1), (.1, .1), (.19, -.42), (-.19, -.42))
    low = Pen().disc(0, -.16, .18).poly((-.08, -.2), (.08, -.2), (.15, -.65), (-.15, -.65))
    return [key.sdf(), lock.sdf()], [hole.sdf(), low.sdf()]


def vault(S, n, die):
    """Black iron plates, locks and keyholes with gold shining inside."""
    P, (d, r, th) = S.P, center(S)
    g = fbm(P * .22, 4, 4)
    R = min(S.inr, 80)
    sh = np.where(S.face % 2 == 0, 1, -1)
    x, y = d[:, 0] * sh, d[:, 1]
    b1, b2 = np.abs(y - R * .62), np.where(y < R * .62, np.abs(np.abs(x) - R * .66), np.abs(x - R * .1))
    b = np.minimum(b1, b2)
    c = S.face * 9 + (y > R * .62) * 4 + np.where(y > R * .62, x > R * .1, np.sign(x) * (np.abs(x) > R * .66) + 1).astype(int)
    tone = pick(c, 5)
    L = Look(n, cmix("#17181b", "#44474d", np.clip(.4 + g * .7 + (tone - .5) * .4, 0, 1)), .48, .85, h=smooth(.4, 1.4, b) * 1.6 + g * .5)
    crack = (1 - smooth(.2, .6, b)) * L.calm * smooth(3.4, 4.2, S.e)
    L.paint(crack, "#ffcf5a", 0, .5, -.6, "#ffb020").light(np.exp(-b / 1.6) * L.calm * .45, "#8a4e08")
    s = 1.0 if big(S) else .7
    w = 5.2 * s
    L.paint(smooth(w + .3, w - .3, S.e), cmix("#26282c", "#5c6067", np.clip(.5 + g, 0, 1)), .95, .42, 1.3)
    L.paint(np.exp(-((S.e - w - .5) / .5) ** 2) * L.calm, "#060607")
    p = 7.5 * s
    if die != "d2":
        p = 2 * S.halfedge / np.round(2 * S.halfedge / p)
    t = np.hypot(((S.u / p) % 1 - .5) * p, S.e - w * .5) / (1.35 * s)
    L.paint(smooth(1.1, .95, t), "#8b9098", .95, .38, 0, "#101113")
    L.h = L.h + dome(t) * 1.5 * s
    L.paint(np.exp(-((t - 1.15) / .2) ** 2) * .8, "#08090a")
    A, B = locks()
    v, k, i, x, y, free = place(S, n, A, 26 if big(S) else 18, 31, .33, .5, .95 if big(S) else .55, w + .4, .6, .03)
    L.paint(np.exp(-(v / 1.1) ** 2) * (v < 0) * .8, "#050506", glow="#000000")
    L.paint(smooth(-.2, .2, v), cmix("#8a5c22", "#dba94e", np.clip(.5 + g, 0, 1)), 1, .38, 1.7, "#1c1204")
    m = v > -1
    h = np.full(len(n), -9.0, F)
    h[m] = stamp(B, k[m], x[m], y[m]) * 8 * s
    L.paint(smooth(-.15, .2, h), "#ffe08a", 0, .5, -2, "#ffc23a")
    L.light(np.exp(np.minimum(h, 0) / .9) * m * .5, "#a86008")
    return L.number("#f3d48e", 1, .36, 1.1, "#6a4c18", "#070708", .8).out()


def seabeasts():
    serpent = Pen()
    for q in np.linspace(0, 1, 90):  # winding body that gets thinner towards the tail
        serpent.disc(-.55 + 1.45 * q, -.12 - .4 * np.cos(q * 11) * (1 - .35 * q), .15 * (1 - q) ** .7 + .03)
    for q in np.linspace(0, 1, 30):
        serpent.disc(-.55 - .12 * np.sin(q * 3), -.5 + q * 1.1, .15)
    serpent.poly((-.62, .78), (-.45, .86), (-.1, .56), (-.12, .46), (-.5, .42)).poly((-.72, .75), (-.98, .95), (-.8, .5)).poly((-.72, .4), (-.98, .45), (-.76, .12)).disc(-.45, .67, .05, ink=0)
    whale = Pen().poly(*[(-.15 + .75 * np.cos(t), -.1 + (.42 if np.sin(t) > 0 else .34) * np.sin(t)) for t in np.linspace(0, 6.28, 40)]).poly((.45, 0), (.8, .2), (.62, .55), (.82, .42), (1, .6), (.95, .15), (.55, -.2))
    whale.line((-.8, -.12), (-.35, -.2), w=.05, ink=0).disc(-.5, .02, .05, ink=0).line((-.3, .35), (-.32, .65), (-.5, .82), w=.06).line((-.32, .65), (-.12, .84), w=.06)
    for x in (-.5, -.35, -.2, -.05, .1):
        whale.line((x, -.28), (x + .08, -.4), w=.035, ink=0)
    anchor = Pen().line((0, -.75), (0, .6), w=.14).disc(0, .74, .2).disc(0, .74, .1, ink=0).line((-.4, .38), (.4, .38), w=.12).curve(lambda t: (.7 * np.cos(t), -.05 + .72 * np.sin(t)), np.pi * 1.04, np.pi * 1.96, .14)
    anchor.poly((-.9, -.1), (-.7, .18), (-.52, -.12)).poly((.9, -.1), (.7, .18), (.52, -.12))
    rose = Pen().disc(0, 0, .62).disc(0, 0, .55, ink=0)
    for a in np.arange(8) * np.pi / 4:
        l = .98 if int(round(a / (np.pi / 4))) % 2 == 0 else .6
        rose.poly((l * np.cos(a), l * np.sin(a)), (.15 * np.cos(a + .39), .15 * np.sin(a + .39)), (0, 0), (.15 * np.cos(a - .39), .15 * np.sin(a - .39)))
    return [p.sdf() for p in (serpent, whale, anchor, rose)]


def scrimshaw(S, n, die):
    """Polished bone, engraved with ships and sea monsters."""
    P = S.P
    g, gr = fbm(P * .03, 4, 4), noise(P * [.9, .05, .9], 3)
    L = Look(n, cmix("#e2cfa2", "#fbf3de", np.clip(.6 + g * .9 + gr * .12, 0, 1)), .34)
    L.paint((1 - smooth(0, 9, S.e + 5 * g)) * .5, "#b98a4c")
    L.paint(smooth(.55, .7, noise(P * [1.1, .12, 1.1], 14)) * .2, "#a88450")
    ink = "#241408"
    s = 1.0 if big(S) else .7
    p = 4.2 * s  # rope border
    L.paint(np.maximum(rim(S.e, 1.6 * s, 2.0 * s, .18), rim(S.e, 4.8 * s, 5.2 * s, .18)) * L.calm, ink, lift=-.35)
    y = (S.e - 1.8 * s) / (3.2 * s)
    tw = np.abs(((S.u / p + .5 * np.sin((y - .5) * 2.6)) % 1) - .5) * p
    L.paint((1 - smooth(.16, .42, tw)) * (y > 0) * (y < 1) * L.calm, ink, lift=-.35)
    free = n
    A = [ship()] + seabeasts()
    for k, (pt, c) in enumerate(((29, 1), (21 * s, 1), (14 * s, .8))):
        if k == 0 and not big(S):
            continue
        v, w, i, x, yy, free = place(S, free, A if k < 2 else A[2:], pt, 13 + k * 8, .42, .5, c, 6 * s, .8, .08)
        line = 1 - smooth(.2, .45, np.abs(v - .12))
        hatch = (np.abs(((x * .8 + yy) * 6) % 1 - .5) < .26) * smooth(.1, .5, v)
        L.paint(np.maximum(line, hatch * .8), ink, 0, .6, -.45)
        L.paint(smooth(-.1, .3, v) * .18, "#6a4a22")
    return L.number("#1c0f06", 0, .5, -.7, None, "#fbf3de").out()


def alchemist(S, n, die):
    """Brass fittings around two liquids that swirl into each other."""
    P = S.P
    q = warp(warp(P, 22, .022, 4), 7, .06, 9)
    f = noise(q * .021, 5) + .35 * noise(q * .05, 15)
    t = smooth(-.05, .05, f)
    swirl = .5 + .5 * np.sin(f * 26)
    ca, cb = cmix("#05606a", "#2ff0d0", swirl * .8), cmix("#a83204", "#ffb52e", swirl * .8)
    L = Look(n, mix(ca, cb, t[:, None]), .28)
    L.emis = L.base * (mix(.22, .5, L.calm) * (.6 + .5 * swirl))[:, None]
    sk = np.exp(-(f / .02) ** 2) * L.calm
    L.paint(sk, "#fffbe0").light(sk * .6, "#fff0b0")
    d, r, R, i, on = spots(S, n, 9, 21, .1, .34, .6, 3.5, .6)
    u = r / R
    L.paint(np.exp(-((u - .85) / .12) ** 2) * on * .8, "#f4fff0", glow="#60a080")
    gl = np.exp(-(np.hypot(d[:, 0] + R * .35, d[:, 1] - R * .4) / (R * .18)) ** 2) * on
    L.paint(gl, "#ffffff").light(gl * .5, "#ffffff")
    br = cmix("#a8752c", "#e8bd68", np.clip(.5 + fbm(P * .3, 3, 3), 0, 1))
    s = 1.0 if big(S) else .72
    w = 3.4 * s
    m = smooth(w + .3, w - .3, S.e)
    if die != "d2":
        cr = 13 * s
        m = np.maximum(m, smooth(.3, -.3, S.corner - cr) * smooth(-1.4, -2.2, n))
    L.paint(np.exp(-((S.e - w - .5) / .7) ** 2) * .5 * L.calm, "#0c0a08")
    L.paint(m, br, 1, .36, 1.3, br * .16)
    if die != "d2":
        v = np.hypot(S.corner - 8.4 * s, 0 * r)
        mid = np.minimum(S.e, 99)
        L.paint(np.exp(-((S.corner - cr + 1.6 * s) / (.4 * s)) ** 2) * m, "#5a3a10", lift=-.5)
    return L.number("#fffdf0", 0, .34, .9, "#7a7a68", "#0a0f10").out()


# ---------------------------------------------------------------- nature and worlds
def shrooms():
    cap, stem = [], []
    for lean, h, w in ((.08, .5, .85), (-.1, .62, .6), (.05, .35, .95)):
        a = np.linspace(0, np.pi, 24)
        cap.append(Pen().poly(*[(lean + w * np.cos(t), .12 + h * .95 * np.sin(t)) for t in a], (lean - w * .5, .0), (lean + w * .5, .0)).sdf())
        stem.append(Pen().poly((lean - .11, .05), (lean + .11, .05), (.17, -.95), (-.17, -.95)).sdf())
    return cap, stem


def mycelium(S, n, die):
    """Dark earth, glowing mushrooms and pulsing threads."""
    P = S.P
    g, g2 = fbm(P * .11, 5, 4), noise(P * .6, 8)
    L = Look(n, cmix("#120c08", "#3e2a1b", np.clip(.45 + g + g2 * .25, 0, 1)), .95, h=g * 1.8 + g2 * .5)
    q = warp(P, 6, .07, 3)
    for sp, sd, w, a in ((27, 4, .3, .75), (12, 9, .16, .35)):
        b = cells(q, sp, sd)[0]
        m = (1 - smooth(w * .5, w * 1.5, b)) * L.calm * a * (1 if sp > 15 else smooth(-.15, .25, noise(P * .035, 6)))
        L.paint(m, "#a8ffe0", 0, .6, .4).light(m, "#2fe0b0").light(np.exp(-b / 1.3) * L.calm * a * .4, "#0c7a68")
    cap, stem = shrooms()
    free = n
    s = 1.0 if big(S) else .68
    for k, p in enumerate((23 * s, 14 * s, 9 * s)):
        v, w, i, x, y, f2 = place(S, free, cap, p, 33 + k * 7, .38, .49, .95 if k < 2 else .7, 1.2, .6, .35)
        m = v > -90
        R = np.maximum(np.abs(v), 0) * 0 + p * .44
        st = np.full(len(n), -9.0, F)
        st[m] = stamp(stem, w[m], x[m], y[m]) * p * .44
        L.paint(np.exp(-(np.maximum(v, st) / 1.4) ** 2) * (np.maximum(v, st) < 0) * .75, "#060403", glow="#000000")
        sm = smooth(-.15, .2, st)
        L.paint(sm, cmix("#7fb0a0", "#e6fff2", np.clip(.5 - x * 3, 0, 1)), 0, .5, 1.0, "#1f6a5a")
        c = smooth(-.15, .2, v)
        vio = pick(i, 5) > .6
        hi, lo = np.where(vio[:, None], rgb("#d78aff"), rgb("#5affd8")), np.where(vio[:, None], rgb("#5a1a9a"), rgb("#067a80"))
        t = np.clip(.15 + y * .9 + v * .05, 0, 1)
        dots = smooth(.35, .5, noise(np.stack([x * 4, y * 5, i * 1.7], 1), 5))
        L.paint(c, cmix(lo + (hi - lo) * t[:, None], "#ffffff", dots * .8), 0, .4, 0, (lo + (hi - lo) * t[:, None]) * .6)
        L.h = L.h + c * (1.2 + np.clip(v, 0, 3) * .55)
        free = f2
    return L.number("#eafff4", 0, .45, .9, "#6fb8a0", "#060403").out()


def leaves(c={}):
    """Outlines and veins of five leaves."""
    if not c:
        def star(pts, veins):
            return Pen().poly(*pts, *[(-x, y) for x, y in pts[::-1]]).line((0, -.95), (0, -.3), w=.06), veins
        out = []
        maple = [(0, 1), (.14, .68), (.34, .74), (.28, .3), (.52, .52), (.6, .36), (.95, .36), (.78, .08), (.92, -.06), (.42, -.36), (.46, -.52), (.05, -.45)]
        oak = [(0, .95), (.2, .82), (.18, .62), (.4, .55), (.28, .3), (.52, .18), (.34, -.02), (.5, -.18), (.22, -.36), (.16, -.6), (0, -.62)]
        birch = [(0, 1), (.16, .6), (.36, .3), (.44, -.05), (.36, -.38), (.16, -.6), (0, -.65)]
        beech = [(0, .95), (.22, .7), (.4, .35), (.5, 0), (.42, -.35), (.2, -.6), (0, -.68)]
        for pts, kind in ((maple, 0), (oak, 1), (birch, 1), (beech, 1), (maple, 0)):
            body = Pen().poly(*pts, *[(-x, y) for x, y in pts[::-1]]).line((0, -.98), (0, -.3), w=.07)
            v = Pen().line((0, -.98), (0, .85), w=.045)
            for x, y, x2, y2 in (((0, -.4, .75, .28), (0, -.38, .4, -.4), (0, .1, .25, .55)) if kind == 0 else [(0, t, .42, t + .32) for t in (-.45, -.2, .05, .3, .5)]):
                v.line((x, y), (x2, y2), w=.035).line((x, y), (-x2, y2), w=.035)
            out.append((body.sdf(), v.sdf()))
        c["b"], c["v"] = [o[0] for o in out], [o[1] for o in out]
    return c["b"], c["v"]


def autumncourt(S, n, die):
    """Layers of red, orange and golden leaves."""
    P = S.P
    B, V = leaves()
    a = 24 if big(S) else 17
    rad = lambda i: a * (.44 + .12 * pick(i, 9))
    kind = lambda i: (pick(i, 10) * 5).astype(int)
    x, y, D, i, z = scatter(S, a * .4, 9, lambda x, y, i: stamp(B, kind(i), x / rad(i), y / rad(i)) * rad(i), 2, .9)
    on, R = i >= 0, rad(i)
    L = Look(n, "#1c0c06", .9, h=np.zeros_like(n) - 1.5)
    pal = np.stack([rgb(c) for c in ("#8f1410", "#c8321a", "#e8701c", "#f2a62a", "#a8461a", "#d9541e", "#f5c443")])
    t = pick(i, 12) * 6.999
    col = pal[t.astype(int)] * (.78 + .3 * z + .2 * fbm(P * .18, 3, 4))[:, None]
    col = cmix(col, pal[(t.astype(int) + 2) % 7], smooth(.1, .6, noise(P * .12, 8)) * .55)
    vein = smooth(-.16, .1, stamp(V, np.where(on, kind(i), 0), x / R, y / R) * R)
    L.paint(on * 1.0, col, 0, .6, 0, col * .06)
    L.paint(vein * on * .55 * L.calm, "#fbd98a")
    L.h = np.where(on, z * 3.2 + smooth(0, 1.2, D) * .5 - vein * .5 + noise(P * .12, 5) * .6, L.h)
    L.paint((1 - smooth(.05, .45, D)) * on * .8, "#2a0c04")
    L.h = L.h * mix(.3, 1, L.calm)
    L.paint(smooth(-2.9, -2.2, n), "#220b06", 0, .7, 0, "#000000")
    return L.number("#ffd9b4", .7, .36, 1.0, "#8a4c22", "#220b06", 1.0).out()


def reef_motifs():
    shell = Pen().poly((-.14, -.8), (.14, -.8), *[((.95 + .06 * np.cos(t * 22)) * np.cos(t) * .95, -.15 + (.95 + .06 * np.cos(t * 22)) * np.sin(t)) for t in np.linspace(-.25, np.pi + .25, 80)])
    for a in np.linspace(.15, np.pi - .15, 8):
        shell.line((.14 * np.cos(a), -.62), (.82 * np.cos(a), -.15 + .78 * np.sin(a)), w=.045, ink=0)
    star = Pen().poly(*[((.95 if k % 2 == 0 else .36) * np.sin(k * np.pi / 5), (.95 if k % 2 == 0 else .36) * np.cos(k * np.pi / 5)) for k in range(10)])
    for k in range(5):
        star.disc(.95 * np.sin(k * np.pi * .4) * .9, .95 * np.cos(k * np.pi * .4) * .9, .1)
    return [shell.sdf(), star.sdf()]


def coralreef(S, n, die):
    """Corals and shells in pink, orange and turquoise."""
    P = S.P
    b1, b2 = cells(warp(P, 7, .05, 2), 19, 5)[0], fbm(P * .02, 3, 6)
    L = Look(n, cmix("#0a5a78", "#22b8b8", np.clip(.5 + b2 * 1.3, 0, 1)), .3)
    net = (1 - smooth(.1, 2, b1)) ** 2 * L.calm
    L.paint(net * .6, "#a8fff0").light(net * .4, "#1f8a80")
    q = warp(P, 5, .05, 6)
    reg = noise(P * .028, 41)
    f = np.abs(noise(q * .19, 21))  # brain coral
    m1 = smooth(.2, .25, reg + .05 * noise(P * .2, 3)) * L.calm
    fold = smooth(0, .3, f)
    L.paint(m1, cmix("#7a1048", "#ff5c86", fold), 0, .6)
    L.h = mix(L.h, 1.5 + fold * 1.6, m1)
    b, c, r = cells(P, 5.6, 9)  # tube coral
    m2 = smooth(-.2, -.25, reg + .05 * noise(P * .2, 7)) * L.calm
    t = r / 2.6
    L.paint(m2, cmix(cmix("#5a2a9a", "#c9a0ff", np.clip(t, 0, 1)), "#220a44", smooth(.45, .25, t)), 0, .6)
    L.h = mix(L.h, 1.4 + 1.8 * np.exp(-((t - .65) / .28) ** 2), m2)
    v = vines(P, .05, 13, 8) + .06 * noise(P * .3, 4)  # branches in front
    m3 = (1 - smooth(.11, .15, v)) * L.calm
    L.paint((1 - smooth(.15, .23, v)) * L.calm * .6, "#0a2a3a")
    L.paint(m3, cmix("#ffe9d0", "#ff7a3c", smooth(.0, .13, v)), 0, .55)
    L.h = mix(L.h, 2.2 + 2 * (1 - np.clip(v / .14, 0, 1)), m3)
    s = 1.0 if big(S) else .7
    vv, k, i, x, y, free = place(S, n, reef_motifs(), 19 * s, 47, .34, .46, .85, 1.5, .8, 3.1)
    L.paint(np.exp(-(vv / .9) ** 2) * (vv < 0) * .7, "#0a2030")
    m = smooth(-.15, .2, vv)
    L.paint(m, np.where((k == 0)[:, None], cmix("#e8a890", "#fff6e6", np.clip(.5 + y * .6, 0, 1)), cmix("#f07a18", "#ffc24a", np.clip(vv * .5, 0, 1))), 0, .45)
    L.h = mix(L.h, 3 + np.clip(vv, 0, 2) * .8, m)
    return L.number("#fffaf0", 0, .35, 1.0, "#5a6a6a", "#04283a", .8).out()


def desertmirage(S, n, die):
    """Wind-rippled dunes under a hot evening sky."""
    P, (d, r, th) = S.P, center(S)
    x, y = d.T
    R = min(S.inr, 80)
    t = np.clip((y / R + .1) / 1.35, 0, 1)
    sky = np.where((t < .45)[:, None], cmix("#ffd27a", "#f4703a", t / .45), cmix("#f4703a", "#5a1f6a", np.clip((t - .45) / .55, 0, 1)))
    L = Look(n, sky, .4)
    L.emis = sky * .3
    sx, sy, sr = (-R * .58, R * .34, R * .2)
    sun = smooth(.3, -.3, np.hypot(x - sx, y - sy) - sr) * smooth(1.5, 2.5, -n)
    L.light(np.exp(-np.maximum(np.hypot(x - sx, y - sy) - sr, 0) / (R * .16)) * .4, "#ffb050")
    L.paint(sun, "#fff3c4", glow="#ffd880")
    band = np.abs(np.sin(y * .9 + noise(np.stack([x * .04, y * .1, S.face * 3.], 1), 3) * 2))
    L.paint(smooth(.9, 1, band) * smooth(.25, .5, t) * .25, "#ffe0b0")
    for k, (lv, am, lo, hi) in enumerate(((.12, .13, "#a8482a", "#f2a054"), (-.22, .2, "#8a3a1c", "#f0b060"), (-.62, .2, "#7a3014", "#f8c67c"))):
        f = np.stack([x / R * (1.0 + k * .2) + k * 5.3, 0 * x, S.face * 7.1 + k], 1)
        rg = noise(f, 6 + k)
        top = R * (lv + am * rg * 1.6)
        dep = top - y
        m = smooth(-.25, .25, dep)
        rip = np.sin(dep * (2.6 if big(S) else 3.6) + 2.2 * noise(np.stack([x * .06, y * .06, S.face * 2. + k], 1), 12) + x * .12)
        lit = np.clip(.62 + .5 * rg + rip * .09 - smooth(0, R * .5, dep) * .4, 0, 1)
        L.paint(m, cmix(lo, hi, lit), 0, .8, 0, cmix(lo, hi, lit) * .06)
        L.h = mix(L.h, .8 + k * .9 + rip * .14 * mix(.3, 1, L.calm), m)
        L.paint(np.exp(-((dep - .5) / .6) ** 2) * .6 * mix(.3, 1, L.calm), "#ffe2a4")
    return L.number("#3c0f24", 0, .45, -.7, None, "#ffe9c0").out()


# ---------------------------------------------------------------- classics
BASIC = {  # body, numbers: the colours of the dice in the first boxes, one per die type
    "d4": ("#efb00c", "#15120c"), "d6": ("#ea3a12", "#fbf6ea"), "d8": ("#07754a", "#fbf6ea"), "d10": ("#4b1a5c", "#fbf6ea"),
    "d100": ("#17171d", "#fbf6ea"), "d12": ("#1272cc", "#fbf6ea"), "d20": ("#f1e7d0", "#15141a"),
    "d2": ("#a3121f", "#fbf6ea"), "df": ("#8b9097", "#15141a")}


def basic(S, n, die):
    """Plain plastic with painted, engraved numbers."""
    P = S.P
    body, ink = BASIC[die]
    g = fbm(P * .05, 3, 4)
    L = Look(n, np.clip(rgb(body) * (1 + g * .05)[:, None], 0, 1), np.clip(.36 + g * .06, 0, 1), h=noise(P * .035, 9) * .12)
    L.emis = L.base * .03  # a little light inside the plastic
    worn = smooth(.42, .6, noise(P * .9, 12) + .25 * noise(P * .2, 5)) * .35  # the paint does not cover perfectly
    L.number(ink, 0, .5, -.9)
    L.base = cmix(L.base, body, worn * smooth(-.3, .3, n))
    return L.out()


CIN = "cinzel-latin-800-normal"
MAR = "marcellus-latin-400-normal"
gloss = clear(.3, .32)
shimmer = lambda f: {"KHR_materials_iridescence": dict(iridescenceFactor=f, iridescenceIor=1.4, iridescenceThicknessMaximum=480)}
CONCEPTS = {
    "sunforged": dict(fn=sunforged, font=CIN, scale=.88, animated=True, ext=strength(1.2)),
    "hourglass": dict(fn=hourglass, font="alegreya" + _, animated=True, ext=gloss),
    "spellbook": dict(fn=spellbook, font="almendra" + _),
    "feywilddusk": dict(fn=feywilddusk, font="alegreya" + _, animated=True, ext=strength(1.3)),
    "hexfire": dict(fn=hexfire, font="almendra" + _, animated=True, ext=strength(1.3)),
    "wildsurge": dict(fn=wildsurge, font="alegreya" + _, animated=True, ext=gloss),
    "eclipse": dict(fn=eclipse, font="cinzel" + _, scale=.82, animated=True, ext=strength(1.3)),
    "mimic": dict(fn=mimic, font="almendra" + _, scale=.95),
    "whitedragon": dict(fn=whitedragon, font="almendra" + _, animated=True),
    "blackdragon": dict(fn=dragon("#040506", "#30383a", "#050802", "#e2e8c0", "#b8f000", num_metal=0), font="almendra" + _, animated=True, ext={**gloss, **strength(2.2)}),
    "kraken": dict(fn=kraken, font="almendra" + _, scale=.95, ext=gloss),
    "spiderqueen": dict(fn=spiderqueen, font="almendra" + _, ext=gloss),
    "phoenix": dict(fn=phoenix, font="almendra" + _, animated=True),
    "owlbear": dict(fn=owlbear, font="almendra" + _, scale=1.05),
    "swarm": dict(fn=swarm, font="almendra" + _, ext=shimmer(.6)),
    "lapis": dict(fn=lapis, font="cinzel" + _, scale=.88, ext=gloss),
    "bloodstone": dict(fn=bloodstone, font=CIN, scale=.92, ext=gloss),
    "fossilbed": dict(fn=fossilbed, font="crimson-text" + _, scale=1.03),
    "mosaic": dict(fn=mosaic, font="alegreya" + _, ext=gloss),
    "delft": dict(fn=delft, font="crimson-text" + _, scale=1.0, ext=gloss),
    "dragonhoard": dict(fn=dragonhoard, font=CIN, scale=.95),
    "taverntable": dict(fn=taverntable, font="almendra" + _),
    "tapestry": dict(fn=tapestry, font="almendra" + _),
    "vault": dict(fn=vault, font=CIN, scale=.9),
    "scrimshaw": dict(fn=scrimshaw, font="crimson-text" + _, scale=1.0, ext=gloss),
    "alchemist": dict(fn=alchemist, font="alegreya" + _, animated=True, ext={**gloss, **strength(1.15)}),
    "mycelium": dict(fn=mycelium, font="almendra" + _, animated=True, ext=strength(1.3)),
    "autumncourt": dict(fn=autumncourt, font="almendra" + _),
    "coralreef": dict(fn=coralreef, font="alegreya" + _, ext=gloss),
    "desertmirage": dict(fn=desertmirage, font="alegreya" + _),
    "basic": dict(fn=basic, font="engraved", scale=1.14, soft=1.5),
}
for c in CONCEPTS.values():
    c.setdefault("scale", 1.0)
    c.setdefault("emissive", [1, 1, 1])
