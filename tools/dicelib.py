"""Geometry, noise, lettering and glTF helpers for build_dice.py."""
import io, itertools, json, os, struct
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
WORK, SIZE, PAD = 2048, 1024, 14  # working and final atlas size, tile padding (working pixels)
F = np.float32
RADIUS = dict(d2=5.0, d4=7.0, d6=7.5, d8=6.0, d10=5.0, d12=5.0, d20=4.5)  # edge rounding
norm = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
mix = lambda a, b, t: a + (b - a) * t


def rgb(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)], F)


def cmix(a, b, t):
    a = rgb(a) if isinstance(a, str) else a
    b = rgb(b) if isinstance(b, str) else b
    return a + (b - a) * np.asarray(t)[..., None]


# ---------------------------------------------------------------- geometry
class Face:
    pass


def load_faces(shape, soft=1.0):
    """Faces of a shape: outline in a local (right, up) frame that matches Dice So Nice's label orientation."""
    raw = json.load(open(os.path.join(HERE, "faces.json")))[shape]
    r = RADIUS[shape] * soft
    N = norm(np.array([f["n"] for f in raw], float))
    if shape == "d2":
        faces = []
        for f, n in zip(raw, N):
            q = Face()
            q.value, q.n, q.d, q.up = f["value"], n, r, norm(np.array(f["up"], float))
            q.right = np.cross(q.up, n)
            a = np.linspace(0, 2 * np.pi, 96, endpoint=False)
            q.sharp = np.stack([np.cos(a), np.sin(a)], 1) * 90.0
            q.core = q.sharp * (90 - r) / 90
            q.circle, q.center, q.nbr = True, np.zeros(2), None
            faces.append(q)
        return faces, r
    d = float(np.mean([f["d"] for f in raw]))
    V = []
    for t in itertools.combinations(range(len(N)), 3):
        A = N[list(t)]
        if abs(np.linalg.det(A)) < 1e-3:
            continue
        v = np.linalg.solve(A, np.full(3, d))
        if (N @ v).max() < d + 0.6 and not any(np.linalg.norm(v - w) < 4 for w in V):
            V.append(v)
    V = np.array(V)
    faces = []
    for f, n in zip(raw, N):
        q = Face()
        q.value, q.n, q.d = f["value"], n, d
        up = np.array(f["up"], float)
        q.up = norm(up - n * (up @ n))
        q.right = np.cross(q.up, n)
        on = [i for i in range(len(V)) if abs(V[i] @ n - d) < 0.9]
        p = np.stack([V[on] @ q.right, V[on] @ q.up], 1)
        o = np.argsort(np.arctan2(*(p - p.mean(0)).T[::-1]))
        on, q.sharp = [on[i] for i in o], p[o]
        q.core = q.sharp * (d - r) / d
        q.circle = False
        q.nbr, q.vdir = [], []
        for i, a in enumerate(on):
            b = on[(i + 1) % len(on)]
            q.nbr.append(next(m for m in N if abs(V[a] @ m - d) < .9 and abs(V[b] @ m - d) < .9 and m @ n < .999))
            q.vdir.append(norm(sum(m for m in N if abs(V[a] @ m - d) < .9)))
        q.verts = V[on]
        # centre of the largest circle inside the face
        g = np.stack(np.meshgrid(np.linspace(*q.sharp[:, 0][[q.sharp[:, 0].argmin(), q.sharp[:, 0].argmax()]], 120),
                                 np.linspace(*q.sharp[:, 1][[q.sharp[:, 1].argmin(), q.sharp[:, 1].argmax()]], 120)), -1).reshape(-1, 2)
        e = np.min([_edge(g, q.sharp[i], q.sharp[(i + 1) % len(on)]) for i in range(len(on))], 0)
        q.inr = e.max()
        q.center = g[e > e.max() - .4].mean(0)
        faces.append(q)
    return faces, r


def _edge(p, a, b):
    """Signed distance to the line a->b, positive inside a counter-clockwise polygon."""
    t = (b - a) / np.hypot(*(b - a))
    return (p[..., 1] - a[1]) * t[0] - (p[..., 0] - a[0]) * t[1]


def _closest(p, poly):
    """Closest point inside the polygon."""
    best, bd = None, None
    inside = np.ones(len(p), bool)
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ab = b - a
        t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
        c = a + t[:, None] * ab
        dd = np.sum((p - c) ** 2, 1)
        if best is None:
            best, bd = c, dd
        else:
            m = dd < bd
            best = np.where(m[:, None], c, best)
            bd = np.where(m, dd, bd)
        inside &= _edge(p, a, b) >= 0
    return np.where(inside[:, None], p, best)


def layout(faces, r):
    """Place every face in a grid on the texture. Returns pixels per unit (working size)."""
    ext = []
    for f in faces:
        reach = r * 1.6 if f.circle else r * .9
        lo, hi = f.core.min(0) - reach, f.core.max(0) + reach
        ext.append((lo, hi))
    w = max(h[0] - l[0] for l, h in ext)
    h = max(h[1] - l[1] for l, h in ext)
    best = max(((min((WORK / c - 2 * PAD) / w, (WORK / rows - 2 * PAD) / h), c, rows)
                for c in range(1, 9) for rows in [int(np.ceil(len(faces) / c))]))
    s, c, rows = best
    for i, (f, (lo, hi)) in enumerate(zip(faces, ext)):
        cx, cy = (i % c + .5) * WORK / c, (i // c + .5) * WORK / rows
        f.origin = np.array([cx, cy]) - s * np.array([(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2])
        f.box = (int(i % c * WORK / c), int(i // c * WORK / rows), int((i % c + 1) * WORK / c), int((i // c + 1) * WORK / rows))
    return s


class Surface:
    """All texels of a die: position P, normal N, face-local xy, distance e to the (rounded) edge."""

    def __init__(self, shape, soft=1.0):
        self.shape = shape
        self.faces, self.r = faces, r = load_faces(shape, soft)
        self.s = s = layout(faces, r)
        cols = {k: [] for k in ("idx", "P", "N", "xy", "e", "u", "corner", "face")}
        for fi, f in enumerate(faces):
            x0, y0, x1, y1 = f.box
            X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
            p = np.stack([(X.ravel() - f.origin[0]) / s, -(Y.ravel() - f.origin[1]) / s], 1)
            q = p * np.minimum(1, (90 - r) / np.maximum(np.hypot(*p.T), 1e-6))[:, None] if f.circle else _closest(p, f.core)
            o = p - q
            lo = np.hypot(*o.T)
            keep = lo < r * 1.75 + PAD / s if f.circle else lo < r * 1.1 + PAD / s
            p, q, o, lo = p[keep], q[keep], o[keep], lo[keep]
            th = lo / r
            od = o / np.maximum(lo, 1e-9)[:, None]
            D = np.cos(th)[:, None] * f.n + np.sin(th)[:, None] * (od[:, :1] * f.right + od[:, 1:] * f.up)
            P = f.n * (f.d - r) + q[:, :1] * f.right + q[:, 1:] * f.up + r * D
            if f.circle:
                rad = np.hypot(*p.T)
                e = r * np.pi / 2 + (90 - r) - rad
                u = np.arctan2(p[:, 1], p[:, 0]) * 90
                corner = np.full(len(p), 1e3)
            else:
                e, u = np.full(len(p), 1e3), np.zeros(len(p))
                for i, m in enumerate(f.nbr):
                    a, b = f.core[i], f.core[(i + 1) % len(f.core)]
                    ej = r * (np.arccos(np.clip(D @ m, -1, 1)) - np.arccos(np.clip(D @ f.n, -1, 1))) / 2 + np.maximum(_edge(q, a, b), 0)
                    t = (b - a) / np.hypot(*(b - a))
                    uj = (p - (a + b) / 2) @ t
                    k = ej < e
                    e, u = np.where(k, ej, e), np.where(k, uj, u)
                corner = np.min([np.hypot(*(p - c).T) for c in f.sharp], 0)
            idx = (Y.ravel()[keep].astype(int) * WORK + X.ravel()[keep].astype(int))
            for k, v in dict(idx=idx, P=P, N=D, xy=p, e=e, u=u, corner=corner, face=np.full(len(p), fi)).items():
                cols[k].append(v)
        for k, v in cols.items():
            v = np.concatenate(v)
            setattr(self, k, v if k in ("idx", "face") else v.astype(F))
        self.inr = 80.0 if shape == "d2" else faces[0].inr
        self.halfedge = 1e3 if shape == "d2" else min(np.hypot(*(faces[0].sharp[i] - faces[0].sharp[i - 1])) for i in range(len(faces[0].sharp))) / 2

    def image(self, v, fill=0.0):
        im = np.full((WORK * WORK,) + v.shape[1:], fill, F)
        im[self.idx] = v
        return im.reshape((WORK, WORK) + v.shape[1:])

    def blur(self, v, units):
        m = getattr(self, "_mask", None)
        if m is None:
            m = self._mask = self.image(np.ones(len(self.idx), F))
        a = ndimage.gaussian_filter(self.image(v), units * self.s)
        b = ndimage.gaussian_filter(m, units * self.s)
        return (a / np.maximum(b, 1e-4)).ravel()[self.idx]


# ---------------------------------------------------------------- noise
_rng = np.random.default_rng(7)
_perm = np.tile(_rng.permutation(256), 3).astype(np.int32)
_grad = norm(_rng.normal(size=(256, 3))).astype(F)


def noise(p, seed=0):
    """3D gradient noise, about -1..1."""
    p = p + seed * 17.31
    i = np.floor(p).astype(np.int32)
    f = (p - i).astype(F)
    i &= 255
    w = f * f * f * (f * (f * 6 - 15) + 10)
    r = 0
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        h = _perm[_perm[_perm[i[:, 0] + dx] + i[:, 1] + dy] + i[:, 2] + dz]
        g = _grad[h]
        v = g[:, 0] * (f[:, 0] - dx) + g[:, 1] * (f[:, 1] - dy) + g[:, 2] * (f[:, 2] - dz)
        r = r + v * (w[:, 0] if dx else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1]) * (w[:, 2] if dz else 1 - w[:, 2])
    return r * 1.6


def fbm(p, octaves=4, seed=0, gain=.5):
    a, t, r = 1.0, 0.0, 0.0
    for o in range(octaves):
        r = r + a * noise(p * 2.03 ** o, seed + o * 3)
        t += a
        a *= gain
    return r / t


def warp(p, amount, freq, seed=0):
    return p + amount * np.stack([noise(p * freq, seed + k * 5 + 1) for k in range(3)], 1)


def cells(p, spacing, seed=0, jitter=.85):
    """Voronoi cells: distance to the cell border and the id of the cell, in the units of p."""
    rng = np.random.default_rng(seed)
    n = int(np.ceil(125 / spacing)) + 1
    g = np.stack(np.meshgrid(*[np.arange(-n, n + 1)] * 3), -1).reshape(-1, 3) * spacing
    g = (g + rng.uniform(-.5, .5, g.shape) * jitter * spacing)
    g = g[np.linalg.norm(g, axis=1) < 130]
    d, i = cKDTree(g).query(p, k=2, workers=2)
    a, b = g[i[:, 0]], g[i[:, 1]]
    border = np.abs(np.einsum("ij,ij->i", p - (a + b) / 2, norm(b - a)))
    return border.astype(F), i[:, 0], d[:, 0].astype(F)


# ---------------------------------------------------------------- lettering
def _font(name, px, _c={}):
    k = (name, px)
    if k not in _c:
        from fontTools.ttLib import TTFont
        t = TTFont(os.path.join(HERE, "fonts", name + ".woff2"))
        t.flavor = None
        b = io.BytesIO()
        t.save(b)
        b.seek(0)
        _c[k] = ImageFont.truetype(b, px)
    return _c[k]


def _digits():
    """Plain figures as if cut with a round tool: strokes in a box of height 1 and a width of about 0.6, y up."""
    def arc(cx, cy, rx, ry, a, b):
        t = np.radians(np.linspace(a, b, 60))
        return [(cx + rx * np.cos(v), cy + ry * np.sin(v)) for v in t]

    t = np.linspace(0, 1, 40)
    stem = [((1 - v) ** 2 * .47 + 2 * v * (1 - v) * .03, (1 - v) ** 2 + 2 * v * (1 - v) * .8 + v * v * .31) for v in t]
    six = [arc(.3, .31, .3, .31, 0, 360), stem]
    return {
        "0": [arc(.3, .5, .3, .5, 0, 360)], "1": [[(0, .77), (.25, 1), (.25, 0)]],
        "2": [arc(.3, .71, .29, .29, 165, -38) + [(0, 0), (.6, 0)]],
        "3": [arc(.28, .76, .26, .24, 150, -90) + arc(.28, .26, .31, .26, 90, -150)],
        "4": [[(.45, 0), (.45, 1), (0, .3), (.63, .3)]],
        "5": [[(.55, 1), (.1, 1)] + arc(.28, .32, .31, .32, 135, -145)],
        "6": six, "7": [[(0, 1), (.58, 1), (.18, 0)]],
        "8": [arc(.3, .76, .25, .24, 0, 360), arc(.3, .26, .3, .26, 0, 360)],
        "9": [[(.6 - x, 1 - y) for x, y in s] for s in six]}


def engraved_sdf(text, mark=None):
    """Like text_sdf, with the figures of _digits. mark: "dot" or "line" for 6 and 9."""
    M, H, T = 160, 360, 66  # margin, height of the strokes, width of the strokes
    D, x, strokes = _digits(), 0, []
    for ch in text:
        strokes += [[(x + a, b) for a, b in s] for s in D[ch]]
        x += max(a for s in D[ch] for a, b in s) + .3
    w, h = int((x - .3) * H) + T, H + T
    im = Image.new("L", (w + 2 * M, h + 2 * M), 0)
    dr = ImageDraw.Draw(im)

    def draw(pts):
        dr.line(pts, fill=255, width=T, joint="curve")
        for a, b in pts:
            dr.ellipse((a - T / 2, b - T / 2, a + T / 2, b + T / 2), fill=255)

    for s in strokes:
        draw([(M + T / 2 + a * H, M + T / 2 + (1 - b) * H) for a, b in s])
    if mark == "line":
        draw([(M + w * .2, M + h + 55), (M + w * .8, M + h + 55)])
    elif mark == "dot":
        draw([(M + w + 42, M + h - T / 2)] * 2)
    a = np.asarray(im) > 127
    return (ndimage.distance_transform_edt(a) - ndimage.distance_transform_edt(~a)).astype(F), h, w, M


def text_sdf(text, font, underline=False):
    """Signed distance field of a label (positive inside). Returns the field, ink height and width in pixels."""
    if font == "engraved":
        return engraved_sdf(text, underline)
    M = 160
    f = _font(font, 420)
    x0, y0, x1, y1 = f.getbbox(text)
    ref = f.getbbox("0")
    h = ref[3] - ref[1]
    w = x1 - x0
    extra = 95 if underline else 0
    im = Image.new("L", (w + 2 * M, h + 2 * M + extra), 0)
    dr = ImageDraw.Draw(im)
    dr.text((M - x0, M - ref[1]), text, font=f, fill=255)
    if underline:
        dr.rectangle((M + w * .1, M + h + 52, M + w * .9, M + h + 88), fill=255)
    a = np.asarray(im) > 127
    sdf = ndimage.distance_transform_edt(a) - ndimage.distance_transform_edt(~a)
    return sdf.astype(F), h, w, M


# per shape: figure height, maximum width, vertical shift (units)
LETTER = dict(d2=(74, 90, 0), d4=(27, 30, 0), d6=(50, 60, 0), d8=(37, 44, -1), d10=(35, 38, 0), d100=(29, 42, 0),
              d12=(39, 45, 0), d20=(31, 35, -1.5))


def labels(die):
    if die == "d10":
        return lambda v: str(v % 10)
    if die == "d100":
        return lambda v: f"{v % 10}0"
    return str


FUDGE = ["-", "", "+"]  # d6 faces 1 to 3, again on 4 to 6: Dice So Nice turns the face 1, 2 or 3 up for -1, 0 or +1


def fudge_sdf(surf, font, scale=1.0):
    """Like numeral_sdf, for the signs of a fudge die. Drawn here because not every font has a minus sign."""
    out = np.full(len(surf.idx), -60.0, F)
    L, T, R = 23 * scale, 3.8 if "marcellus" in font else 5.2, 1.2  # half length, half width, corner radius
    # straight bars on purpose: with wider ends, the plus looks like an Iron Cross

    def bar(a, b):
        d = np.stack([np.abs(a) - L + R, np.abs(b) - T + R], 1)
        return R - (np.hypot(*np.maximum(d, 0).T) + np.minimum(d.max(1), 0))

    for fi, f in enumerate(surf.faces):
        sign = FUDGE[(f.value - 1) % 3]
        if not sign:
            continue
        m = surf.face == fi
        x, y = (surf.xy[m] - f.center).T
        out[m] = bar(x, y) if sign == "-" else np.maximum(bar(x, y), bar(y, x))
    return out


def numeral_sdf(surf, die, font, scale=1.0):
    """Distance to the numerals for every texel, in units, positive inside."""
    if die == "df":
        return fudge_sdf(surf, font, scale)
    out = np.full(len(surf.idx), -60.0, F)
    H, W, dy = LETTER[die]
    H, W = H * scale, W * scale
    text = labels(die)
    for fi, f in enumerate(surf.faces):
        sel = np.nonzero(surf.face == fi)[0]
        p = surf.xy[sel]
        marks = []
        if die == "d4":
            for c, v3 in zip(f.sharp, f.verts):
                opp = min(surf.faces, key=lambda o: o.n @ v3)  # the corner shows the value of the face opposite to it
                up = c / np.hypot(*c)
                marks.append((str(opp.value), c * .47, up))
        else:
            marks.append((text(f.value), f.center + [0, dy], np.array([0., 1.])))
        for t, c, up in marks:
            mark = t in ("6", "9") and die in ("d10", "d12", "d20")
            if font == "engraved" and t in ("6", "9"):
                mark = {"d10": "line", "d8": "dot", "d12": "dot", "d20": "dot"}.get(die)
            sdf, h, w, M = text_sdf(t, font, mark)
            k = min(H / h, W / w)
            right = np.array([up[1], -up[0]])
            q = p - c
            x, y = (q @ right) / k + sdf.shape[1] / 2, -(q @ up) / k + M + h / 2
            v = ndimage.map_coordinates(sdf, [y, x], order=1, mode="nearest")
            over = np.hypot(x - np.clip(x, 0, sdf.shape[1] - 1), y - np.clip(y, 0, sdf.shape[0] - 1))
            out[sel] = np.maximum(out[sel], (v - over) * k)
    return out


# ---------------------------------------------------------------- mesh + glb
def mesh(surf, K):
    P, N, UV, I = [], [], [], []
    r = surf.r
    for f in surf.faces:
        base = {}

        def vert(c, D):
            key = (round(c[0], 3), round(c[1], 3), *np.round(D, 4))
            if key in base:
                return base[key]
            co = np.clip(D @ f.n, -1, 1)
            th = np.arccos(co)
            t = np.array([D @ f.right, D @ f.up])
            t = t / np.hypot(*t) if th > 1e-6 else np.zeros(2)
            p2 = c + r * th * t
            P.append(f.n * (f.d - r) + c[0] * f.right + c[1] * f.up + r * D)
            N.append(D)
            UV.append((f.origin + surf.s * np.array([p2[0], -p2[1]])) / WORK)
            base[key] = len(P) - 1
            return base[key]

        def tri(a, b, c):
            if len({a, b, c}) == 3:
                I.append((a, b, c))

        n = len(f.core)
        mid = []
        for i in range(n):
            if f.circle:
                a = (i + .5) * 2 * np.pi / n
                mid.append(None)
            else:
                mid.append(norm(f.n + f.nbr[i]))
        ctr = vert(np.zeros(2) if f.circle else f.core.mean(0), f.n)
        for i in range(n):
            a, b = f.core[i], f.core[(i + 1) % n]
            tri(ctr, vert(a, f.n), vert(b, f.n))
            if f.circle:
                ra, rb = (norm(c[0] * f.right + c[1] * f.up) for c in (a, b))
                for k in range(K):
                    t0, t1 = k / K * np.pi / 2, (k + 1) / K * np.pi / 2
                    d = lambda t, o: np.cos(t) * f.n + np.sin(t) * o
                    q = [vert(a, d(t0, ra)), vert(a, d(t1, ra)), vert(b, d(t1, rb)), vert(b, d(t0, rb))]
                    tri(q[0], q[1], q[2])
                    tri(q[0], q[2], q[3])
                continue
            m = mid[i]
            for k in range(K):
                d0, d1 = norm(mix(f.n, m, k / K)), norm(mix(f.n, m, (k + 1) / K))
                q = [vert(a, d0), vert(a, d1), vert(b, d1), vert(b, d0)]
                tri(q[0], q[1], q[2])
                tri(q[0], q[2], q[3])
            mp, v = mid[i - 1], f.vdir[i]  # corner: between the previous and this edge
            D = lambda s, t: norm((1 - s) * ((1 - t) * f.n + t * m) + s * ((1 - t) * mp + t * v))
            for s in range(K):
                for t in range(K):
                    q = [vert(a, D(x / K, y / K)) for x, y in ((s, t), (s + 1, t), (s + 1, t + 1), (s, t + 1))]
                    tri(q[0], q[1], q[2])
                    tri(q[0], q[2], q[3])
    return np.array(P, F), np.array(N, F), np.array(UV, F), np.array(I, np.uint16)


def downsample(im):
    return im.reshape(SIZE, 2, SIZE, 2, -1).mean((1, 3))


def webp(im, quality):
    b = io.BytesIO()
    Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8), "RGB").save(b, "WEBP", quality=quality, method=6)
    return b.getvalue()


def fill_gaps(im, surf):
    """Spread the edge colours into the unused texture area so mipmaps do not bleed."""
    if not hasattr(surf, "_near"):
        m = np.zeros(WORK * WORK, bool)
        m[surf.idx] = True
        surf._near = ndimage.distance_transform_edt(~m.reshape(WORK, WORK), return_distances=False, return_indices=True)
    return im[tuple(surf._near)]


def write_glb(path, name, surf, maps, material, animated, K):
    """maps: base, h, metal, rough, emis. Bakes occlusion and normals, and writes one self-contained file."""
    s = surf.s
    h = maps["h"]
    cavity = np.clip((surf.blur(h, 2.2) - h) * .55 + (surf.blur(h, .8) - h) * .5, -.25, .7)
    occ = 1 - np.clip(cavity, 0, .7)
    H = fill_gaps(surf.image(h), surf)
    gy, gx = np.gradient(H * s)
    n = norm(np.stack([-gx, gy, np.ones_like(gx)], -1))
    n = norm(downsample(n))
    img = lambda v: downsample(fill_gaps(surf.image(v.astype(F)), surf))
    base = img(maps["base"] * (1 - .55 * np.clip(cavity, 0, 1) + .25 * np.clip(-cavity, 0, 1))[:, None])
    orm = img(np.stack([occ, maps["rough"], maps["metal"]], 1))
    images = [webp(base, 90), webp(n * .5 + .5, 93), webp(orm, 86), webp(img(maps["emis"]), 86)]
    P, N, UV, I = mesh(surf, K)
    blobs, views, off = [], [], 0

    def add(b, target=None):
        nonlocal off
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(b)}
        if target:
            v["target"] = target
        b = b + b"\0" * (-len(b) % 4)
        blobs.append(b)
        off += len(b)
        views.append(v)
        return len(views) - 1

    acc = [dict(bufferView=add(P.tobytes(), 34962), componentType=5126, count=len(P), type="VEC3", min=P.min(0).tolist(), max=P.max(0).tolist()),
           dict(bufferView=add(N.tobytes(), 34962), componentType=5126, count=len(N), type="VEC3"),
           dict(bufferView=add(UV.tobytes(), 34962), componentType=5126, count=len(UV), type="VEC2"),
           dict(bufferView=add(I.tobytes(), 34963), componentType=5123, count=I.size, type="SCALAR")]
    ext = dict(material.get("ext", {}))
    used = ["EXT_texture_webp"] + sorted(ext)
    mat = dict(name=name, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicRoughnessTexture=dict(index=2)),
               normalTexture=dict(index=1), occlusionTexture=dict(index=2), emissiveTexture=dict(index=3),
               emissiveFactor=material.get("emissive", [0, 0, 0]))
    if ext:
        mat["extensions"] = ext
    nodes = [dict(mesh=0, name=name)]
    g = dict(asset=dict(version="2.0", generator="niks-dice build_dice.py", copyright="nikolai.sw"), scene=0, scenes=[dict(nodes=[0])],
             nodes=nodes, meshes=[dict(name=name, primitives=[dict(attributes=dict(POSITION=0, NORMAL=1, TEXCOORD_0=2), indices=3, material=0)])],
             materials=[mat], samplers=[dict(magFilter=9729, minFilter=9987)])
    if animated:
        # Dice So Nice only keeps rendering dice that have an animation: an empty, motionless child node is enough
        t = np.array([0, 1], F)
        z = np.zeros((2, 3), F)
        acc += [dict(bufferView=add(t.tobytes()), componentType=5126, count=2, type="SCALAR", min=[0], max=[1]),
                dict(bufferView=add(z.tobytes()), componentType=5126, count=2, type="VEC3")]
        nodes[0]["children"] = [1]
        nodes.append(dict(name=name + "_ticker"))
        g["animations"] = [dict(name="idle", samplers=[dict(input=4, output=5, interpolation="LINEAR")],
                                channels=[dict(sampler=0, target=dict(node=1, path="translation"))])]
    g["images"] = [dict(mimeType="image/webp", bufferView=add(b)) for b in images]
    g["textures"] = [dict(sampler=0, extensions=dict(EXT_texture_webp=dict(source=i))) for i in range(4)]
    g.update(extensionsUsed=used, extensionsRequired=["EXT_texture_webp"], accessors=acc, bufferViews=views, buffers=[dict(byteLength=off)])
    j = json.dumps(g, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    b = b"".join(blobs)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(b)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(b), b"BIN\0") + b)
    return len(I), sum(map(len, images))


# ---------------------------------------------------------------- shared by the sets
def rim(e, a, b, soft=.5):
    """1 between the distances a and b from the edge."""
    return smooth(a - soft, a + soft, e) * (1 - smooth(b - soft, b + soft, e))


GLYPHS = [  # invented angular signs, as strokes in a unit square
    [(.5, 0, .5, 1), (.5, .5, .95, .85), (.5, .5, .95, .15)], [(.15, 0, .15, 1), (.85, 0, .85, 1), (.15, .35, .85, .65)],
    [(.15, 0, .15, 1), (.15, 1, .85, 1), (.85, 1, .85, .45), (.85, .45, .15, .45)], [(.2, 0, .2, 1), (.2, 1, .85, .7), (.2, .55, .85, .25)],
    [(.5, 0, .1, .5), (.1, .5, .5, 1), (.5, 1, .9, .5), (.9, .5, .5, 0)], [(.15, 0, .85, 1), (.85, 0, .15, 1)],
    [(.1, 1, .9, 1), (.5, 1, .5, 0), (.2, .45, .8, .45)], [(.15, 0, .15, 1), (.15, .5, .8, 1), (.8, 1, .8, 0)],
    [(.5, 0, .5, 1), (.1, .7, .9, .7), (.1, .3, .9, .3)], [(.1, 0, .5, .9), (.5, .9, .9, 0), (.3, .4, .7, .4)]]


def glyph_band(u, v, width, height, seed):
    """Distance to a row of glyphs; u runs along the edge, v from 0 to height across it."""
    pitch = width * 1.45
    k = np.floor(u / pitch + .5)
    x, y = (u - k * pitch) / width + .5, v / height
    pick = ((np.abs(k) * 7 + (k < 0) * 3 + seed * 5) % len(GLYPHS)).astype(int)
    d = np.full(len(u), 1e3, F)
    for g, strokes in enumerate(GLYPHS):
        m = pick == g
        if not m.any():
            continue
        p = np.stack([x[m] * width, y[m] * height], 1)
        best = np.full(len(p), 1e3)
        for x0, y0, x1, y1 in strokes:
            a, b = np.array([x0 * width, y0 * height]), np.array([x1 * width, y1 * height])
            t = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
            best = np.minimum(best, np.hypot(*(p - a - t[:, None] * (b - a)).T))
        d[m] = best
    return d, np.abs(k) * pitch + width / 2


clear = lambda f, r: {"KHR_materials_clearcoat": dict(clearcoatFactor=f, clearcoatRoughnessFactor=r)}
strength = lambda s: {"KHR_materials_emissive_strength": dict(emissiveStrength=s)}
