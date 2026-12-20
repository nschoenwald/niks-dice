#!/usr/bin/env python3
"""Builds the dice models of niks-dice: one .glb per die, everything procedural.

    python build_dice.py <output folder> [--sets a,b | --sets candidates] [--dice d6,d20] [--jobs 4]
"""
import argparse, os, time
from multiprocessing import Pool
import numpy as np
from candidates import CANDIDATES
from concepts import CONCEPTS
from dicelib import *

DICE = ["d2", "d4", "d6", "d8", "d10", "d100", "d12", "d20", "df"]
SHAPE = dict(d100="d10", df="d6")  # dice that use the shape of another die


# Every set returns colour, height (units), metalness, roughness and glow for all texels.

def wormhollow(S, n, die):
    """Old bone, riddled with worm tunnels that glow a sickly green."""
    P = S.P
    q = warp(P, 10, .03, 3)
    # two zero surfaces of noise cross in winding lines: the tunnels
    t = np.minimum(np.abs(noise(q * .036, 11)) + .9 * np.abs(noise(q * .036, 47)), np.abs(noise(q * .043, 83)) + .9 * np.abs(noise(q * .043, 29)))
    size = .082 + .03 * noise(P * .05, 5)
    keep = smooth(3.0, 7.0, -n)  # no tunnels through the numerals
    tunnel = (1 - smooth(size * .55, size * 1.5, t)) * keep
    core = (1 - smooth(size * .1, size * 1.0, t)) * keep
    b, _, _ = cells(P, 17, 4)
    holes_d = cells(P, 23, 9)[2]
    hole = (1 - smooth(2.0, 3.0, holes_d)) * keep
    tunnel, core = np.maximum(tunnel, hole), np.maximum(core, 1 - smooth(.6, 2.4, holes_d)) * keep
    grain = fbm(P * [.05, .30, .05], 4, 21)
    pores = smooth(.42, .62, noise(P * .55, 31)) * smooth(-.1, .3, fbm(P * .04, 2, 8))
    stain = smooth(-.25, .55, fbm(P * .022, 4, 13))
    crack = (1 - smooth(.10, .42, b + .9 * np.abs(noise(P * .12, 2)))) * keep * smooth(.0, .3, noise(P * .03, 61))
    base = cmix("#e9dcb8", "#b08a55", stain * .75)
    base = cmix(base, "#f4ecd2", smooth(.1, .7, grain) * .5)
    base = cmix(base, "#7d5c35", np.clip(smooth(.15, .7, -grain) * .45 + (1 - smooth(1, 9, S.e)) * .35, 0, 1))
    base = cmix(base, "#4a3320", np.maximum(pores * .7, crack * .85))
    base = cmix(base, "#5d5a2a", (1 - smooth(size * 1.1, size * 2.6, t)) * keep * .5)
    base = cmix(base, "#161a08", tunnel)
    ink = smooth(-.35, .35, n)
    base = cmix(base, "#140c06", ink)
    h = grain * .28 - pores * .5 - crack * .7 - tunnel * 2.6 - 1.5 * smooth(-.7, 1.0, n)
    rough = .52 + .2 * stain + .25 * tunnel + .2 * ink
    glow = core ** 1.5 * (.55 + .45 * noise(P * .06, 77))
    emis = cmix("#000000", "#8dff2a", np.clip(glow * 1.9, 0, 1)) + cmix("#000000", "#6fd41c", np.exp(-((n + .1) / .55) ** 2) * .5)
    return base, h, np.zeros_like(n), rough, emis


def emberheart(S, n, die):
    """Cracked volcanic rock with molten veins and numerals."""
    P = S.P
    q = warp(P, 7, .045, 2)
    b1, c1, _ = cells(q, 27, 3)
    b2, c2, _ = cells(q, 11.5, 6)
    keep = smooth(1.5, 5.0, -n)
    heat = np.clip(.62 + .75 * fbm(P * .026, 3, 9), .12, 1.25)
    w1 = 1.15 * heat
    v1 = (1 - smooth(w1 * .35, w1 * 1.35, b1)) * keep
    v2 = (1 - smooth(.15, .75, b2)) * keep * smooth(.5, .95, heat)
    plate = fbm(P * .12, 5, 14)
    tone = np.random.default_rng(1).uniform(0, 1, c1.max() + 1)[c1]
    base = cmix("#1c1817", "#3a302c", np.clip(.4 + plate * .8 + (tone - .5) * .5, 0, 1))
    base = cmix(base, "#6b4a3a", smooth(.3, .8, plate) * .35)
    halo = (1 - smooth(0, 5.5, b1)) * heat * keep
    base = cmix(base, "#4a1606", np.clip(halo * .6, 0, 1))
    vein = np.maximum(v1, v2 * .75)
    ink = smooth(-.45, .25, n)
    base = cmix(base, "#e06010", np.clip(np.maximum(vein, ink), 0, 1))
    h = plate * .95 + (tone - .5) * 1.1 + smooth(0, 4, b1) * 1.5 - v1 * 1.1 - v2 * .6 + smooth(0, 2, b2) * .35
    h = mix(h, plate * .3 + 1.2, 1 - smooth(1.5, 5, -n)) - 1.7 * smooth(-.8, .6, n)
    rim_n = (1 - smooth(0, 3.2, -n)) * (1 - ink)
    base = cmix(base, "#120c0a", rim_n * .8)
    hot = np.clip(v1 * heat + v2 * .5 * heat, 0, 1)
    emis = cmix("#000000", "#ff4a08", np.clip(hot * 1.2 + halo ** 2 * .22, 0, 1))
    emis = cmix(emis, "#ffc04a", np.clip(smooth(.6, 1.0, hot) * .8, 0, 1))
    num = cmix("#e8480a", "#ffa02e", smooth(.0, 2.6, n))
    emis = cmix(emis, num, ink)
    return base, h, np.zeros_like(n), np.clip(.86 - .3 * vein + plate * .1, .3, 1), emis


def starfall(S, n, die):
    """Polished night sky: nebula, stars and silver inlay."""
    P = S.P
    q = warp(warp(P, 22, .018, 4), 8, .05, 9)
    a, b, c = fbm(q * .019, 5, 2), fbm(q * .024, 5, 33), fbm(q * .05, 4, 51)
    base = cmix("#060821", "#141a52", smooth(-.5, .6, a))
    neb1 = smooth(-.02, .62, a + .35 * c)
    neb2 = smooth(.0, .6, b + .3 * c)
    base = cmix(base, "#6a1f9c", neb1 * .8)
    base = cmix(base, "#1576a8", neb2 * .75)
    base = cmix(base, "#e070c8", smooth(.35, .95, a + .5 * c) * .75)
    base = cmix(base, "#7fe3ee", smooth(.4, 1.0, b + .45 * c) * .55)
    star = np.zeros_like(n)
    tint = np.zeros((len(n), 3), F)
    for k, (spacing, size, gain) in enumerate(((7.5, .42, .75), (13, .75, 1.0), (34, 1.5, 1.0))):
        # stars: one per cell of a lattice on each face
        g = spacing
        cell = np.floor(S.xy / g)
        hsh = lambda s: np.modf(np.abs(np.sin(cell[:, 0] * 127.1 + cell[:, 1] * 311.7 + S.face * 74.7 + s * 19.19 + k * 7.7) * 43758.5453))[0].astype(F)
        cx = np.stack([(cell[:, 0] + .2 + .6 * hsh(1)) * g, (cell[:, 1] + .2 + .6 * hsh(2)) * g], 1) - S.xy
        d = np.hypot(*cx.T)
        rad = size * (.5 + .9 * hsh(3))
        on = hsh(4) < (.55 if k < 2 else .6)
        s = np.exp(-(d / rad) ** 2) * gain
        if k == 2:  # large stars get a cross flare
            fl = np.exp(-np.abs(cx[:, 0]) / 2.6) * np.exp(-(cx[:, 1] / .28) ** 2) + np.exp(-np.abs(cx[:, 1]) / 3.4) * np.exp(-(cx[:, 0] / .28) ** 2)
            s = np.maximum(s, fl * .9)
        s = s * on * smooth(1.0, 3.0, -n) * smooth(3.4, 4.6, S.e)
        tint += s[:, None] * cmix("#cfe2ff", "#ffe6bd", hsh(5))
        star = np.maximum(star, s)
    base = np.clip(base + tint * .9, 0, 1)
    wide = 1.0 if S.inr > 34 else .8
    line = np.maximum(1 - smooth(1.3 * wide, 2.1 * wide, S.e), rim(S.e, 3.5 * wide, 4.7 * wide, .35))
    ink = smooth(-.3, .3, n)
    metal = np.maximum(line, ink)
    brushed = fbm(P * .3, 3, 70)
    base = cmix(base, cmix("#f6f9ff", "#cfd8e8", np.clip(.4 + brushed, 0, 1)), metal)
    h = .6 * smooth(-.4, 1.0, n) + .3 * line
    emis = np.clip(tint, 0, 1) + cmix("#000000", "#7a3fd0", smooth(.45, 1.1, a + .5 * c) * .42) + cmix("#000000", "#1f7fb0", smooth(.5, 1.1, b + .45 * c) * .32)
    emis = emis * (1 - metal)[:, None] + cmix("#000000", "#5a6f9c", ink * .9) + cmix("#000000", "#39465f", line * .6)
    base = cmix(base, "#04061a", np.exp(-((n + .7) / .5) ** 2) * .8)
    return base, h, metal * .8, mix(.36, .38 + .08 * brushed, metal), emis


def runeforged(S, n, die):
    """Hammered dark steel in a riveted brass frame, with engraved dwarven signs where there is room."""
    P = S.P
    band = S.inr > 39 and die not in ("d10", "d100")
    outer = 3.6 if S.inr > 34 else 2.6
    wide = outer + (9.4 if band else 2.2)
    _, ci, cd = cells(P, 10, 8)
    ham = smooth(0, 8.5, cd)
    grit = fbm(P * .35, 4, 5)
    wear = fbm(P * .05, 4, 15)
    steel = cmix("#4a515c", "#858d99", np.clip(.35 + wear * .6 + grit * .25, 0, 1))
    steel = cmix(steel, "#2a2523", smooth(.2, .7, -wear) * .55)
    brass = cmix("#c8923a", "#f2cd78", np.clip(.5 + wear * .6 + grit * .35, 0, 1))
    brass = cmix(brass, "#5f4a22", smooth(.2, .75, -wear + grit * .3) * .6)
    frame = 1 - smooth(wide - .35, wide + .35, S.e)
    h = ham * .55 + grit * .18 + 1.8 * (1 - smooth(wide - .9, wide + .9, S.e)) - .35 * (1 - smooth(0, 2.4, S.e - wide)) * smooth(0, .6, S.e - wide)
    dark = np.zeros_like(n)
    if band:
        d, far = glyph_band(S.u, S.e - outer - .9, 4.6, 6.6, 1)
        limit = 1e3 if die == "d2" else S.halfedge - wide * (1.2 if S.inr > 45 else 1.0) - 3
        room = (far < limit) if die != "d2" else np.abs(S.u) < np.pi * 90 - 5
        cut = (1 - smooth(.38, .85, d)) * room * (S.e > outer) * (S.e < wide - .5)
        groove = rim(S.e, outer - .35, outer + .15, .2)
        dark = np.maximum(cut, groove * .8)
        h = h - 1.1 * cut - .7 * groove
    if die != "d2":
        cr = S.corner
        at = wide * (1.22 if S.inr > 45 else 1.5) + (0 if band else 1.5)
        rr = 2.7 if band else 1.7
        rv = np.abs(cr - at * 1.0)
        # one rivet per corner, on the bisector
        near = np.full(len(n), 1e3, F)
        for fi, f in enumerate(S.faces):
            m = S.face == fi
            for c in f.sharp:
                a = c - f.center
                near[m] = np.minimum(near[m], np.hypot(*(S.xy[m] - (c - a / np.hypot(*a) * at)).T))
        dome = np.sqrt(np.clip(1 - (near / rr) ** 2, 0, 1))
        ring = np.exp(-((near - rr - .3) / .35) ** 2)
        frame = np.maximum(frame, 1 - smooth(rr - .2, rr + .2, near))
        h = np.where(near < rr, np.maximum(h, 1.8) * 1 + dome * 1.2, h) - ring * .6
        dark = np.maximum(dark * (near > rr), ring * .6)
    ink = smooth(-.3, .3, n)
    base = cmix(steel, brass, np.maximum(frame, ink))
    base = cmix(base, "#15110d", np.clip(dark, 0, 1) * .9)
    base = cmix(base, "#17181b", np.exp(-((n + .55) / .5) ** 2) * .85)
    h = mix(h, .9, smooth(-1.6, -.2, n)) - .9 * np.exp(-((n + .55) / .5) ** 2) + 1.1 * smooth(-.1, 1.3, n)
    rough = np.clip(mix(.46 + grit * .14 + .15 * ham, .36 + grit * .12, np.maximum(frame, ink)) + dark * .3, .18, .95)
    return base, h, np.clip(1 - .55 * dark - .25 * ink, 0, 1), rough, cmix("#000000", "#7a5218", ink * .9) + cmix("#000000", "#2c1e0a", frame * (1 - ink) * (1 - np.clip(dark, 0, 1)))


def rimefrost(S, n, die):
    """Clear glacier ice with fractures and frosted edges."""
    P = S.P
    q = warp(P, 5, .03, 6)
    b1, c1, _ = cells(q, 36, 12)
    b2, c2, _ = cells(q, 17, 15)
    r1, r2 = (np.random.default_rng(s).uniform(0, 1, 40000)[c] for s, c in ((3, c1), (4, c2)))
    deep = fbm(P * .02, 4, 3)
    base = cmix("#1f6fae", "#9fdcf2", np.clip(.42 + deep * .55 + (r1 - .5) * .5 + (r2 - .5) * .28, 0, 1))
    frac = np.maximum((1 - smooth(.12, .7, b1)), (1 - smooth(.08, .42, b2)) * .55)
    veil = (1 - smooth(0, 6, b1)) * smooth(.3, .8, r1) * .55 + (1 - smooth(0, 3.2, b2)) * smooth(.4, .9, r2) * .35
    fine = fbm(P * .22, 4, 18)
    frost = np.clip((1 - smooth(1.0, 11.5, S.e + fine * 8)), 0, 1)
    crystals = 1 - np.abs(noise(warp(P, 2, .2, 1) * .5, 25))
    feather = frost * smooth(.55, .95, crystals)
    bub = cells(P, 6.5, 30)[2]
    bubble = (1 - smooth(.35, .75, bub)) * smooth(.1, .4, noise(P * .04, 44))
    keep = smooth(1.5, 4.5, -n)
    base = cmix(base, "#e2f6ff", np.clip(np.maximum(frac * .85, veil) * mix(.25, 1, keep), 0, 1))
    base = cmix(base, "#f4fcff", np.clip(frost * .62 + feather * .35 + bubble * .7, 0, 1))
    ink = smooth(-.3, .3, n)
    base = cmix(base, "#d8f2ff", np.exp(-((n + .8) / .8) ** 2) * .75)
    base = cmix(base, "#0a2650", ink)
    h = (r1 - .5) * .5 * smooth(0, 1.5, b1) - frac * .45 * keep + feather * .35 + frost * fine * .5 - 1.3 * smooth(-.6, .9, n)
    rough = np.clip(.09 + frost * .5 + frac * .2 + .22 * ink, .05, 1)
    emis = cmix("#000000", "#3aa0e8", np.clip(veil * .3 + frac * .22, 0, 1) * keep * (1 - ink)) + cmix("#000000", "#2c7fd0", ink * .25)
    return base, h, np.zeros_like(n), rough, emis


def malachite(S, n, die):
    """Banded green stone, polished, with gold frame, corner ornaments and gold numerals."""
    P = S.P
    q = warp(P, 16, .022, 8)
    _, ci, cd = cells(q, 46, 21, .95)
    ph = cd * .62 + 3.0 * fbm(P * .03, 3, 5) + .5 * noise(P * .15, 19)
    w = .5 + .5 * np.sin(ph * 1.15)
    w2 = .5 + .5 * np.sin(ph * 3.7 + 1.3)
    base = cmix("#04412b", "#2fa877", w ** 1.25)
    base = cmix(base, "#7fd6a6", smooth(.8, 1, w) * .55 * (.4 + .6 * w2))
    base = cmix(base, "#022a1c", smooth(.65, 1, w2) * .45)
    big = S.inr > 39
    o = 3.0 if big else 2.2
    bead0 = o + 1.3
    line = np.maximum(1 - smooth(o - .4, o + .4, S.e), rim(S.e, bead0 + .6, bead0 + 1.8, .35))
    orn = np.zeros_like(n)
    if big and die not in ("d2", "d10", "d100"):  # a small fan of leaves in every corner
        for fi, f in enumerate(S.faces):
            m = S.face == fi
            for c in f.sharp:
                a = (f.center - c) / np.hypot(*(f.center - c))
                p = S.xy[m] - c
                x, y = p @ a, p @ np.array([-a[1], a[0]])
                x0 = (bead0 + 1.6) * (2.15 if len(f.sharp) == 3 else 1.5) + .8
                L = {3: 13.5, 4: 13, 5: 8}[len(f.sharp)]
                o2 = np.zeros(m.sum())
                for ang, ln in ((0, 1), (.62, .74), (-.62, .74)):
                    ca, sa = np.cos(ang), np.sin(ang)
                    X, Y = (x - x0) * ca + y * sa, -(x - x0) * sa + y * ca
                    t = np.clip(X / (L * ln), 0, 1)
                    half = .2 * L * np.sin(np.pi * t ** .75)
                    o2 = np.maximum(o2, smooth(-.25, .25, half - np.abs(Y)) * (X > 0) * (X < L * ln))
                o2 = np.maximum(o2, 1 - smooth(.1 * L, .1 * L + .4, np.hypot(x - x0 - L * 1.16, y)))
                orn[m] = np.maximum(orn[m], o2)
    orn *= smooth(1.2, 2.2, -n)
    ink = smooth(-.3, .3, n)
    gold = np.maximum(np.maximum(line, orn), ink)
    g = fbm(P * .25, 3, 4)
    base = cmix(base, cmix("#ffd873", "#dda43a", np.clip(.45 + g, 0, 1)), gold)
    base = cmix(base, "#03190f", np.exp(-((n + .6) / .45) ** 2) * .8)
    h = .4 * line + .4 * orn + .8 * smooth(-.4, 1.4, n)
    return base, h, gold * (1 - .25 * ink), mix(.34 + .06 * w2, .36 + .1 * g, gold), cmix("#000000", "#7d5a18", ink * .9) + cmix("#000000", "#3a2808", (line + orn) * (1 - ink) * .8)


SETS = {
    "wormhollow": dict(fn=wormhollow, font="almendra-latin-700-normal", scale=1.08, animated=True, emissive=[1, 1, 1], ext=strength(1.4)),
    "emberheart": dict(fn=emberheart, font="almendra-latin-700-normal", scale=1.08, animated=True, emissive=[1, 1, 1], ext=strength(1.25)),
    "starfall": dict(fn=starfall, font="cinzel-latin-700-normal", scale=.95, animated=True, emissive=[1, 1, 1], ext=clear(.3, .34)),
    "runeforged": dict(fn=runeforged, font="almendra-latin-700-normal", scale=1.02, emissive=[1, 1, 1]),
    "rimefrost": dict(fn=rimefrost, font="marcellus-latin-400-normal", scale=1.05,
                      ext={**clear(.45, .22), "KHR_materials_iridescence": dict(iridescenceFactor=.35, iridescenceIor=1.3, iridescenceThicknessMaximum=420)}),
    "malachite": dict(fn=malachite, font="cinzel-latin-800-normal", scale=.9, emissive=[1, 1, 1], ext=clear(.3, .34)),
}

ALL = {**SETS, **CANDIDATES, **CONCEPTS}


def job(a):
    shape, dice, sets, out = a
    surfs, log = {}, []
    K = 3 if shape in ("d4", "d6", "d8") else 4 if shape == "d2" else 2
    for die in dice:
        for s in sets:
            t = time.time()
            c = ALL[s]
            soft = c.get("soft", 1.0)  # rounder edges than usual
            surf = surfs.get(soft) or surfs.setdefault(soft, Surface(shape, soft))
            n = numeral_sdf(surf, die, c["font"], c["scale"])
            m = dict(zip(("base", "h", "metal", "rough", "emis"), c["fn"](surf, n, die)))
            os.makedirs(os.path.join(out, s), exist_ok=True)
            tris, size = write_glb(os.path.join(out, s, die + ".glb"), f"{s}_{die}", surf, m, c, c.get("animated"), K)
            log.append(f"{s:11} {die:5} {tris:5} triangles {size // 1024:4} KB textures {time.time() - t:5.1f} s")
    return "\n".join(log)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--dice", default=",".join(DICE))
    ap.add_argument("--jobs", type=int, default=4)
    o = ap.parse_args()
    dice = o.dice.split(",")
    sets = [s for k in o.sets.split(",") for s in (CONCEPTS if k == "candidates" else [k])]
    jobs = [(SHAPE.get(d, d), [d], [s], o.out) for d in dice for s in sets]
    with Pool(o.jobs, maxtasksperchild=4) as pool:
        for line in pool.imap_unordered(job, jobs):
            print(line, flush=True)
