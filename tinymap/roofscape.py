"""Three readings of the roofscape beyond the fitted volumes (tinymap/roofs.py).

    lines(scene)            1. the roof's own lines, read in the LiDAR: ridges, valleys, steps (dormers,
                               chimneys, setbacks), as straight pen strokes on a fine world raster that
                               render/ink.py drapes over the rendered roofs (TINYMAP_DRAPE).
    materials(scene, ortho) 2. the real roof material and colour of every building, from the IGN ortho.
    catalogue(scene)        3. every fitted section snapped to one of a few Paris roof types, with the
                               canonical proportions of its type.
"""
from __future__ import annotations

import colorsys
import os

import numpy as np
import shapely
from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from skimage import feature, morphology, transform
from scipy import ndimage

from tinymap import roofs

DRAPE_RES = 0.05          # metres per cell of the drape raster


# ---------------------------------------------------------------- 1. the lines of the roofs
def building_mask(scene, grid, inset=0.75):
    """LiDAR cells well inside a fused building (the outlines are drawn by the renderer)."""
    X, Y = grid.centres()
    mask = np.zeros(grid.a.shape, bool)
    for b in scene["buildings"]:
        if b.get("lidar") != "fused":
            continue
        foot = shapely.make_valid(Polygon(b["polygon"][0], b["polygon"][1:])).buffer(-inset)
        if foot.is_empty:
            continue
        x0, y0, x1, y1 = foot.bounds
        c0, c1 = max(int((x0 - grid.x0) / grid.res), 0), int((x1 - grid.x0) / grid.res) + 1
        r0, r1 = max(int((grid.y1 - y1) / grid.res), 0), int((grid.y1 - y0) / grid.res) + 1
        sub = shapely.contains_xy(foot, X[r0:r1, c0:c1], Y[r0:r1, c0:c1])
        mask[r0:r1, c0:c1] |= sub
    return mask


def detect(L, mask, M=None, P=None):
    """Masks of steps, ridges and valleys on the LiDAR heights L (metres, one cell = grid.res). With the
    model heights M, only what the model does not already draw: its own breaks are left to the renderer."""
    P = {**LINES, **(P or {})}
    steps = feature.canny(L, sigma=P["sigma"], low_threshold=P["step_lo"], high_threshold=P["step_hi"], mask=mask)
    H = feature.hessian_matrix(L, sigma=P["sigma"] * 1.2, order="rc", use_gaussian_derivatives=True)
    l1, l2 = feature.hessian_matrix_eigvals(H)
    grad = np.hypot(*np.gradient(ndimage.gaussian_filter(L, P["sigma"])))
    near_step = ndimage.binary_dilation(steps, iterations=2)
    calm = (grad < 1.2) & mask & ~near_step                # a fold, not the side of a step
    ridge = morphology.skeletonize((l2 < -P["fold"]) & calm)
    valley = morphology.skeletonize((l1 > P["fold"]) & calm)
    if M is not None and P["residual"]:
        ms = feature.canny(M, sigma=P["sigma"], low_threshold=P["step_lo"], high_threshold=P["step_hi"])
        Hm = feature.hessian_matrix(M, sigma=P["sigma"] * 1.2, order="rc", use_gaussian_derivatives=True)
        m1, m2 = feature.hessian_matrix_eigvals(Hm)
        known = ndimage.binary_dilation(ms | (m2 < -P["fold"]) | (m1 > P["fold"]), iterations=P["known"])
        steps, ridge, valley = steps & ~known, ridge & ~known, valley & ~known
    out = {}
    for name, m in (("step", steps), ("ridge", ridge), ("valley", valley)):
        lab, n = ndimage.label(m, np.ones((3, 3)))
        size = ndimage.sum(m, lab, range(1, n + 1))
        out[name] = np.isin(lab, 1 + np.flatnonzero(size >= P["min_cells"]))
    return out


LINES = {"step_lo": 0.3, "step_hi": 0.6, "fold": 0.1, "sigma": 1.0, "min_cells": 4, "residual": True,
         "known": 1, "min_len": 1.5, "votes": 5, "gap": 2, "angle": 10.0}


def axes(scene):
    """Facade directions (degrees mod 180) of every fused building, with its footprint, for an STRtree."""
    feet, dirs = [], []
    for b in scene["buildings"]:
        if b.get("lidar") != "fused":
            continue
        ring = np.array(b["polygon"][0])
        e = np.diff(np.vstack([ring, ring[:1]]), axis=0)
        ln = np.hypot(e[:, 0], e[:, 1])
        ang = np.degrees(np.arctan2(e[:, 1], e[:, 0])) % 180
        keep = ln > 2.0
        feet.append(shapely.make_valid(Polygon(b["polygon"][0], b["polygon"][1:])))
        dirs.append(ang[keep] if keep.any() else ang)
    return feet, dirs


def strokes(masks, grid, scene, P=None):
    """Straight segments (scene metres) through each mask, kept only along a facade direction of their
    building: a pen does not follow the LiDAR noise."""
    P = {**LINES, **(P or {})}
    feet, dirs = axes(scene)
    tree = shapely.STRtree(feet)
    out = []
    for name, m in masks.items():
        segs = transform.probabilistic_hough_line(m, threshold=P["votes"], line_length=int(P["min_len"] / grid.res),
                                                  line_gap=P["gap"], rng=7)
        for (c0, r0), (c1, r1) in segs:
            p = [(grid.x0 + (c + 0.5) * grid.res, grid.y1 - (r + 0.5) * grid.res) for c, r in ((c0, r0), (c1, r1))]
            mid = shapely.Point((p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2)
            hit = [i for i in tree.query(mid, predicate="within")]
            if not hit:
                continue
            a = np.degrees(np.arctan2(p[1][1] - p[0][1], p[1][0] - p[0][0])) % 180
            dev = np.abs((dirs[hit[0]] - a + 90) % 180 - 90)
            if dev.min() <= P["angle"]:
                out.append((name, p))
    return dedupe(out)


def dedupe(segs, tol=0.6):
    """Hough finds the same stroke several times: keep the longest of near-parallel overlapping ones."""
    segs = sorted(segs, key=lambda s: -np.hypot(s[1][1][0] - s[1][0][0], s[1][1][1] - s[1][0][1]))
    kept, lines = [], []
    for name, p in segs:
        g = shapely.LineString(p)
        if any(h.buffer(tol).intersection(g).length > 0.6 * g.length for h in lines):
            continue
        kept.append((name, p))
        lines.append(g)
    return kept


WEIGHT = {"step": 1.0, "ridge": 0.8, "valley": 0.55}


def drape(segs, grid, path, res=DRAPE_RES, width=3):
    """Raster of the strokes on a fine world grid, saved with its frame for render/ink.py."""
    h, w = grid.a.shape
    W, H = int(w * grid.res / res), int(h * grid.res / res)
    img = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(img)
    for name, p in sorted(segs, key=lambda s: WEIGHT[s[0]]):
        xy = [((x - grid.x0) / res, (grid.y1 - y) / res) for x, y in p]
        d.line(xy, fill=int(255 * WEIGHT[name]), width=width)
    np.savez_compressed(path, ink=np.asarray(img), lidar=grid.a.astype(np.float32),
                        frame=np.array([grid.x0, grid.y1, res, grid.res]))
    return path


def lines(scene, path, P=None, res=DRAPE_RES, width=3):
    grid = roofs.Grid(scene["meta"]["lidar"])
    M, _ = roofs.model_heights(scene, grid)
    masks = detect(grid.a.astype(float), building_mask(scene, grid), M.astype(float), P)
    segs = strokes(masks, grid, scene, P)
    drape(segs, grid, path, res, width)
    return segs, masks


def details(scene, P=None):
    """The dormers and the gable stacks the LiDAR sees, as points: bumps of the survey over the fitted roof.
    Writes b["dormers"] (on the brisis, near an exposed facade) and b["stacks"] (on a party wall); an empty
    list means the survey sees none, and the renderer then draws none (instead of one per bay)."""
    P = {"dormer_rise": 0.35, "dormer_band": (0.3, 2.8), "dormer_area": (0.5, 5.0),
         "stack_rise": 0.6, "stack_reach": 1.2, "stack_area": (0.4, 6.0), **(P or {})}
    grid = roofs.Grid(scene["meta"]["lidar"])
    M, _ = roofs.model_heights(scene, grid)
    R = np.where(building_mask(scene, grid, 0.25), grid.a - M, 0.0)
    X, Y = grid.centres()
    blobs = []
    for rise, area in ((P["dormer_rise"], P["dormer_area"]), (P["stack_rise"], P["stack_area"])):
        lab, n = ndimage.label(R > rise, np.ones((3, 3)))
        cnt = ndimage.sum(np.ones_like(R), lab, range(1, n + 1)) * grid.res ** 2
        ok = 1 + np.flatnonzero((cnt >= area[0]) & (cnt <= area[1]))
        cy = ndimage.mean(Y, lab, ok)
        cx = ndimage.mean(X, lab, ok)
        blobs.append(np.column_stack([cx, cy]) if len(ok) else np.zeros((0, 2)))
    bumps, high = blobs
    nd = ns = 0
    for b in scene["buildings"]:
        if b.get("lidar") != "fused" or not b.get("profile"):
            continue
        foot = shapely.make_valid(Polygon(b["polygon"][0], b["polygon"][1:]))
        exposed, party = foot.boundary, None
        if b.get("party"):
            party = shapely.MultiLineString(b["party"])
            ex = foot.boundary.difference(party.buffer(0.05))
            exposed = ex if ex.length > 2.0 else exposed
        x0, y0, x1, y1 = foot.bounds
        sel = (bumps[:, 0] > x0) & (bumps[:, 0] < x1) & (bumps[:, 1] > y0) & (bumps[:, 1] < y1)
        pts = bumps[sel]
        pts = pts[shapely.contains_xy(foot, pts[:, 0], pts[:, 1])] if len(pts) else pts
        d = shapely.distance(exposed, shapely.points(pts)) if len(pts) else np.zeros(0)
        lo, hi = P["dormer_band"]
        b["dormers"] = [[round(x, 2), round(y, 2)] for (x, y), dd in zip(pts, d) if lo <= dd <= hi]
        nd += len(b["dormers"])
        if party is not None:
            sel = (high[:, 0] > x0 - 1) & (high[:, 0] < x1 + 1) & (high[:, 1] > y0 - 1) & (high[:, 1] < y1 + 1)
            q = high[sel]
            q = q[shapely.distance(party, shapely.points(q)) < P["stack_reach"]] if len(q) else q
            b["stacks"] = [[round(x, 2), round(y, 2)] for x, y in q]
            ns += len(b["stacks"])
    return nd, ns


# ---------------------------------------------------------------- 2. the real materials
# swatch (sRGB) per material, the drawn palette the observed colour is pulled towards
SWATCH = {"zinc": (150, 160, 172), "slate": (92, 98, 112), "tile": (182, 104, 74), "glass": (176, 204, 214),
          "green": (122, 150, 92), "terrace": (196, 186, 168)}


def classify(rgb):
    r, g, b = rgb
    h, l, s = colorsys.rgb_to_hls(r / 255, g / 255, b / 255)
    if g > r * 1.05 and g > b * 1.05 and s > 0.12:
        return "green"
    if r > g * 1.18 and r > b * 1.35 and s > 0.18:
        return "tile"
    if b > r * 1.08 and l > 0.62:
        return "glass"
    if l < 0.38:
        return "slate"
    if l > 0.66 and r >= b:
        return "terrace"
    return "zinc"


def materials(scene, ortho_path, frame, pull=0.7):
    """frame: x0, y1, metres per pixel of the ortho in scene coordinates. Writes roof_material, roof_rgb."""
    ortho = (np.asarray(Image.open(ortho_path).convert("RGB")) if isinstance(ortho_path, (str, os.PathLike))
             else ortho_path).astype(np.float32)          # a path or an RGB array
    x0, y1, res = frame
    hgt, wid = ortho.shape[:2]
    counts = {}
    for b in scene["buildings"]:
        if not b.get("polygon"):
            continue
        foot = shapely.make_valid(Polygon(b["polygon"][0], b["polygon"][1:])).buffer(-0.6)
        if foot.is_empty or foot.area < 4:
            continue
        pts = roofs.cells(foot, 0.4)
        if len(pts) < 10:
            continue
        c = ((pts[:, 0] - x0) / res).astype(int)
        r = ((y1 - pts[:, 1]) / res).astype(int)
        ok = (c >= 0) & (c < wid) & (r >= 0) & (r < hgt)
        if ok.sum() < 10:
            continue
        px = ortho[r[ok], c[ok]]
        lum = px.mean(1)
        lit = px[(lum > np.percentile(lum, 35)) & (lum < np.percentile(lum, 95))]   # off shadows and glints
        if len(lit) < 5:
            continue
        rgb = np.median(lit, 0)
        mat = classify(rgb)
        if mat == "terrace" and not b.get("flat_roof"):    # sunlit zinc, not a terrace
            mat = "zinc"
        sw = np.array(SWATCH[mat], np.float32)
        out = sw * pull + rgb * (1 - pull)
        b["roof_material"] = mat
        b.pop("roof_rgb", None)
        if mat != "zinc":                                   # zinc keeps the drawn palette's own blue-grey
            b["roof_rgb"] = "#%02x%02x%02x" % tuple(int(v) for v in np.clip(out, 0, 255))
        counts[mat] = counts.get(mat, 0) + 1
    return counts


# ---------------------------------------------------------------- 3. the catalogue of Paris roofs
TYPES = {
    # brisis at ~75 degrees one storey high, terrasson at ~20 degrees
    "mansarde": {"brisis": np.radians(75), "rises": (2.5, 3.0, 3.5, 4.0), "terrasson": np.radians(20)},
    # the plain two-slope comble of the old houses
    "comble": {"slopes": np.radians((30, 40, 45))},
}


def snap(profile, flat=0.5):
    """(type, profile) of the nearest catalogue roof to a fitted section [[0,0],[wb,hb],[D,hr]]."""
    if not profile:
        return "terrasse", None
    kd, kz = np.array(profile).T
    D, hr = float(kd[-1]), float(kz[-1])
    if hr < 1.2:
        return "terrasse", None
    if len(kd) == 3:
        T = TYPES["mansarde"]
        hb = min(T["rises"], key=lambda r: abs(r - float(kz[1])))
        wb = round(hb / np.tan(T["brisis"]), 2)
        D = max(D, wb + 1.0)
        top = hb + (D - wb) * np.tan(T["terrasson"])
        top = min(top, hr + 0.5) if hr > hb else hb + 0.3   # a terrasson does not climb past the survey
        return "mansarde", [[0.0, 0.0], [wb, hb], [round(D, 2), round(top, 2)]]
    slope = min(TYPES["comble"]["slopes"], key=lambda a: abs(np.tan(a) - hr / max(D, 0.1)))
    rise = D * np.tan(slope)
    if rise > hr * 1.5 + 1:                                # a wide roof: keep the survey's ridge, flat top
        Dk = hr / np.tan(slope)
        return "comble", [[0.0, 0.0], [round(Dk, 2), round(hr, 2)], [round(D, 2), round(hr, 2)]]
    return "comble", [[0.0, 0.0], [round(D, 2), round(rise, 2)]]


def catalogue(scene):
    counts = {}
    for b in scene["buildings"]:
        if b.get("lidar") != "fused":
            continue
        kind, prof = snap(b.get("profile"))
        b["roof_type"] = kind
        if b.get("flat_roof") or prof is None:
            b["flat_roof"], b["profile"] = True, None
            b["roof_height"] = 0.0
        else:
            b["profile"], b["roof_height"] = prof, prof[-1][1]
        for f in b.get("features") or []:
            if f.get("height") and f.get("profile"):
                _, fp = snap(f["profile"])
                f["profile"] = fp
        counts[kind] = counts.get(kind, 0) + 1
    return counts
