"""Surveyed detail on top of the street-life scene, in four steps that can be compared one by one.

    1 streets()    the real carriageways, kerbs, crossings, street lamps, café terraces and metro entrances
    2 buildings()  BD TOPO construction date, floor count and wall and roof materials of every building
    3 lidar()      IGN LiDAR HD: the real height of every point of every roof
    4 city()       everything else from the Ville de Paris: bus and bike lanes, traffic lights, parking,
                   carriage doors, benches, kiosks, bus shelters, bollards, Vélib', building volumes,
                   protected buildings, tree species

Inputs are cut by tinymap/paris_open.py (data/raw/paris) and the LiDAR rasters (data/raw/lidar).
Everything is in scene metres; render/haussmann.py draws the new props.
"""
from __future__ import annotations

import json
import math
import random
import re

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, shape
from shapely.ops import unary_union

from . import config
from .prepare import TO_LAMBERT

PARIS = config.RAW_DIR / "paris"
LIDAR = config.RAW_DIR / "lidar"
LIDAR_BOX = (651172.7, 6862660.6, 651562.7, 6863080.6)   # Lambert 93 box of the LiDAR rasters
LIDAR_RES = 0.5
STREET_PROPS = ("kerb", "stripe", "lamp", "parasol")      # replaced by surveyed ones in step 1
CARS = ["#B8483B", "#3D5F8F", "#E8E4DA", "#2F3237", "#D8B25A", "#8C9AA5", "#3E7A5E", "#F1EFE9"]


# ---------------------------------------------------------------- helpers
class Ctx:
    def __init__(self, scene: dict):
        self.scene = scene
        self.origin = np.array(scene["meta"]["origin_lambert"])
        self.land = union(scene["boundary"])
        self.area = self.land.envelope.buffer(10)
        self.inside = self.land.buffer(-0.6)
        shapely.prepare(self.land)
        shapely.prepare(self.inside)
        self.built = union([b["polygon"] for b in scene["buildings"] + scene["parts"]])
        shapely.prepare(self.built)
        self.rng = random.Random(11)

    def local(self, geom):
        return shapely.transform(geom, lambda c: np.column_stack(TO_LAMBERT.transform(c[:, 0], c[:, 1])) - self.origin)

    def read(self, name: str):
        """(local geometry, properties) of every feature of a dataset that touches the scene."""
        out = []
        for f in json.loads((PARIS / f"{name}.geojson").read_text(encoding="utf-8"))["features"]:
            if f.get("geometry"):
                g = self.local(shapely.force_2d(shape(f["geometry"])))
                if g.intersects(self.area):
                    out.append((g, f["properties"]))
        return out

    def put(self, kind: str, x: float, y: float, a: float = 0.0, **extra):
        if not self.inside.contains(Point(x, y)):
            return
        self.scene["props"].append({"type": kind, "x": round(float(x), 2), "y": round(float(y), 2),
                                    "a": round(float(a), 3), **extra})

    def slab(self, geom, z0, z1, colour, buf="walls"):
        """A flat-topped solid (z0 < z1) or a flat mark on the ground, from any polygon."""
        try:
            clipped = geom.intersection(self.land)
        except shapely.errors.GEOSException:              # a surveyed polygon that is not valid
            clipped = shapely.make_valid(geom).buffer(0).intersection(self.land)
        for p in shapely.get_parts(clipped):
            if isinstance(p, Polygon) and p.area > 0.05:
                p = p.simplify(0.05)
                c = p.representative_point()
                self.put("slab", c.x, c.y, pts=ring_list(p), z0=z0, z1=z1, c=colour, buf=buf)

    def facing(self, point: Point, geom=None):
        """Nearest point on the outline of geom (the buildings) and the outward direction there."""
        geom = self.built if geom is None else geom
        cache = self.__dict__.setdefault("_edges", {})
        if id(geom) not in cache:                 # the outline of the whole city block is costly: once
            edge = shapely.union_all([g.boundary for g in shapely.get_parts(geom)
                                      if isinstance(g, Polygon)] or [shapely.LineString()])
            shapely.prepare(edge)
            cache[id(geom)] = (geom, edge)
        edge = cache[id(geom)][1]
        if edge.is_empty:                         # nothing to face (a chunk on the edge of the city)
            return point, 1.0, 0.0
        near = edge.interpolate(edge.project(point))
        a, b = edge.interpolate(max(edge.project(point) - 0.5, 0)), edge.interpolate(edge.project(point) + 0.5)
        tx, ty = b.x - a.x, b.y - a.y
        n = math.hypot(tx, ty) or 1.0
        ox, oy = ty / n, -tx / n                  # one of the two normals: keep the one that leaves geom
        if geom.contains(Point(near.x + ox * 0.4, near.y + oy * 0.4)):
            ox, oy = -ox, -oy
        return near, ox, oy


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def union(polys):
    return unary_union([shapely.make_valid(Polygon(p[0], p[1:])) for p in polys if len(p[0]) >= 3])


def ring_list(p: Polygon):
    return [[[round(x, 2), round(y, 2)] for x, y in list(r.coords)[:-1]] for r in (p.exterior, *p.interiors)]


def rings(geom):
    return [ring_list(p) for p in shapely.get_parts(geom) if isinstance(p, Polygon) and p.area > 1]


def angle_out(ox, oy):
    """Prop angle whose 'right' (d > 0 in haussmann.Edge) points along (ox, oy)."""
    return math.atan2(ox, -oy)


def rect(cx, cy, ux, uy, length, width):
    """Rectangle of the given length along (ux, uy) and width to its left, starting on the centre line."""
    vx, vy = -uy, ux
    hl = length / 2
    return Polygon([(cx - ux * hl, cy - uy * hl), (cx + ux * hl, cy + uy * hl),
                    (cx + ux * hl + vx * width, cy + uy * hl + vy * width),
                    (cx - ux * hl + vx * width, cy - uy * hl + vy * width)])


def axes(p: Polygon):
    """Long axis unit vector, long and short sizes of the minimum rotated rectangle."""
    box = list(shapely.minimum_rotated_rectangle(p).exterior.coords)
    e1 = np.subtract(box[1], box[0])
    e2 = np.subtract(box[2], box[1])
    if np.linalg.norm(e1) < np.linalg.norm(e2):
        e1, e2 = e2, e1
    l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
    return (e1 / (l1 or 1)), l1, l2


def objects(lines, gap=0.25):
    """CAD drawings come as loose strokes: merge strokes that touch into one object outline each."""
    blobs = unary_union([g.buffer(gap) for g, _ in lines])
    return [p for p in shapely.get_parts(blobs) if isinstance(p, Polygon)]


def walk(line, start, step):
    d = start
    while d < line.length:
        a, b = line.interpolate(max(d - 0.4, 0)), line.interpolate(min(d + 0.4, line.length))
        yield line.interpolate(d), math.atan2(b.y - a.y, b.x - a.x)
        d += step


# ---------------------------------------------------------------- 1. the streets
def streets(scene: dict) -> None:
    ctx = Ctx(scene)
    road = unary_union([g for g, _ in ctx.read("plan-de-voirie-chaussees")
                        + ctx.read("plan-de-voirie-aires-mixtes-vehicules-et-pietons")])
    islands = unary_union([g for g, _ in ctx.read("plan-de-voirie-terre-pleins")
                           + ctx.read("plan-de-voirie-ilots-directionnels")])
    road = road.difference(islands).intersection(ctx.land).difference(ctx.built.buffer(0.3))
    road = road.difference(union(scene["green"]))
    scene["roads"] = rings(road)
    shapely.prepare(road)
    inner = road.buffer(-0.9)
    shapely.prepare(inner)

    def keep(p):
        if p["type"] in STREET_PROPS:
            return False
        pt = Point(p["x"], p["y"])
        if p["type"] in ("car", "bus", "dash"):
            return inner.contains(pt)
        if p["type"] in ("person", "joint", "bench"):
            return not road.contains(pt)
        return True
    scene["props"] = [p for p in scene["props"] if keep(p)]

    # kerbs along every edge between carriageway and pavement
    near_built, well_in = ctx.built.buffer(0.8), ctx.land.buffer(-1)
    shapely.prepare(near_built)
    shapely.prepare(well_in)
    for ring in shapely.get_parts(road.boundary):
        for line in shapely.get_parts(ring):
            for pt, a in walk(line, 1.0, 2.0):
                if not near_built.contains(pt) and well_in.contains(pt):
                    ctx.put("kerb", pt.x, pt.y, a)

    # zebra crossings: white bars across the walking direction
    for g, _ in ctx.read("plan-de-voirie-passages-pietons"):
        for p in shapely.get_parts(g):
            u, long_side, short_side = axes(p)
            c = p.centroid
            bar = math.atan2(-u[0], u[1])               # bars run along the traffic: across u
            k = -long_side / 2 + 0.5
            while k < long_side / 2 - 0.3:
                x, y = c.x + u[0] * k, c.y + u[1] * k
                if p.buffer(0.2).contains(Point(x, y)):
                    ctx.put("stripe", x, y, bar, len=round(short_side - 0.4, 2))
                k += 1.0

    # street lamps where they stand: candelabra, lanterns on wall brackets, lights in the ground
    for g, p in ctx.read("eclairage-public"):
        if not ctx.land.contains(g):
            continue
        kind = p.get("lib_ouvrag")
        label = (p.get("support_libelle") or "").upper()
        heads = int(m.group(1)) if (m := re.search(r"(\d)\s*/?\s*BRANCHES", label)) else 1
        globe = "BOULE" in (p.get("luminaire_libelle") or "").upper()
        if kind == "Console":
            near, ox, oy = ctx.facing(g)
            ctx.put("bracket", near.x, near.y, angle_out(ox, oy))
        elif kind == "Sol":
            ctx.put("groundlight", g.x, g.y)
        else:
            h = num(p.get("support_hauteur")) or 4.6
            ctx.put("lamp", g.x, g.y, ctx.rng.uniform(0, math.tau), h=round(min(max(h, 3.0), 9.0), 2),
                    heads=heads, globe=globe)

    # café terraces with their surveyed length and depth
    pavement_side = ctx.land.difference(road).difference(ctx.built)
    for g, p in ctx.read("terrasses-autorisations"):
        if not ctx.land.contains(g):
            continue
        kind = (p.get("typologie") or "").upper()
        length, width = num(p.get("longueur")) or 4.0, num(p.get("largeur")) or 1.5
        length, width = min(max(length, 1.5), 30), min(max(width, 0.8), 6)
        contre = kind.startswith("CONTRE")
        base = road if contre else ctx.built
        if base.is_empty:
            continue
        near, ox, oy = ctx.facing(g, base)
        if contre and "STATIONNEMENT" in kind:
            ox, oy = -ox, -oy                           # out into the parking lane
        ux, uy = oy, -ox                                # along the facade; rect() grows to its left: out
        area = rect(near.x, near.y, ux, uy, length, width)
        area = area.intersection(ctx.land).difference(ctx.built)
        if area.is_empty:
            continue
        if "FERM" in kind:                              # glazed winter terrace
            ctx.slab(area, 0.0, 2.6, "#9FB3BE", buf="glass")
            continue
        if "STATIONNEMENT" in kind:                     # wooden deck over the parking lane
            ctx.slab(area, 0.0, 0.25, "#B58E63")
        if kind == "ETALAGE":                           # crates of fruit and flowers
            for k in np.arange(0.6, length - 0.3, 0.9):
                x, y = near.x + ux * (k - length / 2) + ox * 0.6, near.y + uy * (k - length / 2) + oy * 0.6
                ctx.put("crate", x, y, math.atan2(uy, ux), c=ctx.rng.choice(["#C8553D", "#E0A13A", "#6E9A4A", "#B23A48"]))
            continue
        for k in np.arange(0.8, length - 0.4, 1.7):     # tables in rows, parasols over some of them
            for j in np.arange(0.7, width - 0.2, 1.4):
                x = near.x + ux * (k - length / 2) + ox * j
                y = near.y + uy * (k - length / 2) + oy * j
                if area.buffer(0.1).contains(Point(x, y)):
                    ctx.put("table", x, y, math.atan2(uy, ux), c=ctx.rng.choice(["#3B3A40", "#8A5A3C", "#2F5446"]))
        if "ESTIVALE" in kind or "OUVERTE" in kind:
            colour = ctx.rng.choice(["#B8483B", "#E8E0CF", "#2F5446", "#D8B25A"])
            for k in np.arange(1.6, length - 1.0, 3.4):
                x = near.x + ux * (k - length / 2) + ox * width / 2
                y = near.y + uy * (k - length / 2) + oy * width / 2
                ctx.put("parasol", x, y, c=colour)

    # metro and car-park entrances: a stair well inside an iron balustrade, and a mast
    for g, _ in ctx.read("plan-de-voirie-acces-pietons-metro-et-parkings"):
        for p in shapely.get_parts(g):
            if not ctx.land.contains(p.centroid):
                continue
            ctx.slab(p, 0.0, 0.13, "#2B2A2E")
            ring = list(p.exterior.coords)
            longest = max(range(len(ring) - 1), key=lambda k: math.dist(ring[k], ring[k + 1]))
            for k in range(len(ring) - 1):
                if math.dist(ring[k], ring[k + 1]) < 0.3:
                    continue
                if k == (longest + 2) % (len(ring) - 1) and len(ring) == 5:
                    continue                            # the open end of the stairs
                (x0, y0), (x1, y1) = ring[k], ring[k + 1]
                ctx.put("rail", x0, y0, math.atan2(y1 - y0, x1 - x0), len=round(math.dist(ring[k], ring[k + 1]), 2),
                        h=1.0, c="#2F4A3A")
            ctx.put("mast", *ring[longest])


# ---------------------------------------------------------------- 2. the buildings
def buildings(scene: dict) -> None:
    """Construction date, floor count and materials of the BD TOPO footprint under each building."""
    ctx = Ctx(scene)
    rows = []
    for f in json.loads((config.RAW_DIR / "batiment.geojson").read_text(encoding="utf-8"))["features"]:
        g = ctx.local(shapely.force_2d(shape(f["geometry"])))
        if g.intersects(ctx.area):
            rows.append((g, f["properties"]))
    tree = shapely.STRtree([g for g, _ in rows])
    for b in scene["buildings"]:
        foot = shapely.make_valid(Polygon(b["polygon"][0], b["polygon"][1:]))
        hits = tree.query(foot, predicate="intersects")
        if not len(hits):
            continue
        g, p = rows[max(hits, key=lambda i: rows[i][0].intersection(foot).area)]
        year = (p.get("date_d_apparition") or "")[:4]
        b["year"] = int(year) if year.isdigit() else None
        b["floors"] = int(p["nombre_d_etages"]) if p.get("nombre_d_etages") else None
        b["walls_m"] = p.get("materiaux_des_murs") or None
        b["roof_m"] = p.get("materiaux_de_la_toiture") or None


# ---------------------------------------------------------------- 3. LiDAR HD roofs
def lidar_grid(smooth: bool = False) -> np.ndarray:
    """Height above the ground (MNH), 0.5 m cells, row 0 to the north; despeckled (and smoothed)."""
    x0, y0, x1, y1 = LIDAR_BOX
    w, h = round((x1 - x0) / LIDAR_RES), round((y1 - y0) / LIDAR_RES)
    a = np.fromfile(LIDAR / "MNH.bil", "<f4").reshape(h, w).astype(np.float32)
    a = np.where(np.isfinite(a) & (a > -5) & (a < 200), a, 0)
    pad = np.pad(a, 1, mode="edge")
    stack = np.stack([pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    a = np.median(stack, 0)                          # despeckle
    if not smooth:
        return a.astype(np.float32)
    pad = np.pad(a, 1, mode="edge")
    k = np.array([1, 2, 1], np.float32)
    k2 = (k[:, None] * k[None, :]) / 16
    return sum(k2[dy + 1, dx + 1] * pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
               for dy in (-1, 0, 1) for dx in (-1, 0, 1)).astype(np.float32)


def lidar(scene: dict, out_dir, mode: str = "raw") -> None:
    """Eave height of every building from the LiDAR. mode "raw": Blender reads the roof surface itself from
    the grid; mode "guide": the drawn roof gets the measured ridge height, and flat roofs stay flat."""
    ctx = Ctx(scene)
    grid = lidar_grid()
    path = out_dir / "mnh.npy"
    np.save(path, grid)
    x0, _, _, y1 = LIDAR_BOX
    meta = {"path": str(path), "x0": x0 - ctx.origin[0], "y1": y1 - ctx.origin[1], "res": LIDAR_RES}
    scene["meta"]["lidar"] = meta

    def sample(xs, ys):
        c = np.clip(((xs - meta["x0"]) / LIDAR_RES - 0.5).round().astype(int), 0, grid.shape[1] - 1)
        r = np.clip(((meta["y1"] - ys) / LIDAR_RES - 0.5).round().astype(int), 0, grid.shape[0] - 1)
        return grid[r, c]

    for b in scene["buildings"]:
        if b.get("style") in ("glasscourt", "pavilion"):
            continue                                     # Louvre: keep the drawn models
        foot = shapely.make_valid(Polygon(b["polygon"][0], b["polygon"][1:]))
        measure(b, foot, sample, mode)
    scene["meta"]["lidar_mode"] = mode


def measure(b, foot, sample, mode):
    if mode == "fused":
        return fuse(b, foot, sample)
    band = foot.difference(foot.buffer(-1.2)).intersection(foot.buffer(-0.3))
    pts = sample_points(band, 0.5)
    if len(pts) < 4:
        pts = sample_points(foot.buffer(-0.3), 0.5)
    if len(pts) < 4:
        return
    eave = float(np.percentile(sample(pts[:, 0], pts[:, 1]), 35 if mode == "guide" else 55))
    top = sample_points(foot.buffer(-1.5), 0.5)
    if len(top) < 4:
        top = pts
    heights = sample(top[:, 0], top[:, 1])
    peak = float(np.percentile(heights, 95))
    if eave < 2.5:
        return
    b["height"] = round(eave, 2)
    b["roof_height"] = round(min(max(peak - eave, 0.0), 9.0), 2)
    if mode == "raw":
        b["lidar"] = True
    else:
        b["flat_roof"] = peak - float(np.percentile(heights, 10)) < 1.0     # measured flat: a roof terrace


def simplify_profile(d, z, tol=0.2):
    """Douglas-Peucker on the roof section: a few straight slopes instead of half-metre steps."""
    keep = {0, len(d) - 1}

    def split(i, j):
        if j <= i + 1:
            return
        t = (d[i + 1:j] - d[i]) / max(d[j] - d[i], 1e-6)
        err = np.abs(z[i + 1:j] - (z[i] + t * (z[j] - z[i])))
        k = int(err.argmax())
        if err[k] > tol:
            keep.add(i + 1 + k)
            split(i, i + 1 + k)
            split(i + 1 + k, j)

    split(0, len(d) - 1)
    return [[round(float(d[k]), 2), round(float(z[k]), 2)] for k in sorted(keep)]


def fit_mansard(rd, rz, rn, eave0):
    """Least absolute error over the measured section of a mansard: gutter height, a steep brisis
    (width wb, rise hb, or none), then the gentle terrasson up to the ridge (at D from the facade, hr high)."""
    if len(rd) < 2:
        return eave0, 0.0, 0.0, 1.0, 0.0
    dmax = float(rd.max())
    shapes = [(0.0, 0.0)] + [(w, hgt) for w in np.arange(0.5, 2.51, 0.25) for hgt in np.arange(0.5, 5.01, 0.25)
                             if 1.5 <= hgt / w <= 6.0]
    best = None
    for e in eave0 + np.arange(-1.5, 3.01, 0.25):
        for w, hgt in shapes:
            Ds = np.arange(w + 0.5, max(dmax, w + 0.5) + 0.01, 0.5)
            hrs = hgt + np.arange(0.0, 9.01, 0.25)
            DD, HH = np.meshgrid(Ds, hrs, indexing="ij")          # (nD, nH)
            t = np.clip((rd[None, None] - w) / np.maximum(DD[..., None] - w, 1e-6), 0, 1)
            model = e + np.where(rd[None, None] < w, hgt * rd[None, None] / max(w, 1e-6), hgt + (HH[..., None] - hgt) * t)
            cost = (np.abs(model - rz[None, None]) * rn[None, None]).sum(-1) / rn.sum()
            cost += 0.02 * (w > 0)                                 # a brisis has to earn its place
            cost[(HH - hgt) > 1.0 * (DD - w)] = np.inf             # no terrasson steeper than 45 degrees
            i, j = np.unravel_index(cost.argmin(), cost.shape)
            if best is None or cost[i, j] < best[0]:
                best = (cost[i, j], float(e), float(w), float(hgt), float(DD[i, j]), float(HH[i, j]))
    return best[1:]


def fuse(b, foot, sample, nested=False):
    """Raw + guided LiDAR. The roof section (height against distance to the facade) is read from the survey,
    so slopes, break line and ridge are the real ones but stay straight; whatever stands out of that section
    (chimney stacks, dormers, roof rooms, glass roofs) is kept as its own block."""
    pts = sample_points(foot, 0.5)
    if len(pts) < 6:
        return
    z = sample(pts[:, 0], pts[:, 1])
    d = shapely.distance(foot.boundary, shapely.points(pts))
    edge = (d > 0.25) & (d < 0.9)                     # the foot of the brisis, just behind the gutter
    if edge.sum() < 4:
        edge = d < 1.5
    eave = float(np.percentile(z[edge], 30))
    if eave < 2.5:
        return
    # section: median height of every half-metre ring, then the Paris roof that fits it best
    step = 0.5
    bins = np.floor(d / step).astype(int)
    ring_d, ring_z, ring_n = [], [], []
    for k in range(bins.max() + 1):
        sel = bins == k
        if sel.sum() >= 3:
            ring_d.append((k + 0.5) * step)
            ring_z.append(float(np.median(z[sel])))
            ring_n.append(float(sel.sum()))
    eave, wb, hb, D, hr = fit_mansard(np.array(ring_d), np.array(ring_z), np.array(ring_n), eave)
    if wb == 0 and hr > 4.0 * D:                     # a cliff, not a roof: the gutter is higher
        eave, hr = eave + hr, 0.0
    b["height"] = round(eave, 2)
    b["roof_height"] = round(hr, 2)
    b["lidar"] = "fused"
    if hr < 0.8:                                     # a roof terrace
        b["flat_roof"] = True
        b["profile"] = None
        roof = np.full(len(pts), eave)
    else:
        b["profile"] = ([[0.0, 0.0], [wb, hb]] if wb > 0 else [[0.0, 0.0]]) + [[D, hr]]
        kd, kz = np.array(b["profile"]).T
        roof = eave + np.interp(d, kd, kz)
    # what stands out of the section, as blocks
    up = (z - roof > 0.9) & (d > 0.4)
    feats = []
    if up.any():
        cells = shapely.unary_union([shapely.box(x - 0.26, y - 0.26, x + 0.26, y + 0.26) for x, y in pts[up]])
        for g in shapely.get_parts(cells):
            if g.area < 0.7 or g.area > 0.6 * foot.area:
                continue
            inside = shapely.contains_xy(g, pts[:, 0], pts[:, 1]) & up
            if inside.sum() < 3:
                continue
            top = float(np.percentile(z[inside], 75))
            base = float(roof[inside].min())
            small = g.area < 12
            if top - base < (0.8 if small else 1.8) or (small and top - base > 4.0):
                continue                             # too low to see, part of the slope, or a tree over the roof
            shape = g.minimum_rotated_rectangle if small else g.buffer(0.4).buffer(-0.4).simplify(0.8)
            shape = shape.intersection(foot.buffer(-0.2))
            if shape.is_empty or not isinstance(shape, Polygon) or shape.area < 0.5:
                continue
            if not small and shape.buffer(-1.0).is_empty:
                continue                             # a thin strip along a slope: the fit, not a block
            f = {"polygon": [[[round(x, 2), round(y, 2)] for x, y in shape.exterior.coords[:-1]]],
                 "z0": round(base - 0.3, 2), "z1": round(min(top, base + 8), 2), "area": round(shape.area, 1)}
            if not nested and shape.area >= 30:      # an upper storey: its own surveyed roof, stepped back
                sub = {}
                fuse(sub, shape, sample, nested=True)
                if sub.get("height", 0) > base + 1.0:
                    f.update(height=sub["height"], profile=sub["profile"], features=sub["features"])
            feats.append(f)
    b["features"] = feats


def sample_points(geom, step):
    if geom.is_empty:
        return np.zeros((0, 2))
    x0, y0, x1, y1 = geom.bounds
    xs, ys = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(y0, y1, step) + step / 2)
    pts = np.column_stack([xs.ravel(), ys.ravel()])
    if not len(pts):
        return pts
    return pts[shapely.contains_xy(geom, pts[:, 0], pts[:, 1])]


# ---------------------------------------------------------------- 4. everything else from the city
LANES = {"Piste": "#A9BE98", "Piste cyclable": "#A9BE98", "Couloir bus": "#C9A58E", "Couloir mixte bus-vélo": "#C4AE92"}
SPECIES = {"Platane": 1, "Marronnier": 2, "Tilleul": 0, "Erable": 0, "Sophora": 1, "Micocoulier": 2}


def city(scene: dict, out_dir=None) -> None:
    ctx = Ctx(scene)
    road = union(scene["roads"])
    shapely.prepare(road)

    road_wide = road.buffer(0.3)
    road_edge = shapely.union_all([g.boundary for g in shapely.get_parts(road) if isinstance(g, Polygon)])
    for g, p in ctx.read("plan-de-voirie-pistes-cyclables-et-couloirs-de-bus"):
        colour = LANES.get(p.get("lib_classe"), "#C4AE92")
        ctx.slab(g.intersection(road_wide), 0.0, 0.125, colour)

    # traffic lights: one mast per signal group (the dataset lists every lamp head)
    seen = []
    for g, p in ctx.read("signalisation-tricolore"):
        if not ctx.land.contains(g) or any(g.distance(s) < 0.8 for s in seen):
            continue
        seen.append(g)
        pedestrian = "PI" in (p.get("lib_lumi_1") or "").upper() or "PIÉTON" in (p.get("lib_lumi_1") or "").upper()
        if road_edge.is_empty:
            continue
        to_road = road_edge.interpolate(road_edge.project(g))
        ctx.put("tlight", g.x, g.y, math.atan2(to_road.y - g.y, to_road.x - g.x), small=pedestrian)

    # parking: cars, motorbikes and bicycles in the surveyed bays
    for g, p in ctx.read("stationnement-sur-voie-publique-emprises"):
        for bay in shapely.get_parts(g.intersection(ctx.land)):
            if not isinstance(bay, Polygon) or bay.area < 2:
                continue
            u, long_side, short_side = axes(bay)
            c = bay.centroid
            regime = (p.get("regpri") or "").upper()
            places = max(int(p.get("placal") or 0), 1)
            kind = "moto" if "2 ROUES" in regime or "MOTO" in regime else "bike" if "VELO" in regime else "car"
            if kind == "car" and ("LIVRAISON" in regime or "GIG" in regime):
                ctx.slab(bay, 0.0, 0.115, "#D9C36A" if "LIVRAISON" in regime else "#8FA7C4")
                if ctx.rng.random() < 0.4:
                    ctx.put("car", c.x, c.y, math.atan2(u[1], u[0]), c="#F1EFE9", van=True)
                continue
            spacing = long_side / places if kind == "car" else (1.0 if kind == "moto" else 0.75)
            if typ := p.get("typsta"):
                angle = math.atan2(u[1], u[0]) + (math.pi / 2 if typ.startswith(("Bat", "Épi", "Epi")) else 0)
            else:
                angle = math.atan2(u[1], u[0])
            k = -long_side / 2 + spacing / 2
            while k < long_side / 2:
                x, y = c.x + u[0] * k, c.y + u[1] * k
                if bay.buffer(0.3).contains(Point(x, y)) and ctx.rng.random() < (0.85 if kind == "car" else 0.6):
                    ctx.put(kind, x, y, angle, c=ctx.rng.choice(CARS))
                k += max(spacing, 0.7)

    # carriage doors on the facades
    for g, _ in ctx.read("plan-de-voirie-portes-cocheres"):
        for p in shapely.get_parts(g):
            if not ctx.land.contains(p.centroid) or ctx.built.distance(p) > 3:
                continue
            near, ox, oy = ctx.facing(p.centroid)
            _, long_side, _ = axes(p)
            ctx.put("door", near.x, near.y, angle_out(ox, oy), w=round(min(max(long_side, 2.4), 4.5), 2),
                    c=ctx.rng.choice(["#2F4A3A", "#5B2A26", "#3A3F4A", "#5A4636"]))

    # street furniture, reassembled from the plan strokes and sorted by size
    def furniture(name, classify):
        for p in objects(ctx.read(name)):
            if not ctx.land.contains(p.centroid) or ctx.built.contains(p.centroid):
                continue
            u, long_side, short_side = axes(p)
            classify(p, p.centroid, math.atan2(u[1], u[0]), long_side, short_side)

    def environment(p, c, a, L, W):
        if L < 0.9:
            ctx.put("bin", c.x, c.y, a)
        elif W < 1.0 and L < 3.2:
            ctx.put("bench", c.x, c.y, a, len=round(L, 2))
        else:
            ctx.slab(p.buffer(-0.2), 0.0, 0.7, "#8A7A66")       # planter, with shrubs on top
            u = (math.cos(a), math.sin(a))
            for k in np.arange(-L / 2 + 0.6, L / 2 - 0.3, 1.1):
                ctx.put("shrub", c.x + u[0] * k, c.y + u[1] * k, a, r=round(min(W / 2.6, 0.55), 2))

    def concession(p, c, a, L, W):
        if L < 1.0:
            ctx.put("morris", c.x, c.y, a) if L > 0.6 else ctx.put("post", c.x, c.y, a, h=2.4, c="#2F4A3A")
        elif W < 0.8:
            ctx.put("panel", c.x, c.y, a, len=round(L, 2))
        else:
            ctx.slab(p.buffer(-0.25), 0.0, 2.6, "#3F5C4A")      # kiosk or public toilet

    def shelter(p, c, a, L, W):
        if L > 2.0:
            ctx.put("shelter", c.x, c.y, a, len=round(L, 2), wid=round(max(W, 1.2), 2))
        else:
            ctx.put("post", c.x, c.y, a, h=2.6, c="#2F4A3A")

    def bollard(p, c, a, L, W):
        if L < 0.9:
            ctx.put("post", c.x, c.y, a, h=0.9, c="#4A3B30")
        else:
            ctx.put("rail", c.x - math.cos(a) * L / 2, c.y - math.sin(a) * L / 2, a, len=round(L, 2), h=0.9, c="#4A3B30")

    furniture("plan-de-voirie-mobiliers-urbains-jardinieres-bancs-corbeilles-de-rue", environment)
    furniture("plan-de-voirie-mobiliers-urbains-kiosques-toilettes-publiques-panneaux-publicita", concession)
    furniture("plan-de-voirie-mobiliers-urbains-abris-voyageurs-points-darrets-bus", shelter)
    furniture("plan-de-voirie-mobiliers-urbains-bornes-barrieres-potelets", bollard)

    for g, _ in ctx.read("kiosques-de-presse"):
        if ctx.land.contains(g):
            ctx.put("kiosk", g.x, g.y, 0.0)
    for g, _ in ctx.read("fontaines-a-boire"):
        if ctx.land.contains(g):
            ctx.put("wallace", g.x, g.y, 0.0)
    for g, _ in ctx.read("sanisettesparis"):
        if ctx.land.contains(g):
            ctx.slab(g.buffer(1.4, cap_style=3), 0.0, 2.6, "#3F5C4A")

    # Vélib' stations: a row of grey-green bikes along the nearest kerb
    for g, p in ctx.read("velib-emplacement-des-stations"):
        if not ctx.land.contains(g) or road.is_empty:
            continue
        near, ox, oy = ctx.facing(g, road)
        ux, uy = oy, -ox                                # along the kerb; (ox, oy) points onto the pavement
        n = min(int(p.get("capacity") or 20), 40)
        for k in range(n):
            if ctx.rng.random() < 0.55:
                d = (k - n / 2) * 0.8
                ctx.put("bike", near.x + ux * d + ox * 1.2, near.y + uy * d + oy * 1.2,
                        math.atan2(oy, ox), c="#8AA39A")

    # low stone details drawn in front of the facades: steps, plinths, pillars
    for g, _ in ctx.read("plan-de-voirie-details-de-batis0"):
        if ctx.land.contains(g.centroid) and not ctx.built.contains(g.centroid) and g.length > 0.6:
            for part in shapely.get_parts(g):
                coords = list(part.coords)
                for (x0, y0), (x1, y1) in zip(coords, coords[1:]):
                    if math.dist((x0, y0), (x1, y1)) > 0.3:
                        ctx.put("rail", x0, y0, math.atan2(y1 - y0, x1 - x0), len=round(math.dist((x0, y0), (x1, y1)), 2),
                                h=0.25, c="#D8CCB4", wide=0.3)

    volumes(scene, ctx)
    protected(scene, ctx)
    trees(scene, ctx)


def volumes(scene: dict, ctx: Ctx) -> None:
    """Split each building into the cadastre's built volumes (R, R+1 ... R+8), so wings step up and down."""
    vols = [(g, p) for g, p in ctx.read("volumesbatisparis") if g.area > 6]
    parts = union([p["polygon"] for p in scene["parts"]])
    tree = shapely.STRtree([shapely.make_valid(Polygon(b["polygon"][0], b["polygon"][1:])) for b in scene["buildings"]])
    feet = tree.geometries
    keep_whole = [b for b in scene["buildings"] if b.get("style") in ("glasscourt", "pavilion")]
    out = list(keep_whole)
    used = set()
    for g, p in vols:
        for v in shapely.get_parts(shapely.make_valid(g)):
            if not isinstance(v, Polygon) or v.area < 6 or not ctx.land.contains(v.representative_point()):
                continue
            if not parts.is_empty and v.intersection(parts).area > 0.5 * v.area:
                continue
            hits = tree.query(v, predicate="intersects")
            if not len(hits):
                continue
            k = max(hits, key=lambda i: feet[i].intersection(v).area)
            parent = scene["buildings"][k]
            if parent in keep_whole:
                continue
            used.add(k)
            plan = p.get("l_plan_h") or ""
            floors = int(plan[2:]) + 1 if plan.startswith("R+") and plan[2:].isdigit() else 1 if plan == "R" else None
            b = {**parent, "polygon": ring_list(v.simplify(0.15)), "floors": floors or parent.get("floors"),
                 "palace": abs(feet[k].area) > 1500}
            b.pop("lidar", None)
            for key in ("flat_roof", "profile", "features"):
                b.pop(key, None)
            if floors == 1:
                b["height"], b["roof_height"] = 4.6, 0.0
            elif floors:
                b["height"] = 4.2 + (floors - 1) * 3.1
            out.append(b)
    # buildings the cadastre does not cover (public monuments) stay as they are
    out += [b for k, b in enumerate(scene["buildings"]) if k not in used and b not in keep_whole]
    scene["buildings"] = out
    if scene["meta"].get("lidar"):
        lidar_again(scene)


def lidar_again(scene):
    """Volumes replaced the footprints: read their eaves from the LiDAR too."""
    meta = scene["meta"]["lidar"]
    grid = np.load(meta["path"])

    def sample(xs, ys):
        c = np.clip(((xs - meta["x0"]) / meta["res"] - 0.5).round().astype(int), 0, grid.shape[1] - 1)
        r = np.clip(((meta["y1"] - ys) / meta["res"] - 0.5).round().astype(int), 0, grid.shape[0] - 1)
        return grid[r, c]

    for b in scene["buildings"]:
        if b.get("style") in ("glasscourt", "pavilion") or b.get("lidar"):
            continue
        measure(b, shapely.make_valid(Polygon(b["polygon"][0], b["polygon"][1:])), sample,
                scene["meta"].get("lidar_mode", "raw"))


def protected(scene: dict, ctx: Ctx) -> None:
    prot = unary_union([g for g, _ in ctx.read("plub_surf_pvp")])
    if prot.is_empty:
        return
    for b in scene["buildings"]:
        foot = shapely.make_valid(Polygon(b["polygon"][0], b["polygon"][1:]))
        if foot.intersection(prot).area > 0.4 * foot.area:
            b["protected"] = True


def trees(scene: dict, ctx: Ctx) -> None:
    """Surveyed street trees: their species picks the crown colour, their size the crown size."""
    rows = [(g, p) for g, p in ctx.read("les-arbres") if ctx.land.contains(g)]
    if not rows:
        return
    pts = shapely.points([(t[0], t[1]) for t in scene["trees"]] or np.zeros((0, 2)))
    tree = shapely.STRtree(pts)
    for g, p in rows:
        species = SPECIES.get((p.get("libellefrancais") or "").split()[0], 0) if p.get("libellefrancais") else 0
        h = num(p.get("hauteurenm")) or 8.0
        hit = tree.query_nearest(g, max_distance=2.5)
        entry = [round(g.x, 2), round(g.y, 2), round(min(max(h, 3), 14), 1), species]   # crowns of tall trees overlap
        if len(hit):
            scene["trees"][int(hit[0])] = entry
        else:
            scene["trees"].append(entry)
