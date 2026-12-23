"""Small things that make the streets alive: kerbs, crossings, vehicles, lamps, people, parasols and the
Buren columns. Positions follow the BD TOPO street axes; the vehicles and people themselves are made up.

`add(scene)` fills scene["props"]; render/haussmann.py draws them.
"""
from __future__ import annotations

import json
import math
import random

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon, box, shape
from shapely.ops import unary_union

from . import config
from .prepare import TO_LAMBERT

BUREN = (-713.0, 526.0)                  # Cour d'honneur of the Palais-Royal, in scene metres
FOUNTAIN = (-651.7, 696.2)               # centre of the Palais-Royal garden basin
LOUVRE = (-1060, 150, -540, 470)         # zone where pavilions and covered courtyards are recognised
ROAD_SCALE, MIN_ROAD = 1.5, 6.0          # carriageways are drawn wider than surveyed, to read on the map
CARS = ["#B8483B", "#3D5F8F", "#E8E4DA", "#2F3237", "#D8B25A", "#8C9AA5", "#3E7A5E"]
CLOTHES = ["#B8483B", "#2E4565", "#33333A", "#D8B25A", "#3E7A5E", "#7A4E7E", "#E07A4F"]
PARASOLS = ["#B8483B", "#E8E0CF", "#2F5446", "#D8B25A"]


def tag_louvre(scene: dict) -> None:
    """Small very tall volumes are pavilions; volumes standing in another one's hole are glazed courtyards."""
    zone = box(*LOUVRE)
    inside = [b for b in scene["buildings"] if zone.contains(Polygon(b["polygon"][0]).representative_point())]
    holes = [(Polygon(h), b) for b in inside for h in b["polygon"][1:]]
    for b in inside:
        footprint = Polygon(b["polygon"][0])
        b["style"] = "louvre"
        if footprint.area < 500 and b["height"] >= 38:
            b["style"] = "pavilion"
        elif any(owner is not b and hole.buffer(3).contains(footprint) for hole, owner in holes):
            b["style"] = "glasscourt"


def add(scene: dict, seed: int = 7, road_scale: float = ROAD_SCALE) -> None:
    rng = random.Random(seed)
    tag_louvre(scene)
    origin = np.array(scene["meta"]["origin_lambert"])

    def local(coords):
        x, y = TO_LAMBERT.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([x, y]) - origin

    def union(polys):
        return unary_union([shapely.make_valid(Polygon(p[0], p[1:])) for p in polys])

    land = union(scene["boundary"]).buffer(-2)
    built = union([b["polygon"] for b in scene["buildings"] + scene["parts"]])
    blocked = unary_union([built.buffer(1.0), union(scene["water"]).buffer(1.0)])
    free = land.difference(blocked)
    shapely.prepare(free)
    props: list[dict] = []

    def put(kind, x, y, angle=0.0, **extra):
        if free.contains(Point(x, y)):
            props.append({"type": kind, "x": round(x, 2), "y": round(y, 2), "a": round(angle, 3), **extra})
            return True
        return False

    streets = []
    for feature in json.loads((config.RAW_DIR / "troncon_de_route.geojson").read_text())["features"]:
        p = feature["properties"]
        if not p.get("largeur_de_chaussee") or p.get("position_par_rapport_au_sol") not in (None, "0", 0):
            continue
        line = shapely.transform(shapely.force_2d(shape(feature["geometry"])), local)
        name = (p.get("nom_collaboratif_gauche") or "").upper()
        if line.intersects(land) and not name.startswith(("GAL", "PAS", "PSTY")):  # arcaded galleries: on foot
            streets.append((line, max(float(p["largeur_de_chaussee"]) * road_scale, MIN_ROAD)))

    def walk(line: LineString, start: float, step):
        d = start
        while d < line.length:
            a, b = line.interpolate(max(d - 0.5, 0)), line.interpolate(min(d + 0.5, line.length))
            yield line.interpolate(d), math.atan2(b.y - a.y, b.x - a.x)
            d += step()

    for line, width in streets:
        half = width / 2
        for side in (-1, 1):
            for point, angle in walk(line, 1.0, lambda: 2.0):
                nx, ny = -math.sin(angle) * side, math.cos(angle) * side
                put("kerb", point.x + nx * half, point.y + ny * half, angle)
            for point, angle in walk(line, rng.uniform(6, 14), lambda: 22.0):
                nx, ny = -math.sin(angle) * side, math.cos(angle) * side
                put("lamp", point.x + nx * (half + 0.8), point.y + ny * (half + 0.8), angle)
        for point, angle in walk(line, rng.uniform(4, 20), lambda: rng.uniform(11, 34)):
            lane = min(half / 2, 2.2) if width >= 6 else 0.0
            side = rng.choice((-1, 1))
            x, y = point.x - math.sin(angle) * lane * side, point.y + math.cos(angle) * lane * side
            if width >= 7 and rng.random() < 0.08:
                put("bus", x, y, angle)
            else:
                put("car", x, y, angle, c=rng.choice(CARS))
        if width >= 5 and line.length > 30:
            for d in (6.0, line.length - 6.0):
                point, angle = next(walk(line, d, lambda: 1e9))
                offset = -half + 0.5
                while offset < half:
                    put("stripe", point.x - math.sin(angle) * offset, point.y + math.cos(angle) * offset, angle)
                    offset += 1.1

    carriageway = unary_union([line.buffer(width / 2) for line, width in streets])
    pavement = free.difference(carriageway)
    shapely.prepare(pavement)

    def rings(geom):
        return [[[[round(x, 2), round(y, 2)] for x, y in list(r.coords)[:-1]] for r in (p.exterior, *p.interiors)]
                for p in shapely.get_parts(geom) if isinstance(p, Polygon) and p.area > 4]

    green = union(scene["green"])
    scene["roads"] = rings(carriageway.intersection(land).difference(built.buffer(1.2)).difference(green))

    for line, width in streets:                              # dashed centre line
        if width >= 9:
            for point, angle in walk(line, 3.0, lambda: 6.0):
                put("dash", point.x, point.y, angle)

    # paving joints on the squares, in short pieces so that every tile finds them
    paved = pavement.difference(green).buffer(-1.0)
    minx, miny, maxx, maxy = land.bounds
    for horizontal, lo, hi in ((True, miny, maxy), (False, minx, maxx)):
        for v in np.arange(lo, hi, 7.0):
            line = LineString([(minx, v), (maxx, v)] if horizontal else [(v, miny), (v, maxy)])
            for part in shapely.get_parts(line.intersection(paved)):
                if not isinstance(part, LineString):
                    continue
                for d in np.arange(0, part.length, 6.0):
                    a, b = part.interpolate(d), part.interpolate(min(d + 6.0, part.length))
                    if a.distance(b) > 0.5:
                        props.append({"type": "joint", "x": round(a.x, 2), "y": round(a.y, 2),
                                      "a": round(math.atan2(b.y - a.y, b.x - a.x), 3), "len": round(a.distance(b), 2)})

    x, y = FOUNTAIN
    radius = 12.0
    props.append({"type": "fountain", "x": x, "y": y, "a": 0.0})     # stands in the surveyed basin
    for k in range(10):                                     # benches and strollers around the basin
        a = k * math.tau / 10
        put("bench", x + (radius + 5) * math.cos(a), y + (radius + 5) * math.sin(a), a + math.pi / 2)
        put("person", x + (radius + 7) * math.cos(a + 0.3), y + (radius + 7) * math.sin(a + 0.3), a,
            c=rng.choice(CLOTHES))

    def scatter(area, spacing):
        if area.is_empty:
            return
        shapely.prepare(area)
        minx, miny, maxx, maxy = area.bounds
        for x in np.arange(minx, maxx, spacing):
            for y in np.arange(miny, maxy, spacing):
                point = Point(x + rng.uniform(0, spacing), y + rng.uniform(0, spacing))
                if area.contains(point):
                    yield point

    buren = box(BUREN[0] - 24, BUREN[1] - 15, BUREN[0] + 24, BUREN[1] + 15)
    for x in np.arange(buren.bounds[0], buren.bounds[2], 3.2):
        for y in np.arange(buren.bounds[1], buren.bounds[3], 3.2):
            put("column", float(x), float(y), h=rng.choice((0.6, 0.6, 1.1, 1.1, 1.8, 3.0)))

    for point in scatter(pavement.difference(buren), 12.0):   # walkers, in small groups with gaps between
        for _ in range(rng.choice((0, 0, 0, 0, 1, 2, 2, 5))):
            put("person", point.x + rng.uniform(-1.6, 1.6), point.y + rng.uniform(-1.6, 1.6),
                rng.uniform(0, math.tau), c=rng.choice(CLOTHES))

    # café terraces: on pavement just off some facades
    for point in scatter(built.buffer(3.2).difference(built.buffer(2.2)).intersection(pavement), 9.0):
        if rng.random() < 0.16:
            colour = rng.choice(PARASOLS)
            for k in range(3):
                put("parasol", point.x + 2.4 * k, point.y, c=colour)

    scene["props"] = props
