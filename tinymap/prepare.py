"""Turn the raw open data into data/processed/scene.json and ortho.json (contract in PLAN.md).

Everything is computed in EPSG:2154 metres, then shifted so the origin is the centre of the area.
Ground, water, green, roads and bridges are clipped to a 250 m grid (one small union per cell, never
one union of the whole city), so the renderer can cull them. Buildings and tree tests use STRtree.
"""

from __future__ import annotations

import json
import math
import re
import struct
import time
import unicodedata
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Point, Polygon, box, shape
from shapely.ops import unary_union

from . import config
from .fetch import area_boundary_lambert, ortho_path, ortho_tiles, to_lambert, TO_LAMBERT

SIMPLIFY_M = 0.3
MIN_AREA_M2 = 8.0
COORD_PRECISION_M = 0.1
DEDUP_M = 3.0
TREE_MIN_H, TREE_MAX_H, TREE_DEFAULT_H = 4.0, 16.0, 8.0
PARK_MIN_AREA_M2 = 3000.0
TREE_PER_M2 = 1 / 400  # below this density a park is considered to have "almost no trees"
SCATTER_STEP_M = 12.0

PARK_CATEGORIES = {"jardin", "parc", "square", "jardin partagé"}
NON_GROUND_GREEN = {"murs vegetalises"}


# ---------------------------------------------------------------- helpers

def _raw(name: str) -> Path:
    return config.AREA_DIR / name


def _read(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["features"]


def valid(geom):
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = shapely.make_valid(geom)
    return None if geom.is_empty else geom


def metric_geom(feature: dict):
    geom = feature.get("geometry")
    if not geom:
        return None
    return valid(to_lambert(valid(shape(geom))))


def polygons(geom) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    return [p for p in shapely.get_parts(geom) if isinstance(p, Polygon) and not p.is_empty]


def _num(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _position(props: dict) -> int:
    try:
        return int(props.get("position_par_rapport_au_sol"))
    except (TypeError, ValueError):
        return 0


def _union(geoms: list):
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    return unary_union(geoms) if geoms else Polygon()


def _tree(geoms: list):
    return shapely.STRtree(geoms)


def _points_hit(tree, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Boolean mask: which points fall inside (or touch) any geometry of the tree."""
    mask = np.zeros(len(xs), dtype=bool)
    if len(xs) and tree.geometries.size:
        hits = tree.query(shapely.points(xs, ys), predicate="intersects")
        mask[hits[0]] = True
    return mask


def dedup_points(points: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Keep the first point of every cluster closer than DEDUP_M (grid hash, O(n))."""
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    kept = []
    r2 = DEDUP_M * DEDUP_M
    for x, y, h in points:
        cx, cy = math.floor(x / DEDUP_M), math.floor(y / DEDUP_M)
        close = any(
            (px - x) ** 2 + (py - y) ** 2 < r2
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for px, py in grid.get((cx + dx, cy + dy), ())
        )
        if not close:
            kept.append((x, y, h))
            grid.setdefault((cx, cy), []).append((x, y))
    return kept


def _parse_length(value) -> float | None:
    """'12', '12 m', '12,5', '40 ft' or 40' -> metres."""
    if value is None:
        return None
    s = str(value).strip().lower()
    m = re.match(r"^([-+]?\d+(?:[.,]\d+)?)", s)
    if not m:
        return None
    v = float(m.group(1).replace(",", "."))
    if "'" in s or "ft" in s:
        v *= 0.3048
    return v if math.isfinite(v) else None


def _colour(value) -> str | None:
    """OSM colour -> '#rrggbb' (hex, 3/4/8/9-digit hex, or a common English name)."""
    if not value:
        return None
    s = str(value).strip().lower()
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        if len(h) in (6, 8) and re.fullmatch(r"[0-9a-f]+", h):
            return "#" + h[:6]
        return None
    return config.NAMED_COLOURS.get(re.sub(r"[\s_-]", "", s))


def _nearest_landmark(x: float, y: float, landmarks: list[dict], max_dist: float | None = None) -> dict | None:
    """Closest landmark whose radius contains (x, y); with max_dist, any landmark within that distance."""
    best, best_d = None, None
    for lm in landmarks:
        d = math.hypot(lm["x"] - x, lm["y"] - y)
        limit = lm["radius"] if max_dist is None else max_dist
        if d <= limit and (best_d is None or d < best_d):
            best, best_d = lm, d
    return best


# ---------------------------------------------------------------- landmarks and models

def load_landmarks() -> list[dict]:
    out = []
    for name, lon, lat, height, radius in config.LANDMARKS:
        x, y = TO_LAMBERT.transform(lon, lat)
        out.append({"name": name, "x": float(x), "y": float(y), "height": float(height), "radius": float(radius)})
    return out


def _norm_name(s: str) -> str:
    s = str(s).lower().replace("œ", "oe").replace("æ", "ae")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", s)


def _model_vertical_extent(path: Path) -> float | None:
    """Height of a model file in metres, before scaling.

    STL: binary, Y up (as in assets/models/SOURCES.md). GLB: the 3DMR files carry their height on the
    glTF Z axis (their published heights match Z, not Y), root node scale applied.
    """
    data = path.read_bytes()
    if path.suffix.lower() == ".stl":
        n = struct.unpack("<I", data[80:84])[0]
        dt = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        tri = np.frombuffer(data[84:84 + 50 * n], dtype=dt)
        ys = tri["v"][:, :, 1]
        return float(ys.max() - ys.min())
    if data[:4] == b"glTF":
        jl = struct.unpack("<I", data[12:16])[0]
        gltf = json.loads(data[20:20 + jl])
        lo, hi = [], []
        for mesh in gltf.get("meshes", []):
            for prim in mesh.get("primitives", []):
                acc = gltf["accessors"][prim["attributes"]["POSITION"]]
                lo.append(acc["min"][2])
                hi.append(acc["max"][2])
        scale = 1.0
        scene = gltf.get("scenes", [{}])[gltf.get("scene", 0)]
        for i in scene.get("nodes", []):
            s = gltf["nodes"][i].get("scale")
            if s:
                scale *= s[2]
        return (max(hi) - min(lo)) * scale if hi else None
    return None


def load_models(landmarks: list[dict]) -> list[dict]:
    """Models from assets/models/models.json (optional).

    Entries: {"name", "file" (relative to assets/models/), "height_m", "lat", "lon", "rotation_deg"}.
    The name is matched to a landmark (accents and punctuation ignored, aliases in config).
    Position: the entry's lat/lon when given, else the landmark's. Scale = height_m / file height.
    """
    path = config.MODELS_JSON
    if not path.exists():
        print("models  none (assets/models/models.json not found)")
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw.get("models", []) if isinstance(raw, dict) else raw
    out = []
    for m in entries:
        want = _norm_name(config.MODEL_NAME_ALIASES.get(m.get("name", ""), m.get("name", "")))
        lm = next((l for l in landmarks if _norm_name(l["name"]) == want), None)
        if lm is None:
            lm = next((l for l in landmarks if want and (want in _norm_name(l["name"]) or _norm_name(l["name"]) in want)), None)
        if lm is None:
            print(f"models  skip {m.get('name')!r}: no landmark with that name in config.LANDMARKS")
            continue
        height = _num(m.get("height_m", m.get("height"))) or lm["height"]
        file_path = config.MODELS_JSON.parent / str(m["file"])
        if not file_path.exists():
            print(f"models  skip {m.get('name')!r}: {file_path} does not exist")
            continue
        native = _model_vertical_extent(file_path)
        if not native:
            print(f"models  WARNING {file_path.name}: cannot read height, scale 1.0")
            native = height
        x, y = lm["x"], lm["y"]
        if _num(m.get("lat")) is not None and _num(m.get("lon")) is not None:
            x, y = TO_LAMBERT.transform(m["lon"], m["lat"])
        print(f"models  {lm['name']}: {file_path.name}, file height {native:.1f} m -> scale {height / native:.4f}")
        out.append({
            "file": str(file_path.relative_to(config.ROOT)), "x": float(x), "y": float(y), "z": 0.0,
            "rotation_deg": float(m.get("rotation_deg", 0.0)), "scale": round(height / native, 6),
            "name": lm["name"], "height": float(height), "radius": lm["radius"],
            "color": m.get("color"),
        })
    return out


# ---------------------------------------------------------------- OSM building:parts

def _osm_ring_segments(members: list[dict], role: str) -> list[list[tuple[float, float]]]:
    segs = []
    for m in members:
        if m.get("type") != "way" or m.get("role", "") != role or "geometry" not in m:
            continue
        seg = [(n["lon"], n["lat"]) for n in m["geometry"]]
        if len(seg) > 1:
            segs.append(seg)
    return segs


def _stitch(segs: list[list[tuple]]) -> list[list[tuple]]:
    """Join open way segments into closed rings by matching end points."""
    rings = []
    segs = [list(s) for s in segs]
    while segs:
        ring = segs.pop(0)
        progress = True
        while progress and ring[0] != ring[-1]:
            progress = False
            for i, s in enumerate(segs):
                if s[0] == ring[-1]:
                    ring += s[1:]
                elif s[-1] == ring[-1]:
                    ring += s[::-1][1:]
                elif s[-1] == ring[0]:
                    ring = s[:-1] + ring
                elif s[0] == ring[0]:
                    ring = s[::-1][:-1] + ring
                else:
                    continue
                segs.pop(i)
                progress = True
                break
        if ring[0] == ring[-1] and len(ring) >= 4:
            rings.append(ring)
    return rings


def _element_geom(el: dict):
    if el.get("type") == "way" and "geometry" in el:
        coords = [(n["lon"], n["lat"]) for n in el["geometry"]]
        if len(coords) < 4 or coords[0] != coords[-1]:
            return None
        return valid(to_lambert(valid(Polygon(coords))))
    if el.get("type") == "relation" and "members" in el:
        outers = [valid(Polygon(r)) for r in _stitch(_osm_ring_segments(el["members"], "outer"))]
        inners = [valid(Polygon(r)) for r in _stitch(_osm_ring_segments(el["members"], "inner"))]
        outers = [g for g in outers if g is not None]
        if not outers:
            return None
        outer = valid(to_lambert(unary_union(outers)))
        inners = [g for g in inners if g is not None]
        if outer is not None and inners:
            outer = valid(outer.difference(to_lambert(unary_union(inners))))
        return outer
    return None


def _part_attrs(tags: dict) -> dict:
    min_h = _parse_length(tags.get("min_height"))
    if min_h is None:
        levels = _num(tags.get("building:min_level", tags.get("min_level")))
        min_h = levels * config.PART_LEVEL_M if levels else 0.0
    height = _parse_length(tags.get("height"))
    if height is None:
        levels = _num(tags.get("building:levels", tags.get("levels")))
        height = levels * config.PART_LEVEL_M if levels else config.PART_HEIGHT_DEFAULT
    if height <= min_h:
        height = min_h + config.PART_LEVEL_M
    shape_ = (tags.get("roof:shape") or "flat").strip().lower()
    roof_h = _parse_length(tags.get("roof:height"))
    if roof_h is None:
        levels = _num(tags.get("roof:levels"))
        roof_h = levels * config.PART_LEVEL_M if levels else (0.0 if shape_ == "flat" else min(3.0, 0.3 * (height - min_h)))
    roof_h = min(max(roof_h, 0.0), height - min_h)
    return {
        "min_height": round(min_h, 2),
        "height": round(height, 2),
        "roof_shape": shape_,
        "roof_height": round(roof_h, 2),
        "wall_color": _colour(tags.get("building:colour")) or config.PART_WALL_DEFAULT,
        "roof_color": _colour(tags.get("roof:colour")) or config.PART_ROOF_DEFAULT,
    }


def _is_notable(tags: dict, height: float, near_lm: bool) -> bool:
    if near_lm or height >= config.PART_TALL_M:
        return True
    return any(k in tags for k in ("historic", "tourism", "man_made")) or tags.get("amenity") == "place_of_worship"


def _swallows(parts: list[dict]) -> set[int]:
    """Indices of outline parts whose footprint is made of smaller sub-parts that cover their height.

    Example: a tower drawn as one full-height outline plus its real sub-parts. The outline would hide them.
    """
    if not parts:
        return set()
    geoms = [p["geom"] for p in parts]
    tree = _tree(geoms)
    drop = set()
    pairs = tree.query(np.array(geoms, dtype=object), predicate="intersects")
    subs_of: dict[int, list[int]] = {}
    for i, j in zip(pairs[0], pairs[1]):
        if i == j:
            continue
        a, b = parts[i], parts[j]
        if b["geom"].area >= 0.8 * a["geom"].area:
            continue  # sub-parts are clearly smaller
        if b["min_height"] < a["min_height"] - 1 or b["height"] > a["height"] + 1:
            continue  # sub-parts must sit inside the outline's vertical range
        inter = a["geom"].intersection(b["geom"]).area
        if inter >= 0.8 * b["geom"].area:
            subs_of.setdefault(int(i), []).append(int(j))
    for i, subs in subs_of.items():
        a = parts[i]
        cover = unary_union([parts[j]["geom"] for j in subs]).intersection(a["geom"]).area
        top = max(parts[j]["height"] for j in subs)
        if cover >= 0.5 * a["geom"].area and top >= 0.9 * a["height"]:
            drop.add(i)
    return drop


def load_parts(boundary, landmarks: list[dict], model_names: set[str]) -> list[dict]:
    path = _raw("osm_parts.json")
    if not path.exists():
        print("parts   no OSM building:parts file")
        return []
    elements = json.loads(path.read_text())["elements"]
    shapely.prepare(boundary)
    raw_parts = []
    for el in elements:
        tags = el.get("tags", {})
        if tags.get("building:part") in (None, "no"):
            continue
        geom = _element_geom(el)
        if geom is None or geom.area < config.PART_MIN_AREA_M2:
            continue
        rep = geom.representative_point()
        if not boundary.contains(rep):
            continue
        attrs = _part_attrs(tags)
        near = _nearest_landmark(rep.x, rep.y, landmarks)
        near_any = near or _nearest_landmark(rep.x, rep.y, landmarks, config.PART_NEAR_LANDMARK_M)
        if not _is_notable(tags, attrs["height"], near_any is not None):
            continue
        if near is not None and near["name"] in model_names:
            continue  # replaced by a model: drop the OSM volume
        for g in polygons(geom):
            raw_parts.append({
                **attrs,
                "geom": g,
                "name": near["name"] if near else (tags.get("name") or None),
                "osm": f"{el.get('type')}/{el.get('id')}",
            })
    dropped = _swallows(raw_parts)
    parts = [p for i, p in enumerate(raw_parts) if i not in dropped]
    print(f"parts   {len(elements)} OSM elements, {len(raw_parts)} notable parts, "
          f"{len(dropped)} outlines dropped (cover their sub-parts)")
    return parts


# ---------------------------------------------------------------- BD TOPO and OSM green

def load_buildings(boundary, model_landmarks: list[dict]) -> list[tuple]:
    """(metric Polygon, attrs) per footprint part. Whole footprints, not clipped."""
    out = []
    for f in _read(_raw("batiment.geojson")):
        p = f["properties"]
        g = metric_geom(f)
        if g is None or not boundary.contains(g.representative_point()):
            continue
        if any(lm["radius"] > 0 and g.representative_point().distance(Point(lm["x"], lm["y"])) < lm["radius"]
               for lm in model_landmarks):
            continue  # the footprint of a landmark that has a model

        height = _num(p.get("hauteur"))
        if height is None or height <= 0:
            floors = _num(p.get("nombre_d_etages"))
            height = floors * 3.1 if floors and floors > 0 else 12.0

        top, bottom = _num(p.get("altitude_maximale_toit")), _num(p.get("altitude_minimale_toit"))
        roof = min(max(top - bottom, 0.0), 8.0) if top is not None and bottom is not None else 2.5

        attrs = {"height": height, "roof_height": roof, "kind": classify(p), "name": None}
        for part in polygons(g):
            out.append((part, attrs))
    return out


def classify(props: dict) -> str:
    nature = (props.get("nature") or "").lower()
    usage = (props.get("usage_1") or "").lower()
    if "glise" in nature or "chapelle" in nature:
        return "religious"
    if any(k in nature for k in ("monument", "arc de triomphe", "château", "chateau")) or nature.startswith("tour"):
        return "monument"
    if "industriel" in nature or usage == "commercial":
        return "commercial"
    if props.get("construction_legere") is True:
        return "light"
    return "house"


def drop_overlapped_buildings(buildings: list[tuple], parts: list[dict]) -> list[tuple]:
    """Drop BD TOPO footprints that are at least half covered by OSM parts (the parts replace them)."""
    if not buildings or not parts:
        return buildings
    bgeoms = np.array([b[0] for b in buildings], dtype=object)
    pgeoms = np.array([p["geom"] for p in parts], dtype=object)
    pairs = _tree(list(pgeoms)).query(bgeoms, predicate="intersects")
    if pairs.shape[1] == 0:
        return buildings
    inter = shapely.area(shapely.intersection(bgeoms[pairs[0]], pgeoms[pairs[1]]))
    covered = np.bincount(pairs[0], weights=inter, minlength=len(buildings))
    areas = shapely.area(bgeoms)
    keep = covered < 0.5 * areas
    print(f"buildings {int((~keep).sum())} BD TOPO footprints replaced by OSM parts")
    return [b for b, k in zip(buildings, keep) if k]


def load_water(boundary) -> list:
    geoms = []
    for f in _read(_raw("surface_hydrographique.geojson")):
        if _position(f["properties"]) < 0:
            continue  # underground / tunnelled water
        g = metric_geom(f)
        if g is not None:
            geoms.extend(polygons(g))
    return geoms


def load_roads() -> tuple[list, list]:
    """(all road surfaces, elevated road surfaces). Unclipped."""
    ground, elevated = [], []
    for f in _read(_raw("troncon_de_route.geojson")):
        p = f["properties"]
        pos = _position(p)
        if pos < 0 or p.get("fictif") or "escalier" in (p.get("nature") or "").lower():
            continue
        line = metric_geom(f)
        if line is None:
            continue
        width = _num(p.get("largeur_de_chaussee"))
        if not width or width <= 0:
            width = 5.0
        surface = line.buffer(width / 2, cap_style="flat", join_style="mitre")
        (elevated if pos > 0 else ground).extend(polygons(surface))
    return ground + elevated, elevated


def load_green() -> tuple[list, list]:
    """(green polygons, park polygons used for tree density and scatter). Unclipped."""
    polys, parks = [], []

    for f in _read(_raw("espaces_verts.geojson")):
        cat = (f["properties"].get("categorie") or "").strip().lower()
        if cat in NON_GROUND_GREEN:
            continue
        g = metric_geom(f)
        if g is None:
            continue
        polys.extend(polygons(g))
        if cat in PARK_CATEGORIES:
            parks.extend(polygons(g))

    for f in _read(_raw("zone_de_vegetation.geojson")):
        polys.extend(polygons(metric_geom(f)))

    for f in _read(_raw("zone_d_activite_ou_d_interet.geojson")):
        nature = (f["properties"].get("nature") or "").lower()
        if "jardin" in nature or "parc" in nature:
            polys.extend(polygons(metric_geom(f)))

    osm_path = _raw("osm_green.json")
    if osm_path.exists():
        for el in json.loads(osm_path.read_text())["elements"]:
            if el.get("type") != "way" or "geometry" not in el:
                continue
            g = _element_geom(el)
            if g is None:
                continue
            tags = el.get("tags", {})
            if "highway" in tags:
                continue  # paved squares (e.g. place Vendome) are not green
            polys.extend(polygons(g))
            if tags.get("leisure") in ("park", "garden"):
                parks.extend(polygons(g))
    return polys, parks


def load_trees(boundary) -> list[tuple[float, float, float]]:
    """Opendata trees (preferred) followed by OSM trees, in metres, inside the boundary."""
    xs, ys, hs = [], [], []
    for f in _read(_raw("les-arbres.geojson")):
        p = f["properties"]
        gp = p.get("geo_point_2d")
        if not gp:
            continue
        h = _num(p.get("hauteurenm"))
        xs.append(gp["lon"])
        ys.append(gp["lat"])
        hs.append(min(max(h, TREE_MIN_H), TREE_MAX_H) if h is not None else TREE_DEFAULT_H)

    osm_path = _raw("osm_green.json")
    if osm_path.exists():
        for el in json.loads(osm_path.read_text())["elements"]:
            if el.get("type") == "node" and el.get("tags", {}).get("natural") == "tree":
                xs.append(el["lon"])
                ys.append(el["lat"])
                hs.append(TREE_DEFAULT_H)
    if not xs:
        return []
    x, y = TO_LAMBERT.transform(np.array(xs), np.array(ys))
    x, y = np.asarray(x), np.asarray(y)
    inside = shapely.contains_xy(boundary, x, y)
    return [(float(a), float(b), float(c)) for a, b, c, k in zip(x, y, hs, inside) if k]


# ---------------------------------------------------------------- grid layers

def grid_cells(boundary):
    minx, miny, maxx, maxy = boundary.bounds
    g = config.GRID_M
    x0 = math.floor(minx / g) * g
    while x0 < maxx:
        y0 = math.floor(miny / g) * g
        while y0 < maxy:
            cell = box(x0, y0, x0 + g, y0 + g)
            if boundary.intersects(cell):
                yield cell
            y0 += g
        x0 += g


def clip_layers(boundary, water: list, roads: list, elevated: list, green: list) -> dict[str, list]:
    """Cut ground, water, green, roads and bridges per 250 m cell.

    Each cell only unions the features whose envelope touches it, so no giant union is needed.
    """
    water_t, road_t, elev_t, green_t = _tree(water), _tree(roads), _tree(elevated), _tree(green)
    water_arr, road_arr = np.array(water, dtype=object), np.array(roads, dtype=object)
    elev_arr, green_arr = np.array(elevated, dtype=object), np.array(green, dtype=object)
    out: dict[str, list] = {k: [] for k in ("ground", "water", "green", "roads", "bridges")}
    n_cells = 0
    for cell in grid_cells(boundary):
        bcell = boundary.intersection(cell)
        if bcell.is_empty:
            continue
        n_cells += 1
        w_idx = water_t.query(cell)
        w = shapely.intersection(shapely.union_all(water_arr[w_idx]), bcell) if len(w_idx) else Polygon()
        r_idx = road_t.query(cell)
        r = shapely.intersection(shapely.union_all(road_arr[r_idx]), bcell).difference(w) if len(r_idx) else Polygon()
        e_idx = elev_t.query(cell)
        br = shapely.intersection(shapely.union_all(elev_arr[e_idx]), w) if len(e_idx) and not w.is_empty else Polygon()
        g_idx = green_t.query(cell)
        gr = (
            shapely.intersection(shapely.union_all(green_arr[g_idx]), bcell).difference(w).difference(r)
            if len(g_idx) else Polygon()
        )
        ground = bcell.difference(w)
        for key, geom in (("ground", ground), ("water", w), ("green", gr), ("roads", r), ("bridges", br)):
            out[key].extend(polygons(geom))
    print(f"grid    {n_cells} cells of {config.GRID_M:.0f} m")
    return out


# ---------------------------------------------------------------- assembly

def _ring(coords) -> list[list[float]]:
    return [[round(float(x), 1), round(float(y), 1)] for x, y in list(coords)[:-1]]


def emit_polygons(geoms, shift) -> list:
    """Simplify, shift to the scene origin, round to 0.1 m.

    Input: polygons or geometries. Output: flat list of [exterior, hole1, ...] with unclosed rings.
    """
    out = []
    for geom in geoms:
        for part in polygons(geom):
            part = part.simplify(SIMPLIFY_M, preserve_topology=True)
            if part.is_empty or part.area < MIN_AREA_M2:
                continue
            part = shapely.set_precision(shift(part), COORD_PRECISION_M, mode="valid_output")
            for p in polygons(valid(part)):
                if p.area < MIN_AREA_M2:
                    continue
                out.append([_ring(p.exterior.coords), *[_ring(i.coords) for i in p.interiors]])
    return out


def scatter_trees(parks: list, boundary, obstacle_tree, tree_xy: np.ndarray, rng) -> list:
    """Fill low-density parks with a jittered grid of trees (not on buildings or water)."""
    tree_t = _tree(list(shapely.points(tree_xy[:, 0], tree_xy[:, 1]))) if len(tree_xy) else None
    scattered = []
    scattered_parks = 0
    for park in parks:
        if park.area < PARK_MIN_AREA_M2:
            continue
        inside = len(tree_t.query(park, predicate="intersects")) if tree_t is not None else 0
        if inside >= park.area * TREE_PER_M2:
            continue
        shapely.prepare(park)
        scattered_parks += 1
        px0, py0, px1, py1 = park.bounds
        gx, gy = np.meshgrid(
            np.arange(px0, px1, SCATTER_STEP_M), np.arange(py0, py1, SCATTER_STEP_M)
        )
        xs = gx.ravel() + rng.uniform(-3, 3, gx.size)
        ys = gy.ravel() + rng.uniform(-3, 3, gx.size)
        ok = shapely.contains_xy(park, xs, ys) & shapely.contains_xy(boundary, xs, ys)
        ok &= ~_points_hit(obstacle_tree, xs, ys)
        hs = rng.uniform(7.0, 11.0, gx.size)
        scattered.extend(zip(xs[ok].tolist(), ys[ok].tolist(), hs[ok].tolist()))
    return scattered, scattered_parks


def _fix_landmark_shapes(scene: dict) -> None:
    """Hand fixes where the open data renders badly."""
    marks = {l["name"]: l for l in scene["landmarks"]}

    # Pointed roofs only work on compact outlines; elsewhere they make huge fans. Soften very dark roof tags.
    for part in scene["parts"]:
        outer = Polygon(part["polygon"][0])
        compact = len(part["polygon"]) == 1 and outer.area > 0.85 * outer.convex_hull.area
        if part["roof_shape"] in ("pyramidal", "hipped", "gabled") and outer.area > 400 and not compact:
            part["roof_shape"], part["roof_height"] = "flat", 0.0
        colour = part.get("roof_color")
        if colour and sum(int(colour[i:i + 2], 16) for i in (1, 3, 5)) < 330:
            mixed = [(int(colour[i:i + 2], 16) + slate) // 2 for i, slate in zip((1, 3, 5), (125, 138, 150))]
            part["roof_color"] = "#%02x%02x%02x" % tuple(mixed)

    # The Invalides dome is gilded.
    mark = marks.get("Dôme des Invalides")
    if mark:
        for part in scene["parts"]:
            if part["roof_shape"] == "dome" and Polygon(part["polygon"][0]).centroid.distance(Point(mark["x"], mark["y"])) < 40:
                part["roof_color"] = "#c9a34a"

    # BD TOPO stores the Louvre pyramid as a 2 m slab: turn that footprint into a glass pyramid.
    mark = marks.get("Pyramide du Louvre")
    if mark:
        for i, b in enumerate(scene["buildings"]):
            ring = Polygon(b["polygon"][0])
            if ring.area > 600 and ring.centroid.distance(Point(mark["x"], mark["y"])) < 25:
                del scene["buildings"][i]
                scene["parts"].append({
                    "polygon": b["polygon"], "min_height": 0.0, "height": 21.6, "roof_shape": "pyramidal",
                    "roof_height": 21.6, "wall_color": "#8fbac6", "roof_color": "#8fbac6", "name": mark["name"],
                })
                break
        else:
            print("WARNING: Louvre pyramid footprint not found")

    # The Concorde obelisk is in neither source.
    mark = marks.get("Obélisque de la Concorde")
    if mark:
        x, y, r = mark["x"], mark["y"], 1.6
        scene["parts"].append({
            "polygon": [[[x - r, y - r], [x + r, y - r], [x + r, y + r], [x - r, y + r]]],
            "min_height": 0.0, "height": 23.0, "roof_shape": "pyramidal", "roof_height": 3.0,
            "wall_color": "#d9b98c", "roof_color": "#e3b95a", "name": mark["name"],
        })


def prepare(out_path: Path = config.SCENE_PATH) -> Path:
    t0 = time.monotonic()
    boundary = area_boundary_lambert()
    shapely.prepare(boundary)
    minx, miny, maxx, maxy = boundary.bounds
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    origin = np.array([cx, cy])

    def shift(g):
        return shapely.transform(g, lambda c: c - origin)

    landmarks = load_landmarks()
    models = load_models(landmarks)
    # A landmark with a model: its OSM parts and BD TOPO footprints around the model's position go.
    model_landmarks = [{"name": m["name"], "x": m["x"], "y": m["y"], "radius": m["radius"]} for m in models]
    model_names = {m["name"] for m in models}

    water = load_water(boundary)
    roads, elevated = load_roads()
    green, parks = load_green()
    print(f"loaded  water {len(water)}, roads {len(roads)}, green {len(green)}, parks {len(parks)}"
          f"  ({time.monotonic() - t0:.1f}s)")

    buildings = load_buildings(boundary, model_landmarks)
    parts = load_parts(boundary, landmarks, model_names)
    buildings = drop_overlapped_buildings(buildings, parts)
    print(f"loaded  buildings {len(buildings)}  ({time.monotonic() - t0:.1f}s)")

    layers = clip_layers(boundary, water, roads, elevated, green)
    print(f"clipped layers  ({time.monotonic() - t0:.1f}s)")

    # Obstacles for trees: footprints, parts and water, as one STRtree (no giant union).
    obstacle_geoms = [b[0] for b in buildings] + [p["geom"] for p in parts] + water
    obstacle_tree = _tree(obstacle_geoms)

    trees = load_trees(boundary)
    if trees:
        tx = np.array([t[0] for t in trees])
        ty = np.array([t[1] for t in trees])
        free = ~_points_hit(obstacle_tree, tx, ty)
        trees = [t for t, k in zip(trees, free) if k]
    trees = dedup_points(trees)
    rng = np.random.default_rng(42)
    tree_xy = np.array([(x, y) for x, y, _ in trees]) if trees else np.empty((0, 2))
    scattered, scattered_parks = scatter_trees(parks, boundary, obstacle_tree, tree_xy, rng)
    trees = dedup_points(trees + scattered)
    print(f"trees   ({time.monotonic() - t0:.1f}s)")

    b_shift = shift(boundary).bounds
    scene = {
        "meta": {
            "name": "Paris " + _area_label(),
            "area": config.AREA_KEY,
            "arrondissements": config.ARRONDISSEMENTS,
            "bounds": [round(v, 1) for v in b_shift],
            "origin_lambert": [round(cx, 1), round(cy, 1)],
            "grid_m": config.GRID_M,
        },
        "boundary": emit_polygons([boundary], shift),
        "ground": emit_polygons(layers["ground"], shift),
        "water": emit_polygons(layers["water"], shift),
        "green": emit_polygons(layers["green"], shift),
        "roads": emit_polygons(layers["roads"], shift),
        "bridges": emit_polygons(layers["bridges"], shift),
        "buildings": [],
        "parts": [],
        "landmarks": [
            {"name": lm["name"], "x": round(lm["x"] - cx, 1), "y": round(lm["y"] - cy, 1), "height": lm["height"]}
            for lm in landmarks
        ],
        "models": [
            {k: (round(m[k] - (cx if k == "x" else cy), 1) if k in ("x", "y") else m[k])
             for k in ("file", "x", "y", "z", "rotation_deg", "scale", "name", "height", "color")}
            for m in models
        ],
        "trees": [[round(x - cx, 1), round(y - cy, 1), round(h, 1)] for x, y, h in trees],
    }

    for geom, attrs in buildings:
        for poly in emit_polygons([geom], shift):
            scene["buildings"].append({
                "polygon": poly,
                "height": round(attrs["height"], 1),
                "roof_height": round(attrs["roof_height"], 1),
                "kind": attrs["kind"],
                "name": attrs["name"],
            })

    for p in parts:
        for poly in emit_polygons([p["geom"]], shift):
            scene["parts"].append({
                "polygon": poly,
                "min_height": p["min_height"],
                "height": p["height"],
                "roof_shape": p["roof_shape"],
                "roof_height": p["roof_height"],
                "wall_color": p["wall_color"],
                "roof_color": p["roof_color"],
                "name": p["name"],
            })

    _fix_landmark_shapes(scene)
    scene_bytes = json.dumps(scene, separators=(",", ":"), ensure_ascii=False).encode()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic(out_path, scene_bytes)
    write_ortho(boundary, cx, cy)

    _report(scene, water, layers, scattered_parks, len(scattered), landmarks, out_path, time.monotonic() - t0)
    return out_path


def _area_label() -> str:
    arrs = config.ARRONDISSEMENTS
    return f"{arrs[0]}" if len(arrs) == 1 else f"{arrs[0]}-{arrs[-1]}"


def _atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def write_ortho(boundary, cx: float, cy: float) -> None:
    tiles = []
    for t in ortho_tiles(boundary):
        p = ortho_path(t)
        if not p.exists():
            print(f"ortho   missing {p.name}, run fetch")
            continue
        tiles.append({
            "file": str(p.relative_to(config.ROOT)),
            "bounds": [round(t[0] - cx, 1), round(t[1] - cy, 1), round(t[2] - cx, 1), round(t[3] - cy, 1)],
        })
    config.ORTHO_JSON.parent.mkdir(parents=True, exist_ok=True)
    _atomic(config.ORTHO_JSON, json.dumps({"tiles": tiles}, separators=(",", ":")).encode())
    print(f"ortho   {len(tiles)} tiles -> {config.ORTHO_JSON}")


def _report(scene, water, layers, scattered_parks, scattered_n, landmarks, out_path, elapsed):
    def count(key):
        return len(scene[key])

    heights = np.array([b["height"] for b in scene["buildings"]]) if scene["buildings"] else np.array([0.0])
    kinds: dict[str, int] = {}
    for b in scene["buildings"]:
        kinds[b["kind"]] = kinds.get(b["kind"], 0) + 1
    print(f"boundary  {count('boundary')} polygon(s)")
    print(f"ground    {count('ground')} polygons")
    print(f"water     {count('water')} polygons")
    print(f"roads     {count('roads')} polygons")
    print(f"bridges   {count('bridges')} polygons")
    print(f"green     {count('green')} polygons")
    print(f"buildings {count('buildings')} {kinds}")
    print(f"parts     {count('parts')} ({sum(1 for p in scene['parts'] if p['name'])} named)")
    print(f"landmarks {count('landmarks')}, models {count('models')}")
    print(f"heights   median {np.median(heights):.1f} m, p95 {np.percentile(heights, 95):.1f} m, max {heights.max():.1f} m")
    print(f"trees     {count('trees')} (scattered {scattered_n} in {scattered_parks} low-density parks)")
    print(f"size      {out_path.stat().st_size / 1e6:.2f} MB -> {out_path}")
    print(f"time      {elapsed:.1f} s")

    # Sanity points (lon, lat). Water and green are checked by distance to the feature.
    water_u = unary_union(water) if water else Polygon()
    checks = {
        "Seine at Pont Neuf": (2.34145, 48.85720, water_u),
        "Tuileries": (2.32700, 48.86340, None),
    }
    for name, (lon, lat, geom) in checks.items():
        x, y = TO_LAMBERT.transform(lon, lat)
        if geom is not None:
            print(f"check     {name}: distance to water {geom.distance(Point(x, y)):.1f} m")
        else:
            hit = any(polygon_contains(poly, x - scene["meta"]["origin_lambert"][0],
                                       y - scene["meta"]["origin_lambert"][1]) for poly in scene["green"])
            print(f"check     {name}: inside green polygon: {hit}")
    eiffel = [p for p in scene["parts"] if p["name"] == "Tour Eiffel"]
    print(f"check     Eiffel Tower parts: {len(eiffel)}")


def polygon_contains(poly_rings: list, x: float, y: float) -> bool:
    return shapely.contains_xy(Polygon(poly_rings[0], poly_rings[1:]), x, y)
