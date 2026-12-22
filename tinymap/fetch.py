"""Download the open data for the area in config.ARRONDISSEMENTS into data/raw/<AREA_KEY>/.

OpenStreetMap comes from the Geofabrik Ile-de-France extract, read locally with pyosmium
(the Overpass API was overloaded, see git history).

Robustness:
- every request goes through one throttle (config.MIN_REQUEST_INTERVAL_S), well under 10 requests/s;
- retries with exponential backoff (Retry-After honoured); HTTP errors and timeouts make a tile
  split into 2x2 pieces (WFS startIndex limit, Overpass timeouts), at most MAX_SPLIT_DEPTH times;
- every file is written atomically (.part then rename), so an interrupted run never leaves a
  half-written cache and the next run resumes from the tiles already on disk;
- caches live under data/raw/<AREA_KEY>/, so another area never reuses them.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import requests
import shapely
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import unary_union

from . import config

HEADERS = {"User-Agent": config.USER_AGENT}
TO_LAMBERT = Transformer.from_crs("EPSG:4326", config.TARGET_CRS, always_xy=True)


class FetchError(RuntimeError):
    """The network or a service is unavailable: stop, the run can be resumed."""


class SplitRequest(Exception):
    """A request failed in a way that smaller requests may avoid (HTTP error, timeout, too big)."""


# ---------------------------------------------------------------- low-level I/O

_last_request = [0.0]


def _throttle() -> None:
    wait = _last_request[0] + config.MIN_REQUEST_INTERVAL_S - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_request[0] = time.monotonic()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _maybe_gunzip(data: bytes) -> bytes:
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


def _json_ok(data: bytes) -> None:
    json.loads(data)  # rejects HTML error pages served with a 200


def request(method: str, url: str, *, params=None, data=None, validate=_json_ok,
            attempts: int | None = None) -> bytes:
    """Return the body of a request. Retries transient failures; raises SplitRequest or FetchError."""
    last: Exception | None = None
    attempts = attempts or config.RETRY_ATTEMPTS
    for attempt in range(attempts):
        _throttle()
        wait = config.RETRY_BASE_S * 2**attempt
        try:
            resp = requests.request(
                method, url, params=params, data=data, headers=HEADERS,
                timeout=config.REQUEST_TIMEOUT_S,
            )
        except requests.Timeout as exc:
            last = SplitRequest(f"timeout: {exc}")
        except requests.ConnectionError as exc:
            last = FetchError(f"connection error: {exc}")
        else:
            code = resp.status_code
            if code == 429 or code >= 500:
                retry_after = resp.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.replace(".", "", 1).isdigit() else wait
                last = SplitRequest(f"HTTP {code}") if code != 429 else FetchError("HTTP 429")
            elif code >= 400:
                # Permanent for this query: no point retrying, a smaller request may work.
                raise SplitRequest(f"HTTP {code}: {resp.text[:200]!r}")
            else:
                body = _maybe_gunzip(resp.content)
                try:
                    validate(body)
                    return body
                except ValueError as exc:
                    last = FetchError(f"bad response body: {exc}")
        if attempt + 1 < attempts:
            print(f"  attempt {attempt + 1} failed ({last}); retrying in {wait:.0f}s")
            time.sleep(wait)
    assert last is not None
    raise last


# ---------------------------------------------------------------- geometry helpers

def to_lambert(geom):
    """Lon/lat shapely geometry -> EPSG:2154 metres."""
    def _project(coords: np.ndarray) -> np.ndarray:
        x, y = TO_LAMBERT.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([x, y])

    return shapely.transform(shapely.force_2d(geom), _project)


def area_wgs84():
    """Union of the selected arrondissements, lon/lat."""
    arr = json.loads((config.RAW_DIR / "arrondissements.geojson").read_bytes())
    geoms = [
        shape(f["geometry"])
        for f in arr["features"]
        if int(f["properties"]["c_ar"]) in config.ARRONDISSEMENTS
    ]
    if len(geoms) != len(config.ARRONDISSEMENTS):
        raise RuntimeError(f"arrondissements {config.ARRONDISSEMENTS} not all found")
    return unary_union(geoms)


def area_boundary_lambert():
    """Union of the selected arrondissements in EPSG:2154 metres (not shifted)."""
    g = to_lambert(area_wgs84())
    return shapely.make_valid(g) if not g.is_valid else g


def compute_bbox() -> tuple[float, float, float, float]:
    """(minlon, minlat, maxlon, maxlat) of the selected arrondissements plus the margin."""
    minx, miny, maxx, maxy = area_wgs84().bounds
    lat = (miny + maxy) / 2
    dlat = config.BBOX_MARGIN_M / 111_320
    dlon = config.BBOX_MARGIN_M / (111_320 * math.cos(math.radians(lat)))
    return (minx - dlon, miny - dlat, maxx + dlon, maxy + dlat)


def grid_tiles(bbox: tuple, area) -> list[tuple]:
    """Cut bbox into TILE_DEG_LON x TILE_DEG_LAT tiles, keeping those that touch the area."""
    minlon, minlat, maxlon, maxlat = bbox
    tiles = []
    lon = minlon
    while lon < maxlon:
        lat = minlat
        while lat < maxlat:
            t = (lon, lat, min(lon + config.TILE_DEG_LON, maxlon), min(lat + config.TILE_DEG_LAT, maxlat))
            if area.intersects(box(*t)):
                tiles.append(tuple(round(v, 6) for v in t))
            lat += config.TILE_DEG_LAT
        lon += config.TILE_DEG_LON
    return tiles


def _split4(t: tuple) -> list[tuple]:
    minlon, minlat, maxlon, maxlat = t
    midlon, midlat = (minlon + maxlon) / 2, (minlat + maxlat) / 2
    return [
        (minlon, minlat, midlon, midlat), (midlon, minlat, maxlon, midlat),
        (minlon, midlat, midlon, maxlat), (midlon, midlat, maxlon, maxlat),
    ]


def _tile_name(t: tuple) -> str:
    return "_".join(f"{v:.5f}" for v in t)


# ---------------------------------------------------------------- tiled fetch with cache

def fetch_tiled(kind: str, tile: tuple, fetch_fn, key_fn, force: bool, depth: int = 0) -> list:
    """Fetch one tile, cache it, and split it on SplitRequest. Returns the items of the tile."""
    cache = config.SPLIT_CACHE_DIR / kind / f"{_tile_name(tile)}.json"
    if cache.exists() and not force:
        return json.loads(cache.read_bytes())
    try:
        items = fetch_fn(tile)
    except SplitRequest as exc:
        if depth >= config.MAX_SPLIT_DEPTH:
            raise FetchError(f"{kind} tile {tile} still failing after splitting: {exc}") from exc
        print(f"  {kind}: split tile {tile} ({exc})")
        merged: dict = {}
        for sub in _split4(tile):
            for item in fetch_tiled(kind, sub, fetch_fn, key_fn, force, depth + 1):
                merged.setdefault(key_fn(item), item)
        items = list(merged.values())
    atomic_write(cache, json.dumps(items).encode())
    return items


def _feature_key(f: dict):
    props = f.get("properties") or {}
    return props.get("cleabs") or f.get("id") or hashlib.sha1(
        json.dumps(f, sort_keys=True).encode()
    ).hexdigest()


def _element_key(el: dict):
    return (el.get("type"), el.get("id")) if el.get("id") is not None else json.dumps(el, sort_keys=True)


def _write_feature_collection(dest: Path, features: list[dict]) -> None:
    atomic_write(dest, json.dumps({"type": "FeatureCollection", "features": features}).encode())


# ---------------------------------------------------------------- BD TOPO (WFS)

def _wfs_tile(layer: str, tile: tuple) -> list[dict]:
    minlon, minlat, maxlon, maxlat = tile
    features: list[dict] = []
    start = 0
    while True:
        if start >= config.WFS_MAX_START:
            raise SplitRequest(f"startIndex {start} too large")
        params = {
            "service": "WFS",
            "version": "2.0.0",
            "request": "GetFeature",
            "outputFormat": "application/json",
            "srsName": "EPSG:4326",
            "bbox": f"{minlon},{minlat},{maxlon},{maxlat},EPSG:4326",
            "typenames": f"BDTOPO_V3:{layer}",
            "count": config.WFS_PAGE,
            "startIndex": start,
            "sortBy": "cleabs",
        }
        body = request("GET", config.WFS_URL, params=params)
        batch = json.loads(body)["features"]
        features.extend(batch)
        if len(batch) < config.WFS_PAGE:
            return features
        start += config.WFS_PAGE


def fetch_wfs_layer(layer: str, tiles: list[tuple], force: bool) -> Path:
    dest = config.AREA_DIR / f"{layer}.geojson"
    if dest.exists() and not force:
        print(f"cached  {dest.relative_to(config.ROOT)}")
        return dest
    merged: dict = {}
    for i, tile in enumerate(tiles, 1):
        for f in fetch_tiled(f"wfs-{layer}", tile, lambda t: _wfs_tile(layer, t), _feature_key, force):
            merged.setdefault(_feature_key(f), f)
        if i % 20 == 0 or i == len(tiles):
            print(f"  {layer}: {i}/{len(tiles)} tiles, {len(merged)} features")
    _write_feature_collection(dest, list(merged.values()))
    print(f"wrote   {dest.relative_to(config.ROOT)} ({len(merged)} features)")
    return dest


# ---------------------------------------------------------------- opendata.paris.fr

def _opendata_tile(dataset: str, where_fmt: str, tile: tuple) -> list[dict]:
    minlon, minlat, maxlon, maxlat = tile
    # Lat/lon order for the opendata in_bbox() filter.
    where = where_fmt.format(minlat=minlat, minlon=minlon, maxlat=maxlat, maxlon=maxlon)
    url = config.OPENDATA_EXPORT_URL.format(dataset=dataset)
    body = request("GET", url, params={"where": where, "limit": -1})
    return json.loads(body)["features"]


def fetch_opendata(dataset: str, where_fmt: str, dest_name: str, tiles: list[tuple], force: bool) -> Path:
    dest = config.AREA_DIR / dest_name
    if dest.exists() and not force:
        print(f"cached  {dest.relative_to(config.ROOT)}")
        return dest
    merged: dict = {}
    for i, tile in enumerate(tiles, 1):
        fn = lambda t: _opendata_tile(dataset, where_fmt, t)  # noqa: E731
        for f in fetch_tiled(f"opendata-{dataset}", tile, fn, _feature_key, force):
            merged.setdefault(_feature_key(f), f)
        if i % 20 == 0 or i == len(tiles):
            print(f"  {dataset}: {i}/{len(tiles)} tiles, {len(merged)} features")
    _write_feature_collection(dest, list(merged.values()))
    print(f"wrote   {dest.relative_to(config.ROOT)} ({len(merged)} features)")
    return dest


# ---------------------------------------------------------------- OpenStreetMap (Geofabrik extract, pyosmium)

def download_osm_extract(force: bool = False) -> Path:
    """Download the Geofabrik extract with resume. Written as .part, checked against Content-Length, then renamed."""
    dest = config.OSM_PBF
    if dest.exists() and not force:
        print(f"cached  {dest.relative_to(config.ROOT)}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    head = requests.head(config.OSM_URL, headers=HEADERS, allow_redirects=True, timeout=60)
    head.raise_for_status()
    total = int(head.headers["Content-Length"])
    print(f"fetch   {config.OSM_URL} ({total / 1e6:.0f} MB)")
    for attempt in range(config.RETRY_ATTEMPTS):
        have = part.stat().st_size if part.exists() else 0
        if force or have > total:
            part.unlink(missing_ok=True)
            have = 0
        if have == total:
            break
        _throttle()
        headers = {**HEADERS, "Range": f"bytes={have}-"} if have else dict(HEADERS)
        try:
            with requests.get(config.OSM_URL, headers=headers, stream=True, allow_redirects=True,
                              timeout=(30, 120)) as r:
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
        except (requests.RequestException, OSError) as exc:
            wait = config.RETRY_BASE_S * 2**attempt
            print(f"  download attempt {attempt + 1} failed ({exc}); resuming in {wait:.0f}s")
            time.sleep(wait)
    size = part.stat().st_size if part.exists() else 0
    if size != total:
        raise FetchError(f"OSM extract incomplete: {size} of {total} bytes")
    import osmium  # noqa: PLC0415

    osmium.io.Reader(osmium.io.File(str(part), "pbf")).header()  # raises if this is not an OSM PBF file
    os.replace(part, dest)
    print(f"wrote   {dest.relative_to(config.ROOT)} ({total / 1e6:.0f} MB)")
    return dest


def _is_part(tags: dict) -> bool:
    return tags.get("building:part") not in (None, "no")


def _is_green(tags: dict) -> bool:
    return tags.get("leisure") in config.OSM_GREEN_LEISURE or tags.get("landuse") in config.OSM_GREEN_LANDUSE


def extract_osm(pbf: Path, bbox: tuple, out_dir: Path, force: bool = False) -> tuple[Path, Path]:
    """Read the extract once per pass with pyosmium and write osm_parts.json and osm_green.json.

    Output elements use the Overpass-like shape read by prepare: closed ways carry `geometry`,
    multipolygon relations carry `members` with their own `geometry` (rings are stitched in prepare).
    Only the bbox is kept; relation members are kept whole so their rings can be closed.
    """
    import osmium  # noqa: PLC0415

    parts_path, green_path = out_dir / "osm_parts.json", out_dir / "osm_green.json"
    if parts_path.exists() and green_path.exists() and not force:
        print(f"cached  {parts_path.relative_to(config.ROOT)}, {green_path.name}")
        return parts_path, green_path
    minlon, minlat, maxlon, maxlat = bbox

    def in_bbox(lat: float, lon: float, pad: float = 0.0) -> bool:
        return minlat - pad <= lat <= maxlat + pad and minlon - pad <= lon <= maxlon + pad

    class RelationScan(osmium.SimpleHandler):
        def __init__(self):
            super().__init__()
            self.rels: dict[int, tuple[dict, list]] = {}
            self.member_ids: set[int] = set()

        def relation(self, r):
            tags = {t.k: t.v for t in r.tags}
            if tags.get("type") != "multipolygon" or not (_is_part(tags) or _is_green(tags)):
                return
            members = [(m.ref, m.role) for m in r.members if m.type == "w"]
            self.rels[r.id] = (tags, members)
            self.member_ids.update(ref for ref, _ in members)

    class GeomScan(osmium.SimpleHandler):
        def __init__(self, member_ids: set[int]):
            super().__init__()
            self.member_ids = member_ids
            self.member_geom: dict[int, list] = {}
            self.ways: list[dict] = []
            self.trees: list[dict] = []

        def node(self, n):
            if n.tags.get("natural") == "tree" and n.location.valid() and in_bbox(n.location.lat, n.location.lon):
                self.trees.append({"type": "node", "id": n.id, "lat": n.location.lat, "lon": n.location.lon,
                                   "tags": {"natural": "tree"}})

        def way(self, w):
            if not w.nodes or not all(n.location.valid() for n in w.nodes):
                return
            coords = [{"lat": n.location.lat, "lon": n.location.lon} for n in w.nodes]
            if w.id in self.member_ids:
                self.member_geom[w.id] = coords
            tags = {t.k: t.v for t in w.tags}
            if w.is_closed() and (_is_part(tags) or _is_green(tags)):
                if any(in_bbox(c["lat"], c["lon"], 0.001) for c in coords):
                    self.ways.append({"type": "way", "id": w.id, "tags": tags, "geometry": coords})

    print("osm     pass 1/2: relations")
    rel_scan = RelationScan()
    rel_scan.apply_file(str(pbf))
    print(f"osm     {len(rel_scan.rels)} multipolygon relations, {len(rel_scan.member_ids)} member ways")
    print("osm     pass 2/2: ways and trees (with node locations)")
    geo = GeomScan(rel_scan.member_ids)
    geo.apply_file(str(pbf), locations=True)

    rel_elements, missing = [], 0
    for rid, (tags, members) in rel_scan.rels.items():
        mem = []
        for ref, role in members:
            coords = geo.member_geom.get(ref)
            if coords is None:
                missing += 1
                continue
            mem.append({"type": "way", "role": role, "geometry": coords})
        if not mem or not any(role == "outer" for _, role in members):
            continue
        if not any(in_bbox(c["lat"], c["lon"], 0.001) for m in mem for c in m["geometry"]):
            continue
        rel_elements.append({"type": "relation", "id": rid, "tags": tags, "members": mem})
    if missing:
        print(f"osm     WARNING {missing} member ways missing from the extract")

    all_elements = geo.ways + rel_elements
    parts = [e for e in all_elements if _is_part(e["tags"])]
    green = [e for e in all_elements if _is_green(e["tags"]) and not _is_part(e["tags"])]
    green += geo.trees
    atomic_write(parts_path, json.dumps({"elements": parts}).encode())
    atomic_write(green_path, json.dumps({"elements": green}).encode())
    print(f"wrote   {parts_path.name}: {len(parts)} elements, {green_path.name}: {len(green)} elements "
          f"({len(geo.trees)} trees)")
    return parts_path, green_path


# ---------------------------------------------------------------- IGN orthophotos (WMS)

def ortho_tiles(boundary) -> list[tuple[float, float, float, float]]:
    """1 km squares on a global EPSG:2154 grid that intersect boundary (Lambert metres)."""
    minx, miny, maxx, maxy = boundary.bounds
    s = config.ORTHO_TILE_M
    tiles = []
    x0 = math.floor(minx / s) * s
    while x0 < maxx:
        y0 = math.floor(miny / s) * s
        while y0 < maxy:
            t = (x0, y0, x0 + s, y0 + s)
            if boundary.intersects(box(*t)):
                tiles.append(t)
            y0 += s
        x0 += s
    return tiles


def ortho_path(t: tuple) -> Path:
    return config.ORTHO_DIR / f"E{int(t[0])}_N{int(t[1])}.jpg"


def _is_jpeg(data: bytes) -> None:
    if data[:3] != b"\xff\xd8\xff":
        raise ValueError(f"not a JPEG: {data[:120]!r}")


def fetch_ortho(tiles: list[tuple], force: bool) -> None:
    config.ORTHO_DIR.mkdir(parents=True, exist_ok=True)
    done = 0
    for i, t in enumerate(tiles, 1):
        dest = ortho_path(t)
        if dest.exists() and not force:
            continue
        params = {
            "service": "WMS",
            "version": "1.3.0",
            "request": "GetMap",
            "layers": config.WMS_LAYER,
            "styles": "",
            "crs": config.TARGET_CRS,
            "bbox": f"{t[0]},{t[1]},{t[2]},{t[3]}",
            "width": config.ORTHO_PX,
            "height": config.ORTHO_PX,
            "format": "image/jpeg",
        }
        body = request("GET", config.WMS_URL, params=params, validate=_is_jpeg)
        atomic_write(dest, body)
        done += 1
        if done % 20 == 0:
            print(f"  ortho: {i}/{len(tiles)} tiles")
    print(f"ortho   {len(tiles)} tiles ({done} downloaded, {len(tiles) - done} cached)")


# ---------------------------------------------------------------- orchestration

def fetch_all(force: bool = False) -> None:
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    config.AREA_DIR.mkdir(parents=True, exist_ok=True)
    arr_path = config.RAW_DIR / "arrondissements.geojson"
    if not arr_path.exists() or force:
        atomic_write(arr_path, request("GET", config.ARRONDISSEMENTS_URL, validate=_json_ok))
        print(f"fetch   {arr_path.relative_to(config.ROOT)}")

    print(f"area    {config.AREA_KEY}: arrondissements {config.ARRONDISSEMENTS[0]}..{config.ARRONDISSEMENTS[-1]}")
    area = area_wgs84()
    bbox = compute_bbox()
    minlon, minlat, maxlon, maxlat = bbox
    print(f"bbox    lon {minlon:.5f}..{maxlon:.5f}  lat {minlat:.5f}..{maxlat:.5f}")
    tiles = grid_tiles(bbox, area)
    print(f"tiles   {len(tiles)} x {config.TILE_DEG_LON}/{config.TILE_DEG_LAT} deg")

    for layer in config.WFS_LAYERS:
        fetch_wfs_layer(layer, tiles, force)

    fetch_opendata(
        "les-arbres", "in_bbox(geo_point_2d, {minlat}, {minlon}, {maxlat}, {maxlon})",
        "les-arbres.geojson", tiles, force,
    )
    fetch_opendata(
        "espaces_verts", "in_bbox(geom, {minlat}, {minlon}, {maxlat}, {maxlon})",
        "espaces_verts.geojson", tiles, force,
    )

    pbf = download_osm_extract(force)
    extract_osm(pbf, compute_bbox(), config.AREA_DIR, force)

    boundary = area_boundary_lambert()
    fetch_ortho(ortho_tiles(boundary), force)
