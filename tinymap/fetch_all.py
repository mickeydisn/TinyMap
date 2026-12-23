"""Everything for the whole of Paris that the enrich steps read, downloaded once.

    uv run python -m tinymap.fetch_all                # both
    uv run python -m tinymap.fetch_all paris|lidar    # one of them

- Ville de Paris open data: every dataset of tinymap.paris_open, whole (no box), in data/raw/paris_all/.
- IGN LiDAR HD rasters (MNH height above ground, MNT ground), 0.5 m, as 1 km tiles on the Lambert-93 grid
  that touch Paris: data/raw/lidar_paris/<layer>/<x km>_<y km>.bil (float32, 2000 x 2000, row 0 = north).
Already downloaded files are skipped, so the script can be stopped and run again.
"""
from __future__ import annotations

import concurrent.futures as cf
import sys
import time
import urllib.request

from shapely.geometry import box

from . import config, fetch, paris_open

PARIS_DIR = config.RAW_DIR / "paris_all"
LIDAR_DIR = config.RAW_DIR / "lidar_paris"
LAYERS = ["MNH", "MNT"]
WMS = ("https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&STYLES=&CRS=EPSG:2154"
       "&LAYERS=IGNF_LIDAR-HD_{layer}_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93"
       "&BBOX={x0},{y0},{x1},{y1}&WIDTH=2000&HEIGHT=2000&FORMAT=image/x-bil;bits=32")
TILE_BYTES = 2000 * 2000 * 4


def paris() -> None:
    PARIS_DIR.mkdir(parents=True, exist_ok=True)
    for name in paris_open.DATASETS:
        dest = PARIS_DIR / f"{name}.geojson"
        if dest.exists():
            continue
        t = time.time()
        try:
            data = paris_open.get(paris_open.API.format(name))
            tmp = dest.with_suffix(".part")
            tmp.write_text(__import__("json").dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.rename(dest)
            print(f"paris  {len(data['features']):8d}  {name}  {time.time() - t:.0f} s", flush=True)
        except Exception as error:
            print(f"paris  ERROR  {name}: {error}", flush=True)


def lidar_tiles():
    area = fetch.area_boundary_lambert().buffer(150)
    x0, y0, x1, y1 = (int(v // 1000) for v in area.bounds)
    return [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)
            if area.intersects(box(x * 1000, y * 1000, x * 1000 + 1000, y * 1000 + 1000))]


def lidar_one(layer: str, x: int, y: int) -> str:
    dest = LIDAR_DIR / layer / f"{x}_{y}.bil"
    if dest.exists() and dest.stat().st_size == TILE_BYTES:
        return "skip"
    url = WMS.format(layer=layer, x0=x * 1000, y0=y * 1000, x1=x * 1000 + 1000, y1=y * 1000 + 1000)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "tinymap/0.1"}),
                                        timeout=180) as r:
                body = r.read()
            if len(body) != TILE_BYTES:
                raise ValueError(f"{len(body)} bytes")
            tmp = dest.with_suffix(".part")
            tmp.write_bytes(body)
            tmp.rename(dest)
            return "ok"
        except Exception as error:
            last = error
            time.sleep(5 * (attempt + 1))
    return f"ERROR {last}"


def lidar() -> None:
    tiles = lidar_tiles()
    jobs = [(layer, x, y) for layer in LAYERS for x, y in tiles]
    for layer in LAYERS:
        (LIDAR_DIR / layer).mkdir(parents=True, exist_ok=True)
    print(f"lidar  {len(tiles)} tiles x {len(LAYERS)} layers", flush=True)
    done, t = 0, time.time()
    with cf.ThreadPoolExecutor(3) as pool:            # gentle with the Géoplateforme
        for (layer, x, y), status in zip(jobs, pool.map(lambda j: lidar_one(*j), jobs)):
            done += 1
            if status != "skip":
                print(f"lidar  {done}/{len(jobs)}  {layer} {x}_{y}  {status}  {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    what = sys.argv[1:] or ["paris", "lidar"]
    with cf.ThreadPoolExecutor(2) as pool:             # the two sources in parallel
        list(pool.map(lambda w: globals()[w](), what))
    print("done", flush=True)
