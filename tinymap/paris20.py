"""Version 20 of the whole of Paris: the ink map with the LiDAR roofs of the Palais-Royal sample tile.

    uv run python -m tinymap.paris20 shard        # cut every source into 1 km chunks (streamed)
    uv run python -m tinymap.paris20 chunks [-j N] [KEY ...]   # enrich every chunk (or the KEYs, e.g. 651_6862)
    uv run python -m tinymap.paris20 merge        # one scene for the renderer
    uv run python -m tinymap.paris20 render [--only R0-R1,C0-C1]   # ink tiles, version 9 render settings
    uv run python -m tinymap.paris20 strips N     # the same, in N Blender processes side by side
    uv run python -m tinymap.paris20 web          # Deep Zoom website
    uv run python -m tinymap.paris20 serve        # http://127.0.0.1:8002

Version 20, on each 1 km chunk (Lambert 93 kilometre squares, with a context margin):
street life, real streets, BD TOPO buildings, LiDAR eaves, Ville de Paris city data, then the roofs fitted
to the LiDAR with party walls (roofs.fit_scene), the roof catalogue, the dormers and stacks seen in the
LiDAR, the roof materials of the IGN ortho, and the LiDAR pen strokes (one drape raster per chunk).
"""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from shapely.geometry import Point, Polygon, box

from . import config

CHUNK = 1000                 # metres, on the Lambert 93 kilometre grid (as the LiDAR and ortho tiles)
MARGIN = 60                  # context around a chunk: neighbours for party walls, data on the seams
WORK = config.PROCESSED_DIR / "paris20"
SHARDS, CHUNKS = WORK / "shards", WORK / "chunks"
SCENE = WORK / "scene.json"
LIDAR_DIR = config.RAW_DIR / "lidar_paris" / "MNH"
TILES = config.OUT_DIR / "paris20" / "ink"
WEB = config.OUT_DIR / "web-paris20"
DRAPE_RES = 0.1
PAPER = (247, 240, 222)
SOURCES = [config.RAW_DIR / "ar1-20" / "batiment.geojson", config.RAW_DIR / "ar1-20" / "troncon_de_route.geojson"]
SOURCES += sorted((config.RAW_DIR / "paris_all").glob("*.geojson"))


def base_scene():
    return json.loads(config.SCENE_PATH.read_text(encoding="utf-8"))


def keys_of(scene):
    """Kilometre squares (Lambert x, y in km) touching the city."""
    ox, oy = scene["meta"]["origin_lambert"]
    land = shapely.union_all([Polygon(r[0], r[1:]) for r in scene["boundary"]])
    x0, y0, x1, y1 = land.bounds
    out = []
    for X in range(math.floor((x0 + ox) / CHUNK), math.floor((x1 + ox) / CHUNK) + 1):
        for Y in range(math.floor((y0 + oy) / CHUNK), math.floor((y1 + oy) / CHUNK) + 1):
            if land.intersects(core_box(X, Y, ox, oy)):
                out.append((X, Y))
    return out


def core_box(X, Y, ox, oy):
    return box(X * CHUNK - ox, Y * CHUNK - oy, (X + 1) * CHUNK - ox, (Y + 1) * CHUNK - oy)


def key_name(k):
    return f"{k[0]}_{k[1]}"


# ---------------------------------------------------------------- 1. shards
def _bbox(coords, acc):
    if isinstance(coords[0], (int, float)):
        acc[0], acc[1] = min(acc[0], coords[0]), min(acc[1], coords[1])
        acc[2], acc[3] = max(acc[2], coords[0]), max(acc[3], coords[1])
    else:
        for c in coords:
            _bbox(c, acc)


def shard_one(src: Path, keys: list) -> str:
    import ijson
    from .prepare import TO_LAMBERT
    keyset = set(map(tuple, keys))
    files, first = {}, {}

    def out(k):
        if k not in files:
            d = SHARDS / key_name(k)
            d.mkdir(parents=True, exist_ok=True)
            files[k] = open(d / f"{src.stem}.part", "w", encoding="utf-8")
            files[k].write('{"type":"FeatureCollection","features":[')
            first[k] = True
        return files[k]

    def flush(batch):
        if not batch:
            return
        bb = np.array([b for _, b in batch])
        xa, ya = TO_LAMBERT.transform(bb[:, 0], bb[:, 1])
        xb, yb = TO_LAMBERT.transform(bb[:, 2], bb[:, 3])
        for (feat, _), x0, y0, x1, y1 in zip(batch, xa, ya, xb, yb):
            text = None
            for X in range(math.floor((x0 - MARGIN) / CHUNK), math.floor((x1 + MARGIN) / CHUNK) + 1):
                for Y in range(math.floor((y0 - MARGIN) / CHUNK), math.floor((y1 + MARGIN) / CHUNK) + 1):
                    if (X, Y) in keyset:
                        text = text or json.dumps(feat, ensure_ascii=False, separators=(",", ":"))
                        f = out((X, Y))
                        f.write(text if first[(X, Y)] else "," + text)
                        first[(X, Y)] = False
        batch.clear()

    n, batch = 0, []
    with open(src, "rb") as fh:
        for feat in ijson.items(fh, "features.item", use_float=True):
            g = feat.get("geometry")
            if not g or not g.get("coordinates"):
                continue
            acc = [1e9, 1e9, -1e9, -1e9]
            _bbox(g["coordinates"], acc)
            batch.append((feat, acc))
            n += 1
            if len(batch) >= 20000:
                flush(batch)
    flush(batch)
    for k in keyset:                                   # every chunk gets every dataset, maybe empty
        f = out(k)
        f.write("]}")
        f.close()
        p = SHARDS / key_name(k) / f"{src.stem}.part"
        p.rename(p.with_suffix(".geojson"))
    return f"{src.stem}: {n} features"


def shard():
    keys = keys_of(base_scene())
    todo = [s for s in SOURCES if not all((SHARDS / key_name(k) / f"{s.stem}.geojson").exists() for k in keys)]
    print(f"shard: {len(keys)} chunks, {len(todo)} of {len(SOURCES)} sources to cut", flush=True)
    todo.sort(key=lambda p: -p.stat().st_size)
    with ProcessPoolExecutor(6) as pool:
        for fut in as_completed([pool.submit(shard_one, s, keys) for s in todo]):
            print("shard", fut.result(), flush=True)


# ---------------------------------------------------------------- 2. one chunk
def lidar_window(lx0, ly0, lx1, ly1, res=0.5):
    """MNH heights over a Lambert box from the 1 km tiles (row 0 to the north), despeckled."""
    from scipy import ndimage
    w, h = round((lx1 - lx0) / res), round((ly1 - ly0) / res)
    a = np.zeros((h, w), np.float32)
    n = round(CHUNK / res)
    for X in range(math.floor(lx0 / CHUNK), math.floor((lx1 - 1e-6) / CHUNK) + 1):
        for Y in range(math.floor(ly0 / CHUNK), math.floor((ly1 - 1e-6) / CHUNK) + 1):
            p = LIDAR_DIR / f"{X}_{Y}.bil"
            if not p.exists():
                continue
            t = np.fromfile(p, "<f4").reshape(n, n)
            # tile cells: columns from X*CHUNK, rows from (Y+1)*CHUNK down
            c0 = round((X * CHUNK - lx0) / res)
            r0 = round((ly1 - (Y + 1) * CHUNK) / res)
            sr0, sc0 = max(0, -r0), max(0, -c0)
            dr0, dc0 = max(0, r0), max(0, c0)
            hh, ww = min(n - sr0, h - dr0), min(n - sc0, w - dc0)
            if hh > 0 and ww > 0:
                a[dr0:dr0 + hh, dc0:dc0 + ww] = t[sr0:sr0 + hh, sc0:sc0 + ww]
    a = np.where(np.isfinite(a) & (a > -5) & (a < 200), a, 0)
    return ndimage.median_filter(a, 3).astype(np.float32)


def ortho_window(lx0, ly0, lx1, ly1):
    """The IGN ortho (1 km tiles of config.ORTHO_PX) over a Lambert box: array and (x0, y1, m per px)."""
    n = config.ORTHO_PX
    X0, X1 = math.floor(lx0 / CHUNK), math.floor((lx1 - 1e-6) / CHUNK)
    Y0, Y1 = math.floor(ly0 / CHUNK), math.floor((ly1 - 1e-6) / CHUNK)
    mosaic = np.zeros(((Y1 - Y0 + 1) * n, (X1 - X0 + 1) * n, 3), np.uint8)
    for X in range(X0, X1 + 1):
        for Y in range(Y0, Y1 + 1):
            p = config.ORTHO_DIR / f"E{X * CHUNK}_N{Y * CHUNK}.jpg"
            if p.exists():
                im = np.asarray(Image.open(p).convert("RGB").resize((n, n)))
                mosaic[(Y1 - Y) * n:(Y1 - Y + 1) * n, (X - X0) * n:(X - X0 + 1) * n] = im
    return mosaic, (X0 * CHUNK, (Y1 + 1) * CHUNK, CHUNK / n)


def rings_of(geom):
    out = []
    for part in shapely.get_parts(geom):
        if isinstance(part, Polygon) and part.area > 0.05:
            out.append([[[round(x, 2), round(y, 2)] for x, y in list(r.coords)[:-1]]
                        for r in (part.exterior, *part.interiors)])
    return out


def cut(polys, area):
    out = []
    for poly in polys:
        g = shapely.make_valid(Polygon(poly[0], poly[1:]))
        if g.intersects(area):
            out += rings_of(g.intersection(area))
    return out


def rep(b):
    return Polygon(b["polygon"][0]).representative_point()


def run_chunk(key, base=None, verbose=False):
    from . import enrich, roofs, roofscape, street_life
    t0 = time.time()

    def step(name):
        if verbose:
            print(f"  {key_name(key)} {name} {time.time() - t0:.0f} s", flush=True)
    base = base or base_scene()
    X, Y = key
    ox, oy = base["meta"]["origin_lambert"]
    core = core_box(X, Y, ox, oy)
    ctxbox = core.buffer(MARGIN, join_style=2)
    paris = shapely.union_all([shapely.make_valid(Polygon(r[0], r[1:])) for r in base["boundary"]])
    land = paris.intersection(core)
    if land.area < 1:
        return f"{key_name(key)}: empty"
    out_dir = CHUNKS / key_name(key)
    out_dir.mkdir(parents=True, exist_ok=True)
    shapely.prepare(ctxbox)
    shapely.prepare(core)

    sub = {"meta": copy.deepcopy(base["meta"]), "landmarks": [], "models": [], "props": []}
    for layer in ("ground", "water", "green", "roads", "bridges"):
        sub[layer] = cut(base[layer], ctxbox)
    sub["buildings"] = [copy.deepcopy(b) for b in base["buildings"] if b.get("polygon") and ctxbox.contains(rep(b))]
    sub["parts"] = [copy.deepcopy(p) for p in base["parts"] if p.get("polygon") and core.contains(rep(p))]
    sub["trees"] = [t for t in base["trees"] if core.contains(Point(t[0], t[1]))]

    # sources of this chunk only
    enrich.PARIS = SHARDS / key_name(key)
    config.RAW_DIR = SHARDS / key_name(key)

    # street life sees 2 m less than its boundary; enrich 0.6 m: widen both so the seams are covered
    sub["boundary"] = rings_of(paris.intersection(core.buffer(2.0, join_style=2)))
    step("cut")
    street_life.add(sub)
    step("street life")
    sub["boundary"] = rings_of(paris.intersection(core.buffer(0.6, join_style=2)))
    enrich.streets(sub)
    step("streets")
    enrich.buildings(sub)
    step("buildings")

    # LiDAR window over the context box (+ a little)
    lx0, ly0, lx1, ly1 = (v + o for v, o in zip(ctxbox.buffer(10, join_style=2).bounds, (ox, oy, ox, oy)))
    lx0, ly0 = math.floor(lx0), math.floor(ly0)
    lx1, ly1 = math.ceil(lx1), math.ceil(ly1)
    grid = lidar_window(lx0, ly0, lx1, ly1)
    np.save(out_dir / "mnh.npy", grid)
    meta = {"path": str(out_dir / "mnh.npy"), "x0": lx0 - ox, "y1": ly1 - oy, "res": 0.5}
    sub["meta"]["lidar"], sub["meta"]["lidar_mode"] = meta, "fused"

    def sample(xs, ys):
        c = np.clip(((xs - meta["x0"]) / 0.5 - 0.5).round().astype(int), 0, grid.shape[1] - 1)
        r = np.clip(((meta["y1"] - ys) / 0.5 - 0.5).round().astype(int), 0, grid.shape[0] - 1)
        return grid[r, c]

    for b in sub["buildings"]:          # houses are fitted below (roofs.fit_scene): measure the others only
        if b.get("style") in ("glasscourt", "pavilion") or b.get("kind", "house") in ("house", "commercial"):
            continue
        enrich.measure(b, shapely.make_valid(Polygon(b["polygon"][0], b["polygon"][1:])), sample, "fused")
    step("lidar")
    del sub["meta"]["lidar"]            # so that city() does not measure the new volumes again
    enrich.city(sub)
    sub["meta"]["lidar"] = meta
    step("city")
    t1 = time.time()

    # version 20 roofs
    roofs.fit_scene(sub)
    step("fit")
    roofscape.catalogue(sub)
    roofscape.details(sub)
    step("details")
    ortho, frame = ortho_window(lx0, ly0, lx1, ly1)
    roofscape.materials(sub, ortho, (frame[0] - ox, frame[1] - oy, frame[2]))
    segs, _ = roofscape.lines(sub, out_dir / "drape.npz", res=DRAPE_RES, width=2)

    # keep what belongs to this chunk
    res = {
        "key": list(key),
        "buildings": [b for b in sub["buildings"] if core.contains(rep(b))],
        "roads": cut(sub["roads"], core),
        "props": [p for p in sub["props"] if core.contains(Point(p["x"], p["y"]))],
        "trees": [t for t in sub["trees"] if core.contains(Point(t[0], t[1]))],
    }
    (out_dir / "chunk.json").write_text(json.dumps(res, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return (f"{key_name(key)}: {len(res['buildings'])} buildings, {len(res['props'])} props, {len(segs)} strokes, "
            f"data {t1 - t0:.0f} s, roofs {time.time() - t1:.0f} s")


def _worker(key):
    import warnings
    warnings.filterwarnings("ignore")
    try:
        return run_chunk(tuple(key))
    except Exception as e:  # noqa: BLE001 - one bad chunk must not stop the city
        import traceback
        return f"ERROR {key_name(key)}: {e!r}\n{traceback.format_exc()}"


def chunks(argv):
    jobs = int(argv[argv.index("-j") + 1]) if "-j" in argv else 6
    named = [a for a in argv if "_" in a]
    keys = [tuple(map(int, a.split("_"))) for a in named] or keys_of(base_scene())
    todo = [k for k in keys if named or not (CHUNKS / key_name(k) / "chunk.json").exists()]
    print(f"chunks: {len(todo)} of {len(keys)} to do, {jobs} workers", flush=True)
    t = time.time()
    with ProcessPoolExecutor(jobs) as pool:
        for k, fut in enumerate(as_completed([pool.submit(_worker, key) for key in todo]), 1):
            print(f"[{k}/{len(todo)} {time.time() - t:.0f} s] {fut.result()}", flush=True)


# ---------------------------------------------------------------- 3. one scene
def merge():
    base = base_scene()
    ox, oy = base["meta"]["origin_lambert"]
    scene = {k: base[k] for k in ("meta", "boundary", "ground", "water", "green", "bridges", "parts",
                                  "landmarks", "models")}
    scene["meta"].pop("lidar", None)
    for k in ("buildings", "roads", "props", "trees"):
        scene[k] = []
    n = 0
    for k in keys_of(base):
        p = CHUNKS / key_name(k) / "chunk.json"
        if not p.exists():
            continue
        c = json.loads(p.read_text(encoding="utf-8"))
        for layer in ("buildings", "roads", "props", "trees"):
            scene[layer] += c[layer]
        n += 1
    # parts are drawn from the base scene; drop those that the chunks' volumes replaced
    scene["meta"]["version"] = "20"
    SCENE.write_text(json.dumps(scene, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    index = {"origin": [ox, oy], "chunk": CHUNK, "dir": str(CHUNKS)}
    (WORK / "drape.json").write_text(json.dumps(index))
    print(f"merge: {n} chunks, {len(scene['buildings'])} buildings, {len(scene['props'])} props, "
          f"{len(scene['trees'])} trees, {SCENE.stat().st_size / 1e6:.0f} MB")


# ---------------------------------------------------------------- 4. render, web
def render(argv):
    from . import watercolour as w
    cmd = [config.BLENDER, "--background", "--python-exit-code", "1", "--python",
           str(config.ROOT / "render" / "ink.py"), "--", "--scene", str(SCENE), "--tiles", str(TILES),
           "--tile", str(w.INK_TILE), "--scale", str(w.INK_SCALE), "--margin", "64", "--colors", "map",
           "--azimuth", str(w.AZIMUTH), "--elevation", str(w.ELEVATION), "--samples", "1", "--detail",
           "--light-pen", "--fx", "depth,ao,variety"] + argv
    TILES.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TINYMAP_DRAPE": str(WORK / "drape.json")}
    subprocess.run(cmd, check=True, env=env)


def right_axis():
    from . import watercolour as w
    a, e = math.radians(w.AZIMUTH), math.radians(w.ELEVATION)
    d = np.array([math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)])
    r = np.cross(-d, [0, 0, 1.0])
    return r / np.linalg.norm(r)


def strips(n, argv):
    """Render in n Blender processes side by side: each gets the columns of one strip of the map and only
    the part of the scene those columns can see, on the pixel grid of the whole map."""
    from . import watercolour as w
    info = json.loads((TILES / "render.json").read_text())
    umin, umax, vmin, vmax = info["extent"]
    T, S, cols = info["tile"], info["scale"], info["cols"]
    scene = json.loads(SCENE.read_text(encoding="utf-8"))
    r = right_axis()

    def u_range(poly):
        a = np.asarray(poly[0] if isinstance(poly[0][0], (list, tuple)) else poly, float)
        u = a[:, 0] * r[0] + a[:, 1] * r[1]
        return u.min(), u.max()

    # balance the strips on the buildings, the costly part of every tile
    bu = np.sort([u_range(b["polygon"])[0] for b in scene["buildings"]])
    cuts = [0] + [int((np.quantile(bu, k / n) - umin) * S // T) for k in range(1, n)] + [cols]
    cuts = sorted(set(min(max(c, 0), cols) for c in cuts))
    jobs = []
    for k, (c0, c1) in enumerate(zip(cuts, cuts[1:])):
        lo = umin + (c0 * T - info["margin"]) / S - 120
        hi = umin + (c1 * T + info["margin"]) / S + 120
        sub = {key: scene[key] for key in ("meta", "boundary", "landmarks", "models")}
        for layer in ("ground", "water", "green", "roads", "bridges", "buildings", "parts"):
            sub[layer] = []
            for item in scene[layer]:
                poly = item["polygon"] if isinstance(item, dict) else item
                if not poly:
                    continue
                a0, a1 = u_range(poly)
                if a1 >= lo and a0 <= hi:
                    sub[layer].append(item)
        sub["props"] = [q for q in scene["props"] if lo - 10 <= q["x"] * r[0] + q["y"] * r[1] <= hi + 10]
        sub["trees"] = [t for t in scene["trees"] if lo - 10 <= t[0] * r[0] + t[1] * r[1] <= hi + 10]
        path = WORK / f"strip{k}.json"
        path.write_text(json.dumps(sub, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        out = TILES.parent / f"strip{k}"
        out.mkdir(parents=True, exist_ok=True)
        cmd = [config.BLENDER, "--background", "--python-exit-code", "1", "--python",
               str(config.ROOT / "render" / "ink.py"), "--", "--scene", str(path), "--tiles", str(out),
               "--tile", str(T), "--scale", str(S), "--margin", str(info["margin"]), "--colors", "map",
               "--azimuth", str(w.AZIMUTH), "--elevation", str(w.ELEVATION), "--samples", "1", "--detail",
               "--light-pen", "--fx", "depth,ao,variety", "--only", f"0-{info['rows'] - 1},{c0}-{c1 - 1}"] + argv
        env = {**os.environ, "TINYMAP_DRAPE": str(WORK / "drape.json"),
               "TINYMAP_EXTENT": ",".join(map(str, info["extent"]))}
        print(f"strip {k}: columns {c0}-{c1 - 1}, {len(sub['buildings'])} buildings, {len(sub['props'])} props",
              flush=True)
        jobs.append(subprocess.Popen(cmd, env=env, stdout=open(TILES.parent / f"strip{k}.log", "w"),
                                     stderr=subprocess.STDOUT))
        del sub
    del scene
    while any(j.poll() is None for j in jobs):
        time.sleep(60)
        gather()
    gather()
    print("strips:", [j.returncode for j in jobs], flush=True)


def gather():
    """Move the finished tiles of the strips into the map's tile folder."""
    n = 0
    for d in TILES.parent.glob("strip*/"):
        for p in d.glob("r*_c*.png"):
            dest = TILES / p.name
            if not dest.exists():
                os.link(p, dest)
                n += 1
    return n


def web():
    from .web import build_web
    info = json.loads((TILES / "render.json").read_text())
    info["background"] = "#%02X%02X%02X" % PAPER
    (TILES / "render.json").write_text(json.dumps(info))
    build_web(TILES, WEB, clean=False)


def main(argv):
    cmd = argv[0] if argv else "help"
    if cmd == "shard":
        shard()
    elif cmd == "chunks":
        chunks(argv[1:])
    elif cmd == "merge":
        merge()
    elif cmd == "render":
        render(argv[1:])
    elif cmd == "strips":
        strips(int(argv[1]), argv[2:])
    elif cmd == "web":
        web()
    elif cmd == "serve":
        from .web import serve
        serve(WEB, port=8002)
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
