"""Facade colours (and shop fronts) from Panoramax street pictures, for the facades the map shows.

    uv run python -m tinymap.facades SCENE.json OUT.json      # index, pick, download, measure, write

Only the facades the isometric camera sees matter: an exposed (not party-wall) stretch of outline whose
outward normal faces the camera. For each, the pictures that see it well:
    - taken less than MAX_DIST from it, in front of it (incidence under MAX_INC from its normal),
    - with the facade inside the picture's field (360 panoramas see everything),
    - with no other footprint between the picture and the facade.
The best (frontal, near, recent) are measured: the facade is projected into the picture (equirectangular
for panoramas, pinhole otherwise, horizontal camera at CAM_Z), the upper floors give the wall colour (sky,
trees, windows and glints are dropped), the ground floor the shop front colour when it stands out. The
colours are pulled to the drawn palette (lightness of the paper drawing, softened chroma) before they are
written as wall_rgb / shop_rgb on the building.

Panoramax: the federated api.panoramax.xyz answered 500 on every query in December 2026, so the instances
are asked directly (IGN and OpenStreetMap France). Pictures: Etalab 2.0 / CC-BY-SA.
"""
from __future__ import annotations

import json
import math
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import numpy as np
import shapely
from PIL import Image
from pyproj import Transformer
from shapely.geometry import LineString, MultiLineString, Polygon

from tinymap import config

UA = {"User-Agent": "tinymap/0.1"}
HOSTS = ("https://panoramax.ign.fr", "https://panoramax.openstreetmap.fr")
OUT = config.ROOT / "data" / "raw" / "streetview" / "panoramax"
AZIMUTH, ELEVATION = 45.0, 30.0        # the map camera (render/blender_scene.py View)
MAX_DIST, MAX_INC, CAM_Z = 25.0, 60.0, 2.3
GROUND_H = 3.6                         # top of the ground floor
PER_FACADE = 2                         # pictures measured per facade
STONE = (0.80, 0.76, 0.68)             # mean sRGB lightness reference of the drawn stone palette

TO_L93 = Transformer.from_crs(4326, 2154, always_xy=True)
TO_LL = Transformer.from_crs(2154, 4326, always_xy=True)


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception:  # noqa: BLE001 - network: retry, then give up loudly
            if k == tries - 1:
                raise
            time.sleep(2 + 4 * k)


# ---------------------------------------------------------------- the pictures around the scene
def search(box, cap=500):
    """Every picture of every instance in a lon/lat box, splitting the box while an answer is capped."""
    feats = {}
    for host in HOSTS:
        todo = [box]
        while todo:
            c = todo.pop()
            url = f"{host}/api/search?" + urllib.parse.urlencode({"bbox": ",".join(f"{v:.6f}" for v in c), "limit": cap})
            try:
                d = json.loads(get(url))
            except Exception as e:  # noqa: BLE001
                print(f"{host}: {e}", flush=True)
                break
            fs = d.get("features", [])
            if len(fs) >= cap and c[2] - c[0] > 0.0003:
                mx, my = (c[0] + c[2]) / 2, (c[1] + c[3]) / 2
                todo += [(c[0], c[1], mx, my), (mx, c[1], c[2], my), (c[0], my, mx, c[3]), (mx, my, c[2], c[3])]
                continue
            for f in fs:
                p = f["properties"]
                io = p.get("pers:interior_orientation") or {}
                feats[f["id"]] = {"id": f["id"], "lonlat": f["geometry"]["coordinates"], "date": p.get("datetime"),
                                  "yaw": p.get("view:azimuth", p.get("pers:yaw")), "fov": io.get("field_of_view"),
                                  "license": p.get("license"), "sd": f["assets"].get("sd", {}).get("href")}
        print(f"{host}: {len(feats)} pictures", flush=True)
    return list(feats.values())


def picture(pid, url):
    path = OUT / "img" / f"{pid}.jpg"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = get(url)
        path.with_suffix(".part").write_bytes(data)
        path.with_suffix(".part").rename(path)
    return path


# ---------------------------------------------------------------- the facades the camera sees
def visible_facades(scene, min_len=3.0, tol=0.4):
    cam = np.array([math.sin(math.radians(AZIMUTH)), -math.cos(math.radians(AZIMUTH))])
    out = []
    for i, b in enumerate(scene["buildings"]):
        if not b.get("polygon") or b.get("kind") == "light":
            continue
        ring = list(Polygon(b["polygon"][0]).exterior.coords)[:-1]
        if Polygon(ring).exterior.is_ccw is False:
            ring = ring[::-1]
        party = MultiLineString(b["party"]).buffer(tol) if b.get("party") else None
        for a, c in zip(ring, ring[1:] + ring[:1]):
            a, c = np.array(a), np.array(c)
            L = float(np.linalg.norm(c - a))
            if L < min_len:
                continue
            u = (c - a) / L
            n = np.array([u[1], -u[0]])                       # outward for a counter-clockwise ring
            if n @ cam < 0.15:
                continue
            seg = LineString([a, c])
            if party is not None and seg.intersection(party).length > 0.5 * L:
                continue
            out.append({"b": i, "a": a, "c": c, "u": u, "n": n, "L": L, "h": float(b.get("height") or 10)})
    return out


def choose(facades, pics, feet):
    """The pictures that see each facade well, best first."""
    tree = shapely.STRtree(feet)
    P = np.array([p["xy"] for p in pics]) if pics else np.zeros((0, 2))
    year = np.array([float((p["date"] or "2000")[:4]) for p in pics])
    for f in facades:
        mid = (f["a"] + f["c"]) / 2
        v = P - mid
        d = np.linalg.norm(v, axis=1)
        cand = np.flatnonzero((d < MAX_DIST) & (d > 2.0))
        best = []
        for k in cand:
            # from the picture to the facade middle; and the nearest point, for the incidence
            w = -v[k] / d[k]
            inc = math.degrees(math.acos(np.clip(-(w @ f["n"]), -1, 1)))
            if inc > MAX_INC:
                continue
            p = pics[k]
            if p["fov"] is None or p["yaw"] is None:
                continue
            if p["fov"] < 300:
                head = math.degrees(math.atan2(w[0], w[1]))
                off = (head - p["yaw"] + 180) % 360 - 180
                half = p["fov"] / 2
                # both ends of the middle half of the facade inside the field
                ends = [f["a"] + f["u"] * f["L"] * t for t in (0.3, 0.7)]
                offs = [(math.degrees(math.atan2(*(e - P[k]))) - p["yaw"] + 180) % 360 - 180 for e in ends]
                if max(abs(o) for o in offs + [off]) > half * 0.9:
                    continue
            sight = LineString([P[k], mid + f["n"] * 0.3])
            hits = [j for j in tree.query(sight, predicate="intersects")]
            if any(feet[j].intersection(sight).length > 0.3 for j in hits):
                continue
            score = math.cos(math.radians(inc)) * (1 - d[k] / MAX_DIST) + 0.04 * (year[k] - 2015)
            best.append((score, k))
        f["pics"] = [k for _, k in sorted(best, reverse=True)[:PER_FACADE]]
    return facades


# ---------------------------------------------------------------- measuring a facade in a picture
def project(p, img_wh, X, Y, Z):
    """Pixel (u, v) of world points in picture p (horizontal camera at CAM_Z, heading yaw)."""
    w, h = img_wh
    dx, dy, dz = X - p["xy"][0], Y - p["xy"][1], Z - CAM_Z
    head = np.degrees(np.arctan2(dx, dy))
    off = np.radians((head - p["yaw"] + 180) % 360 - 180)
    dist = np.hypot(dx, dy)
    elev = np.arctan2(dz, dist)
    if p["fov"] >= 300:                              # equirectangular panorama
        u = (0.5 + np.degrees(off) / 360) * w
        v = (0.5 - np.degrees(elev) / 180) * h
    else:
        fpx = (w / 2) / math.tan(math.radians(p["fov"]) / 2)
        ok = np.abs(off) < math.radians(85)
        u = np.where(ok, w / 2 + fpx * np.tan(off), -1)
        v = np.where(ok, h / 2 - fpx * np.tan(elev) / np.maximum(np.cos(off), 1e-3), -1)
    return u, v


def sample(img, p, f, z0, z1, nt=24, nz=16):
    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]
    t = np.linspace(0.12, 0.88, nt) * f["L"]
    z = np.linspace(z0, z1, nz)
    T, Z = np.meshgrid(t, z)
    X, Y = f["a"][0] + f["u"][0] * T, f["a"][1] + f["u"][1] * T
    u, v = project(p, (w, h), X.ravel(), Y.ravel(), Z.ravel())
    ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    if ok.sum() < 20:
        return None
    # each sample is the median of a small window: one brick of wall, not one pixel
    out = []
    for uu, vv in zip(u[ok].astype(int), v[ok].astype(int)):
        win = arr[max(vv - 3, 0):vv + 4, max(uu - 3, 0):uu + 4].reshape(-1, 3)
        out.append(np.median(win, 0))
    return np.array(out)


def wall_pixels(px):
    """Drop the sky, the trees, the windows (dark) and the glints: what remains is the wall."""
    r, g, b = px.T
    lum = px.mean(1)
    mx, mn = px.max(1), px.min(1)
    sat = (mx - mn) / np.maximum(mx, 1)
    sky = (b > r * 1.08) & (b > g) & (lum > 150)
    tree = (g > r * 1.05) & (g > b * 1.05) & (sat > 0.12)
    keep = ~sky & ~tree & (lum > np.percentile(lum, 35)) & (lum < 245)
    return px[keep]


def measure(f, pics):
    walls, shops = [], []
    for k in f["pics"]:
        p = pics[k]
        try:
            img = Image.open(picture(p["id"], p["sd"])).convert("RGB")
        except Exception as e:  # noqa: BLE001
            print(f"picture {p['id']}: {e}", flush=True)
            continue
        up = sample(img, p, f, GROUND_H + 0.6, max(f["h"] - 1.0, GROUND_H + 2.0))
        gr = sample(img, p, f, 0.6, GROUND_H - 0.6, nz=8)
        if up is not None:
            wp = wall_pixels(up)
            if len(wp) >= 20 and np.median(wp, 0).mean() > 95:   # darker: trees or a van, not the stone
                walls.append(np.median(wp, 0))
        if gr is not None and len(gr) >= 20:
            shops.append(np.median(gr, 0))
        f.setdefault("used", []).append(p["id"])
    f["wall"] = np.median(walls, 0) if walls else None
    f["ground"] = np.median(shops, 0) if shops else None
    return f


# ---------------------------------------------------------------- pulled to the drawing
def to_palette(rgb, ref=STONE, keep=0.55, chroma=0.7):
    """The observed hue at the drawing's lightness: photos are dark and noisy, the map is a light wash."""
    c = np.asarray(rgb, np.float32) / 255
    lum = c.mean()
    grey = np.full(3, lum)
    c = grey + (c - grey) * chroma
    c = c * (np.mean(ref) / max(lum, 1e-3))
    out = keep * c + (1 - keep) * np.asarray(ref)
    return "#%02x%02x%02x" % tuple(int(v) for v in np.clip(out * 255, 0, 255))


def shop_colour(wall, ground):
    """A shop front stands out of its wall: darker or more coloured. Kept close to the photo, darkened."""
    if wall is None or ground is None:
        return None
    sat = lambda c: (c.max() - c.min()) / max(c.max(), 1)
    if ground.mean() < wall.mean() * 0.72 or sat(ground) > sat(wall) + 0.12:
        c = np.asarray(ground, np.float32) / 255
        lum = c.mean()
        c = lum + (c - lum) * 1.1
        c = c * (0.32 / max(lum, 1e-3)) if lum > 0.32 else c
        return "#%02x%02x%02x" % tuple(int(v) for v in np.clip(c * 255, 0, 255))
    return None


def run(scene, index_path=None):
    feet = [shapely.make_valid(Polygon(b["polygon"][0], b["polygon"][1:])) for b in scene["buildings"] if b.get("polygon")]
    facades = visible_facades(scene)
    ox, oy = scene["meta"]["origin_lambert"]
    xs = np.array([[f["a"][0], f["c"][0]] for f in facades]).ravel()
    ys = np.array([[f["a"][1], f["c"][1]] for f in facades]).ravel()
    lo = TO_LL.transform(ox + xs.min() - MAX_DIST, oy + ys.min() - MAX_DIST)
    hi = TO_LL.transform(ox + xs.max() + MAX_DIST, oy + ys.max() + MAX_DIST)
    index_path = index_path or OUT / "sample-index.json"
    if index_path.exists():
        pics = json.loads(index_path.read_text())
    else:
        pics = search((lo[0], lo[1], hi[0], hi[1]))
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(pics))
    for p in pics:
        x, y = TO_L93.transform(*p["lonlat"])
        p["xy"] = (x - ox, y - oy)
    choose(facades, pics, feet)
    seen = [f for f in facades if f["pics"]]
    print(f"{len(pics)} pictures, {len(facades)} visible facades, {len(seen)} with a picture", flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda f: measure(f, pics), seen))
    # per building: the facades weighted by length
    per = {}
    for f in seen:
        if f["wall"] is not None:
            per.setdefault(f["b"], []).append(f)
    for i, fs in per.items():
        w = np.array([f["L"] for f in fs])
        wall = np.average(np.array([f["wall"] for f in fs]), 0, weights=w)
        b = scene["buildings"][i]
        b["wall_rgb"] = to_palette(wall)
        b["wall_photo"] = [pid for f in fs for pid in f.get("used", [])][:4]
        g = [f["ground"] for f in fs if f["ground"] is not None]
        sc = shop_colour(wall, np.median(np.array(g), 0)) if g else None
        if sc:
            b["shop_rgb"] = sc
    return {"pictures": len(pics), "facades": facades, "seen": seen, "buildings": len(per),
            "shops": sum(1 for i in per if scene["buildings"][i].get("shop_rgb"))}


if __name__ == "__main__":
    s = json.loads(open(sys.argv[1]).read())
    r = run(s)
    print({k: (len(v) if isinstance(v, list) else v) for k, v in r.items()})
    open(sys.argv[2], "w").write(json.dumps(s, ensure_ascii=False))
