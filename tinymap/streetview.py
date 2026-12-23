"""Street-level pictures of Paris, to prepare the facades (colour, shop fronts).

    uv run python -m tinymap.streetview panoramax [--images sample|all]
    uv run python -m tinymap.streetview mapillary [--images sample|all]   # needs MAPILLARY_TOKEN

Panoramax (the open French street-view commons, IGN-hosted, mostly Etalab 2.0 / CC-BY-SA) needs no key.
Mapillary (CC-BY-SA) needs a free client token from https://www.mapillary.com/dashboard/developers, in the
environment or in .env as MAPILLARY_TOKEN=MLY|...

Metadata of every picture in Paris goes to data/raw/streetview/<source>/index.geojson, pictures to
data/raw/streetview/<source>/img/<id>.jpg ("sample" first: the Palais-Royal tile, then the rest).
Resumable: what is already on disk is skipped.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tinymap import config

UA = {"User-Agent": "tinymap/0.1"}
PARIS = (2.224, 48.815, 2.470, 48.902)            # lon/lat box of the city
SAMPLE = (2.3305, 48.8615, 2.3365, 48.8660)       # the Palais-Royal sample tile
OUT = config.ROOT / "data" / "raw" / "streetview"


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception:  # noqa: BLE001 - network: retry, then give up loudly
            if k == tries - 1:
                raise
            time.sleep(2 + 4 * k)


def cells(box, step=0.01):
    x0, y0, x1, y1 = box
    x = x0
    while x < x1:
        y = y0
        while y < y1:
            yield (round(x, 5), round(y, 5), round(min(x + step, x1), 5), round(min(y + step, y1), 5))
            y += step
        x += step


def inside(lon, lat, box):
    return box[0] <= lon <= box[2] and box[1] <= lat <= box[3]


# ---------------------------------------------------------------- Panoramax
# the instances themselves: the api.panoramax.xyz meta-catalogue in front of them is sometimes down (HTTP 500)
INSTANCES = ("https://panoramax.ign.fr", "https://panoramax.openstreetmap.fr")


def panoramax_index():
    feats, failed = {}, []
    todo = [(inst, c) for inst in INSTANCES for c in cells(PARIS)]
    while todo:
        inst, c = todo.pop()
        try:
            d = json.loads(get(f"{inst}/api/search?" + urllib.parse.urlencode(
                {"bbox": ",".join(map(str, c)), "limit": 1000})))
        except Exception as e:  # noqa: BLE001 - one bad box must not lose the whole index
            print(f"ERROR {inst} {c}: {e}", flush=True)
            failed.append((inst, c))
            continue
        if len(d.get("features", [])) >= 1000 and c[2] - c[0] > 0.0005:   # capped: split the box in four
            mx, my = round((c[0] + c[2]) / 2, 6), round((c[1] + c[3]) / 2, 6)
            todo += [(inst, b) for b in ((c[0], c[1], mx, my), (mx, c[1], c[2], my),
                                         (c[0], my, mx, c[3]), (mx, my, c[2], c[3]))]
            continue
        for f in d.get("features", []):
            p = f["properties"]
            feats[f["id"]] = {"type": "Feature", "geometry": f["geometry"], "properties": {
                "id": f["id"], "date": p.get("datetime"), "yaw": p.get("view:azimuth", p.get("pers:yaw")),
                "fov": (p.get("pers:interior_orientation") or {}).get("field_of_view"),
                "license": p.get("license"), "sd": f["assets"].get("sd", {}).get("href"),
                "hd": f["assets"].get("hd", {}).get("href")}}
        print(f"panoramax {inst} {c}: {len(feats)} pictures so far, {len(todo)} boxes left", flush=True)
    print(f"panoramax: {len(failed)} boxes failed: {failed}", flush=True)
    return list(feats.values())


# ---------------------------------------------------------------- Mapillary
def token():
    t = os.environ.get("MAPILLARY_TOKEN")
    env = config.ROOT / ".env"
    if not t and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("MAPILLARY_TOKEN="):
                t = line.split("=", 1)[1].strip()
    if not t:
        sys.exit("MAPILLARY_TOKEN missing: create a client token at https://www.mapillary.com/dashboard/developers")
    return t


def mapillary_index():
    t, feats = token(), {}
    fields = "id,captured_at,compass_angle,computed_compass_angle,computed_geometry,geometry,is_pano,thumb_1024_url,camera_type"
    for c in cells(PARIS, 0.005):                 # the API refuses boxes over 0.01 square degree
        url = "https://graph.mapillary.com/images?" + urllib.parse.urlencode(
            {"access_token": t, "fields": fields, "bbox": ",".join(map(str, c)), "limit": 2000})
        d = json.loads(get(url))
        for im in d.get("data", []):
            g = im.get("computed_geometry") or im.get("geometry")
            feats[im["id"]] = {"type": "Feature", "geometry": g, "properties": {
                "id": im["id"], "date": im.get("captured_at"),
                "yaw": im.get("computed_compass_angle", im.get("compass_angle")), "pano": im.get("is_pano"),
                "camera": im.get("camera_type"), "license": "CC-BY-SA-4.0", "sd": im.get("thumb_1024_url")}}
        print(f"mapillary {c}: {len(feats)} pictures so far", flush=True)
    return list(feats.values())


# ---------------------------------------------------------------- pictures
def pictures(src, feats, which):
    img = OUT / src / "img"
    img.mkdir(parents=True, exist_ok=True)
    first = [f for f in feats if inside(*f["geometry"]["coordinates"], SAMPLE)]
    todo = first + ([f for f in feats if f not in first] if which == "all" else [])
    print(f"{src}: {len(first)} pictures on the sample tile, {len(todo)} to fetch", flush=True)

    def one(f):
        p = img / f"{f['properties']['id']}.jpg"
        if p.exists() or not f["properties"].get("sd"):
            return 0
        try:
            data = get(f["properties"]["sd"])
        except Exception as e:  # noqa: BLE001
            print(f"ERROR {p.name}: {e}", flush=True)
            return 0
        p.with_suffix(".part").write_bytes(data)
        p.with_suffix(".part").rename(p)
        return 1

    done = 0
    with ThreadPoolExecutor(3) as pool:
        for k, n in enumerate(pool.map(one, todo)):
            done += n
            if k % 200 == 0:
                print(f"{src}: {k}/{len(todo)} pictures", flush=True)
    print(f"{src}: {done} new pictures", flush=True)


def main(argv):
    src = argv[0] if argv else "panoramax"
    which = argv[argv.index("--images") + 1] if "--images" in argv else "sample"
    (OUT / src).mkdir(parents=True, exist_ok=True)
    index = OUT / src / "index.geojson"
    if index.exists():
        feats = json.loads(index.read_text())["features"]
    else:
        feats = panoramax_index() if src == "panoramax" else mapillary_index()
        index.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    print(f"{src}: {len(feats)} pictures in Paris", flush=True)
    pictures(src, feats, which)


if __name__ == "__main__":
    main(sys.argv[1:])
