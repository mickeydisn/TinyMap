"""Street-level datasets of the Ville de Paris open-data portal, cut to a box.

    uv run python -m tinymap.paris_open lon1 lat1 lon2 lat2     # -> data/raw/paris/<dataset>.geojson
"""
from __future__ import annotations

import gzip
import json
import sys
import urllib.parse
import urllib.request

from . import config

API = "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/{}/exports/geojson?"
META = "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/{}"
OUT = config.RAW_DIR / "paris"

DATASETS = [
    # 1. the street itself
    "plan-de-voirie-chaussees", "plan-de-voirie-trottoirs-emprises", "plan-de-voirie-passages-pietons",
    "plan-de-voirie-terre-pleins", "plan-de-voirie-ilots-directionnels", "plan-de-voirie-aires-mixtes-vehicules-et-pietons",
    "eclairage-public", "terrasses-autorisations", "plan-de-voirie-acces-pietons-metro-et-parkings",
    # 4. everything else
    "plan-de-voirie-pistes-cyclables-et-couloirs-de-bus", "signalisation-tricolore",
    "stationnement-sur-voie-publique-emprises", "plan-de-voirie-portes-cocheres",
    "plan-de-voirie-mobiliers-urbains-jardinieres-bancs-corbeilles-de-rue",
    "plan-de-voirie-mobiliers-urbains-kiosques-toilettes-publiques-panneaux-publicita",
    "plan-de-voirie-mobiliers-urbains-abris-voyageurs-points-darrets-bus",
    "plan-de-voirie-mobiliers-urbains-bornes-barrieres-potelets",
    "kiosques-de-presse", "velib-emplacement-des-stations", "fontaines-a-boire", "sanisettesparis",
    "volumesbatisparis", "plub_surf_pvp", "les-arbres", "plan-de-voirie-details-de-batis0",
]


def get(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "tinymap/0.1", "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(request, timeout=300) as response:
        body = response.read()
    return json.loads(gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body)


def fetch(dataset: str, bbox: tuple[float, float, float, float]) -> int:
    lon1, lat1, lon2, lat2 = bbox
    fields = {f["type"]: f["name"] for f in get(META.format(dataset))["fields"][::-1]}
    if "geo_shape" in fields:        # whole shapes that cross the box, not only those centred in it
        ring = f"{lon1} {lat1}, {lon2} {lat1}, {lon2} {lat2}, {lon1} {lat2}, {lon1} {lat1}"
        where = f"intersects({fields['geo_shape']}, geom'POLYGON(({ring}))')"
    else:
        where = f"in_bbox({fields['geo_point_2d']}, {lat1}, {lon1}, {lat2}, {lon2})"
    data = get(API.format(dataset) + urllib.parse.urlencode({"where": where}))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{dataset}.geojson").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return len(data["features"])


if __name__ == "__main__":
    box = tuple(float(v) for v in sys.argv[1:5])
    for name in DATASETS:
        try:
            print(f"{fetch(name, box):7d}  {name}", flush=True)
        except Exception as error:          # one broken dataset must not stop the others
            print(f"  ERROR  {name}: {error}", flush=True)
