"""Paths, URLs and constants shared by the pipeline."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUT_DIR = ROOT / "out"
SCENE_PATH = PROCESSED_DIR / "scene.json"
ORTHO_JSON = PROCESSED_DIR / "ortho.json"
OUT_IMAGE = OUT_DIR / "paris-1-2.png"
RENDER_SCRIPT = ROOT / "render" / "blender_scene.py"
MODELS_JSON = ROOT / "assets" / "models" / "models.json"

BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"

# ---------------------------------------------------------------- area
ARRONDISSEMENTS = list(range(1, 21))
BBOX_MARGIN_M = 100.0


def _area_key(arrs: list[int]) -> str:
    """Short name for the cache folder, e.g. 'ar1-20' or 'ar1-2' or 'ar1-2_5'."""
    arrs = sorted(arrs)
    if arrs == list(range(arrs[0], arrs[-1] + 1)):
        return f"ar{arrs[0]}-{arrs[-1]}"
    return "ar" + "_".join(str(a) for a in arrs)


AREA_KEY = _area_key(ARRONDISSEMENTS)
# Everything that depends on the area lives under this folder, so changing
# ARRONDISSEMENTS never reuses the cache of another area.
AREA_DIR = RAW_DIR / AREA_KEY
ORTHO_DIR = RAW_DIR / "ortho"  # 1 km tiles on a global grid: identical for every area
SPLIT_CACHE_DIR = AREA_DIR / "tiles"

# ---------------------------------------------------------------- network
USER_AGENT = "tinymap/0.1"
REQUEST_TIMEOUT_S = 180
MIN_REQUEST_INTERVAL_S = 0.15  # about 6-7 requests per second overall, under the 10/s limit
RETRY_ATTEMPTS = 4
RETRY_BASE_S = 2.0
MAX_SPLIT_DEPTH = 3  # a failing tile is cut into 2x2 pieces, at most this many times

ARRONDISSEMENTS_URL = (
    "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/arrondissements/exports/geojson"
)
OPENDATA_EXPORT_URL = (
    "https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/{dataset}/exports/geojson"
)

WFS_URL = "https://data.geopf.fr/wfs/ows"
WFS_PAGE = 5000
WFS_MAX_START = 10000  # beyond this startIndex a tile is split instead of paged
WFS_LAYERS = [
    "batiment",
    "troncon_de_route",
    "surface_hydrographique",
    "zone_de_vegetation",
    "zone_d_activite_ou_d_interet",
]

WMS_URL = "https://data.geopf.fr/wms-r"
WMS_LAYER = "HR.ORTHOIMAGERY.ORTHOPHOTOS"  # BD ORTHO 20 cm; plain ORTHOIMAGERY.ORTHOPHOTOS is the fallback
ORTHO_TILE_M = 1000
ORTHO_PX = 2048

# OpenStreetMap: Geofabrik extract of Ile-de-France, read locally with pyosmium.
OSM_URL = "https://download.geofabrik.de/europe/france/ile-de-france/ile-de-france-latest.osm.pbf"
OSM_PBF = RAW_DIR / "osm" / "ile-de-france-latest.osm.pbf"
OSM_GREEN_LEISURE = {"park", "garden"}
OSM_GREEN_LANDUSE = {"grass", "recreation_ground", "village_green"}

# Tiles used to cut large WFS / Overpass requests (degrees, WGS84).
TILE_DEG_LON = 0.02
TILE_DEG_LAT = 0.015

TARGET_CRS = "EPSG:2154"
GRID_M = 250.0  # ground, water, green, roads and bridges are cut on this grid

# ---------------------------------------------------------------- 3D defaults (Paris)
PART_WALL_DEFAULT = "#d8cdb8"  # Haussmann limestone
PART_ROOF_DEFAULT = "#6e7478"  # zinc
PART_HEIGHT_DEFAULT = 12.0
PART_LEVEL_M = 3.1
PART_MIN_AREA_M2 = 6.0
PART_TALL_M = 50.0  # building:parts at least this tall are kept as "tall or notable"
PART_NEAR_LANDMARK_M = 200.0

# name, lon, lat, height (m, approximate), radius (m: parts, buildings and model placement)
LANDMARKS = [
    ("Tour Eiffel", 2.29448, 48.85837, 330, 130),
    ("Arc de Triomphe", 2.29503, 48.87380, 50, 40),
    ("Pyramide du Louvre", 2.33576, 48.86106, 21, 25),
    ("Notre-Dame de Paris", 2.34997, 48.85300, 96, 60),
    ("Sacré-Cœur", 2.34319, 48.88667, 83, 50),
    ("Panthéon", 2.34611, 48.84620, 83, 40),
    ("Tour Montparnasse", 2.32193, 48.84209, 210, 40),
    ("Opéra Garnier", 2.33183, 48.87183, 73, 50),
    ("Sainte-Chapelle", 2.34499, 48.85539, 75, 30),
    ("Saint-Eustache", 2.34510, 48.86340, 33, 40),
    ("Bourse de Commerce", 2.34283, 48.86282, 40, 40),
    ("Colonne Vendôme", 2.32944, 48.86746, 44, 30),
    ("Obélisque de la Concorde", 2.32116, 48.86556, 23, 25),
    ("Tour Saint-Jacques", 2.34891, 48.85800, 52, 20),
    ("Saint-Sulpice", 2.33487, 48.85104, 68, 50),
    ("Église de la Madeleine", 2.32435, 48.86991, 43, 50),
    ("Hôtel de Ville", 2.35225, 48.85660, 69, 50),
    ("Centre Pompidou", 2.35242, 48.86075, 48, 40),
    ("Colonne de Juillet", 2.36914, 48.85317, 52, 25),
    ("Gare du Nord", 2.35530, 48.88090, 30, 60),
    ("Gare de Lyon", 2.37467, 48.84488, 50, 40),
    ("Gare de l'Est", 2.35911, 48.87665, 30, 50),
    ("Grand Palais", 2.31251, 48.86624, 45, 60),
    ("Institut de France", 2.33700, 48.85710, 60, 40),
    ("Musée d'Orsay", 2.32660, 48.86000, 40, 40),
    ("Opéra Bastille", 2.37010, 48.85200, 50, 50),
    ("Dôme des Invalides", 2.31263, 48.85505, 105, 50),
    ("Église Saint-Augustin", 2.31895, 48.87614, 65, 40),
    ("Église Saint-Paul-Saint-Louis", 2.36146, 48.85468, 40, 30),
    ("Porte Saint-Denis", 2.35268, 48.86979, 25, 15),
    ("Porte Saint-Martin", 2.35563, 48.86915, 18, 15),
    ("Fontaine Saint-Michel", 2.34376, 48.85323, 18, 15),
    ("Basilique Sainte-Clotilde", 2.31917, 48.85830, 60, 30),
    ("Grande Mosquée de Paris", 2.35506, 48.84198, 33, 40),
    ("Arènes de Lutèce", 2.35272, 48.84509, 10, 30),
    ("Place de la Nation", 2.39566, 48.84807, 30, 40),
    ("Palais-Royal", 2.33698, 48.86317, 20, 40),
]
LANDMARK_DEFAULT_RADIUS_M = 40.0
# Model names that differ from the landmark names above.
MODEL_NAME_ALIASES = {"Eiffel Tower": "Tour Eiffel"}

# Colour names used in OSM tags (building:colour, roof:colour) -> #rrggbb.
NAMED_COLOURS = {
    "white": "#f2f2f0", "ivory": "#f5f0e1", "cream": "#f1e7cf", "beige": "#d8c9a7",
    "grey": "#8c8f91", "gray": "#8c8f91", "lightgrey": "#c4c6c7", "lightgray": "#c4c6c7",
    "darkgrey": "#5a5d60", "darkgray": "#5a5d60", "black": "#2b2b2b", "brown": "#7a5a3c",
    "darkbrown": "#55392a", "red": "#a8382c", "darkred": "#7a2620", "orange": "#d07a35",
    "yellow": "#e5c35a", "green": "#4f7a46", "blue": "#3d6aa0", "lightblue": "#8fb3d6",
    "teal": "#3b8080", "copper": "#b87350", "bronze": "#706550", "gold": "#c8a54a",
    "pink": "#e0a9a4", "purple": "#6f4f7d", "sand": "#d9c49a", "stone": "#c9bfae",
    "terracotta": "#b5623f", "silver": "#b8bcc0", "zinc": "#6e7478",
}
