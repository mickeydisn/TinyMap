"""Render data/processed/scene.json as an isometric "tiny map" diorama (Blender 4.3, Cycles).

Single image (as before):
  /Applications/Blender.app/Contents/MacOS/Blender --background --python-exit-code 1 \
      --python render/blender_scene.py -- --scene PATH --out PATH [--width 4000] [--samples 64] \
      [--crop cx,cy,size_in_m] [--ortho PATH --colors photo|map]

Tiles (website pyramid, one global pixel grid):
  ... -- --scene PATH --tiles DIR --scale 4 --tile 2048 [--margin 128] [--only R0-R1,C0-C1]
      [--ortho PATH --colors photo|map] [--samples 64] [--denoise BALANCED] [--photo-texel 0.5]
  Writes DIR/r{row}_c{col}.png (row 0 = top) and DIR/render.json. Existing tiles are skipped,
  empty tiles are not written, and each file is written atomically. Every tile renders
  tile + 2*margin pixels; the margin feeds the denoiser and is cropped away.
  --only takes row and column ranges, inclusive: "3-5,10-12" means rows 3..5, columns 10..12.

Photo colours: --ortho gives aerial photo tiles (IGN, EPSG:2154 converted to scene metres).
Roofs, ground, roads, green and bridges are draped with the photo (planar UV from x, y);
facades and water keep the palette. --photo-sat and --photo-gamma grade the photo.

Conventions: metres, x = east, y = north, z = up. Ground top is z = 0; the slab bottom is at
z = -25. Azimuth 0 looks north from the south; 35 moves the camera towards the south-east.
Only bpy, bmesh, mathutils, numpy and the standard library are used.

Optional scene keys (all absent in old scenes): "parts", "models", "landmarks". Optional
ortho.json: {"tiles": [{"file", "bounds": [minx, miny, maxx, maxy]}]} in scene metres.
"""

import argparse
import bmesh
import bpy
import json
import math
import os
import random
import sys
import time
from array import array
from collections import OrderedDict
from itertools import accumulate

import numpy as np
from mathutils import Matrix, Vector, geometry

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import haussmann

# --------------------------------------------------------------------------- constants
SLAB_DEPTH = 25.0        # slab bottom at z = -25
WATER_DEPTH = 4.0        # water surface at z = -4, quay walls rise from it to the ground
ROAD_Z = 0.10
GREEN_Z = 0.25
BRIDGE_Z = 0.30
BRIDGE_BOTTOM = -2.5
SIDE_SINK = -0.3         # side skirts start below ground so no seam shows
WALL_SINK = 0.3          # building walls start below ground
WINDOW_PROUD = 0.06      # windows sit this far off the facade
FLOOR_H = 3.2
CAM_DIST = 8000.0
FRAME_MARGIN = 0.04
CORNICE_OUT = 0.30
CORNICE_TOP = 0.45       # cornice ledge sits this far below the eave
MANSARD_LOW = 0.62       # fraction of roof_height where the steep lower slope ends
MAX_TREE_R = 0.4         # tree footprint radius bound, in units of tree height

# Sun: light travels along SUN_RAY (towards NE, sun in the SW). Shadows fall along the
# ground offset SH_X, SH_Y per metre of height.
SUN_RAY = Vector((0.55, 0.65, -0.75)).normalized()
SH_X = SUN_RAY.x / -SUN_RAY.z
SH_Y = SUN_RAY.y / -SUN_RAY.z

PHOTO_CATS_DEFAULT = ("roofs", "ground", "roads", "green", "bridges")
LAYER_CATS = ("ground", "water", "green", "roads", "bridges")
BLD_CATS = ("buildings", "parts", "trees", "models")
CATS = ("slab", "ground", "water", "quay", "roads", "green", "bridge", "walls", "roofs",
        "part_roof", "glass", "windows", "trunks")


def hex_lin(h):
    """sRGB hex string -> linear RGB tuple (Blender colour data is scene linear)."""
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


C = {
    "ground": hex_lin("#E9E0D0"),      # warm pale pavement
    "road": hex_lin("#D2C6B0"),        # a touch darker, just above ground
    "park": hex_lin("#B7D196"),        # soft green, raised
    "park_side": hex_lin("#9DB27C"),
    "water": hex_lin("#4E9C9A"),       # soft teal water
    "quay": hex_lin("#8DBFB6"),        # stone quay walls, soft teal
    "slab": hex_lin("#7A6D5F"),        # earth / stone side of the diorama
    "bridge": hex_lin("#E4D7BE"),
    "bridge_side": hex_lin("#BFAE92"),  # shaded stone flank
    "religious": [hex_lin("#F7F2E8"), hex_lin("#EFE8DA")],
    "religious_roof": [hex_lin("#4B5866"), hex_lin("#3F4C5A")],
    "monument": [hex_lin("#E9CFA6"), hex_lin("#E2C294")],
    "commercial": [hex_lin("#EBD9C2"), hex_lin("#E7CDB4")],
    # Paris limestone (Lutetian/Saint-Maximin tones), lightly varied per building
    "stone": [hex_lin("#E9DCC4"), hex_lin("#E2D2B5"), hex_lin("#EFE5D2"),
              hex_lin("#D9C7A7"), hex_lin("#E6D6BA"), hex_lin("#F1E8D8")],
    "zinc": [hex_lin("#6F8190"), hex_lin("#7A8B99"), hex_lin("#667887")],
    "glass": [hex_lin("#B8D7D9"), hex_lin("#C7E0DE"), hex_lin("#A9CBD0")],
    "window": [hex_lin("#55626F"), hex_lin("#616E7B")],
    "terracotta": hex_lin("#B5674A"),
    "trunk": hex_lin("#7C5A3E"),
    "foliage": [hex_lin("#6F9A4F"), hex_lin("#86AD5E"), hex_lin("#5E8A48")],
    "model": hex_lin("#D8CBB2"),
}
BG_LIN = hex_lin("#F6F1E8")      # flat background of the final image
BG_HEX = "#F6F1E8"
SUN_LIN = hex_lin("#FFE9CF")     # warm sun
AMBIENT_LIN = hex_lin("#DCE6EE") # soft cool ambient (world)
PHOTO_FALLBACK = (0.62, 0.58, 0.52)  # sRGB, used where no aerial photo covers a tile

MAT_SPEC = {  # name: (roughness, specular)
    "slab": (0.95, 0.2), "ground": (0.9, 0.25), "roads": (0.9, 0.25), "green": (0.85, 0.2),
    "bridge": (0.9, 0.25), "walls": (0.85, 0.3), "roofs": (0.55, 0.45), "part_roof": (0.55, 0.45),
    "glass": (0.12, 0.6), "windows": (0.45, 0.35), "water": (0.2, 0.5), "quay": (0.8, 0.3),
    "trunks": (0.9, 0.2), "bridges": (0.9, 0.25),
}

COLL = None
LIGHT_PEN = False        # --light-pen: ink for the watercolour filter (tinymap/wash.py)
DETAIL = False           # --detail: Paris facades and roofs (haussmann.py)
FX = set()               # --fx: render variants (see ink.py)
LIDAR = None             # (grid, meta) when the scene carries LiDAR HD roofs (tinymap/enrich.py)
TMPL = "tmpl_"           # prefix of datablocks that survive between tiles


# --------------------------------------------------------------------------- args
def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    # "--crop -420,-420,480" would be read as an option; glue the value onto the flag
    fixed = []
    for tok in argv:
        if fixed and fixed[-1] in ("--crop", "--only"):
            fixed[-1] = fixed[-1] + "=" + tok
        else:
            fixed.append(tok)
    argv = fixed
    p = argparse.ArgumentParser(description="Render a TinyMap scene.json")
    p.add_argument("--scene", required=True)
    p.add_argument("--out", default=None, help="single image mode: output PNG")
    p.add_argument("--tiles", default=None, help="tiled mode: output directory")
    p.add_argument("--tile", type=int, default=2048, help="tile size in pixels (tiled mode)")
    p.add_argument("--scale", type=float, default=4.0, help="pixels per metre (tiled mode)")
    p.add_argument("--margin", type=int, default=128,
                   help="overlap in pixels rendered around each tile and cropped away")
    p.add_argument("--only", default=None, help="tiled mode, e.g. 3-5,10-12 (rows,cols inclusive)")
    p.add_argument("--width", type=int, default=4000)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--azimuth", type=float, default=35.0)
    p.add_argument("--elevation", type=float, default=35.264)
    p.add_argument("--crop", default=None, help="cx,cy,size_in_m: square detail zone")
    p.add_argument("--ortho", default=None, help="ortho.json of aerial photo tiles")
    p.add_argument("--colors", default="photo", choices=["photo", "map"])
    p.add_argument("--photo-cats", default=",".join(PHOTO_CATS_DEFAULT),
                   help="categories that take the aerial photo (roofs,ground,roads,green,bridges,water)")
    p.add_argument("--photo-sat", type=float, default=1.25, help="saturation of the photo")
    p.add_argument("--photo-gamma", type=float, default=0.9, help="<1 lifts shadows in the photo")
    p.add_argument("--photo-texel", type=float, default=0.5, help="metres per texel of the photo texture")
    p.add_argument("--denoise", default="BALANCED", choices=["HIGH", "BALANCED", "FAST"],
                   help="OpenImageDenoise quality (HIGH is slowest)")
    p.add_argument("--detail", action="store_true", help="balconies, shopfronts, dormers, chimneys")
    p.add_argument("--light-pen", action="store_true", help="ink drawing without hatching, pale shadows")
    p.add_argument("--fx", default="", help="render variants, comma separated: depth, ao, variety")
    a = p.parse_args(argv)
    global DETAIL, LIGHT_PEN, FX
    DETAIL, LIGHT_PEN = a.detail, a.light_pen
    FX = set(filter(None, a.fx.split(",")))
    if DETAIL:       # late afternoon: a lower, warmer sun and long shadows; darker carriageways
        global SUN_RAY, SH_X, SH_Y
        SUN_RAY = Vector((0.72, 0.45, -0.56)).normalized()
        SH_X, SH_Y = SUN_RAY.x / -SUN_RAY.z, SUN_RAY.y / -SUN_RAY.z
        C["road"] = hex_lin("#BDB2A4")
        C["quay"] = hex_lin("#C4B59C")      # stone embankments, and no teal stripe round the base
        C["zinc"] = [hex_lin(h) for h in ("#6585A8", "#7293B0", "#5A7698", "#7E9AAE", "#6C86A0")]
    if not a.out and not a.tiles:
        p.error("need --out (single image) or --tiles DIR")
    crop = None
    if a.crop:
        cx, cy, s = (float(v) for v in a.crop.split(","))
        crop = (cx, cy, s)
    return a, crop


def parse_only(text):
    """'3-5,10-12' -> predicate on (row, col). Each side is 'a' or 'a-b', inclusive."""
    if not text:
        return None
    parts = text.split(",")
    if len(parts) != 2:
        raise SystemExit("--only expects ROW_RANGE,COL_RANGE, e.g. 3-5,10-12")

    def rng_of(s):
        a, _, b = s.partition("-")
        return int(a), int(b or a)

    (r0, r1), (c0, c1) = rng_of(parts[0]), rng_of(parts[1])
    return lambda r, c: r0 <= r <= r1 and c0 <= c <= c1


def resolve_path(path, base_dir):
    """Relative paths are tried against the scene folder, its project root and the cwd."""
    if os.path.isabs(path):
        return path
    for cand in (os.path.join(base_dir, path),
                 os.path.join(base_dir, "..", "..", path),
                 os.path.join(os.getcwd(), path)):
        if os.path.exists(cand):
            return os.path.abspath(cand)
    return os.path.abspath(os.path.join(base_dir, "..", "..", path))


# --------------------------------------------------------------------------- 2D geometry
def signed_area(ring):
    s = 0.0
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return 0.5 * s


def clean_ring(ring):
    out = []
    for p in ring:
        t = (float(p[0]), float(p[1]))
        if not out or abs(t[0] - out[-1][0]) > 1e-7 or abs(t[1] - out[-1][1]) > 1e-7:
            out.append(t)
    while len(out) > 1 and abs(out[0][0] - out[-1][0]) < 1e-7 and abs(out[0][1] - out[-1][1]) < 1e-7:
        out.pop()
    return out


def oriented_polygon(poly):
    """[exterior, hole, ...] -> rings with the building interior on the left of every ring.

    Exterior is CCW (positive area), holes are CW. Returns [] for empty input.
    """
    rings = [r for r in (clean_ring(r) for r in poly or []) if len(r) >= 3]
    if not rings:
        return []
    ext = rings[0]
    if signed_area(ext) < 0:
        ext.reverse()
    out = [ext]
    for h in rings[1:]:
        if signed_area(h) > 0:
            h.reverse()
        out.append(h)
    return out


def poly_bbox(poly):
    xs = [p[0] for r in poly or [] for p in r]
    ys = [p[1] for r in poly or [] for p in r]
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def offset_ring(ring, d):
    """Miter offset. d > 0 moves each edge away from the interior (to its right). None if degenerate."""
    n = len(ring)
    normals = []
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        ex, ey = x1 - x0, y1 - y0
        L = math.hypot(ex, ey)
        if L < 1e-9:
            return None
        normals.append((ey / L, -ex / L))
    out = []
    for i in range(n):
        n0 = normals[i - 1]
        n1 = normals[i]
        mx, my = n0[0] + n1[0], n0[1] + n1[1]
        ml = math.hypot(mx, my)
        if ml < 1e-9:
            return None
        mx, my = mx / ml, my / ml
        cosh = max(mx * n0[0] + my * n0[1], 0.3)  # clamp very sharp miters
        k = d / cosh
        out.append((ring[i][0] + mx * k, ring[i][1] + my * k))
    return out


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segs_cross(a, b, c, d):
    d1, d2 = _orient(c, d, a), _orient(c, d, b)
    d3, d4 = _orient(a, b, c), _orient(a, b, d)
    return d1 * d2 < 0 and d3 * d4 < 0


def rings_simple(rings):
    """True if no edge of any ring properly crosses another edge."""
    segs = []
    for ri, r in enumerate(rings):
        n = len(r)
        for k in range(n):
            segs.append((ri, k, n, r[k], r[(k + 1) % n]))
    for i in range(len(segs)):
        ri, ki, ni, a, b = segs[i]
        lo_a, hi_a = min(a[0], b[0]), max(a[0], b[0])
        lo_b, hi_b = min(a[1], b[1]), max(a[1], b[1])
        for j in range(i + 1, len(segs)):
            rj, kj, nj, c, d = segs[j]
            if ri == rj and (kj - ki) % ni in (1, ni - 1):
                continue  # adjacent edges share a vertex
            if max(c[0], d[0]) < lo_a or min(c[0], d[0]) > hi_a:
                continue
            if max(c[1], d[1]) < lo_b or min(c[1], d[1]) > hi_b:
                continue
            if _segs_cross(a, b, c, d):
                return False
    return True


def inset_rings(rings, d):
    """Inset a whole polygon (exterior shrinks, holes grow) by d metres. None if not robust."""
    out = []
    for r in rings:
        o = offset_ring(r, -d)
        if o is None:
            return None
        out.append(o)
    for r0, o in zip(rings, out):
        if signed_area(o) * signed_area(r0) <= 0:
            return None
    if abs(signed_area(out[0])) < 0.2 * abs(signed_area(rings[0])):
        return None
    if not rings_simple(out):
        return None
    return out


def point_in(pt, rings):
    inside = False
    for r in rings:
        n = len(r)
        for k in range(n):
            x0, y0 = r[k]
            x1, y1 = r[(k + 1) % n]
            if (y0 > pt[1]) != (y1 > pt[1]):
                xc = x0 + (pt[1] - y0) * (x1 - x0) / (y1 - y0)
                if pt[0] < xc:
                    inside = not inside
    return inside


def ring_centroid(ring):
    a = signed_area(ring)
    if abs(a) < 1e-9:
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        return (sum(xs) / len(xs), sum(ys) / len(ys))
    cx = cy = 0.0
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        cr = x0 * y1 - x1 * y0
        cx += (x0 + x1) * cr
        cy += (y0 + y1) * cr
    return (cx / (6 * a), cy / (6 * a))


def is_convex(ring):
    n = len(ring)
    signs = set()
    for i in range(n):
        cr = _orient(ring[i], ring[(i + 1) % n], ring[(i + 2) % n])
        if abs(cr) > 1e-9:
            signs.add(cr > 0)
    return len(signs) == 1


def clip_halfplane(poly, nx, ny, c, keep_pos):
    """Sutherland-Hodgman: keep the part of poly where (p.n - c) >= 0 (or <= 0)."""
    sgn = 1.0 if keep_pos else -1.0
    out = []
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        sa = sgn * (a[0] * nx + a[1] * ny - c)
        sb = sgn * (b[0] * nx + b[1] * ny - c)
        if sa >= 0:
            out.append(a)
        if (sa >= 0) != (sb >= 0):
            t = sa / (sa - sb)
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


# --------------------------------------------------------------------------- projection
class View:
    """Orthographic isometric camera basis. Image x = right, image y = up."""

    def __init__(self, az, el):
        ar, er = math.radians(az), math.radians(el)
        self.d = Vector((math.sin(ar) * math.cos(er), -math.cos(ar) * math.cos(er), math.sin(er)))
        self.f = -self.d
        self.right = self.f.cross(Vector((0, 0, 1))).normalized()
        self.up = self.right.cross(self.f).normalized()

    def uv(self, x, y, z):
        r, u = self.right, self.up
        return (x * r.x + y * r.y + z * r.z, x * u.x + y * u.y + z * u.z)


# --------------------------------------------------------------------------- mesh buffers
class Buf:
    """Accumulates polygons for one merged mesh. Each loop carries an RGBA colour attribute 'col'."""

    def __init__(self):
        self.co = array("f")
        self.nv = 0
        self.loops = array("i")
        self.sizes = array("i")
        self.lcol = array("f")

    def empty(self):
        return not self.sizes

    def vert(self, p):
        self.co.extend((p[0], p[1], p[2]))
        self.nv += 1
        return self.nv - 1

    def poly(self, pts, col, hint=None):
        """Planar polygon. Flipped if its normal disagrees with hint (outward)."""
        if hint is not None and len(pts) >= 3:
            nrm = (pts[1] - pts[0]).cross(pts[2] - pts[0])
            if nrm.dot(hint) < 0:
                pts = pts[::-1]
        ids = [self.vert(p) for p in pts]
        self.loops.extend(ids)
        self.sizes.append(len(ids))
        rgba = tuple(col) if len(col) == 4 else (*col, 1.0)
        self.lcol.extend(rgba * len(ids))

    def cap(self, rings, z, col, up=True):
        """Triangulated cap of a polygon with holes (holes stay open)."""
        flat = [p for r in rings for p in r]
        try:
            tris = geometry.tessellate_polygon([[Vector(p) for p in r] for r in rings])
        except Exception:
            return False
        if not tris:
            return False
        base = [self.vert((x, y, z)) for (x, y) in flat]
        rgba = col + (1.0,) if len(col) == 3 else col
        for a, b, c in tris:
            pa, pb, pc = flat[a], flat[b], flat[c]
            area = _orient(pa, pb, pc)
            if abs(area) < 1e-9:
                continue
            ia, ib, ic = base[a], base[b], base[c]
            if (area > 0) != up:
                ib, ic = ic, ib
            self.loops.extend((ia, ib, ic))
            self.sizes.append(3)
            self.lcol.extend(rgba * 3)
        return True

    def cap_z(self, poly2d, zs, col):
        """Upward-facing cap of a 2D polygon whose vertices have individual heights."""
        try:
            tris = geometry.tessellate_polygon([[Vector(p) for p in poly2d]])
        except Exception:
            return
        for a, b, c in tris:
            pts = [Vector((poly2d[i][0], poly2d[i][1], zs[i])) for i in (a, b, c)]
            self.poly(pts, col, Vector((0, 0, 1)))

    def build(self, name, mat, uv=None):
        """uv = (x0, y0, w, h): UVs from world x, y (planar drape of the aerial photo)."""
        if not self.sizes:
            return None
        me = bpy.data.meshes.new(name)
        me.vertices.add(self.nv)
        me.vertices.foreach_set("co", self.co)
        me.loops.add(len(self.loops))
        me.loops.foreach_set("vertex_index", self.loops)
        me.polygons.add(len(self.sizes))
        ends = list(accumulate(self.sizes))
        me.polygons.foreach_set("loop_start", array("i", [0] + ends[:-1]))
        me.polygons.foreach_set("loop_total", self.sizes)
        me.update(calc_edges=True)
        ca = me.color_attributes.new("col", "FLOAT_COLOR", "CORNER")
        ca.data.foreach_set("color", self.lcol)
        if uv is not None:
            x0, y0, w, h = uv
            flat = array("f")
            co = self.co
            for v in self.loops:
                flat.append((co[3 * v] - x0) / w)
                flat.append((co[3 * v + 1] - y0) / h)
            layer = me.uv_layers.new(name="UVMap")
            layer.data.foreach_set("uv", flat)
        me.materials.append(mat)
        ob = bpy.data.objects.new(name, me)
        COLL.objects.link(ob)
        return ob


def wall_quad(buf, p0, p1, z0, z1, col, flip=False):
    """Vertical quad along ring edge p0->p1 (outward for interior-left rings; flip reverses)."""
    wall_quad_var(buf, p0, p1, z0, z0, z1, z1, col, flip)


def wall_quad_var(buf, p0, p1, z00, z01, z10, z11, col, flip=False):
    """Quad along p0->p1 with bottom heights z00 (at p0), z01 (at p1), tops z10 (p0), z11 (p1)."""
    ex, ey = p1[0] - p0[0], p1[1] - p0[1]
    L = math.hypot(ex, ey)
    if L < 1e-6:
        return
    if max(z10, z11) <= min(z00, z01) + 1e-6:
        return
    hint = Vector((ey / L, -ex / L, 0.0))
    if flip:
        hint = -hint
    buf.poly([Vector((p0[0], p0[1], z00)), Vector((p1[0], p1[1], z01)),
              Vector((p1[0], p1[1], z11)), Vector((p0[0], p0[1], z10))], col, hint)


def side_skirt(buf, rings, z0, z1, col, flip=False):
    for r in rings:
        n = len(r)
        for k in range(n):
            wall_quad(buf, r[k], r[(k + 1) % n], z0, z1, col, flip)


def band(buf, ring_a, za, ring_b, zb, col):
    """Sloped band between two rings with the same vertex count (outward-up facing)."""
    n = len(ring_a)
    for k in range(n):
        a0, a1 = ring_a[k], ring_a[(k + 1) % n]
        b0, b1 = ring_b[k], ring_b[(k + 1) % n]
        ex, ey = a1[0] - a0[0], a1[1] - a0[1]
        L = math.hypot(ex, ey)
        if L < 1e-6:
            continue
        hint = Vector((ey / L, -ex / L, 1.0))
        buf.poly([Vector((a0[0], a0[1], za)), Vector((a1[0], a1[1], za)),
                  Vector((b1[0], b1[1], zb)), Vector((b0[0], b0[1], zb))], col, hint)


def add_box(buf, cx, cy, w, d, z0, z1, col, top=True):
    hw, hd = w / 2.0, d / 2.0
    corners = [(cx - hw, cy - hd), (cx + hw, cy - hd), (cx + hw, cy + hd), (cx - hw, cy + hd)]
    side_skirt(buf, [corners], z0, z1, col)
    if top:
        buf.cap([corners], z1, col, up=True)


# --------------------------------------------------------------------------- buildings
def add_windows(buf, ring, h, rng):
    n = len(ring)
    for k in range(n):
        p0, p1 = ring[k], ring[(k + 1) % n]
        ex, ey = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(ex, ey)
        if L < 3.0:
            continue
        ux, uy = ex / L, ey / L
        nx, ny = uy, -ux
        cnt = int(L // 2.6)
        if cnt < 1:
            continue
        s = L / cnt
        col = rng.choice(C["window"])
        z_top = h - 1.3
        while z_top - 1.5 >= 1.0:
            zb = z_top - 1.5
            for j in range(cnt):
                if rng.random() < 0.12:
                    continue
                t0 = (j + 0.5) * s - 0.45
                t1 = t0 + 0.9
                pts = []
                for t, z in ((t0, zb + 0.2), (t1, zb + 0.2), (t1, z_top - 0.1), (t0, z_top - 0.1)):
                    pts.append(Vector((p0[0] + ux * t + nx * WINDOW_PROUD,
                                       p0[1] + uy * t + ny * WINDOW_PROUD, z)))
                hint = Vector((nx, ny, 0.0))
                buf.poly(pts, col, hint)
            z_top -= FLOOR_H


HERE = sys.modules[__name__]
GROUND_MIN_H = 7.0       # lower buildings keep the plain style
CHURCHES = ("saint", "sainte", "église", "chapelle", "notre-dame")


def add_building(bd, idx, B):
    rings = oriented_polygon(bd.get("polygon") or [])
    if not rings:
        return 0
    kind = bd.get("kind") or "house"
    h = max(float(bd.get("height") or 0.0), 3.0)
    rh = max(float(bd.get("roof_height") or 0.0), 0.0)
    rng = random.Random(1009 * (idx + 1))  # keyed on the building index: tile-independent
    area = abs(signed_area(rings[0])) - sum(abs(signed_area(r)) for r in rings[1:])
    wb = B["walls"]
    rb = B["roofs"]
    if DETAIL:
        rings = [haussmann.simplify(r) for r in rings]

    if kind == "light":
        wcol = rng.choice(C["glass"])
        wall_buf, roof_buf, rcol, rh = B["glass"], B["glass"], wcol, 0.0
    elif kind == "religious":
        wcol = rng.choice(C["religious"])
        rcol = rng.choice(C["religious_roof"])
        wall_buf, roof_buf = wb, rb
        rh *= 1.4  # steeper, darker
    elif kind == "monument":
        wcol = rng.choice(C["monument"])
        rcol = wcol
        wall_buf, roof_buf = wb, wb
        rh = 0.0   # flat stone top
    elif kind == "commercial":
        wcol = rng.choice(C["stone"])
        rcol = rng.choice(C["zinc"])
        wall_buf, roof_buf = wb, rb
    else:
        wcol = rng.choice(C["stone"])
        rcol = rng.choice(C["zinc"])
        wall_buf, roof_buf = wb, rb

    style = bd.get("style") if DETAIL else None
    era, steep, flat = "haussmann", None, False
    if DETAIL and kind in ("house", "commercial") and style is None:
        era = haussmann.era(bd.get("year"))
        wcol = haussmann.wall_colour(HERE, bd.get("walls_m"), rng) or wcol
        steep, top, flat = haussmann.roof_colours(HERE, bd.get("roof_m"), rng)
        rcol = top or rcol
        flat = flat or era == "modern" or bd.get("flat_roof", False)
        if bd.get("lidar") == "fused":
            flat = bd.get("flat_roof", False)          # the survey knows better than the era
        if era == "old" and not bd.get("lidar"):
            rh = max(rh, 4.2)
    if DETAIL and "variety" in FX:
        wcol, rcol = haussmann.jitter(wcol, rng, 0.12), haussmann.jitter(rcol, rng, 0.15)
    if DETAIL and bd.get("roof_rgb"):                  # the material seen on the orthophoto
        rcol = haussmann.jitter(hex_lin(bd["roof_rgb"]), rng, 0.04)
        if bd.get("roof_material") in ("tile", "green", "terrace", "glass"):
            steep = rcol
    if DETAIL and bd.get("wall_rgb"):                  # the wall seen in the street pictures (tinymap/facades.py)
        wcol = hex_lin(bd["wall_rgb"])
    if style == "glasscourt":
        haussmann.glasscourt(HERE, rings, h, B)
        return 1
    if style in ("louvre", "pavilion"):
        rcol = hex_lin(rng.choice(haussmann.SLATE))
        rh = max(rh, 6.5)

    # walls
    for ring in rings:
        n = len(ring)
        for k in range(n):
            wall_quad(wall_buf, ring[k], ring[(k + 1) % n], -WALL_SINK, h, wcol)

    # cornice ledge just below the eave
    if kind != "light":
        for ring in rings:
            o = offset_ring(ring, CORNICE_OUT)
            if o is None:
                continue
            n = len(ring)
            zl, zt = h - 0.8, h - CORNICE_TOP
            for k in range(n):
                wall_quad(wall_buf, o[k], o[(k + 1) % n], zl, zt, wcol)
                a0, a1 = ring[k], ring[(k + 1) % n]
                b0, b1 = o[k], o[(k + 1) % n]
                wall_buf.poly([Vector((a0[0], a0[1], zt)), Vector((b0[0], b0[1], zt)),
                               Vector((b1[0], b1[1], zt)), Vector((a1[0], a1[1], zt))],
                              wcol, Vector((0, 0, 1)))

    # roof: two-tier mansard by insetting the eave polygon, or a flat top
    roofed = False
    detail = DETAIL and kind in ("house", "commercial") and h >= GROUND_MIN_H
    if style == "pavilion":
        haussmann.pavilion(HERE, rings, h, rng, B)
        roofed, detail = True, True
    elif detail and bd.get("lidar") == "fused":
        roofed = haussmann.fused_roof(HERE, rings, h, bd.get("profile"), bd.get("features"), rcol, wcol, steep, rng, B,
                                          party=bd.get("party"), dormer_at=bd.get("dormers"), stacks_at=bd.get("stacks"))
    elif detail and bd.get("lidar") and LIDAR is not None:
        roofed = haussmann.lidar_roof(HERE, rings, h, LIDAR, rcol, steep, B)
    elif detail and flat:
        roofed = False
    elif detail:
        roofed = haussmann.roof(HERE, rings, h, max(rh, 5.0 if area > haussmann.PALACE_AREA else 3.2),
                                rcol, wcol, rng, B, steep=steep)
    if not roofed and rh >= 1.0 and kind != "light" and not (detail and flat):
        for D in (2.6, 1.8, 1.1):
            if area < D * D * 4.0:
                continue
            M = inset_rings(rings, 0.35 * D)
            Bt = inset_rings(rings, D)
            if M is None or Bt is None:
                continue
            for r0, r1, r2 in zip(rings, M, Bt):
                band(roof_buf, r0, h, r1, h + MANSARD_LOW * rh, rcol)
                band(roof_buf, r1, h + MANSARD_LOW * rh, r2, h + rh, rcol)
            roof_buf.cap(Bt, h + rh, rcol, up=True)
            roofed = True
            top_z = h + rh
            # terracotta chimney on some residential mansards (walls buffer: never photo-draped)
            if kind == "house" and rng.random() < 0.55:
                cx, cy = ring_centroid(Bt[0])
                if point_in((cx, cy), Bt):
                    cx += rng.uniform(-0.8, 0.8)
                    cy += rng.uniform(-0.8, 0.8)
                    if point_in((cx, cy), Bt):
                        add_box(wb, cx, cy, 0.7, 0.7, top_z - 0.8, top_z + 1.6, C["terracotta"])
            break
    if not roofed:
        roof_buf.cap(rings, h, rcol, up=True)
        if detail:
            haussmann.seams(HERE, rings, h, hex_lin("#3D5068"), rng, B)
        for r in rings:
            haussmann.ridge(r, h, B, hex_lin("#D3DCE4"))
        haussmann.clutter(HERE, rings, h, rcol, rng, B)

    if detail:
        palace = bd.get("palace", area > haussmann.PALACE_AREA)
        for ring in rings:
            haussmann.facade(HERE, ring, h, wcol, palace, rng, B, era=era, floors=bd.get("floors"),
                             protected=bd.get("protected", False), shop_rgb=bd.get("shop_rgb"))
    elif kind != "light":
        for ring in rings:
            add_windows(B["windows"], ring, h, rng)
    return 1


# --------------------------------------------------------------------------- landmark parts
PROFILES = {  # (t, r): t = fraction of roof_height, r = radius as fraction of the footprint
    "dome": [(0.0, 1.0), (0.18, 0.98), (0.34, 0.92), (0.5, 0.84), (0.64, 0.72), (0.76, 0.6),
             (0.86, 0.46), (0.94, 0.3), (1.0, 0.0)],
    "onion": [(0.0, 1.0), (0.16, 1.12), (0.34, 1.16), (0.5, 1.0), (0.63, 0.8), (0.75, 0.58),
              (0.86, 0.38), (0.94, 0.2), (1.0, 0.0)],
    "cone": [(0.0, 1.0), (1.0, 0.0)],
}


def revolve(buf, ring, h1, rh, prof, col):
    """Solid of revolution about the footprint centre, built from scaled copies of the ring."""
    c = ring_centroid(ring)
    n = len(ring)
    levels = []
    for t, r in prof:
        pts = [(c[0] + (x - c[0]) * r, c[1] + (y - c[1]) * r) for x, y in ring]
        levels.append((h1 + t * rh, pts, r))
    for k in range(len(levels) - 1):
        z0, A, _ = levels[k]
        z1, Bq, rb = levels[k + 1]
        for i in range(n):
            j = (i + 1) % n
            mx = (A[i][0] + A[j][0]) / 2 - c[0]
            my = (A[i][1] + A[j][1]) / 2 - c[1]
            hint = Vector((mx, my, 0.5))
            if rb <= 1e-6:
                buf.poly([Vector((A[i][0], A[i][1], z0)), Vector((A[j][0], A[j][1], z0)),
                          Vector((c[0], c[1], z1))], col, hint)
            else:
                buf.poly([Vector((A[i][0], A[i][1], z0)), Vector((A[j][0], A[j][1], z0)),
                          Vector((Bq[j][0], Bq[j][1], z1)), Vector((Bq[i][0], Bq[i][1], z1))],
                         col, hint)


def add_part(p, idx, B):
    """A landmark volume: walls from min_height to height, then a roof of roof_height."""
    rings = oriented_polygon(p.get("polygon") or [])
    if not rings:
        return 0
    h0 = max(float(p.get("min_height") or 0.0), 0.0)
    h1 = max(float(p.get("height") or 0.0), h0 + 0.5)
    rh = max(float(p.get("roof_height") or 0.0), 0.0)
    shape = (p.get("roof_shape") or "flat").lower()
    if shape != "flat":  # "height" is the total, roof included: the walls stop at the eave
        h1 = max(h1 - rh, h0 + 0.1)
    rng = random.Random(7919 * (idx + 1))
    wcol = hex_lin(p["wall_color"]) if p.get("wall_color") else rng.choice(C["stone"])
    if p.get("roof_color"):
        rcol, rbuf = hex_lin(p["roof_color"]), B["part_roof"]
    else:
        rcol, rbuf = rng.choice(C["zinc"]), B["roofs"]
    ring = rings[0]
    area = abs(signed_area(ring))
    wb = B["walls"]

    # gable: ridge along the longest edge; top height varies across the footprint
    top_z = None
    if shape == "gabled" and rh > 0.5 and len(rings) == 1 and is_convex(ring):
        n = len(ring)
        best = max(range(n), key=lambda i: math.dist(ring[i], ring[(i + 1) % n]))
        ex = ring[(best + 1) % n][0] - ring[best][0]
        ey = ring[(best + 1) % n][1] - ring[best][1]
        L = math.hypot(ex, ey)
        nx, ny = -ey / L, ex / L
        cc = ring_centroid(ring)
        smax = max(abs((x - cc[0]) * nx + (y - cc[1]) * ny) for x, y in ring)
        if smax > 0.5:
            def top_z(x, y, nx=nx, ny=ny, cc=cc, smax=smax):
                s = abs((x - cc[0]) * nx + (y - cc[1]) * ny)
                return h1 + rh * max(0.0, 1.0 - s / smax)
            top_z_ok = True
        else:
            top_z_ok = False
    else:
        top_z_ok = False

    # walls
    for r in rings:
        n = len(r)
        for k in range(n):
            a, b = r[k], r[(k + 1) % n]
            z0a = -WALL_SINK if h0 <= 0 else h0
            if top_z_ok:
                wall_quad_var(wb, a, b, z0a, z0a, top_z(*a), top_z(*b), wcol)
            else:
                wall_quad(wb, a, b, z0a, h1, wcol)

    name = (p.get("name") or "").lower()
    civil = DETAIL and h0 <= 0 and h1 >= GROUND_MIN_H and area > 150 and not any(w in name for w in CHURCHES)
    mansard = civil and (rh < 0.5 or shape == "flat")
    if civil:
        for r in rings:
            haussmann.facade(HERE, r, h1, wcol, True, rng, B)
        if mansard:
            slim = [haussmann.simplify(r) for r in rings]
            if haussmann.roof(HERE, slim, h1, 4.0, rng.choice(C["zinc"]), wcol, rng, B):
                return 1
            haussmann.seams(HERE, rings, h1, hex_lin("#3D5068"), rng, B)
            for r in rings:
                haussmann.ridge(r, h1, B, hex_lin("#D3DCE4"))
            haussmann.clutter(HERE, rings, h1, rcol, rng, B)

    # roof: flat cap, gable halves, hipped (inset top), round profile, or pyramid (fallback)
    inset = None
    if shape == "hipped" and len(rings) == 1 and rh >= 0.5:
        inset = inset_rings(rings, 0.3 * math.sqrt(area))
    if rh < 0.5 or shape == "flat":
        rbuf.cap(rings, h1, rcol, up=True)
    elif shape == "gabled" and top_z_ok:
        # two convex halves split on the ridge; z is linear over each, so each is planar
        for sgn in (1.0, -1.0):
            half = clip_halfplane(ring, nx, ny, nx * cc[0] + ny * cc[1], keep_pos=sgn > 0)
            half = [p2 for i, p2 in enumerate(half) if i == 0 or p2 != half[i - 1]]
            if len(half) >= 3:
                rbuf.cap_z(half, [top_z(x, y) for x, y in half], rcol)
    elif shape == "hipped" and inset is not None:
        band(rbuf, rings[0], h1, inset[0], h1 + rh, rcol)
        rbuf.cap(inset, h1 + rh, rcol, up=True)
    elif shape in PROFILES:
        revolve(rbuf, ring, h1, rh, PROFILES[shape], rcol)
    else:
        cc = ring_centroid(ring)
        apex = Vector((cc[0], cc[1], h1 + rh))
        n = len(ring)
        for k in range(n):
            a0, a1 = ring[k], ring[(k + 1) % n]
            ex, ey = a1[0] - a0[0], a1[1] - a0[1]
            L = math.hypot(ex, ey)
            if L < 1e-6:
                continue
            rbuf.poly([Vector((a0[0], a0[1], h1)), Vector((a1[0], a1[1], h1)), apex], rcol,
                      Vector((ey / L, -ex / L, 1.0)))
        if DETAIL and "pyramide" in name:
            haussmann.lattice(HERE, ring, apex, B)
    return 1


# --------------------------------------------------------------------------- scene geometry
def build_geometry(S, sel):
    """Merge the selected items into per-material buffers. sel: category -> sorted indices."""
    B = {k: Buf() for k in CATS}

    # slab sides from the boundary; land top at z = 0 with quays down to the water level
    boundary = [oriented_polygon(S["boundary"][i]) for i in sel.get("boundary", [])]
    for poly in boundary:
        if poly:
            side_skirt(B["slab"], poly, -SLAB_DEPTH, -WATER_DEPTH, C["slab"])
            B["slab"].cap(poly, -SLAB_DEPTH, C["slab"], up=False)

    def layer(name):
        return [(i, oriented_polygon(S[name][i])) for i in sel.get(name, [])]

    for i, poly in layer("ground"):
        if not poly:
            continue
        if not B["ground"].cap(poly, 0.0, C["ground"], up=True):
            print("[render] WARNING: ground triangulation failed")
        side_skirt(B["quay"], poly, -WATER_DEPTH, 0.0, C["quay"])
    for i, poly in layer("water"):
        if poly:
            B["water"].cap(poly, -WATER_DEPTH, C["water"], up=True)
    for i, poly in layer("roads"):
        if poly:
            B["roads"].cap(poly, ROAD_Z, C["road"], up=True)
            side_skirt(B["roads"], poly, SIDE_SINK, ROAD_Z, C["road"])
    for i, poly in layer("green"):
        if poly:
            B["green"].cap(poly, GREEN_Z, C["park"], up=True)
            side_skirt(B["green"], poly, SIDE_SINK, GREEN_Z, C["park_side"])
    for i, poly in layer("bridges"):
        if poly:
            B["bridge"].cap(poly, BRIDGE_Z, C["bridge"], up=True)
            side_skirt(B["bridge"], poly, BRIDGE_BOTTOM, BRIDGE_Z, C["bridge_side"])

    nb = 0
    for i in sel.get("buildings", []):
        nb += add_building(S["buildings"][i], i, B)
    npart = 0
    for i in sel.get("parts", []):
        npart += add_part(S["parts"][i], i, B)

    for i in sel.get("props", []):
        haussmann.prop(HERE, S["props"][i], B)

    trees = []
    for i in sel.get("trees", []):
        t = S["trees"][i]
        x, y, h = float(t[0]), float(t[1]), float(t[2]) if len(t) > 2 else 8.0
        trees.append((i, x, y, max(h, 3.0), int(t[3]) if len(t) > 3 else None))
        tw = max(0.25, 0.035 * h)
        add_box(B["trunks"], x, y, tw, tw, 0.2, 0.2 + 0.5 * h, C["trunk"])
    return B, trees, nb, npart


def make_material(name, lin_col=None, attr=True):
    rough, spec = MAT_SPEC.get(name, (0.8, 0.3))
    m = bpy.data.materials.new(TMPL + name if name.startswith("foliage") else name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Specular IOR Level"].default_value = spec
    if attr:
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_type = "GEOMETRY"
        a.attribute_name = "col"
        nt.links.new(a.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (*lin_col, 1.0)
    return m


def make_photo_material(name, image):
    """Base colour from the tile's aerial-photo texture, draped by the UVMap layer."""
    rough, spec = MAT_SPEC.get(name, (0.8, 0.3))
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Specular IOR Level"].default_value = spec
    uvn = nt.nodes.new("ShaderNodeUVMap")
    uvn.uv_map = "UVMap"
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.interpolation = "Linear"
    nt.links.new(uvn.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return m


# --------------------------------------------------------------------------- aerial photo
class OrthoCache:
    """Aerial photo tiles (scene metres). Decoded through Blender, kept in a small LRU."""

    def __init__(self, path, base_dir, sat=1.0, gamma=1.0, max_items=12):
        self.sat, self.gamma = sat, gamma
        with open(path) as f:
            meta = json.load(f)
        self.tiles = []
        for t in meta.get("tiles", []):
            b = t["bounds"]
            self.tiles.append((resolve_path(t["file"], base_dir), tuple(float(v) for v in b)))
        self.lru = OrderedDict()
        self.max_items = max_items

    def array(self, k):
        if k in self.lru:
            self.lru.move_to_end(k)
            return self.lru[k]
        path, _ = self.tiles[k]
        img = bpy.data.images.load(path, check_existing=False)
        w, h = img.size
        flat = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(flat)            # row 0 is the bottom row (y = miny)
        bpy.data.images.remove(img)
        arr = (flat.reshape(h, w, 4)[:, :, :3] * 255.0 + 0.5).astype(np.uint8)
        arr = self.grade(arr)
        self.lru[k] = arr
        if len(self.lru) > self.max_items:
            self.lru.popitem(last=False)
        return arr

    def grade(self, arr):
        """Saturation boost and a gamma lift (shadows) applied once per decoded photo tile."""
        if self.sat != 1.0:
            f = arr.astype(np.float32)
            luma = (0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2])[..., None]
            f = np.clip(luma + (f - luma) * self.sat, 0.0, 255.0)
            arr = f.astype(np.uint8)
        if self.gamma != 1.0:
            lut = (255.0 * np.power(np.arange(256) / 255.0, self.gamma) + 0.5).astype(np.uint8)
            arr = lut[arr]
        return arr

    def overlapping(self, x0, y0, x1, y1):
        return [k for k, (_, b) in enumerate(self.tiles)
                if b[2] > x0 and b[0] < x1 and b[3] > y0 and b[1] < y1]


def photo_texture(ortho, x0, y0, x1, y1, texel, name):
    """Aerial photo over [x0,x1]x[y0,y1] at 'texel' m per pixel, grid aligned to 0 m so that
    neighbouring tiles sample the same texel centres. Returns (image, region) or (None, None)."""
    x0 = math.floor(x0 / texel) * texel
    y0 = math.floor(y0 / texel) * texel
    W = max(1, math.ceil((x1 - x0) / texel))
    H = max(1, math.ceil((y1 - y0) / texel))
    ks = ortho.overlapping(x0, y0, x0 + W * texel, y0 + H * texel)
    if not ks:
        return None, None
    canvas = np.empty((H, W, 3), np.uint8)
    canvas[:] = np.array([round(v * 255) for v in PHOTO_FALLBACK], np.uint8)
    xs = x0 + (np.arange(W) + 0.5) * texel
    ys = y0 + (np.arange(H) + 0.5) * texel
    for k in ks:
        _, (bx0, by0, bx1, by1) = ortho.tiles[k]
        arr = ortho.array(k)
        h, w = arr.shape[:2]
        pw, ph = (bx1 - bx0) / w, (by1 - by0) / h
        ci = np.floor((xs - bx0) / pw).astype(np.int64)
        ri = np.floor((ys - by0) / ph).astype(np.int64)
        mc = np.nonzero((ci >= 0) & (ci < w))[0]
        mr = np.nonzero((ri >= 0) & (ri < h))[0]
        if mc.size and mr.size:
            canvas[np.ix_(mr, mc)] = arr[np.ix_(ri[mr], ci[mc])]
    rgba = np.ones((H, W, 4), np.float32)
    rgba[..., :3] = canvas
    rgba[..., :3] /= 255.0
    img = bpy.data.images.new(name, W, H, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "sRGB"
    img.pixels.foreach_set(rgba.ravel())
    img.update()
    return img, (x0, y0, W * texel, H * texel)


# --------------------------------------------------------------------------- trees, models
def make_foliage_variants():
    variants = []
    colours = C["foliage"]
    if "variety" in FX:      # more greens: plane trees light, chestnuts dark, a few already turning
        colours = colours + [hex_lin(c) for c in ("#93B16A", "#4F7A42", "#A3A45A")]
    for i in range(len(colours)):
        rng = random.Random(555 + i)
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.5)
        for v in bm.verts:
            v.co += Vector((rng.uniform(-0.09, 0.09), rng.uniform(-0.09, 0.09), rng.uniform(-0.06, 0.06)))
            v.co.z *= 0.9
        me = bpy.data.meshes.new(f"{TMPL}foliage_{i}")
        bm.to_mesh(me)
        bm.free()
        for p in me.polygons:
            p.use_smooth = False
        me.materials.append(make_material(f"foliage_{i}", colours[i], attr=False))
        variants.append(me)
    return variants


def place_trees(trees, variants):
    for i, x, y, h, species in trees:
        rng = random.Random(4242 + 7919 * i)  # keyed on the tree's index, not on tile order
        pick = rng.randrange(len(variants))
        if species is not None:               # surveyed species: one crown colour per species
            pick = species % 3 + (3 * rng.randrange(len(variants) // 3) if len(variants) > 3 else 0)
        ob = bpy.data.objects.new(f"tree_{i}", variants[pick])
        r = 0.3 * h * rng.uniform(0.9, 1.15)
        tall = 1.0 + (0.45 if "variety" in FX and pick % 3 == 0 else 0.0)   # tilleuls: narrower, taller
        ob.location = (x, y, 0.2 + 0.62 * h)
        ob.scale = (r * 2.0 / tall ** 0.5, r * 2.0 / tall ** 0.5, r * 2.3 * tall)  # icosphere diameter 1 -> radius r
        ob.rotation_euler = (0.0, 0.0, rng.uniform(0, math.tau))
        COLL.objects.link(ob)


def load_model_templates(S, base_dir):
    """Import each listed model once; keep its mesh (normalised: base on z = 0, centred on
    x, y) as a template. Returns {index: (mesh, dx, dy, dz)} with the unit-scale dimensions."""
    tmpl = {}
    for k, m in enumerate(S.get("models", [])):
        path = resolve_path(m["file"], base_dir)
        if not os.path.exists(path):
            print(f"[render] WARNING: missing model {path}")
            continue
        ext = os.path.splitext(path)[1].lower()
        before = set(o.name for o in bpy.data.objects)
        try:
            if ext in (".glb", ".gltf"):
                bpy.ops.import_scene.gltf(filepath=path)
            elif ext == ".obj":
                bpy.ops.wm.obj_import(filepath=path)
            elif ext == ".stl":
                bpy.ops.wm.stl_import(filepath=path, forward_axis="NEGATIVE_Z", up_axis="Y")
            else:
                print(f"[render] WARNING: unsupported model format {ext}")
                continue
        except Exception as exc:
            print(f"[render] WARNING: import failed for {path}: {exc}")
            continue
        new = [o for o in bpy.data.objects if o.name not in before]
        meshes = [o for o in new if o.type == "MESH"]
        bpy.context.view_layer.update()
        for o in meshes:  # keep the parents' rotation and scale before removing them
            world = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = world
        for o in new:
            if o.type != "MESH":
                bpy.data.objects.remove(o, do_unlink=True)
        if not meshes:
            print(f"[render] WARNING: no mesh in {path}")
            continue
        bpy.ops.object.select_all(action="DESELECT")
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        if len(meshes) > 1:
            bpy.ops.object.join()
        ob = bpy.context.view_layer.objects.active
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        me = ob.data
        co = [v.co for v in me.vertices]
        xs, ys, zs = [c.x for c in co], [c.y for c in co], [c.z for c in co]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        zmin = min(zs)
        me.transform(Matrix.Translation((-cx, -cy, -zmin)))
        dx, dy, dz = max(xs) - min(xs), max(ys) - min(ys), max(zs) - zmin
        bpy.data.objects.remove(ob, do_unlink=True)
        me.name = f"{TMPL}model_{k}"
        if m.get("color") or not me.materials:
            me.materials.clear()
            col = hex_lin(m["color"]) if m.get("color") else C["model"]
            me.materials.append(make_material(f"{TMPL}model_mat_{k}", col, attr=False))
        else:  # keep the model's own colours; the prefix protects them between tiles
            for mat in me.materials:
                if mat and not mat.name.startswith(TMPL):
                    mat.name = f"{TMPL}{mat.name}"
                for node in (mat.node_tree.nodes if mat and mat.node_tree else []):
                    img = getattr(node, "image", None)
                    if img and not img.name.startswith(TMPL):
                        img.name = f"{TMPL}{img.name}"
        tmpl[k] = (me, dx, dy, dz)
    return tmpl


def model_scale(m, dz):
    if m.get("height"):
        return float(m["height"]) / max(dz, 1e-6)
    return float(m.get("scale") or 1.0)


def place_models(S, sel, tmpl):
    for k in sel.get("models", []):
        if k not in tmpl:
            continue
        m = S["models"][k]
        me, dx, dy, dz = tmpl[k]
        s = model_scale(m, dz)
        ob = bpy.data.objects.new(m.get("name") or f"model_{k}", me)
        ob.location = (float(m["x"]), float(m["y"]), float(m.get("z") or 0.0))
        ob.rotation_euler = (0.0, 0.0, math.radians(float(m.get("rotation_deg") or 0.0)))
        ob.scale = (s, s, s)
        COLL.objects.link(ob)


def model_extent(S, tmpl):
    """(k) -> (x, y, r, top) for culling; r and top account for the model's own scale."""
    out = {}
    for k, (me, dx, dy, dz) in tmpl.items():
        m = S["models"][k]
        s = model_scale(m, dz)
        r = 0.75 * math.hypot(dx, dy) * s
        out[k] = (float(m["x"]), float(m["y"]), r, dz * s + float(m.get("z") or 0.0))
    return out


# --------------------------------------------------------------------------- lights, camera, render
def clear_scene():
    """Remove everything built for the last tile. Templates (prefix tmpl_) are kept."""
    bpy.context.scene.camera = None
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    for me in list(bpy.data.meshes):
        if not me.name.startswith(TMPL):
            bpy.data.meshes.remove(me)
    for m in list(bpy.data.materials):
        if not m.name.startswith(TMPL):
            bpy.data.materials.remove(m)
    for im in list(bpy.data.images):
        if im.name not in ("Render Result", "Viewer Node") and not im.name.startswith(TMPL):
            bpy.data.images.remove(im)
    for cam in list(bpy.data.cameras):
        bpy.data.cameras.remove(cam)
    for lt in list(bpy.data.lights):
        bpy.data.lights.remove(lt)
    for w in list(bpy.data.worlds):
        bpy.data.worlds.remove(w)


def add_sun():
    ld = bpy.data.lights.new("sun", "SUN")
    ld.energy = 4.2
    ld.angle = math.radians(3.5)
    ld.color = SUN_LIN
    ob = bpy.data.objects.new("sun", ld)
    COLL.objects.link(ob)
    ob.rotation_euler = Vector((0, 0, -1)).rotation_difference(SUN_RAY).to_euler()


def setup_world(scene):
    w = bpy.data.worlds.new("world")
    w.use_nodes = True
    bg = w.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*AMBIENT_LIN, 1.0)
    bg.inputs["Strength"].default_value = 0.55
    scene.world = w


def setup_camera(scene, view, pts3, crop, width):
    """Single image: frame the given points (as before)."""
    us = [view.uv(*p)[0] for p in pts3]
    vs = [view.uv(*p)[1] for p in pts3]
    umin, umax, vmin, vmax = min(us), max(us), min(vs), max(vs)
    aw, ah = umax - umin, vmax - vmin
    target = view.right * ((umin + umax) / 2) + view.up * ((vmin + vmax) / 2)
    cd = bpy.data.cameras.new("camera")
    cd.type = "ORTHO"
    cd.clip_start = 1.0
    cd.clip_end = 40000.0
    cam = bpy.data.objects.new("camera", cd)
    COLL.objects.link(cam)
    scene.camera = cam
    cam.location = target + view.d * CAM_DIST
    cam.rotation_euler = view.f.to_track_quat("-Z", "Y").to_euler()
    if crop:
        side = max(aw, ah)
        res_x = res_y = width
    else:
        side = aw
        res_x = width
        res_y = max(1, round(width * ah / aw))
    cd.sensor_fit = "HORIZONTAL"
    cd.ortho_scale = side * (1.0 + 2.0 * FRAME_MARGIN)
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    return cam


def setup_tile_camera(scene, view, target_u, target_v, ortho_scale, res):
    """Square ortho camera centred on (target_u, target_v) in the image plane."""
    cd = bpy.data.cameras.new("camera")
    cd.type = "ORTHO"
    cd.clip_start = 1.0
    cd.clip_end = 40000.0
    cd.sensor_fit = "AUTO"
    cd.ortho_scale = ortho_scale
    cam = bpy.data.objects.new("camera", cd)
    COLL.objects.link(cam)
    scene.camera = cam
    target = view.right * target_u + view.up * target_v
    cam.location = target + view.d * CAM_DIST
    cam.rotation_euler = view.f.to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x = res
    scene.render.resolution_y = res


def setup_render(scene, samples, out_path, denoise="BALANCED"):
    scene.render.engine = "CYCLES"
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.filepath = out_path
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    cy = scene.cycles
    cy.samples = samples
    cy.use_denoising = True
    cy.denoiser = "OPENIMAGEDENOISE"
    cy.denoising_quality = denoise
    cy.denoising_prefilter = "FAST"
    cy.max_bounces = 4
    cy.diffuse_bounces = 2
    cy.glossy_bounces = 2
    cy.transmission_bounces = 4
    cy.device = "CPU"
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        metal = [d for d in prefs.devices if d.type == "METAL"]
        if metal:
            for d in prefs.devices:
                d.use = d.type == "METAL"
            cy.device = "GPU"
    except Exception as exc:  # no Metal: stay on CPU
        print(f"[render] GPU unavailable, using CPU: {exc}")
    print(f"[render] device: {cy.device}")


def setup_compositor(scene):
    """Alpha-over the transparent render onto a flat background colour."""
    scene.render.use_compositing = True
    scene.use_nodes = True
    nt = scene.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    rl = nt.nodes.new("CompositorNodeRLayers")
    bgn = nt.nodes.new("CompositorNodeRGB")
    bgn.outputs[0].default_value = (*BG_LIN, 1.0)
    over = nt.nodes.new("CompositorNodeAlphaOver")
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(bgn.outputs[0], over.inputs[1])
    nt.links.new(rl.outputs["Image"], over.inputs[2])
    nt.links.new(over.outputs[0], comp.inputs["Image"])


def build_objects(B, tex_img, region):
    """Create one Blender object per buffer. Photo-draped categories use tex_img + region."""
    for name in CATS:
        buf = B[name]
        if buf.empty():
            continue
        if tex_img is not None and name in B["photo_cats"]:
            mat = make_photo_material(name, tex_img)
            buf.build(name, mat, uv=region)
        else:
            buf.build(name, make_material(name))


# --------------------------------------------------------------------------- item index (tiles)
class Index:
    """Every buildable item with its projected pixel bbox on the global grid."""

    def __init__(self, S, view, scale, tile, sel_only=None):
        self.S = S
        self.view = view
        self.scale = scale
        self.tile = tile
        items = []  # (cat, idx, xy_bbox, metric_projected_bbox)

        def push(cat, idx, xy, z0, z1, shadow_h=None):
            x0, y0, x1, y1 = xy
            if shadow_h is not None:  # shadows fall to the NE: extend the box
                x1 += SH_X * shadow_h
                y1 += SH_Y * shadow_h
            us, vs = [], []
            for x in (x0, x1):
                for y in (y0, y1):
                    for z in (z0, z1):
                        u, v = view.uv(x, y, z)
                        us.append(u)
                        vs.append(v)
            items.append((cat, idx, (x0, y0, x1, y1), (min(us), min(vs), max(us), max(vs))))

        for i, poly in enumerate(S.get("boundary", [])):
            bb = poly_bbox(poly)
            if bb:
                push("boundary", i, bb, -SLAB_DEPTH, 0.5)
        for cat in LAYER_CATS:
            for i, poly in enumerate(S.get(cat, [])):
                bb = poly_bbox(poly)
                if bb:
                    push(cat, i, bb, -WATER_DEPTH - 0.5, 1.0)
        for i, bd in enumerate(S.get("buildings", [])):
            bb = poly_bbox(bd.get("polygon"))
            if not bb:
                continue
            H = max(float(bd.get("height") or 0.0) + 1.4 * float(bd.get("roof_height") or 0.0), 3.0)
            push("buildings", i, bb, 0.0, H + (8.0 if DETAIL else 1.0), shadow_h=H)
        for i, p in enumerate(S.get("parts", [])):
            bb = poly_bbox(p.get("polygon"))
            if not bb:
                continue
            H = max(float(p.get("height") or 0.0), float(p.get("min_height") or 0.0)) + \
                float(p.get("roof_height") or 0.0) * 1.2 + 1.0
            push("parts", i, bb, 0.0, H, shadow_h=H)
        for i, p in enumerate(S.get("props", [])):
            x, y = p["x"], p["y"]
            if p.get("pts"):                   # a slab may be long: index its whole outline
                bb = poly_bbox(p["pts"])
                push("props", i, (bb[0] - 1, bb[1] - 1, bb[2] + 1, bb[3] + 1), 0.0, p.get("z1", 1.0) + 1.0)
            else:
                push("props", i, (x - 6, y - 6, x + 6, y + 6), 0.0, 6.0)
        for i, t in enumerate(S.get("trees", [])):
            x, y = float(t[0]), float(t[1])
            h = float(t[2]) if len(t) > 2 else 8.0
            r = max(MAX_TREE_R * h, 1.0)
            push("trees", i, (x - r, y - r, x + r, y + r), 0.0, 1.8 * max(h, 3.0))
        self.model_ext = sel_only or {}
        for k, (x, y, r, top) in self.model_ext.items():
            push("models", k, (x - r, y - r, x + r, y + r), 0.0, top + 1.0, shadow_h=top)

        self.items = items
        self.umin = min(it[3][0] for it in items)
        self.umax = max(it[3][2] for it in items)
        self.vmin = min(it[3][1] for it in items)
        self.vmax = max(it[3][3] for it in items)
        if os.environ.get("TINYMAP_EXTENT"):      # a part of a bigger scene, on that scene's pixel grid
            self.umin, self.umax, self.vmin, self.vmax = map(float, os.environ["TINYMAP_EXTENT"].split(","))
        self.W = math.ceil((self.umax - self.umin) * scale)
        self.H = math.ceil((self.vmax - self.vmin) * scale)
        self.px = []
        self.cells = {}
        for n, (cat, idx, xy, m) in enumerate(items):
            px0, py0 = (m[0] - self.umin) * scale, (self.vmax - m[3]) * scale
            px1, py1 = (m[2] - self.umin) * scale, (self.vmax - m[1]) * scale
            self.px.append((px0, py0, px1, py1))
            for cx in range(math.floor(px0 / tile), math.floor(px1 / tile) + 1):
                for cy in range(math.floor(py0 / tile), math.floor(py1 / tile) + 1):
                    self.cells.setdefault((cx, cy), []).append(n)

    def px_of(self, u, v):
        return ((u - self.umin) * self.scale, (self.vmax - v) * self.scale)

    def select(self, r, c, margin):
        """Items whose pixel bbox reaches the tile window (tile + margin)."""
        T = self.tile
        wx0, wy0 = c * T - margin, r * T - margin
        wx1, wy1 = (c + 1) * T + margin, (r + 1) * T + margin
        cand = set()
        for cx in range(math.floor(wx0 / T), math.floor(wx1 / T) + 1):
            for cy in range(math.floor(wy0 / T), math.floor(wy1 / T) + 1):
                cand.update(self.cells.get((cx, cy), ()))
        sel = {}
        content = False
        for n in sorted(cand):
            px0, py0, px1, py1 = self.px[n]
            if px1 < wx0 or px0 > wx1 or py1 < wy0 or py0 > wy1:
                continue
            cat, idx = self.items[n][0], self.items[n][1]
            sel.setdefault(cat, []).append(idx)
            if cat != "boundary":
                content = True
        for cat in sel:
            sel[cat] = sorted(set(sel[cat]))
        return sel if content else None

    def xy_union(self, sel):
        """Ground bbox of everything the tile draws (the photo texture covers it)."""
        boxes = []
        for cat in ("ground", "water", "green", "roads", "bridges"):
            for i in sel.get(cat, []):
                boxes.append(poly_bbox(self.S[cat][i]))
        for cat in ("buildings", "parts"):
            for i in sel.get(cat, []):
                boxes.append(poly_bbox(self.S[cat][i].get("polygon")))
        boxes = [b for b in boxes if b]
        xs0, ys0 = [b[0] for b in boxes], [b[1] for b in boxes]
        xs1, ys1 = [b[2] for b in boxes], [b[3] for b in boxes]
        for i in sel.get("trees", []):
            t = self.S["trees"][i]
            xs0.append(float(t[0]) - 2); ys0.append(float(t[1]) - 2)
            xs1.append(float(t[0]) + 2); ys1.append(float(t[1]) + 2)
        if not xs0:
            return None
        return min(xs0), min(ys0), max(xs1), max(ys1)


# --------------------------------------------------------------------------- modes
def write_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def save_png_atomic(rgb_top_down, path):
    """rgb_top_down: (T, T, 3) float array, row 0 at the top. Writes 8-bit PNG atomically."""
    h, w = rgb_top_down.shape[:2]
    arr = np.ones((h, w, 4), np.float32)
    arr[..., :3] = rgb_top_down
    arr = np.ascontiguousarray(arr[::-1])  # Blender images are bottom-up
    im = bpy.data.images.new("tile_out", w, h, alpha=False, float_buffer=False)
    im.pixels.foreach_set(arr.ravel())
    tmp = os.path.join(os.path.dirname(path), "." + os.path.basename(path)[:-4] + ".part.png")
    im.filepath_raw = tmp
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)
    os.replace(tmp, path)


def render_grab(T, M, full_path):
    """Render the current scene to full_path, reload it and return the centre T x T
    (top row first). The window is T + 2M pixels square; the M-pixel border only feeds the
    denoiser and is cropped away."""
    bpy.context.scene.render.filepath = full_path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(full_path, check_existing=False)
    w, h = img.size
    flat = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(flat)
    bpy.data.images.remove(img)
    arr = flat.reshape(h, w, 4)[::-1, :, :3]   # top row first
    return arr[M:M + T, M:M + T].copy()


def run_tiles(S, args, base_dir, view, tmpl, ortho):
    T, M = args.tile, args.margin
    S_px = args.scale
    idx = Index(S, view, S_px, T, sel_only=model_extent(S, tmpl) if tmpl else {})
    rows = math.ceil(idx.H / T)
    cols = math.ceil(idx.W / T)
    print(f"[render] grid {idx.W}x{idx.H} px, {cols} x {rows} tiles of {T}, items {len(idx.items)}")
    landmarks = []
    for lm in S.get("landmarks", []):
        px, py = idx.px_of(*view.uv(float(lm["x"]), float(lm["y"]), float(lm.get("height") or 0.0)))
        landmarks.append({"name": lm.get("name"), "px": round(px, 1), "py": round(py, 1)})
    out_dir = args.tiles
    os.makedirs(out_dir, exist_ok=True)
    write_json_atomic(os.path.join(out_dir, "render.json"), {
        "width": idx.W, "height": idx.H, "tile": T, "scale": S_px, "background": BG_HEX,
        "rows": rows, "cols": cols, "margin": M, "landmarks": landmarks,
        "extent": [idx.umin, idx.umax, idx.vmin, idx.vmax],
    })
    keep = parse_only(args.only)
    photo_cats = set(args.photo_cats.split(",")) if args.colors == "photo" else set()
    samples = args.samples
    span = T + 2 * M
    done = skipped = empty = 0
    t_all = time.time()
    for r in range(rows):
        for c in range(cols):
            if keep and not keep(r, c):
                continue
            name = os.path.join(out_dir, f"r{r}_c{c}.png")
            if os.path.exists(name):
                skipped += 1
                continue
            sel = idx.select(r, c, M)
            if sel is None:
                empty += 1
                continue
            t0 = time.time()
            clear_scene()
            t_clear = time.time() - t0
            scene = bpy.context.scene
            tex_img, region = None, None
            if photo_cats and ortho is not None:
                xy = idx.xy_union(sel)
                if xy is not None:
                    texel = args.photo_texel
                    tex_img, region = photo_texture(ortho, xy[0], xy[1], xy[2], xy[3], texel,
                                                    f"photo_r{r}_c{c}")
            t_tex = time.time() - t0
            B, trees, nb, npart = build_geometry(S, sel)
            B["photo_cats"] = photo_cats if tex_img is not None else set()
            build_objects(B, tex_img, region)
            place_trees(trees, tmpl_foliage())
            place_models(S, sel, tmpl)
            add_sun()
            setup_world(scene)
            t_geo = time.time() - t0
            # tile window in pixels -> centre in the image plane
            x0, y0 = c * T - M, r * T - M
            cu = idx.umin + (x0 + span / 2.0) / S_px
            cv = idx.vmax - (y0 + span / 2.0) / S_px
            setup_tile_camera(scene, view, cu, cv, span / S_px, span)
            setup_render(scene, samples, os.path.join(out_dir, "_unused.png"), args.denoise)
            setup_compositor(scene)
            t_pre = time.time() - t0
            rgb = render_grab(T, M, os.path.join(out_dir, f".full_r{r}_c{c}.png"))
            os.remove(os.path.join(out_dir, f".full_r{r}_c{c}.png"))
            t_ren = time.time() - t0
            save_png_atomic(rgb, name)
            done += 1
            print(f"[render] tile r{r} c{c}: buildings={nb} parts={npart} trees={len(trees)} "
                  f"{time.time() - t0:.1f}s (clear {t_clear:.1f}, texture {t_tex - t_clear:.1f}, "
                  f"geometry {t_geo - t_tex:.1f}, setup {t_pre - t_geo:.1f}, render+load {t_ren - t_pre:.1f}, "
                  f"save {time.time() - t0 - t_ren:.1f})")
    print(f"[render] tiles done={done} skipped(existing)={skipped} empty={empty} "
          f"in {time.time() - t_all:.1f}s")


_TMPL_CACHE = {}


def tmpl_foliage():
    if "foliage" not in _TMPL_CACHE:
        _TMPL_CACHE["foliage"] = make_foliage_variants()
    return _TMPL_CACHE["foliage"]


def run_single(S, args, crop, view, tmpl, ortho, base_dir):
    scene = bpy.context.scene
    keep = None
    if crop:
        cx, cy, s = crop
        m = s / 2.0 + 250.0
        keep = (cx - m, cy - m, cx + m, cy + m)
    sel = {"boundary": list(range(len(S.get("boundary", []))))}
    for cat in LAYER_CATS:
        sel[cat] = list(range(len(S.get(cat, []))))
    for cat in ("buildings", "parts", "trees"):
        keep_idx = []
        for i, it in enumerate(S.get(cat, [])):
            if cat == "trees":
                x, y = float(it[0]), float(it[1])
                bb = (x, y, x, y)
            else:
                bb = poly_bbox(it.get("polygon")) or (0, 0, 0, 0)
            if keep is None or not (bb[2] < keep[0] or bb[0] > keep[2] or bb[3] < keep[1] or bb[1] > keep[3]):
                keep_idx.append(i)
        sel[cat] = keep_idx
    sel["models"] = [k for k in tmpl] if tmpl else []
    photo_cats = set(args.photo_cats.split(",")) if args.colors == "photo" else set()
    tex_img = region = None
    if photo_cats and ortho is not None:
        pts = [poly_bbox(p) for p in S.get("boundary", [])]
        xs0 = [b[0] for b in pts if b]
        ys0 = [b[1] for b in pts if b]
        xs1 = [b[2] for b in pts if b]
        ys1 = [b[3] for b in pts if b]
        bx = (min(xs0), min(ys0), max(xs1), max(ys1)) if xs0 else (-1, -1, 1, 1)
        if keep:
            bx = (keep[0], keep[1], keep[2], keep[3])
        span = max(bx[2] - bx[0], bx[3] - bx[1])
        texel = max(0.3, span / 8192.0)
        tex_img, region = photo_texture(ortho, bx[0], bx[1], bx[2], bx[3], texel, "photo_single")
    B, trees, nb, npart = build_geometry(S, sel)
    B["photo_cats"] = photo_cats if tex_img is not None else set()
    build_objects(B, tex_img, region)
    place_trees(trees, tmpl_foliage())
    place_models(S, sel, tmpl)
    print(f"[render] buildings={nb} parts={npart} trees={len(trees)}")
    add_sun()
    setup_world(scene)
    boundary_pts = []
    for poly in S.get("boundary", []):
        for r_ in oriented_polygon(poly):
            for x, y in r_:
                boundary_pts.append((x, y))
    ztop = 10.0
    for bd in S.get("buildings", []):
        ztop = max(ztop, float(bd.get("height") or 0.0) + float(bd.get("roof_height") or 0.0) * 1.4)
    if crop:
        cx, cy, s = crop
        h = s / 2.0
        xy = [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]
    else:
        xy = boundary_pts
    pts3 = [(x, y, z) for (x, y) in xy for z in (-SLAB_DEPTH, ztop)]
    if not pts3:
        raise SystemExit("scene has no boundary and no crop: nothing to frame")
    setup_camera(scene, view, pts3, crop, args.width)
    setup_render(scene, args.samples, args.out, args.denoise)
    setup_compositor(scene)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"[render] {scene.render.resolution_x}x{scene.render.resolution_y}, {args.samples} samples")
    bpy.ops.render.render(write_still=True)


# --------------------------------------------------------------------------- main
def main():
    global COLL
    args, crop = parse_args()
    t0 = time.time()
    base_dir = os.path.dirname(os.path.abspath(args.scene))
    with open(args.scene) as f:
        S = json.load(f)
    global LIDAR
    if S.get("meta", {}).get("lidar"):
        LIDAR = (np.load(S["meta"]["lidar"]["path"]), S["meta"]["lidar"])

    clear_scene()
    scene = bpy.context.scene
    COLL = scene.collection
    view = View(args.azimuth, args.elevation)

    ortho = None
    if args.ortho and args.colors == "photo":
        ortho = OrthoCache(args.ortho, os.path.dirname(os.path.abspath(args.ortho)),
                           sat=args.photo_sat, gamma=args.photo_gamma)
        print(f"[render] aerial photo tiles: {len(ortho.tiles)}")
    elif args.colors == "photo":
        print("[render] no --ortho: roofs and ground use map colours")

    tmpl = load_model_templates(S, base_dir)
    if tmpl:
        print(f"[render] models: {len(tmpl)} templates")

    if args.tiles:
        run_tiles(S, args, base_dir, view, tmpl, ortho)
    else:
        run_single(S, args, crop, view, tmpl, ortho, base_dir)
    print(f"[render] total {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
