"""Paris facades and roofs for blender_scene.py (--detail): floors, balconies, shopfronts, arcades,
dormers and chimneys. Everything is derived from the footprint and heights, nothing is surveyed.

`R` is the blender_scene module (passed in, as it may run as __main__).
"""
import math

import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

BAY = 2.6            # window spacing along a facade
GROUND_H = 4.2       # tall ground floor
FLOOR = 3.1
PALACE_AREA = 1500   # footprints above this get the palace style (pilasters, arches)

GLASS = "#3E4C5C"
IRON = "#2B2A2E"
TRIM = "#F6EFDF"
SHOP = ["#7A3B32", "#2F5446", "#2E4565", "#5A4636", "#33333A"]
AWNING = ["#B8483B", "#3E7A5E", "#3D5F8F", "#D8B25A", "#E8E0CF"]


class Edge:
    """A facade: t runs along the wall, d points out of the building, z is up."""

    def __init__(self, p0, p1):
        ex, ey = p1[0] - p0[0], p1[1] - p0[1]
        self.p0, self.L = p0, (ex * ex + ey * ey) ** 0.5
        self.ux, self.uy = (ex / self.L, ey / self.L) if self.L else (1.0, 0.0)
        self.n = Vector((self.uy, -self.ux, 0.0))

    def pt(self, t, d, z):
        return Vector((self.p0[0] + self.ux * t + self.n.x * d, self.p0[1] + self.uy * t + self.n.y * d, z))

    def face(self, buf, t0, t1, z0, z1, d, col):
        buf.poly([self.pt(t0, d, z0), self.pt(t1, d, z0), self.pt(t1, d, z1), self.pt(t0, d, z1)], col, self.n)

    def arch(self, buf, t0, t1, z0, z1, d, col):
        """Opening with a round head: z1 is the top of the arch."""
        r, c = (t1 - t0) / 2, (t0 + t1) / 2
        spring = z1 - r
        pts = [self.pt(t0, d, z0), self.pt(t1, d, z0), self.pt(t1, d, spring),
               self.pt(c + 0.71 * r, d, spring + 0.71 * r), self.pt(c, d, z1),
               self.pt(c - 0.71 * r, d, spring + 0.71 * r), self.pt(t0, d, spring)]
        buf.poly(pts, col, self.n)

    def face_up(self, buf, t0, t1, d0, d1, z, col):
        buf.poly([self.pt(t0, d0, z), self.pt(t1, d0, z), self.pt(t1, d1, z), self.pt(t0, d1, z)],
                 col, Vector((0, 0, 1)))

    def box(self, buf, t0, t1, d0, d1, z0, z1, col):
        a, b, c, e = (t0, d0), (t1, d0), (t1, d1), (t0, d1)
        u = Vector((self.ux, self.uy, 0.0))
        for (s0, o0), (s1, o1), hint in ((e, c, self.n), (b, a, -self.n), (c, b, u), (a, e, -u)):
            buf.poly([self.pt(s0, o0, z0), self.pt(s1, o1, z0), self.pt(s1, o1, z1), self.pt(s0, o0, z1)],
                     col, hint)
        buf.poly([self.pt(t0, d0, z1), self.pt(t1, d0, z1), self.pt(t1, d1, z1), self.pt(t0, d1, z1)],
                 col, Vector((0, 0, 1)))


def edges(ring):
    return (Edge(ring[k], ring[(k + 1) % len(ring)]) for k in range(len(ring)))


def balcony(R, e, buf, z, stone):
    e.box(buf, 0.15, e.L - 0.15, 0.0, 0.65, z - 0.22, z, stone)
    iron = R.hex_lin(IRON)
    e.face(buf, 0.15, e.L - 0.15, z + 0.85, z + 1.0, 0.62, iron)
    t = 0.2
    while t < e.L - 0.2:
        e.face(buf, t, t + 0.13, z, z + 0.85, 0.62, iron)
        t += 0.55


# ---------------------------------------------------------------- surveyed style (BD TOPO, tinymap/enrich.py)
WALLS = {"1": ["#E9DCC4", "#E2D2B5", "#EFE5D2"],     # pierre de taille
         "2": ["#E4D2AE", "#DDC79C", "#E8D8B8"],     # meulière / moellons, under a plaster render
         "3": ["#D2CCC0", "#C9C3B6"],                # béton
         "4": ["#B8735A", "#A9664F", "#C0806A"],     # brique
         "5": ["#DCD3C3"], "6": ["#A9835A"]}
ROOFS = {"1": ["#B5654A", "#A85A42"], "2": ["#4F5868", "#56607A"], "3": None, "4": ["#C9C2B4"]}


def era(year):
    if not year:
        return "haussmann"
    return "old" if year < 1800 else "early" if year < 1852 else "haussmann" if year < 1950 else "modern"


def wall_colour(R, code, rng):
    code = (code or "").strip()
    first = next((c for c in code if c not in "09"), None)
    return R.hex_lin(rng.choice(WALLS[first])) if first in WALLS else None


def roof_colours(R, code, rng):
    """(steep slope colour, top colour, flat) from the two-digit BD TOPO roof code, e.g. 23 = slate and zinc."""
    digits = [c for c in (code or "") if c in "1234"]
    if not digits:
        return None, None, False
    if digits[0] == "4" and len(digits) == 1:
        return None, R.hex_lin(ROOFS["4"][0]), True
    pick = [R.hex_lin(rng.choice(ROOFS[d])) if ROOFS[d] else None for d in digits]
    steep = pick[0] or R.hex_lin(rng.choice(STEEP))
    top = pick[-1] if len(pick) > 1 else pick[0]
    return steep, top, False


def jitter(col, rng, amount):
    a, b = rng.uniform(-amount, amount), rng.uniform(-amount, amount) * 0.6
    return (col[0] * (1 + a + b), col[1] * (1 + a), col[2] * (1 + a - b))


def guard(R, e, buf, c, half, z):
    """Wrought-iron window guard of the old houses."""
    iron = R.hex_lin(IRON)
    e.face(buf, c - half, c + half, z + 0.62, z + 0.7, 0.13, iron)
    for k in range(5):
        t = c - half + (k + 0.5) * 2 * half / 5
        e.face(buf, t - 0.025, t + 0.025, z, z + 0.62, 0.13, iron)


def facade(R, ring, h, wcol, palace, rng, B, era="haussmann", floors=None, protected=False, shop_rgb=None):
    buf, glass = B["walls"], B["windows"]
    trim, dark = R.hex_lin(TRIM), R.hex_lin(GLASS)
    avail = h - GROUND_H - 0.3
    count = max(int(avail // FLOOR), 0)
    if floors and floors >= 2 and 2.5 <= avail / (floors - 1) <= 4.6:
        count = floors - 1                          # the surveyed number of storeys
    if floors == 1 or avail < 2.4:
        count = 0
    fh = avail / count if count else 0.0
    bay = 3.4 if palace else {"old": 2.2, "modern": 3.0}.get(era, BAY)
    shop = R.hex_lin(rng.choice(SHOP))
    if shop_rgb:                                    # the shop front seen in the street pictures
        shop = R.hex_lin(shop_rgb)
    for e in edges(ring):
        if e.L < 2.4:
            continue
        cnt = max(int(e.L // bay), 1)
        s = e.L / cnt
        # ground floor
        for j in range(cnt):
            c = (j + 0.5) * s
            if palace:
                half = min(1.15, s / 2 - 0.3)
                e.arch(glass, c - half - 0.2, c + half + 0.2, 0.0, 3.9, 0.05, trim)
                e.arch(glass, c - half, c + half, 0.0, 3.7, 0.09, dark)
            elif era == "modern":
                e.face(glass, c - s / 2 + 0.1, c + s / 2 - 0.1, 0.2, 3.4, 0.07, dark)
            else:
                half = min(1.05 if era != "old" else 0.9, s / 2 - 0.15)
                e.face(glass, c - half - 0.15, c + half + 0.15, 0.0, 3.3, 0.05, shop)
                e.face(glass, c - half + 0.1, c + half - 0.1, 0.45, 2.75, 0.09, dark)
                if rng.random() < 0.3:
                    awning = R.hex_lin(rng.choice(AWNING))
                    glass.poly([e.pt(c - half, 0.08, 3.35), e.pt(c + half, 0.08, 3.35),
                                e.pt(c + half, 1.1, 2.7), e.pt(c - half, 1.1, 2.7)],
                               awning, Vector((e.n.x, e.n.y, 1.0)))
        if era != "modern":
            e.box(buf, 0.0, e.L, 0.0, 0.22, GROUND_H - 0.3, GROUND_H, trim)
        # upper floors
        for f in range(count):
            zb = GROUND_H + f * fh + 0.45
            zt = GROUND_H + (f + 1) * fh - 0.45
            top = f == count - 1
            if era == "modern":                     # ribbon windows between concrete bands
                e.face(glass, 0.3, e.L - 0.3, zb, zt, 0.07, dark)
                t = 1.5
                while t < e.L - 0.5:
                    e.face(glass, t - 0.04, t + 0.04, zb, zt, 0.09, R.hex_lin("#8C9299"))
                    t += 1.5
                continue
            if era == "old" and top:
                zt = zb + (zt - zb) * 0.75                 # low attic windows
            for j in range(cnt):
                c = (j + 0.5) * s
                if palace and f == 0:
                    e.arch(glass, c - 0.85, c + 0.85, zb - 0.2, zt + 0.25, 0.05, trim)
                    e.arch(glass, c - 0.6, c + 0.6, zb - 0.1, zt + 0.05, 0.09, dark)
                    continue
                half = 0.42 if era == "old" else 0.5
                if era != "old" or protected:
                    e.face(glass, c - half - 0.22, c + half + 0.22, zb - 0.12, zt + 0.12, 0.05, trim)
                e.face(glass, c - half, c + half, zb, zt, 0.09, dark)
                e.face(glass, c - 0.05, c + 0.05, zb, zt, 0.11, trim)
                if era == "old":
                    guard(R, e, glass, c, half + 0.05, zb)
                if protected and f <= 1:                   # carved pediment over the noble floors
                    e.box(buf, c - 0.8, c + 0.8, 0.0, 0.3, zt + 0.16, zt + 0.36, trim)
                    e.face(buf, c - 0.6, c + 0.6, zt + 0.36, zt + 0.62, 0.28, trim)
                elif not top and fh > 2.6 and era != "old":
                    e.box(buf, c - 0.8, c + 0.8, 0.0, 0.28, zt + 0.14, zt + 0.32, trim)
                if "variety" in R.FX and not top and rng.random() < 0.07:      # a window box of flowers
                    e.box(buf, c - 0.5, c + 0.5, 0.05, 0.35, zb - 0.1, zb + 0.25, R.hex_lin("#5E8A48"))
                    e.box(buf, c - 0.4, c + 0.4, 0.1, 0.3, zb + 0.25, zb + 0.4,
                          R.hex_lin(rng.choice(["#C8553D", "#E07A9F", "#E3B23C"])))
            balconies = (f == 1 or top) if era == "haussmann" else (f == 1) if era == "early" else False
            if not palace and count >= 3 and balconies and e.L > 4:
                balcony(R, e, buf, GROUND_H + f * fh + 0.12, trim)
        if palace:
            for j in range(cnt + 1):
                t = min(max(j * s, 0.3), e.L - 0.3)
                e.box(buf, t - 0.3, t + 0.3, 0.0, 0.3, GROUND_H, h - 0.8, trim)


def points_in(xy, rings):
    """Vectorised even-odd test of many points against a polygon with holes."""
    inside = np.zeros(len(xy), bool)
    x, y = xy[:, 0], xy[:, 1]
    for r in rings:
        a = np.array(r)
        b = np.roll(a, -1, 0)
        for (x0, y0), (x1, y1) in zip(a, b):
            if y0 == y1:
                continue
            cross = (y0 > y) != (y1 > y)
            xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            inside ^= cross & (x < xc)
    return inside


def lidar_roof(R, rings, h, L, rcol, steep, B):
    """The surveyed roof: walls stop at the eave, the roof follows the LiDAR HD height of every half metre."""
    grid, meta = L
    res = meta["res"]

    def sample(xy):                                  # bilinear, cell centres at (k + 0.5) * res
        fx = (xy[:, 0] - meta["x0"]) / res - 0.5
        fy = (meta["y1"] - xy[:, 1]) / res - 0.5
        c0 = np.clip(np.floor(fx).astype(int), 0, grid.shape[1] - 2)
        r0 = np.clip(np.floor(fy).astype(int), 0, grid.shape[0] - 2)
        tx, ty = np.clip(fx - c0, 0, 1), np.clip(fy - r0, 0, 1)
        return ((grid[r0, c0] * (1 - tx) + grid[r0, c0 + 1] * tx) * (1 - ty)
                + (grid[r0 + 1, c0] * (1 - tx) + grid[r0 + 1, c0 + 1] * tx) * ty)

    segments = [(a, b) for ring in rings for a, b in zip(ring, ring[1:] + ring[:1]) if math.dist(a, b) > 1e-6]
    if not segments:
        return False
    A = np.array([a for a, _ in segments])
    AB = np.array([b for _, b in segments]) - A

    def distance(points):
        out = []
        for chunk in np.array_split(points, max(len(points) // 3000, 1)):
            rel = chunk[:, None, :] - A[None]
            t = np.clip((rel * AB).sum(-1) / (AB * AB).sum(-1), 0, 1)
            out.append(np.linalg.norm(rel - t[..., None] * AB, axis=-1).min(1))
        return np.concatenate(out) if out else np.zeros(0)

    outline = []
    for a, b in segments:
        n = max(int(math.dist(a, b) / 0.5), 1)
        outline += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)]
    xs = np.array([p[0] for r in rings for p in r])
    ys = np.array([p[1] for r in rings for p in r])
    gx = np.arange(np.floor((xs.min() - meta["x0"]) / res), np.ceil((xs.max() - meta["x0"]) / res)) * res + meta["x0"] + res / 2
    gy = meta["y1"] - (np.arange(np.floor((meta["y1"] - ys.max()) / res), np.ceil((meta["y1"] - ys.min()) / res)) * res + res / 2)
    inner = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
    if len(inner):
        inner = inner[points_in(inner, rings)]
        if len(inner):
            inner = inner[distance(inner) > 0.3]
    pts = np.vstack([np.array(outline), inner]) if len(inner) else np.array(outline)
    z = np.full(len(pts), h)
    if len(inner):
        z[len(outline):] = np.clip(sample(inner), max(h - 6.0, 0.6), h + 18.0)
    verts, _, faces, *_ = delaunay_2d_cdt([Vector(p) for p in pts], [], [], 0, 1e-5)
    if not faces:
        return False
    xy = np.array([(v.x, v.y) for v in verts])
    if len(xy) != len(pts):                          # merged duplicates: look the heights up again
        zs = np.full(len(xy), h)
        far = distance(xy) > 0.3
        zs[far] = np.clip(sample(xy[far]), max(h - 6.0, 0.6), h + 18.0)
        z = zs
    tris = [list(f) for f in faces]
    centres = np.array([xy[f].mean(0) for f in tris])
    keep = points_in(centres, rings)
    steep = steep or R.hex_lin(STEEP[0])
    for f, ok in zip(tris, keep):
        if not ok:
            continue
        p = [Vector((xy[i][0], xy[i][1], z[i])) for i in f]
        n = (p[1] - p[0]).cross(p[2] - p[0])
        if n.length < 1e-9:
            continue
        slope = abs(n.z) / n.length
        B["roofs"].poly(p, steep if slope < 0.72 else rcol, Vector((0, 0, 1)))
    ridge_col = R.hex_lin("#D3DCE4")
    for r in rings:
        ridge(r, h - 0.05, B, ridge_col)               # a light zinc edge along the gutter
    return True


def roof(R, rings, h, rh, rcol, wcol, rng, B, steep=None):
    """Two-slope mansard with dormers and chimney stacks. Returns False if the footprint is too tight."""
    low = 0.68 * rh
    palace = abs(R.signed_area(rings[0])) > PALACE_AREA
    for D in ((4.5, 3.4) if palace else ()) + (2.6, 1.8, 1.1):
        M, T = R.inset_rings(rings, 0.3 * D), R.inset_rings(rings, D)
        if M is not None and T is not None:
            break
    else:
        return skin_roof(R, rings, h, rh, rcol, wcol, rng, B, steep)
    steep = steep or R.hex_lin(rng.choice(STEEP))
    seam, bead = R.hex_lin("#3D5068"), R.hex_lin("#D3DCE4")
    for r0, r1, r2 in zip(rings, M, T):
        R.band(B["roofs"], r0, h, r1, h + low, steep)
        R.band(B["roofs"], r1, h + low, r2, h + rh, rcol)
        ridge(r1, h + low, B, bead)
        slope_seams(r1, h + low, r2, h + rh, seam, B)
    # a second, shallow slope up to a ridge deck: hips and ridges instead of one flat top
    for E in (3.5, 2.2, 1.2):
        U = R.inset_rings(T, E)
        if U is not None:
            break
    if U is None:
        B["roofs"].cap(T, h + rh, rcol, up=True)
        seams(R, T, h + rh, seam, rng, B)
        clutter(R, T, h + rh, rcol, rng, B)
    else:
        for r0, r1 in zip(T, U):
            R.band(B["roofs"], r0, h + rh, r1, h + rh + 0.45 * E, rcol)
            slope_seams(r0, h + rh, r1, h + rh + 0.45 * E, seam, B)
            ridge(r1, h + rh + 0.45 * E, B, bead)
        B["roofs"].cap(U, h + rh + 0.45 * E, rcol, up=True)
        seams(R, U, h + rh + 0.45 * E, seam, rng, B)
        clutter(R, U, h + rh + 0.45 * E, rcol, rng, B)

    furnish(R, rings, h, rh, low, rcol, wcol, rng, B)
    return True


def clutter(R, rings, z, rcol, rng, B):
    """Break up wide flat tops: zinc ribs, skylights and small chimney stacks."""
    xs = [p[0] for p in rings[0]]
    ys = [p[1] for p in rings[0]]
    e = max(edges(rings[0]), key=lambda edge: edge.L)    # grid aligned with the longest facade
    ts = [(x - e.p0[0]) * e.ux + (y - e.p0[1]) * e.uy for x, y in zip(xs, ys)]
    ds = [(x - e.p0[0]) * e.n.x + (y - e.p0[1]) * e.n.y for x, y in zip(xs, ys)]

    def inside(t, d, r):
        return all(R.point_in(tuple(e.pt(t + a, d + b, 0).xy), rings) for a in (-r, r) for b in (-r, r))

    t = min(ts) + 2.0
    while t < max(ts):
        d = min(ds) + 2.0
        while d < max(ds):
            pick = rng.random()
            if inside(t, d, 1.6):
                if pick < 0.10:                                  # skylight
                    e.box(B["walls"], t - 0.9, t + 0.9, d - 0.6, d + 0.6, z, z + 0.45, R.hex_lin(TRIM))
                    B["windows"].cap([[tuple(e.pt(t + a, d + b, 0).xy) for a, b in
                                       ((-0.7, -0.4), (0.7, -0.4), (0.7, 0.4), (-0.7, 0.4))]],
                                     z + 0.47, R.hex_lin(GLASS))
                elif pick < 0.20:                                # chimney stack
                    e.box(B["walls"], t - 0.3, t + 0.3, d - 0.9, d + 0.9, z, z + 1.3, R.hex_lin(TRIM))
                    for k in range(3):
                        e.box(B["walls"], t - 0.16, t + 0.16, d - 0.7 + k * 0.55, d - 0.45 + k * 0.55,
                              z + 1.3, z + 1.9, R.C["terracotta"])
            d += 4.0
        t += 4.0


def prop(R, p, B):
    """One small street object (see tinymap/street_life.py)."""
    buf, x, y, a, kind = B["walls"], p["x"], p["y"], p["a"], p["type"]
    e = Edge((x, y), (x + math.cos(a), y + math.sin(a)))          # t = forward, d = right
    col = R.hex_lin
    if kind == "joint":
        e.box(buf, 0.0, p["len"], -0.06, 0.06, 0.0, 0.03, col("#D3C9B4"))
    elif kind == "dash":
        e.box(buf, -1.4, 1.4, -0.14, 0.14, 0.1, 0.16, col("#FBF8F0"))
    elif kind == "bench":
        half = min(p.get("len", 2.0), 3.0) / 2
        e.box(buf, -half, half, -0.3, 0.3, 0.35, 0.55, col("#5E7A52"))
        e.box(buf, -half, half, 0.22, 0.36, 0.55, 1.1, col("#5E7A52"))
    elif kind == "fountain":                                 # jet in the middle of a real basin
        foam = col("#EAF6F6")
        e.box(buf, -1.4, 1.4, -1.4, 1.4, -4.0, 1.0, col("#E8DEC8"))
        e.box(buf, -0.3, 0.3, -0.3, 0.3, 1.0, 6.5, foam)
        for k in range(9):
            a, d = k * math.tau / 9, 3.4
            e.box(buf, d * math.cos(a) - 0.18, d * math.cos(a) + 0.18, d * math.sin(a) - 0.18,
                  d * math.sin(a) + 0.18, -1.0, 2.0, foam)
    elif kind == "kerb":
        e.box(buf, -1.05, 1.05, -0.12, 0.12, 0.1, 0.32, col("#A79C88"))
    elif kind == "stripe":
        half = p.get("len", 3.0) / 2
        e.box(buf, -half, half, -0.25, 0.25, 0.1, 0.16, col("#FBF8F0"))
    elif kind in ("car", "bus"):
        half, wide, body, high = (2.3, 1.0, p.get("c"), 0.95) if kind == "car" else (5.8, 1.35, "#3E8C6A", 2.0)
        if p.get("van"):
            half, wide, high = 2.6, 1.05, 1.9
        for t in (-half * 0.62, half * 0.62):
            for d in (-wide, wide):
                e.box(buf, t - 0.42, t + 0.42, d - 0.14, d + 0.14, 0.05, 0.6, col(IRON))
        e.box(buf, -half, half, -wide, wide, 0.35, 0.35 + high, col(body))
        top = 0.35 + high
        if kind == "car" and not p.get("van"):
            e.box(buf, -1.2, 0.85, -wide + 0.08, wide - 0.08, top, top + 0.62, col(GLASS))
            e.box(buf, -1.05, 0.6, -wide + 0.08, wide - 0.08, top + 0.62, top + 0.78, col(body))
        else:
            e.box(buf, -half + 0.2, half - 0.2, -wide + 0.02, wide - 0.02, top, top + 0.7, col(GLASS))
            e.box(buf, -half, half, -wide, wide, top + 0.7, top + 0.95, col("#F1EDE2"))
    elif kind == "person":
        e.box(buf, -0.2, 0.2, -0.28, 0.28, 0.0, 0.85, col("#35343C"))
        e.box(buf, -0.25, 0.25, -0.36, 0.36, 0.85, 1.65, col(p["c"]))
        e.box(buf, -0.22, 0.22, -0.22, 0.22, 1.65, 2.1, col("#D9A982"))
    elif kind == "lamp":
        h = p.get("h", 4.6)
        e.box(buf, -0.1, 0.1, -0.1, 0.1, 0.0, h, col(IRON))
        heads = p.get("heads", 1)
        spots = [(0.0, 0.0)] if heads == 1 else [(0.8 * math.cos(k * math.tau / heads), 0.8 * math.sin(k * math.tau / heads))
                                                for k in range(heads)]
        for t, d in spots:
            if heads > 1:
                e.box(buf, min(t, 0) - 0.05, max(t, 0) + 0.05, min(d, 0) - 0.05, max(d, 0) + 0.05, h - 0.1, h, col(IRON))
            if p.get("globe"):
                e.box(buf, t - 0.3, t + 0.3, d - 0.3, d + 0.3, h, h + 0.6, col("#F7EFD8"))
            else:
                e.box(buf, t - 0.3, t + 0.3, d - 0.3, d + 0.3, h, h + 0.6, col("#F4D98A"))
                e.box(buf, t - 0.38, t + 0.38, d - 0.38, d + 0.38, h + 0.6, h + 0.78, col(IRON))
    elif kind in EXTRA:
        EXTRA[kind](R, p, e, buf, B)
    elif kind == "parasol":
        e.box(buf, -0.06, 0.06, -0.06, 0.06, 0.0, 2.2, col(IRON))
        rim = [Vector((x + 1.3 * math.cos(k * math.pi / 3), y + 1.3 * math.sin(k * math.pi / 3), 2.1))
               for k in range(6)]
        for k in range(6):
            q, r = rim[k], rim[(k + 1) % 6]
            buf.poly([q, r, Vector((x, y, 2.9))], col(p["c"]),
                     Vector(((q.x + r.x) / 2 - x, (q.y + r.y) / 2 - y, 1.0)))
        e.box(buf, -0.9, -0.3, -0.3, 0.3, 0.0, 0.8, col("#8A6A4A"))
    elif kind == "column":
        steps = max(int(p["h"] / 0.3), 2)
        for k in range(steps):
            e.box(buf, -0.45, 0.45, -0.45, 0.45, k * p["h"] / steps, (k + 1) * p["h"] / steps,
                  col("#2B2A2E" if k % 2 else "#F6F3EA"))


# ---------------------------------------------------------------- surveyed street objects (tinymap/enrich.py)
def _slab(R, p, e, buf, B):
    rings = R.oriented_polygon(p["pts"])
    if not rings:
        return
    target = B[p.get("buf", "walls")]
    c = R.hex_lin(p["c"])
    z0, z1 = p.get("z0", 0.0), p.get("z1", 0.13)
    if z1 - z0 > 0.2:
        for ring in rings:
            for k in range(len(ring)):
                R.wall_quad(target, ring[k], ring[(k + 1) % len(ring)], z0, z1, c)
    target.cap(rings, z1, c, up=True)


def _bracket(R, p, e, buf, B):           # lantern on a wall bracket, 5 m up
    iron = R.hex_lin(IRON)
    e.box(buf, -0.05, 0.05, 0.0, 0.9, 5.2, 5.3, iron)
    e.box(buf, -0.25, 0.25, 0.65, 1.15, 4.6, 5.25, R.hex_lin("#F4D98A"))
    e.box(buf, -0.32, 0.32, 0.58, 1.22, 5.25, 5.4, iron)


def _groundlight(R, p, e, buf, B):
    e.box(buf, -0.15, 0.15, -0.15, 0.15, 0.0, 0.25, R.hex_lin("#F4D98A"))


def _table(R, p, e, buf, B):             # bistro table and two chairs
    c, iron = R.hex_lin(p.get("c", "#3B3A40")), R.hex_lin(IRON)
    e.box(buf, -0.05, 0.05, -0.05, 0.05, 0.0, 0.72, iron)
    e.box(buf, -0.32, 0.32, -0.32, 0.32, 0.72, 0.77, R.hex_lin("#E8E0CF"))
    for d in (-0.6, 0.6):
        e.box(buf, -0.2, 0.2, d - 0.2, d + 0.2, 0.42, 0.47, c)
        e.box(buf, -0.2, 0.2, d + (0.16 if d > 0 else -0.2), d + (0.2 if d > 0 else -0.16), 0.47, 0.9, c)


def _crate(R, p, e, buf, B):
    e.box(buf, -0.4, 0.4, -0.3, 0.3, 0.0, 0.5, R.hex_lin("#9A7650"))
    e.box(buf, -0.35, 0.35, -0.25, 0.25, 0.5, 0.62, R.hex_lin(p["c"]))


def _rail(R, p, e, buf, B):              # railings, barriers, low stone steps
    half = p.get("wide", 0.07) / 2
    e.box(buf, 0.0, p["len"], -half, half, 0.0 if p.get("wide") else p["h"] - 0.08, p["h"], R.hex_lin(p["c"]))
    if not p.get("wide"):
        t = 0.0
        while t <= p["len"]:
            e.box(buf, t - 0.03, t + 0.03, -0.03, 0.03, 0.0, p["h"], R.hex_lin(p["c"]))
            t += 0.5


def _mast(R, p, e, buf, B):              # metro sign on its mast
    e.box(buf, -0.07, 0.07, -0.07, 0.07, 0.0, 3.4, R.hex_lin("#2F4A3A"))
    e.box(buf, -0.35, 0.35, -0.35, 0.35, 3.4, 4.1, R.hex_lin("#E3B23C"))


def _tlight(R, p, e, buf, B):
    h = 2.4 if p.get("small") else 3.2
    e.box(buf, -0.06, 0.06, -0.06, 0.06, 0.0, h, R.hex_lin("#3B4B3E"))
    e.box(buf, -0.16, 0.16, -0.16, 0.16, h, h + 0.95, R.hex_lin("#2B2A2E"))
    for k, c in enumerate(("#D24A3A", "#E3B23C", "#5FA35A")):
        z = h + 0.72 - k * 0.28
        e.box(buf, 0.12, 0.2, -0.08, 0.08, z, z + 0.16, R.hex_lin(c))


def _moto(R, p, e, buf, B):
    e.box(buf, -0.95, 0.95, -0.2, 0.2, 0.2, 0.9, R.hex_lin(p.get("c", "#33333A")))
    e.box(buf, -0.3, 0.3, -0.22, 0.22, 0.9, 1.05, R.hex_lin(IRON))


def _bike(R, p, e, buf, B):
    c = R.hex_lin(p.get("c", "#8AA39A"))
    e.box(buf, -0.85, 0.85, -0.04, 0.04, 0.3, 0.75, c)
    e.box(buf, 0.45, 0.65, -0.25, 0.25, 0.95, 1.0, R.hex_lin(IRON))


def _door(R, p, e, buf, B):              # carriage door in its stone frame, flush with the facade
    w = p.get("w", 3.0) / 2
    e.arch(B["windows"], -w - 0.3, w + 0.3, 0.0, 4.6, 0.1, R.hex_lin(TRIM))
    e.arch(B["windows"], -w, w, 0.0, 4.3, 0.14, R.hex_lin(p["c"]))
    e.face(B["windows"], -0.04, 0.04, 0.0, 4.3 - w, 0.16, R.hex_lin(IRON))


def _bin(R, p, e, buf, B):
    e.box(buf, -0.2, 0.2, -0.2, 0.2, 0.0, 0.85, R.hex_lin("#5E7A52"))


def _shrub(R, p, e, buf, B):
    r = max(p.get("r", 0.5), 0.35)
    leaf = R.hex_lin("#5E8A48")
    e.box(buf, -r, r, -r * 0.6, r * 0.6, 0.7, 0.7 + 1.3 * r, leaf)
    e.box(buf, -r * 0.6, r * 0.6, -r, r, 0.8, 0.7 + 1.5 * r, leaf)


def _morris(R, p, e, buf, B):            # advertising column
    for k in range(8):
        a = k * math.pi / 8
        e.box(buf, -0.6 * math.cos(a), 0.6 * math.cos(a), -0.6 * math.sin(a), 0.6 * math.sin(a) + 0.01, 0.0, 3.0,
              R.hex_lin("#2F4A3A"))
    e.box(buf, -0.55, 0.55, -0.55, 0.55, 0.4, 2.6, R.hex_lin("#E8D9B5"))
    e.box(buf, -0.4, 0.4, -0.4, 0.4, 3.0, 3.5, R.hex_lin("#2F4A3A"))


def _post(R, p, e, buf, B):
    e.box(buf, -0.08, 0.08, -0.08, 0.08, 0.0, p.get("h", 0.9), R.hex_lin(p.get("c", "#4A3B30")))


def _panel(R, p, e, buf, B):             # lit advertising panel
    half = min(p.get("len", 1.2), 2.4) / 2
    e.box(buf, -half, half, -0.12, 0.12, 0.3, 2.3, R.hex_lin("#2F4A3A"))
    e.box(buf, -half + 0.08, half - 0.08, -0.14, 0.14, 0.45, 2.1, R.hex_lin("#F2E6C6"))


def _shelter(R, p, e, buf, B):           # bus shelter: glass box with a dark roof
    half, wid = min(p.get("len", 4.0), 6.0) / 2, min(p.get("wid", 1.4), 2.0)
    for t in (-half, half - 0.08):
        e.box(buf, t, t + 0.08, -wid / 2, wid / 2, 0.0, 2.4, R.hex_lin(IRON))
    e.box(B["glass"], -half, half, wid / 2 - 0.05, wid / 2, 0.15, 2.3, R.hex_lin("#A9BBC4"))
    e.box(buf, -half - 0.1, half + 0.1, -wid / 2 - 0.1, wid / 2 + 0.1, 2.4, 2.55, R.hex_lin("#3B3F45"))


def _kiosk(R, p, e, buf, B):             # newspaper kiosk: green box with a small dome
    green = R.hex_lin("#2F4A3A")
    e.box(buf, -1.5, 1.5, -1.1, 1.1, 0.0, 2.8, green)
    e.box(buf, -1.4, 1.4, -1.15, 1.15, 0.9, 2.2, R.hex_lin("#E8D9B5"))
    e.box(buf, -1.7, 1.7, -1.3, 1.3, 2.8, 3.0, green)
    e.box(buf, -0.6, 0.6, -0.5, 0.5, 3.0, 3.8, green)


def _wallace(R, p, e, buf, B):           # Wallace drinking fountain
    green = R.hex_lin("#2F4A3A")
    e.box(buf, -0.35, 0.35, -0.35, 0.35, 0.0, 0.6, green)
    e.box(buf, -0.12, 0.12, -0.12, 0.12, 0.6, 2.0, green)
    e.box(buf, -0.4, 0.4, -0.4, 0.4, 2.0, 2.4, green)


EXTRA = {"slab": _slab, "bracket": _bracket, "groundlight": _groundlight, "table": _table, "crate": _crate,
         "rail": _rail, "mast": _mast, "tlight": _tlight, "moto": _moto, "bike": _bike, "door": _door, "bin": _bin,
         "shrub": _shrub, "morris": _morris, "post": _post, "panel": _panel, "shelter": _shelter, "kiosk": _kiosk,
         "wallace": _wallace}


def lattice(R, ring, apex, B):
    """Glazing bars on the faces of a glass pyramid."""
    n, iron = 7, R.hex_lin("#5B6B78")
    for k in range(len(ring)):
        a, b = Vector((*ring[k], apex.z - apex.z)), Vector((*ring[(k + 1) % len(ring)], 0.0))
        out = ((a + b) / 2 - Vector((apex.x, apex.y, 0.0))).normalized()
        lift = Vector((out.x, out.y, 0.6)) * 0.12
        for start, end in ((a, b), (b, a)):
            for i in range(n):
                p0 = start.lerp(end, i / n)
                p1 = end.lerp(apex, 1 - i / n)
                side = (p1 - p0).cross(lift).normalized() * 0.11
                B["walls"].poly([p0 + lift - side, p0 + lift + side, p1 + lift + side, p1 + lift - side], iron, lift)


def simplify(ring, tol=1.2):
    """Douglas-Peucker on a closed ring, so that complex footprints can carry a mansard."""
    if len(ring) <= 4:
        return ring

    def reduce(pts):
        if len(pts) < 3:
            return pts
        (ax, ay), (bx, by) = pts[0], pts[-1]
        length = math.hypot(bx - ax, by - ay) or 1e-9
        dist = [abs((bx - ax) * (ay - y) - (ax - x) * (by - ay)) / length for x, y in pts[1:-1]]
        i = max(range(len(dist)), key=dist.__getitem__)
        if dist[i] <= tol:
            return [pts[0], pts[-1]]
        return reduce(pts[:i + 2])[:-1] + reduce(pts[i + 1:])

    far = max(range(len(ring)), key=lambda i: math.dist(ring[0], ring[i]))
    out = reduce(ring[:far + 1])[:-1] + reduce(ring[far:] + ring[:1])[:-1]
    return out if len(out) >= 3 else ring


SLATE = ["#56677C", "#4F6074"]
STEEP = ["#46597A", "#3F5270", "#55667F", "#4A6175"]   # mansard slopes


def pavilion(R, rings, h, rng, B):
    """Louvre corner pavilion: tall square slate dome, cornice, cresting and corner chimneys."""
    slate, trim = R.hex_lin(rng.choice(SLATE)), R.hex_lin(TRIM)
    ring = rings[0]
    cx, cy = R.ring_centroid(ring)

    def scaled(k):
        return [(cx + (x - cx) * k, cy + (y - cy) * k) for x, y in ring]

    levels = [(1.06, h), (1.0, h + 0.8), (0.86, h + 5.0), (0.66, h + 8.5), (0.42, h + 10.5)]
    for (k0, z0), (k1, z1) in zip(levels, levels[1:]):
        R.band(B["roofs"], scaled(k0), z0, scaled(k1), z1, trim if z0 == h else slate)
    B["roofs"].cap([scaled(0.42)], h + 10.5, slate, up=True)
    for e in edges(scaled(0.42)):
        e.box(B["walls"], 0.0, e.L, -0.25, 0.25, h + 10.5, h + 11.1, R.hex_lin("#D8C078"))   # gilt cresting
    for e in edges(scaled(0.9)):
        e.box(B["walls"], e.L / 2 - 1.3, e.L / 2 + 1.3, -1.4, 0.4, h + 1.0, h + 4.6, trim)     # great dormer
        e.arch(B["windows"], e.L / 2 - 0.7, e.L / 2 + 0.7, h + 1.5, h + 4.0, 0.44, R.hex_lin(GLASS))
        e.box(B["walls"], 0.3, 1.1, -0.8, 0.0, h + 1.0, h + 7.5, trim)                         # chimney


def glasscourt(R, rings, h, B):
    """Covered courtyard (Cour Marly, Puget, Khorsabad): a low glazed roof with its iron bars."""
    z = h - 7.0
    glass, iron = R.hex_lin("#B9D6DC"), R.hex_lin("#66757F")
    for D in (7.0, 4.0, 2.0):
        T = R.inset_rings(rings, D)
        if T is not None:
            break
    if T is None:
        B["glass"].cap(rings, z, glass, up=True)
        return
    for r0, r1 in zip(rings, T):
        R.band(B["glass"], r0, z, r1, z + 0.45 * D, glass)
        for a, b in zip(r0, r1):
            _bar(B["walls"], Vector((*a, z + 0.15)), Vector((*b, z + 0.45 * D + 0.15)), 0.18, iron)
        for e in edges(r0):
            t = 2.5
            while t < e.L - 1:
                _bar(B["walls"], e.pt(t, 0, z + 0.15), e.pt(t, -D, z + 0.45 * D + 0.15), 0.09, iron)
                t += 2.5
    B["glass"].cap(T, z + 0.45 * D, glass, up=True)
    xs, ys = [p[0] for p in T[0]], [p[1] for p in T[0]]
    for x in range(int(min(xs)) + 3, int(max(xs)), 3):
        inside = [y for y in range(int(min(ys)), int(max(ys)) + 1) if R.point_in((x, y), T)]
        if len(inside) > 1:
            top = z + 0.45 * D + 0.15
            _bar(B["walls"], Vector((x, inside[0], top)), Vector((x, inside[-1], top)), 0.09, iron)


def _bar(buf, a, b, half, col):
    side = (b - a).cross(Vector((0, 0, 1)))
    if side.length < 1e-6:
        return
    side = side.normalized() * half
    buf.poly([a - side, a + side, b + side, b - side], col, Vector((0, 0, 1)))


def seams(R, rings, z, col, rng, B, spacing=1.5):
    """Standing seams of a zinc roof: thin lines across a flat deck, at right angles to the longest facade."""
    e = max(edges(rings[0]), key=lambda edge: edge.L)
    local = [[((x - e.p0[0]) * e.ux + (y - e.p0[1]) * e.uy, (x - e.p0[0]) * e.n.x + (y - e.p0[1]) * e.n.y)
              for x, y in ring] for ring in rings]
    ts = [t for t, _ in local[0]]
    t = min(ts) + rng.uniform(0.4, spacing)
    while t < max(ts):
        cuts = sorted(d0 + (t - t0) * (d1 - d0) / (t1 - t0)
                      for ring in local for (t0, d0), (t1, d1) in zip(ring, ring[1:] + ring[:1])
                      if (t0 > t) != (t1 > t))
        for lo, hi in zip(cuts[::2], cuts[1::2]):
            if hi - lo > 0.8:
                e.face_up(B["roofs"], t - 0.07, t + 0.07, lo + 0.2, hi - 0.2, z + 0.05, col)
        t += spacing


def slope_seams(lower, z0, upper, z1, col, B, spacing=1.5):
    """Seams running up a sloped band, from each eave edge to the matching edge above."""
    for a0, a1, b0, b1 in zip(lower, lower[1:] + lower[:1], upper, upper[1:] + upper[:1]):
        length = math.dist(a0, a1)
        for k in range(1, int(length / spacing)):
            f = k * spacing / length
            p = Vector((a0[0] + (a1[0] - a0[0]) * f, a0[1] + (a1[1] - a0[1]) * f, z0 + 0.06))
            q = Vector((b0[0] + (b1[0] - b0[0]) * f, b0[1] + (b1[1] - b0[1]) * f, z1 + 0.06))
            _bar(B["roofs"], p, q, 0.06, col)


def ridge(ring, z, B, col):
    for a, b in zip(ring, ring[1:] + ring[:1]):
        _bar(B["roofs"], Vector((*a, z + 0.12)), Vector((*b, z + 0.12)), 0.2, col)


def slots_on(e, points, near=(0.2, 3.0), merge=1.4):
    """Positions along edge e of the surveyed points that sit just inside it (dormers seen in the LiDAR)."""
    out = []
    for x, y in points:
        t = (x - e.p0[0]) * e.ux + (y - e.p0[1]) * e.uy
        d = -((x - e.p0[0]) * e.n.x + (y - e.p0[1]) * e.n.y)
        if 0.7 <= t <= e.L - 0.7 and near[0] <= d <= near[1]:
            out.append(t)
    kept = []
    for t in sorted(out):
        if not kept or t - kept[-1] >= merge:
            kept.append(t)
    return kept


def furnish(R, rings, h, rh, low, rcol, wcol, rng, B, chimneys=True, keep=None, slots=None):
    """Dormers on the steep slope and chimney stacks across the roof, along every facade. With slots (the
    dormers surveyed in the LiDAR), a row only on the facades where the survey sees at least one."""
    dark, trim = R.hex_lin(GLASS), R.hex_lin(TRIM)
    pot = R.C["terracotta"]
    for ring in rings:
        for e in edges(ring):
            if e.L < 3.2 or (keep and not keep(e)):
                continue
            cnt = max(int((e.L - 1.0) // BAY), 1)
            at = [(j + 0.5) * e.L / cnt for j in range(cnt)]
            if slots is not None and not slots_on(e, slots):   # the survey sees no dormer on this facade
                at = []
            for c in at:
                z0, z1 = h + 0.25, h + min(low, 1.9)
                if not R.point_in(tuple(e.pt(c, -1.0, 0).xy), rings):
                    continue
                e.box(B["walls"], c - 0.6, c + 0.6, -1.2, -0.05, z0, z1, trim)
                e.face(B["windows"], c - 0.36, c + 0.36, z0 + 0.15, z1 - 0.2, -0.02, dark)
                e.box(B["roofs"], c - 0.72, c + 0.72, -1.2, 0.05, z1, z1 + 0.18, rcol)
            # chimney stacks cross the roof at right angles to the facade
            t = rng.uniform(1.5, 6.0) if chimneys else e.L
            while t < e.L - 1.0:
                if R.point_in(tuple(e.pt(t, -3.4, 0).xy), rings) and rng.random() < 0.75:
                    top = h + rh + rng.uniform(0.8, 1.6)
                    e.box(B["walls"], t - 0.28, t + 0.28, -3.4, -1.3, h + 0.5, top, wcol)
                    for k in range(rng.randint(3, 5)):
                        d = -3.25 + k * 0.42
                        e.box(B["walls"], t - 0.16, t + 0.16, d, d + 0.24, top, top + rng.uniform(0.45, 0.7), pot)
                t += rng.uniform(6.0, 11.0)


def split_party(rings, party, tol=0.4):
    """Cut the outline into pieces facing the street or courtyard, and pieces on a party wall."""
    all_segments = [(a, b) for ring in rings for a, b in zip(ring, ring[1:] + ring[:1]) if math.dist(a, b) > 1e-6]
    if not party:
        return all_segments, []
    P = [(np.array(a), np.array(b)) for line in party for a, b in zip(line, line[1:])]
    PA = np.array([a for a, _ in P])
    PAB = np.array([b - a for a, b in P])

    def near(m):
        rel = m[None] - PA
        t = np.clip((rel * PAB).sum(-1) / np.maximum((PAB * PAB).sum(-1), 1e-12), 0, 1)
        return np.linalg.norm(rel - t[:, None] * PAB, axis=-1).min() < tol

    exposed, walls = [], []
    for a, b in all_segments:
        n = max(int(math.dist(a, b) / 0.5), 1)
        pts = [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1)]
        for p, q in zip(pts, pts[1:]):
            (walls if near(np.array([(p[0] + q[0]) / 2, (p[1] + q[1]) / 2])) else exposed).append((p, q))
    if sum(math.dist(p, q) for p, q in exposed) < 2.0:
        return all_segments, []
    return exposed, walls


def exposed_edge(e, party_walls, tol=0.4):
    """Most of this facade faces the street or the courtyard (not a party wall)."""
    mids = np.array([tuple(e.pt(e.L * f, 0, 0).xy) for f in (0.25, 0.5, 0.75)])
    P = np.array([((a[0] + b[0]) / 2, (a[1] + b[1]) / 2) for a, b in party_walls])
    return (np.linalg.norm(mids[:, None] - P[None], axis=-1).min(1) > tol + 0.25).sum() >= 2


def fused_roof(R, rings, h, profile, features, rcol, wcol, steep, rng, B, party=None, dormers=True,
               dormer_at=None, stacks_at=None):
    """The surveyed roof drawn clean: every point is as high as the LiDAR section says for its distance to
    the street or courtyard facades (real brisis, break line and ridge), stopped by a gable on every party
    wall, plus the surveyed blocks that stand out of it."""
    segments, party_walls = split_party(rings, party)
    if not segments:
        return False
    A = np.array([a for a, _ in segments])
    AB = np.array([b for _, b in segments]) - A

    def distance(points):
        rel = points[:, None, :] - A[None]
        t = np.clip((rel * AB).sum(-1) / (AB * AB).sum(-1), 0, 1)
        return np.linalg.norm(rel - t[..., None] * AB, axis=-1).min(1)

    steep = steep or R.hex_lin(rng.choice(STEEP))
    seam, bead = R.hex_lin("#3D5068"), R.hex_lin("#D3DCE4")
    if profile:
        kd, kz = np.array(profile, float).T
        # straight lines at every break of the section, so the drawn roof has crisp hips and ridges
        def height(d):
            return h + np.interp(d, kd, kz)

        points = []
        for a, b in segments + party_walls:
            n = max(int(math.dist(a, b) / 0.7), 1)
            points += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)]
        e = max(edges(rings[0]), key=lambda edge: edge.L)
        origin, u, v = np.array(e.p0), np.array([e.ux, e.uy]), np.array([e.n.x, e.n.y])
        local = (np.array(points) - origin) @ np.column_stack([u, v])
        ts, ds = (np.arange(lo, hi, 0.7) for lo, hi in zip(local.min(0), local.max(0)))
        if len(ts) and len(ds):
            grid = origin + np.stack(np.meshgrid(ts, ds), -1).reshape(-1, 2) @ np.array([u, v])
            grid = grid[distance(grid) > 0.35]
            if len(grid):
                points += [tuple(p) for p in grid[points_in(grid, rings)]]
        # the break lines themselves: points at each break distance in from every exposed facade
        for dk in kd[1:]:
            for pa, pb in segments:
                e = Edge(pa, pb)
                n = max(int(e.L / 0.7), 1)
                cand = np.array([tuple(e.pt(e.L * k / n, -float(dk), 0).xy) for k in range(n + 1)])
                ok = points_in(cand, rings) & (np.abs(distance(cand) - dk) < 0.05)
                points += [tuple(c) for c in cand[ok]]
        verts, _, faces, *_ = delaunay_2d_cdt([Vector(p) for p in points], [], [], 0, 1e-4)
        if not faces:
            return False
        xy = np.array([(p.x, p.y) for p in verts])
        dist = distance(xy)
        z = height(dist)
        for face in faces:
            f = list(face)
            if not points_in(xy[f].mean(0)[None], rings)[0]:
                continue
            p = [Vector((xy[i][0], xy[i][1], z[i])) for i in f]
            n = (p[1] - p[0]).cross(p[2] - p[0])
            if n.length < 1e-9:
                continue
            B["roofs"].poly(p, steep if abs(n.z) / n.length < 0.6 else rcol, Vector((0, 0, 1)))
        # zinc seams from the gutter up the slopes, every 1.5 m along the exposed facades
        run = 0.0
        for pa, pb in segments:
            e = Edge(pa, pb)
            run += e.L
            if run < 1.5:
                continue
            run = 0.0
            line = np.array([tuple(e.pt(e.L / 2, -dd, 0).xy) for dd in kd])
            reach = distance(line)
            for k in range(len(kd) - 1):
                if reach[k + 1] < kd[k + 1] - 0.15 or not points_in(line[k + 1][None], rings)[0]:
                    break
                _bar(B["roofs"], Vector((*line[k], height(reach[k:k + 1])[0] + 0.07)),
                     Vector((*line[k + 1], height(reach[k + 1:k + 2])[0] + 0.07)), 0.05, seam)
        # the zinc bead on the brisis / terrasson break
        brisis = float(np.interp(1.2, kd, kz))
        slopes = np.diff(kz) / np.maximum(np.diff(kd), 1e-6)
        brk = next((k for k in range(1, len(slopes)) if slopes[k] < 0.9 <= slopes[k - 1]), None)  # steep, then gentle
        if brk is not None and 0.6 < kd[brk] < 4.0:
            for pa, pb in segments:
                e = Edge(pa, pb)
                q = np.array([tuple(e.pt(0, -float(kd[brk]), 0).xy), tuple(e.pt(e.L, -float(kd[brk]), 0).xy)])
                if points_in(q, rings).all() and (np.abs(distance(q) - kd[brk]) < 0.08).all():
                    zb = h + kz[brk] + 0.04
                    _bar(B["roofs"], Vector((*q[0], zb)), Vector((*q[1], zb)), 0.12, bead)
        if not party_walls:
            top = R.inset_rings(rings, float(kd[-1]))
            if top:
                seams(R, top, h + kz[-1], seam, rng, B)    # chimneys come from the survey, not from clutter()
        # gables: the roof stops on every party wall, which rises above a lower neighbour
        plaster, pot = tuple(c * 0.86 for c in wcol), R.C["terracotta"]
        run = rng.uniform(0.0, 2.0)
        for pa, pb in party_walls:
            za, zb = height(distance(np.array([pa, pb])))
            e = Edge(pa, pb)
            if max(za, zb) > h + 0.05:
                B["walls"].poly([Vector((pa[0], pa[1], h - 0.1)), Vector((pb[0], pb[1], h - 0.1)),
                                 Vector((pb[0], pb[1], zb)), Vector((pa[0], pa[1], za))], plaster, e.n)
            run += e.L
            if stacks_at is not None:                    # the stacks the LiDAR sees on this gable
                here = [(x, y) for x, y in stacks_at
                        if 0 <= (x - pa[0]) * e.ux + (y - pa[1]) * e.uy <= e.L
                        and abs((x - pa[0]) * e.n.x + (y - pa[1]) * e.n.y) < 1.3]
                stack = bool(here) and min(za, zb) > h + 0.6
                stacks_at = [q for q in stacks_at if q not in here] if stack else stacks_at
            else:
                stack = run > 3.2 and min(za, zb) > h + 1.2  # the stacks that line the top of every Paris gable
            if stack:
                run = 0.0
                top = max(za, zb) + 0.9
                e.box(B["walls"], e.L / 2 - 0.45, e.L / 2 + 0.45, -0.35, 0.35, min(za, zb) - 0.4, top, plaster)
                for k in range(3):
                    t = e.L / 2 - 0.3 + 0.3 * k
                    e.box(B["walls"], t - 0.1, t + 0.1, -0.12, 0.12, top, top + 0.5, pot)
        # dormers on the brisis of the street and courtyard sides: nearly every old Paris roof has a row
        if dormers and kz[-1] >= 1.5:
            furnish(R, rings, h, 0, float(np.clip(brisis + 0.6, 1.5, 2.4)), rcol, wcol, rng, B, chimneys=False,
                    keep=(lambda e: exposed_edge(e, party_walls)) if party_walls else None, slots=dormer_at)
    else:
        B["roofs"].cap(rings, h, rcol, up=True)
        seams(R, rings, h, seam, rng, B)
    for pa, pb in segments:                          # a light zinc edge along the gutters
        _bar(B["roofs"], Vector((*pa, h + 0.07)), Vector((*pb, h + 0.07)), 0.2, bead)

    # surveyed blocks: small ones are chimney stacks, larger ones roof rooms or glass roofs
    pot = R.C["terracotta"]
    for f in features or []:
        fr = R.oriented_polygon(f["polygon"])
        if not fr:
            continue
        z0, z1 = f["z0"], f["z1"]
        if f.get("height"):                          # an upper storey with its own surveyed roof
            for ring in fr:
                for k in range(len(ring)):
                    R.wall_quad(B["walls"], ring[k], ring[(k + 1) % len(ring)], z0, f["height"], wcol)
            fused_roof(R, fr, f["height"], f.get("profile"), f.get("features"), rcol, wcol, steep, rng, B, dormers=False)
            continue
        small = f["area"] < 3.5
        side = wcol if small else steep
        for ring in fr:
            for k in range(len(ring)):
                R.wall_quad(B["walls"] if small else B["roofs"], ring[k], ring[(k + 1) % len(ring)], z0, z1, side)
        B["roofs"].cap(fr, z1, rcol if not small else wcol, up=True)
        if small:
            e = max(edges(fr[0]), key=lambda edge: edge.L)
            w = min(edge.L for edge in edges(fr[0]))
            n = max(min(int(e.L / 0.42), 6), 1)
            for k in range(n):
                t = (k + 0.5) * e.L / n
                e.box(B["walls"], t - 0.13, t + 0.13, -w / 2 - 0.12, -w / 2 + 0.12, z1, z1 + 0.55, pot)
        else:
            ridge(fr[0], z1 - 0.05, B, bead)
    return True


def skin_roof(R, rings, h, rh, rcol, wcol, rng, B, steep=None):
    """Mansard for any footprint. Each point of the roof is as high as its distance to the nearest facade
    allows, so ridges appear by themselves along the middle of every wing, however the plan twists."""
    low, steep_d, top_d, rise = 0.68 * rh, 2.2, 9.0, 0.36
    segments = [(a, b) for ring in rings for a, b in zip(ring, ring[1:] + ring[:1]) if math.dist(a, b) > 1e-6]
    A = np.array([a for a, _ in segments])
    AB = np.array([b for _, b in segments]) - A

    def distance(points):
        rel = points[:, None, :] - A[None]
        t = np.clip((rel * AB).sum(-1) / (AB * AB).sum(-1), 0, 1)
        return np.linalg.norm(rel - t[..., None] * AB, axis=-1).min(1)

    def height(d):
        return h + np.where(d < steep_d, low * d / steep_d, low + rise * (np.minimum(d, top_d) - steep_d))

    # outline every 0.8 m, plus a grid turned like the longest facade so that ridges come out straight
    points = []
    for a, b in segments:
        n = max(int(math.dist(a, b) / 0.8), 1)
        points += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)]
    e = max(edges(rings[0]), key=lambda edge: edge.L)
    origin, u, v = np.array(e.p0), np.array([e.ux, e.uy]), np.array([e.n.x, e.n.y])
    local = (np.array(points) - origin) @ np.column_stack([u, v])
    ts, ds = (np.arange(lo, hi, 0.8) for lo, hi in zip(local.min(0), local.max(0)))
    if len(ts) and len(ds):
        grid = origin + np.stack(np.meshgrid(ts, ds), -1).reshape(-1, 2) @ np.array([u, v])
        grid = grid[distance(grid) > 0.4]
        points += [tuple(p) for p in grid if R.point_in(tuple(p), rings)]

    verts, _, faces, *_ = delaunay_2d_cdt([Vector(p) for p in points], [], [], 0, 1e-5)
    xy = np.array([(p.x, p.y) for p in verts])
    dist = distance(xy)
    z = height(dist)
    steep = steep or R.hex_lin(rng.choice(STEEP))
    for face in faces:
        c = xy[list(face)].mean(0)
        if R.point_in(tuple(c), rings):
            col = steep if dist[list(face)].mean() < steep_d else rcol
            B["roofs"].poly([Vector((xy[i][0], xy[i][1], z[i])) for i in face], col, Vector((0, 0, 1)))

    # zinc seams run from each facade up to the ridge
    seam = R.hex_lin("#3D5068")
    steps = np.array([0.1, 1.1, steep_d, 3.4, 4.6, 5.8, 7.0, 8.0, top_d])
    for ring in rings:
        for edge in edges(ring):
            t = 0.8
            while t < edge.L - 0.3:
                line = np.array([tuple(edge.pt(t, -d, 0).xy) for d in steps])
                reached = distance(line)
                zs = height(reached) + 0.08
                for k in range(len(steps) - 1):
                    if reached[k + 1] < steps[k + 1] - 0.15 or not R.point_in(tuple(line[k + 1]), rings):
                        break                                    # past the ridge
                    _bar(B["roofs"], Vector((*line[k], zs[k])), Vector((*line[k + 1], zs[k + 1])), 0.06, seam)
                t += 1.5

    furnish(R, rings, h, rh, low, rcol, wcol, rng, B)
    return True
