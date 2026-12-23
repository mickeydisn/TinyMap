"""Paris roofs fitted to the IGN LiDAR HD, with the party walls that make them read as one block.

A Paris roof only slopes down to the street and to the courtyard: against the neighbour (the party wall,
"mur mitoyen") it stops on a gable. So the section of every roof (height against distance to the
facade) is measured to the *exposed* facades only. Neighbours whose eaves are close share one section, so
the ridge runs on along the block instead of closing on a hip at every property line.

    fit_scene(scene, P)   write height, roof_height, profile, flat_roof, features and party on every building
    score(scene)          the model against the LiDAR: mean error, false and missed breaks

P (all optional, defaults in DEFAULT) are the knobs of the interpretation; DEFAULT is the coordinate descent
of score() on the Palais-Royal sample tile (mean error to the LiDAR 0.88 m).
"""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, Polygon

DEFAULT = {
    "party": True,          # slopes only towards exposed facades
    "party_buffer": 0.35,   # a facade closer than this to a neighbour is a party wall
    "joint_tol": 1.0,       # neighbours whose eaves differ less than this share one section (0: never)
    "brisis_cost": 0.06,    # how much better a fit with a brisis must be to keep one
    "max_slope": 1.0,       # steepest terrasson (1.0 = 45 degrees)
    "flat": 0.5,            # roofs rising less than this are terraces
    "stat": 40,             # percentile of each half-metre ring of the section
    "feature_small": 1.2,   # a chimney stands this much above the roof
    "feature_big": 2.5,     # an upper storey stands this much above the roof
    "eave_pct": 30,
    "party_drop": 5.0,      # a neighbour more than this lower is no party wall: the roof slopes down to it
}
STEP = 0.5


# ---------------------------------------------------------------- the LiDAR grid
class Grid:
    def __init__(self, meta):
        self.a = np.load(meta["path"])
        self.x0, self.y1, self.res = meta["x0"], meta["y1"], meta["res"]

    def sample(self, xs, ys):
        c = np.clip(((xs - self.x0) / self.res - 0.5).round().astype(int), 0, self.a.shape[1] - 1)
        r = np.clip(((self.y1 - ys) / self.res - 0.5).round().astype(int), 0, self.a.shape[0] - 1)
        return self.a[r, c]

    def centres(self):
        h, w = self.a.shape
        xs = self.x0 + (np.arange(w) + 0.5) * self.res
        ys = self.y1 - (np.arange(h) + 0.5) * self.res
        return np.meshgrid(xs, ys)


def cells(geom, step=STEP):
    x0, y0, x1, y1 = geom.bounds
    xs, ys = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(y0, y1, step) + step / 2)
    pts = np.column_stack([xs.ravel(), ys.ravel()])
    return pts[shapely.contains_xy(geom, pts[:, 0], pts[:, 1])] if len(pts) else pts


# ---------------------------------------------------------------- the section
def fit_section(rd, rz, rn, eave0, P):
    """Least absolute error of a mansard over the measured section: gutter, steep brisis (or none), then
    the terrasson up to the ridge. Returns eave, brisis width and rise, ridge distance and rise."""
    if len(rd) < 2:
        return eave0, 0.0, 0.0, 1.0, 0.0
    dmax = float(rd.max())
    shapes = [(0.0, 0.0)] + [(w, h) for w in np.arange(0.5, 2.51, 0.25) for h in np.arange(0.5, 5.01, 0.25)
                             if 1.5 <= h / w <= 6.0]
    es = eave0 + np.arange(-1.5, 3.01, 0.25)
    best = None
    W = rn / rn.sum()
    for w, h in shapes:
        Ds = np.arange(w + 0.5, max(dmax, w + 0.5) + 0.01, 0.5)
        Hs = h + np.arange(0.0, 9.01, 0.25)
        DD, HH = np.meshgrid(Ds, Hs, indexing="ij")
        t = np.clip((rd - w) / np.maximum(DD[..., None] - w, 1e-6), 0, 1)               # (nD, nH, nr)
        shape = np.where(rd < w, h * rd / max(w, 1e-6), h + (HH[..., None] - h) * t)
        cost = (np.abs(es[:, None, None, None] + shape[None] - rz) * W).sum(-1)        # (ne, nD, nH)
        cost += P["brisis_cost"] * (w > 0)
        cost[:, (HH - h) > P["max_slope"] * (DD - w)] = np.inf
        k = np.unravel_index(cost.argmin(), cost.shape)
        if best is None or cost[k] < best[0]:
            best = (cost[k], float(es[k[0]]), float(w), float(h), float(DD[k[1:]]), float(HH[k[1:]]))
    return best[1:]


def profile_of(wb, hb, D, hr):
    return ([[0.0, 0.0], [wb, hb]] if wb > 0 else [[0.0, 0.0]]) + [[D, hr]]


# ---------------------------------------------------------------- the whole scene
def fit_scene(scene, P=None):
    P = {**DEFAULT, **(P or {})}
    grid = Grid(scene["meta"]["lidar"])
    todo = [b for b in scene["buildings"] if b.get("style") not in ("glasscourt", "pavilion")
            and b.get("kind", "house") in ("house", "commercial")]
    feet = [shapely.make_valid(Polygon(b["polygon"][0], b["polygon"][1:])) for b in todo]
    feet = [max(shapely.get_parts(f), key=lambda g: g.area) if f.geom_type != "Polygon" else f for f in feet]
    tree = shapely.STRtree(feet)
    rough = []                                        # a first eave of every building, from its whole outline
    for foot in feet:
        band = foot.difference(foot.buffer(-1.0))
        bp = cells(band) if not band.is_empty else np.zeros((0, 2))
        rough.append(float(np.percentile(grid.sample(bp[:, 0], bp[:, 1]), 60)) if len(bp) >= 4 else 0.0)
    info = []
    for i, (b, foot) in enumerate(zip(todo, feet)):
        near = [j for j in tree.query(foot.buffer(P["party_buffer"]), predicate="intersects") if j != i]
        walls = [j for j in near if rough[j] >= rough[i] - P["party_drop"]]
        exposed = foot.boundary
        party = None
        if P["party"] and walls:
            others = shapely.unary_union([feet[j] for j in walls]).buffer(P["party_buffer"])
            ex = foot.boundary.difference(others)
            if ex.length > 2.0:
                exposed, party = ex, foot.boundary.intersection(others)
        pts = cells(foot)
        if len(pts) < 6:
            info.append(None)
            continue
        z = grid.sample(pts[:, 0], pts[:, 1])
        d = shapely.distance(exposed, shapely.points(pts))
        dd = shapely.distance(foot.boundary, shapely.points(pts))
        edge = (d > 0.25) & (d < 0.9) & (dd > 0.25)
        if edge.sum() < 4:
            edge = dd < 1.5
        eave0 = float(np.percentile(z[edge], P["eave_pct"]))
        bins = np.floor(d / STEP).astype(int)
        rd, rz, rn = [], [], []
        for k in range(bins.max() + 1):
            sel = (bins == k) & (dd > 0.25)
            if sel.sum() >= 3:
                rd.append((k + 0.5) * STEP)
                rz.append(float(np.percentile(z[sel], P["stat"])))
                rn.append(float(sel.sum()))
        info.append(dict(b=b, foot=foot, near=near, exposed=exposed, party=party, pts=pts, z=z, d=d, dd=dd,
                         eave0=eave0, rings=(np.array(rd), np.array(rz), np.array(rn))))

    # 1. each roof on its own
    for it in info:
        if it is None or it["eave0"] < 2.5 or not len(it["rings"][0]):
            continue
        it["fit"] = fit_section(*it["rings"], it["eave0"], P)

    # 2. neighbours with close eaves share one section: the ridge runs on along the block
    parent = list(range(len(info)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    if P["joint_tol"] > 0:
        for i, it in enumerate(info):
            if not it or "fit" not in it:
                continue
            for j in it["near"]:
                jt = info[j]
                if not jt or "fit" not in jt or j < i:
                    continue
                shared = it["foot"].boundary.intersection(jt["foot"].buffer(P["party_buffer"])).length
                fi, fj = it["fit"], jt["fit"]
                pitched_i, pitched_j = fi[4] >= P["flat"], fj[4] >= P["flat"]
                if shared >= 1.5 and abs(fi[0] - fj[0]) <= P["joint_tol"] and pitched_i == pitched_j \
                        and abs((fi[0] + fi[4]) - (fj[0] + fj[4])) <= 1.5 * P["joint_tol"]:
                    parent[root(i)] = root(j)
        groups = {}
        for i, it in enumerate(info):
            if it and "fit" in it:
                groups.setdefault(root(i), []).append(i)
        for members in groups.values():
            if len(members) < 2:
                continue
            rd = np.concatenate([info[i]["rings"][0] for i in members])
            rz = np.concatenate([info[i]["rings"][1] for i in members])
            rn = np.concatenate([info[i]["rings"][2] for i in members])
            e0 = float(np.average([info[i]["eave0"] for i in members], weights=[info[i]["foot"].area for i in members]))
            # pool the rings that sit at the same distance from the facade
            keys = np.floor(rd / STEP).astype(int)
            ud = np.unique(keys)
            pd = (ud + 0.5) * STEP
            pz = np.array([np.average(rz[keys == k], weights=rn[keys == k]) for k in ud])
            pn = np.array([rn[keys == k].sum() for k in ud])
            fit = fit_section(pd, pz, pn, e0, P)
            for i in members:
                info[i]["fit"] = fit
                info[i]["group"] = int(members[0])

    # 3. write the roofs, then what stands out of them
    for it in info:
        if not it:
            continue
        b = it["b"]
        for key in ("profile", "features", "flat_roof", "party", "group"):
            b.pop(key, None)
        if "fit" not in it:
            continue
        eave, wb, hb, D, hr = it["fit"]
        if wb == 0 and hr > 4.0 * D:                 # a cliff, not a roof
            eave, hr = eave + hr, 0.0
        b["height"], b["roof_height"], b["lidar"] = round(eave, 2), round(hr, 2), "fused"
        if "group" in it:
            b["group"] = it["group"]
        if it["party"] is not None and not it["party"].is_empty:
            b["party"] = [[[round(x, 2), round(y, 2)] for x, y in g.coords]
                          for g in shapely.get_parts(shapely.line_merge(it["party"])) if g.length > 0.5]
        if hr < P["flat"]:
            b["flat_roof"], b["profile"] = True, None
            roof = np.full(len(it["pts"]), eave)
        else:
            b["profile"] = profile_of(wb, hb, D, hr)
            kd, kz = np.array(b["profile"]).T
            roof = eave + np.interp(it["d"], kd, kz)
        b["features"] = features(it, roof, P, grid)
    scene["meta"]["roofs"] = P
    return scene


def features(it, roof, P, grid, nested=False):
    pts, z, foot = it["pts"], it["z"], it["foot"]
    up = (z - roof > P["feature_small"]) & (it["dd"] > 0.4)
    out = []
    if not up.any():
        return out
    blob = shapely.unary_union([shapely.box(x - 0.26, y - 0.26, x + 0.26, y + 0.26) for x, y in pts[up]])
    for g in shapely.get_parts(blob):
        if g.area < 0.7 or g.area > 0.6 * foot.area:
            continue
        inside = shapely.contains_xy(g, pts[:, 0], pts[:, 1]) & up
        if inside.sum() < 3:
            continue
        top, base = float(np.percentile(z[inside], 75)), float(roof[inside].min())
        small = g.area < 12
        if top - base < (P["feature_small"] if small else P["feature_big"]) or (small and top - base > 4.0):
            continue
        shape = g.minimum_rotated_rectangle if small else g.buffer(0.4).buffer(-0.4).simplify(0.8)
        shape = shape.intersection(foot.buffer(-0.2))
        if shape.is_empty or shape.geom_type != "Polygon" or shape.area < 0.5:
            continue
        if not small and shape.buffer(-1.0).is_empty:
            continue
        f = {"polygon": [[[round(x, 2), round(y, 2)] for x, y in shape.exterior.coords[:-1]]],
             "z0": round(base - 0.3, 2), "z1": round(min(top, base + 8), 2), "area": round(shape.area, 1)}
        if not nested and shape.area >= 30:          # an upper storey with its own fitted roof
            sp = cells(shape)
            if len(sp) >= 6:
                sz = grid.sample(sp[:, 0], sp[:, 1])
                sd = shapely.distance(shape.boundary, shapely.points(sp))
                bins = np.floor(sd / STEP).astype(int)
                rd, rz, rn = zip(*[((k + 0.5) * STEP, float(np.percentile(sz[bins == k], P["stat"])), float((bins == k).sum()))
                                   for k in range(bins.max() + 1) if (bins == k).sum() >= 3]) or ([], [], [])
                edge = (sd > 0.25) & (sd < 0.9)
                if len(rd) >= 2 and edge.sum() >= 4:
                    e, wb, hb, D, hr = fit_section(np.array(rd), np.array(rz), np.array(rn),
                                                   float(np.percentile(sz[edge], P["eave_pct"])), P)
                    if e > base + 1.0:
                        f["height"] = round(e, 2)
                        f["profile"] = profile_of(wb, hb, D, hr) if hr >= P["flat"] else None
                        f["features"] = []
        out.append(f)
    return out


# ---------------------------------------------------------------- how good is it
def model_heights(scene, grid):
    """The fitted roofs as a height grid on the LiDAR cells (0 off the buildings)."""
    X, Y = grid.centres()
    M = np.zeros_like(grid.a)
    mask = np.zeros(grid.a.shape, bool)
    for b in scene["buildings"]:
        if b.get("lidar") != "fused":
            continue
        foot = shapely.make_valid(Polygon(b["polygon"][0], b["polygon"][1:]))
        x0, y0, x1, y1 = foot.bounds
        c0, c1 = int((x0 - grid.x0) / grid.res), int((x1 - grid.x0) / grid.res) + 1
        r0, r1 = int((grid.y1 - y1) / grid.res), int((grid.y1 - y0) / grid.res) + 1
        c0, r0 = max(c0, 0), max(r0, 0)
        xs, ys = X[r0:r1, c0:c1].ravel(), Y[r0:r1, c0:c1].ravel()
        inside = shapely.contains_xy(foot, xs, ys)
        if not inside.any():
            continue
        pts = shapely.points(xs[inside], ys[inside])
        exposed = foot.boundary
        if b.get("party"):
            party = MultiLineString(b["party"]).buffer(0.05)
            ex = foot.boundary.difference(party)
            if ex.length > 2.0:
                exposed = ex
        z = np.full(inside.sum(), b["height"])
        if b.get("profile"):
            kd, kz = np.array(b["profile"]).T
            z = b["height"] + np.interp(shapely.distance(exposed, pts), kd, kz)
        for f in b.get("features") or []:
            fg = Polygon(f["polygon"][0])
            hit = shapely.contains(fg, pts)
            if f.get("height"):
                fz = np.full(hit.sum(), f["height"])
                if f.get("profile"):
                    kd, kz = np.array(f["profile"]).T
                    fz = f["height"] + np.interp(shapely.distance(fg.boundary, pts[hit]), kd, kz)
                z[hit] = np.maximum(z[hit], fz)
            else:
                z[hit] = np.maximum(z[hit], f["z1"])
        sub = M[r0:r1, c0:c1].ravel()
        msub = mask[r0:r1, c0:c1].ravel()
        sub[inside] = np.maximum(sub[inside], z)
        msub[inside] = True
        M[r0:r1, c0:c1] = sub.reshape(M[r0:r1, c0:c1].shape)
        mask[r0:r1, c0:c1] = msub.reshape(mask[r0:r1, c0:c1].shape)
    return M, mask


def breaks(A, mask, jump=1.0):
    """Cells where the height jumps (a wall, a step) or folds (a valley or a ridge) towards a neighbour."""
    gx = np.abs(np.diff(A, axis=1, prepend=A[:, :1]))
    gy = np.abs(np.diff(A, axis=0, prepend=A[:1]))
    step = (np.maximum(gx, gy) > jump) & mask
    lap = np.abs(4 * A - np.roll(A, 1, 0) - np.roll(A, -1, 0) - np.roll(A, 1, 1) - np.roll(A, -1, 1))
    fold = (lap > 0.9) & ~step & mask
    return step, fold


def dilate(m, n=2):
    out = m.copy()
    for _ in range(n):
        out = out | np.roll(out, 1, 0) | np.roll(out, -1, 0) | np.roll(out, 1, 1) | np.roll(out, -1, 1)
    return out


def score(scene):
    grid = Grid(scene["meta"]["lidar"])
    M, mask = model_heights(scene, grid)
    inner = mask & ~dilate(~mask, 1)                  # off the outlines: walls are not roof breaks
    L = grid.a
    s_m, f_m = breaks(M, inner)
    s_l, f_l = breaks(L, inner)
    n = inner.sum()
    return {
        "mae": float(np.abs(M - L)[inner].mean()),
        "false_steps": float((s_m & ~dilate(s_l)).sum() / n * 100),     # % of roof cells
        "missed_steps": float((s_l & ~dilate(s_m)).sum() / n * 100),
        "false_folds": float((f_m & ~dilate(f_l | s_l)).sum() / n * 100),
    }, M, mask
