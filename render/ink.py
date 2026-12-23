"""Ink-and-wash tiles: the input of the AI repaint. Same arguments as blender_scene.py (tiled mode).

Reuses the renderer's tiling, but renders flat G-buffers and draws lines, washes and hatching from them.
All noise is keyed on global pixel coordinates, so neighbouring tiles match.
"""
import os
import re
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import blender_scene as R

PASSES = (("col", "DiffCol"), ("nrm", "Normal"), ("z", "Depth"), ("dir", "DiffDir"), ("a", "Alpha"))
PAPER = np.array([247, 240, 222], np.float32) / 255
INK = np.array([59, 44, 42], np.float32) / 255
base_setup = R.setup_render
gbuf_dir = None
# TINYMAP_DRAPE=path.npz (tinymap/roofscape.py lines()): pen strokes read in the LiDAR, on a world raster,
# drawn on the rendered roofs at the world position of every pixel
# TINYMAP_DRAPE=drape.json (tinymap/paris20.py): one such raster per kilometre chunk, loaded as the tiles need them
DRAPE = None
if os.environ.get("TINYMAP_DRAPE", "").endswith(".json"):
    import json as _json
    DRAPE = {"index": _json.load(open(os.environ["TINYMAP_DRAPE"])), "cache": {}}
elif os.environ.get("TINYMAP_DRAPE"):
    DRAPE = dict(np.load(os.environ["TINYMAP_DRAPE"]))


def add_sun():  # hard sun: clean, noise-free shadows
    light = bpy.data.lights.new("sun", "SUN")
    light.energy, light.angle = 3.0, 0.0
    ob = bpy.data.objects.new("sun", light)
    R.COLL.objects.link(ob)
    ob.rotation_euler = R.Vector((0, 0, -1)).rotation_difference(R.SUN_RAY).to_euler()


def setup_world(scene):  # no ambient: the direct pass is then the sun only
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    scene.world = world


def setup_render(scene, samples, out_path, denoise="BALANCED"):
    global gbuf_dir
    base_setup(scene, 16 if "ao" in R.FX else 1, out_path, denoise)
    gbuf_dir = os.path.join(os.path.dirname(out_path), ".gbuf")
    cy = scene.cycles
    cy.use_denoising = False
    cy.pixel_filter_type, cy.filter_width = "BOX", 0.01
    cy.max_bounces = cy.diffuse_bounces = 0
    layer = scene.view_layers[0]
    layer.use_pass_z = layer.use_pass_normal = True
    layer.use_pass_diffuse_color = layer.use_pass_diffuse_direct = True
    layer.use_pass_position = DRAPE is not None
    if "ao" in R.FX:          # soft contact shadow at the foot of walls, under cars and trees
        layer.use_pass_ambient_occlusion = True
        scene.world.light_settings.distance = 3.5


def setup_compositor(scene):
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    layers = tree.nodes.new("CompositorNodeRLayers")
    out = tree.nodes.new("CompositorNodeOutputFile")
    out.base_path = gbuf_dir
    out.format.file_format, out.format.color_depth = "OPEN_EXR", "32"
    out.file_slots.clear()
    extra = ((("ao", "AO"),) if "ao" in R.FX else ()) + ((("pos", "Position"),) if DRAPE is not None else ())
    for slot, socket in PASSES + extra:
        out.file_slots.new(slot)
        tree.links.new(layers.outputs[socket], out.inputs[slot])
    comp = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(layers.outputs["Image"], comp.inputs["Image"])


def load(name):
    file = next(f for f in os.listdir(gbuf_dir) if f.startswith(name) and f.endswith(".exr"))
    path = os.path.join(gbuf_dir, file)
    image = bpy.data.images.load(path)
    image.colorspace_settings.name = "Non-Color"
    w, h = image.size
    a = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(a)
    bpy.data.images.remove(image)
    os.remove(path)
    return a.reshape(h, w, 4)[::-1]


def shift(a, dy, dx):
    return np.roll(np.roll(a, dy, 0), dx, 1)


def lattice(iy, ix, seed):
    """Deterministic random value in [0, 1) for each (iy, ix) of an integer grid."""
    h = (iy[:, None].astype(np.uint32) * np.uint32(374761393)
         + ix[None, :].astype(np.uint32) * np.uint32(668265263) + np.uint32(seed * 1442695041 % 2**32))
    h = (h ^ (h >> np.uint32(13))) * np.uint32(1274126177)
    return ((h ^ (h >> np.uint32(16))) & np.uint32(0xFFFF)).astype(np.float32) / 65536


def noise(ys, xs, cell, seed):
    """Smooth value noise sampled at global pixel coordinates."""
    y, x = ys / cell, xs / cell
    y0, x0 = np.floor(y).astype(np.int64), np.floor(x).astype(np.int64)
    fy, fx = (y - y0).astype(np.float32)[:, None], (x - x0).astype(np.float32)[None, :]
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)
    return ((lattice(y0, x0, seed) * (1 - fx) + lattice(y0, x0 + 1, seed) * fx) * (1 - fy)
            + (lattice(y0 + 1, x0, seed) * (1 - fx) + lattice(y0 + 1, x0 + 1, seed) * fx) * fy)


def draw(top, left):
    col, nrm, z = load("col")[..., :3], load("nrm")[..., :3], load("z")[..., 0]
    direct, alpha = load("dir")[..., :3], load("a")[..., 0]
    h, w = z.shape
    ys, xs = np.arange(h) + top, np.arange(w) + left
    srgb = np.where(col <= 0.0031308, col * 12.92, 1.055 * np.clip(col, 0, None) ** (1 / 2.4) - 0.055)
    inside = alpha > 0.5
    z = np.where(inside, z, 1e5)
    lit = direct.sum(-1) > 0.02
    up = nrm[..., 2] > 0.9
    water = inside & (srgb[..., 1] > srgb[..., 0] * 1.5) & (srgb[..., 2] > srgb[..., 0] * 1.5)

    lum = srgb.mean(-1, keepdims=True)
    wash = np.clip(lum + (srgb - lum) * 1.15, 0, 1)
    pigment = (noise(ys, xs, 90, 1) - 0.5) * 0.22 + (noise(ys, xs, 23, 2) - 0.5) * 0.12
    wash = PAPER + (wash - PAPER) * np.clip(0.82 + pigment * 1.6, 0, 1)[..., None]
    wash = wash * (1 - 0.06 * (noise(ys, xs, 3, 3) - 0.5))[..., None]
    sun = np.array([255, 243, 220] if R.DETAIL else [255, 255, 255], np.float32) / 255
    shade = np.array([168, 164, 205] if R.DETAIL else [182, 176, 204], np.float32) / 255
    if R.LIGHT_PEN:
        wash, shade = 1 - (1 - wash) * 0.75, 0.45 * shade + 0.55 * np.array([222, 228, 238], np.float32) / 255
    img = np.where(lit[..., None], wash * sun, wash * shade)
    if "ao" in R.FX:
        ao = load("ao")[..., 0]
        k = 3
        pad = np.pad(ao, k, mode="edge")
        ao = sum(pad[k + dy:k + dy + h, k + dx:k + dx + w] for dy in range(-k, k + 1) for dx in range(-k, k + 1)) / (2 * k + 1) ** 2
        img *= np.where(inside, 0.6 + 0.4 * np.clip(ao, 0, 1), 1.0)[..., None]
    near = None
    if "depth" in R.FX:       # height above the ground at every pixel, from the depth buffer
        rows = np.arange(h)
        ground = [(r, np.percentile(z[r][up[r] & inside[r]], 97)) for r in rows[::8] if (up[r] & inside[r]).sum() > 30]
        if len(ground) > 4:
            a, b = np.polyfit([g[0] for g in ground], [g[1] for g in ground], 1)
            height = np.clip((a * rows[:, None] + b - z) * np.sin(np.radians(30)), 0, 60)
            near = np.clip(height / 22.0, 0, 1)
            low = (1 - near)[..., None]
            img = img * (1 - 0.28 * low) + PAPER * 0.28 * low          # the street level recedes
            img = img * (1 - 0.10 * low) + np.array([0.80, 0.84, 0.92], np.float32) * 0.10 * low

    xx, yy = xs[None, :], ys[:, None]
    hatch = inside & ~up & ~lit & (((xx + yy + (noise(ys, xs, 9, 4) * 4).astype(int)) % 9) < 2)
    img[hatch] *= 1.0 if R.LIGHT_PEN else 0.62
    ripple = water & (((yy + (noise(ys, xs, 40, 5) * 30).astype(int)) % 17) < 2) & (noise(ys, xs, 31, 6) > 0.55)
    img[ripple] *= 0.72

    silhouette = np.zeros((h, w), bool)
    crease = np.zeros((h, w), bool)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        ahead = shift(z, dy, dx) - z
        back = z - shift(z, -dy, -dx)
        silhouette |= (ahead - back > 1.2) & (ahead > 1.2)  # second difference: a slope is not an edge
    for dy, dx in ((0, 1), (1, 0)):
        crease |= ((nrm * shift(nrm, dy, dx)).sum(-1) < 0.85) & (np.abs(shift(z, dy, dx) - z) < 1.2)
    silhouette &= inside
    bold = silhouette | shift(silhouette, 0, 1) | shift(silhouette, 1, 0)
    ink = np.maximum(bold * 1.0, (crease & inside) * 0.6)
    step = (np.abs(srgb - shift(srgb, 0, 1)).sum(-1) + np.abs(srgb - shift(srgb, 1, 0)).sum(-1)) > 0.28
    ink = np.maximum(ink, (step & inside) * 0.55)
    if DRAPE is not None:
        ink = np.maximum(ink, draped(load("pos")[..., :3], nrm, inside))
    wy = np.clip(np.arange(h)[:, None] + ((noise(ys, xs, 26, 7) - 0.5) * 4.5).round().astype(int), 0, h - 1)
    wx = np.clip(np.arange(w)[None, :] + ((noise(ys, xs, 26, 8) - 0.5) * 4.5).round().astype(int), 0, w - 1)
    ink = ink[wy, wx] * np.clip(0.65 + noise(ys, xs, 14, 9) * 0.6, 0, 1)  # wobble, uneven pressure
    if R.LIGHT_PEN:  # one thin line: drop the doubled silhouette and press less
        ink = np.minimum(ink, shift(ink, 0, -1) * 0.5 + ink * 0.5) * 0.85
    if near is not None:      # line weight by height: rooftops pressed harder than the street
        ink = np.clip(ink * (0.4 + 1.0 * near), 0, 1)

    img = img * (1 - ink[..., None]) + INK * ink[..., None]
    img *= (1 + (noise(ys, xs, 2, 10) - 0.5) * 0.07 + (noise(ys, xs, 160, 11) - 0.5) * 0.05)[..., None]
    img[~inside & (ink < 0.05)] = PAPER  # exactly flat outside: the repaint uses it as a mask
    return np.clip(img, 0, 1).astype(np.float32)


def drape_sample(D, pos, ok):
    x0, y1, res, lres = D["frame"]
    ink, lidar = D["ink"], D["lidar"]
    c = ((pos[..., 0] - x0) / res).astype(np.int64)
    r = ((y1 - pos[..., 1]) / res).astype(np.int64)
    ok = ok & (c >= 0) & (c < ink.shape[1]) & (r >= 0) & (r < ink.shape[0])
    c, r = np.where(ok, c, 0), np.where(ok, r, 0)
    lz = lidar[np.clip((r * res / lres).astype(np.int64), 0, lidar.shape[0] - 1),
               np.clip((c * res / lres).astype(np.int64), 0, lidar.shape[1] - 1)]
    ok &= np.abs(pos[..., 2] - lz) < 1.5
    return np.where(ok, ink[r, c].astype(np.float32) / 255 * 0.7, 0.0)


def draped(pos, nrm, inside):
    """The LiDAR strokes under every pixel that shows a roof: sampled at the pixel's world x, y, kept where
    the rendered surface sits at the surveyed height (not on a wall in front of it)."""
    ok = inside & (nrm[..., 2] > 0.25)
    if "index" not in DRAPE:
        return drape_sample(DRAPE, pos, ok)
    idx, cache = DRAPE["index"], DRAPE["cache"]
    ox, oy = idx["origin"]
    kx = np.floor((pos[..., 0] + ox) / idx["chunk"]).astype(np.int64)
    ky = np.floor((pos[..., 1] + oy) / idx["chunk"]).astype(np.int64)
    out = np.zeros(ok.shape, np.float32)
    for X, Y in set(zip(kx[ok].tolist(), ky[ok].tolist())):
        name = f"{X}_{Y}"
        if name not in cache:
            path = os.path.join(idx["dir"], name, "drape.npz")
            if len(cache) > 6:
                cache.pop(next(iter(cache)))
            cache[name] = dict(np.load(path)) if os.path.exists(path) else None
        if cache[name] is not None:
            here = ok & (kx == X) & (ky == Y)
            out = np.maximum(out, drape_sample(cache[name], pos, here))
    return out


def render_grab(T, M, full_path):
    r, c = (int(v) for v in re.search(r"r(\d+)_c(\d+)", os.path.basename(full_path)).groups())
    bpy.context.scene.render.filepath = full_path
    bpy.ops.render.render(write_still=True)
    return draw(r * T - M, c * T - M)[M:M + T, M:M + T].copy()


R.add_sun, R.setup_world, R.setup_render = add_sun, setup_world, setup_render
R.setup_compositor, R.render_grab = setup_compositor, render_grab
R.main()
