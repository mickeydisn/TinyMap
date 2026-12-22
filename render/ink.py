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
    base_setup(scene, 1, out_path, denoise)
    gbuf_dir = os.path.join(os.path.dirname(out_path), ".gbuf")
    cy = scene.cycles
    cy.use_denoising = False
    cy.pixel_filter_type, cy.filter_width = "BOX", 0.01
    cy.max_bounces = cy.diffuse_bounces = 0
    layer = scene.view_layers[0]
    layer.use_pass_z = layer.use_pass_normal = True
    layer.use_pass_diffuse_color = layer.use_pass_diffuse_direct = True


def setup_compositor(scene):
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    layers = tree.nodes.new("CompositorNodeRLayers")
    out = tree.nodes.new("CompositorNodeOutputFile")
    out.base_path = gbuf_dir
    out.format.file_format, out.format.color_depth = "OPEN_EXR", "32"
    out.file_slots.clear()
    for slot, socket in PASSES:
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
    img = np.where(lit[..., None], wash, wash * (np.array([182, 176, 204], np.float32) / 255))

    xx, yy = xs[None, :], ys[:, None]
    hatch = inside & ~up & ~lit & (((xx + yy + (noise(ys, xs, 9, 4) * 4).astype(int)) % 9) < 2)
    img[hatch] *= 0.62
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
    wy = np.clip(np.arange(h)[:, None] + ((noise(ys, xs, 26, 7) - 0.5) * 4.5).round().astype(int), 0, h - 1)
    wx = np.clip(np.arange(w)[None, :] + ((noise(ys, xs, 26, 8) - 0.5) * 4.5).round().astype(int), 0, w - 1)
    ink = ink[wy, wx] * np.clip(0.65 + noise(ys, xs, 14, 9) * 0.6, 0, 1)  # wobble, uneven pressure

    img = img * (1 - ink[..., None]) + INK * ink[..., None]
    img *= (1 + (noise(ys, xs, 2, 10) - 0.5) * 0.07 + (noise(ys, xs, 160, 11) - 0.5) * 0.05)[..., None]
    img[~inside & (ink < 0.05)] = PAPER  # exactly flat outside: the repaint uses it as a mask
    return np.clip(img, 0, 1).astype(np.float32)


def render_grab(T, M, full_path):
    r, c = (int(v) for v in re.search(r"r(\d+)_c(\d+)", os.path.basename(full_path)).groups())
    bpy.context.scene.render.filepath = full_path
    bpy.ops.render.render(write_still=True)
    return draw(r * T - M, c * T - M)[M:M + T, M:M + T].copy()


R.add_sun, R.setup_world, R.setup_render = add_sun, setup_world, setup_render
R.setup_compositor, R.render_grab = setup_compositor, render_grab
R.main()
