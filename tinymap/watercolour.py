"""Watercolour map of a few arrondissements, painted by a local image model.

    uv run --with mflux==0.25.0 python -m tinymap.watercolour          # scene -> ink -> paint -> website
    uv run python -m tinymap.watercolour serve                         # http://127.0.0.1:8001

Every step is cached in out/watercolour/: delete a folder to redo that step.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np
import shapely
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import Point, Polygon, shape
from shapely.ops import unary_union

from . import config
from .prepare import TO_LAMBERT
from .web import build_web, serve

ARRONDISSEMENTS = (1, 2)
WORK = config.OUT_DIR / "watercolour"
SCENE = config.PROCESSED_DIR / "scene_watercolour.json"
WEB = config.OUT_DIR / "web-watercolour"

INK_TILE, INK_SCALE = 2560, 8          # ink is drawn at 8 px/m ...
SHRINK = 0.6                           # ... and painted at 4.8 px/m
AZIMUTH, ELEVATION = 45, 30
SLAB_DEPTH = 25                        # as in render/blender_scene.py
WINDOW, STRIDE = 1024, 832             # repaint window and step (both multiples of 16)
INK_PAPER = (247, 240, 222)
PAPER = (250, 247, 238)
MODEL = "mlx-community/FLUX.2-Klein-4B-6bit"
PROMPT = (
    "Repaint this isometric map as a hand-drawn illustration by an artist: fine black ink pen lines, soft watercolour "
    "washes, visible paper grain, sketchbook travel-journal style, cream limestone walls, blue-grey zinc roofs, pale "
    "sandy streets, soft green trees, turquoise river. Keep the exact layout: every building, roof, street, tree and "
    "the river stay in the same position, shape and size. Do not add anything: no new trees, no people, no text, "
    "nothing on the roofs."
)


# ------------------------------------------------------------------ 1. cut the scene to the area
def cut_scene() -> None:
    scene = json.loads(config.SCENE_PATH.read_text(encoding="utf-8"))
    origin = np.array(scene["meta"]["origin_lambert"])
    features = json.loads((config.RAW_DIR / "arrondissements.geojson").read_text(encoding="utf-8"))["features"]

    def local(coords):
        x, y = TO_LAMBERT.transform(coords[:, 0], coords[:, 1])
        return np.column_stack([x, y]) - origin

    area = unary_union([shapely.transform(shape(f["geometry"]), local) for f in features
                        if int(f["properties"]["c_ar"]) in ARRONDISSEMENTS]).buffer(0)
    shapely.prepare(area)

    def rings(geom):
        out = []
        for part in shapely.get_parts(geom):
            if isinstance(part, Polygon) and part.area > 4:
                out.append([[[round(x, 1), round(y, 1)] for x, y in list(r.coords)[:-1]]
                            for r in (part.exterior, *part.interiors)])
        return out

    scene["boundary"] = rings(area)
    for layer in ("ground", "water", "green", "roads", "bridges"):
        cut = []
        for poly in scene[layer]:
            geom = shapely.make_valid(Polygon(poly[0], poly[1:]))
            if area.intersects(geom):
                cut += rings(geom.intersection(area))
        scene[layer] = cut
    for layer in ("buildings", "parts"):
        scene[layer] = [b for b in scene[layer]
                        if area.contains(Polygon(b["polygon"][0]).representative_point())]
    scene["trees"] = [t for t in scene["trees"] if area.contains(Point(t[0], t[1]))]
    for layer in ("landmarks", "models"):
        scene[layer] = [m for m in scene[layer] if area.contains(Point(m["x"], m["y"]))]
    SCENE.write_text(json.dumps(scene, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"scene: {len(scene['buildings'])} buildings, {len(scene['trees'])} trees")


# ------------------------------------------------------------------ 2. ink drawing
def ink() -> Image.Image:
    tiles = WORK / "ink"
    subprocess.run([config.BLENDER, "--background", "--python-exit-code", "1", "--python",
                    str(config.ROOT / "render" / "ink.py"), "--", "--scene", str(SCENE), "--tiles", str(tiles),
                    "--tile", str(INK_TILE), "--scale", str(INK_SCALE), "--margin", "64", "--colors", "map",
                    "--azimuth", str(AZIMUTH), "--elevation", str(ELEVATION), "--samples", "1"], check=True,
                   stdout=(WORK / "ink.log").open("w"))
    info = json.loads((tiles / "render.json").read_text())
    size = round(INK_TILE * SHRINK)
    canvas = Image.new("RGB", (round(info["width"] * SHRINK), round(info["height"] * SHRINK)), INK_PAPER)
    for path in tiles.glob("r*_c*.png"):
        row, col = (int(v[1:]) for v in path.stem.split("_"))
        tile = Image.open(path).convert("RGB").resize((size, size), Image.LANCZOS)
        canvas.paste(tile, (col * size, row * size))
    canvas.save(WORK / "ink.png")
    return canvas


def land_mask(source: np.ndarray) -> np.ndarray:
    return (np.abs(source.astype(np.int16) - np.array(INK_PAPER)).sum(-1) > 6)


# ------------------------------------------------------------------ 3. repaint window by window
def fill_blank(window: np.ndarray, land: np.ndarray) -> np.ndarray:
    """Cover blank paper with shifted copies of the city. Given mostly empty squares, the model invents
    countryside; the filler is cut away again by the land mask in `assemble`."""
    out, known = window.copy(), land.copy()
    steps = [(dy * d, dx * d) for d in (192, 320, 448) for dy, dx in
             ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))]
    while not known.all():
        before = known.sum()
        for step in steps:
            take = ~known & np.roll(known, step, (0, 1))
            out[take] = np.roll(out, step, (0, 1))[take]
            known |= take
        if known.sum() == before:
            break
    return out


def windows(source: np.ndarray):
    land = land_mask(source)
    height, width = land.shape
    for y in range(-(WINDOW - STRIDE), height, STRIDE):
        for x in range(-(WINDOW - STRIDE), width, STRIDE):
            part = land[max(y, 0):y + WINDOW, max(x, 0):x + WINDOW]
            if part.size and part.sum() > 2000:
                yield x, y


def paint(source_image: Image.Image) -> None:
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.flux2.variants.edit.flux2_klein_edit import Flux2KleinEdit

    out_dir = WORK / "windows"
    out_dir.mkdir(exist_ok=True)
    source = np.asarray(source_image)
    todo = list(windows(source))
    missing = [(x, y) for x, y in todo if not (out_dir / f"{x}_{y}.png").exists()]
    print(f"paint: {len(todo)} squares, {len(missing)} to do", flush=True)
    if not missing:
        return
    model = Flux2KleinEdit(model_config=ModelConfig.flux2_klein_4b(), model_path=MODEL)
    scratch = out_dir / "_input.png"
    start = time.time()
    for n, (x, y) in enumerate(missing, 1):
        window = Image.new("RGB", (WINDOW, WINDOW), INK_PAPER)
        window.paste(source_image, (-x, -y))
        pixels = np.asarray(window)
        Image.fromarray(fill_blank(pixels, land_mask(pixels))).save(scratch)
        result = model.generate_image(seed=42, prompt=PROMPT, num_inference_steps=4, width=WINDOW,
                                      height=WINDOW, image_paths=[scratch])
        part = out_dir / f"{x}_{y}.part.png"
        result.image.convert("RGB").save(part)
        part.replace(out_dir / f"{x}_{y}.png")
        each = (time.time() - start) / n
        print(f"paint: {n}/{len(missing)}  {each:.0f} s each, {each * (len(missing) - n) / 60:.0f} min left",
              flush=True)
    scratch.unlink()


# ------------------------------------------------------------------ 4. blend, tile, website
def remove_invented_water(painted: Image.Image, source: np.ndarray) -> Image.Image:
    """The model turns pale squares and streets into pools and canals. Turquoise paint away from real
    water (known from the ink drawing) becomes pale pavement, keeping its brush texture."""
    r, g, b = (source[..., i].astype(np.int16) for i in range(3))
    real = Image.fromarray((((g - r > 35) & (b - r > 35)) * 255).astype(np.uint8))
    near = np.asarray(real.filter(ImageFilter.MaxFilter(13))) > 0
    pixels = np.asarray(painted, np.int16)
    r, g, b = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    false = (g - r > 14) & (b - r > 8) & (g - b > -8) & (g - b < 16) & ~near
    sr, sg, sb = (source[..., i].astype(np.int16) for i in range(3))
    false &= sb - sr < 6  # never on roofs: they are blue in the ink drawing
    lawn = (sg - sr > 8) & (sg - sb > 15)
    soft = Image.fromarray((false * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
    soft = soft.filter(ImageFilter.GaussianBlur(1.5))
    lum = pixels.mean(-1, keepdims=True).astype(np.float32)
    tone = np.where(lawn[..., None], np.array([198, 214, 170], np.float32), np.array([238, 227, 205], np.float32))
    pavement = tone * np.clip(0.35 + 0.7 * lum / 215, 0.55, 1.04)
    fixed = Image.composite(Image.fromarray(pavement.clip(0, 255).astype(np.uint8)), painted, soft)

    return fixed


def clear_invented_things(painted: Image.Image, source: np.ndarray) -> Image.Image:
    """Where the ink drawing is bare pavement over a wide area, the paint must be bare too: the model likes
    to put houses and trees there."""
    pixels = source.astype(np.int16)
    r, g, b = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    pale = (r > 205) & (g > 195) & (b > 170) & (r - b > 8)
    # the outline of the base itself does not count as a drawn thing
    inland = Image.fromarray((land_mask(source) * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(11))
    lines = Image.fromarray((((pixels.sum(-1) < 450) & (np.asarray(inland) > 0)) * 255).astype(np.uint8))
    near = np.asarray(lines.resize((lines.width // 4, lines.height // 4), Image.BOX).point(lambda v: 255 * (v > 20))
                      .filter(ImageFilter.MaxFilter(9)).resize(lines.size, Image.NEAREST)) > 0
    mask = Image.fromarray(((pale & ~near) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))
    bare = pale & ~near & land_mask(source)
    if not bare.any():
        return painted
    # match the tone the model gave the ground, or the cleared parts show as pale patches around things
    tone = np.median(np.asarray(painted)[bare], axis=0) / np.median(source[bare], axis=0)
    wash = np.clip(source.astype(np.float32) * tone, 0, 255)
    return Image.composite(Image.fromarray(wash.astype(np.uint8)), painted, mask)


def repair_roofs(painted: Image.Image, source: np.ndarray) -> Image.Image:
    """No pools or trees on the zinc roofs: turquoise and green paint there goes back to blue-grey."""
    r, g, b = (source[..., i].astype(np.int16) for i in range(3))
    zinc = (b - r > 12) & (b - g >= 0) & (g - r < 32)
    pixels = np.asarray(painted, np.int16)
    pr, pg, pb = pixels[..., 0], pixels[..., 1], pixels[..., 2]
    wrong = zinc & (pg - pr > 10) & (pg - pb > -14)
    mask = Image.fromarray((wrong * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(3))
    mask = mask.filter(ImageFilter.GaussianBlur(1.5))
    lum = pixels.mean(-1, keepdims=True).astype(np.float32)
    slate = np.array([186, 203, 214], np.float32) * np.clip(0.3 + 0.75 * lum / 205, 0.45, 1.12)
    fixed = Image.composite(Image.fromarray(slate.clip(0, 255).astype(np.uint8)), painted, mask)
    # the model bleaches sunlit zinc to cream: give the roofs part of their drawn hue back, keep its shading
    roofs = Image.fromarray((zinc * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    base = np.asarray(fixed, np.float32)
    drawn = source.astype(np.float32)
    tinted = drawn * (base.mean(-1, keepdims=True) / np.maximum(drawn.mean(-1, keepdims=True), 1)) ** 0.8
    mixed = base * 0.55 + tinted * 0.45
    # it also smooths the seams away on wide roofs: press the drawn lines back on
    lum_drawn = Image.fromarray(drawn.mean(-1).astype(np.uint8))
    local = np.asarray(lum_drawn.filter(ImageFilter.BoxBlur(4)), np.float32)
    line = np.clip((local - np.asarray(lum_drawn, np.float32) - 4) / 35, 0, 1)
    mixed *= 1 - 0.3 * line[..., None]
    return Image.composite(Image.fromarray(mixed.clip(0, 255).astype(np.uint8)), fixed, roofs)


def keep_bright_colours(painted: Image.Image, source: np.ndarray) -> Image.Image:
    """Cars, buses, awnings and clothes come out washed out: give them part of their drawn colour back."""
    r, g, b = (source[..., i].astype(np.int16) for i in range(3))
    bright = ((r - g > 45) | (r - b > 95) | ((g - r > 55) & (g - b > 15)))
    mask = Image.fromarray((bright * 140).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))
    return Image.composite(Image.fromarray(source), painted, mask)


def draw_base_side(image: Image.Image, info: dict) -> Image.Image:
    """Paint the side of the base from the geometry: the model draws windows, trees and stains on it."""
    scene = json.loads(SCENE.read_text(encoding="utf-8"))
    az, el = np.radians(AZIMUTH), np.radians(ELEVATION)
    camera = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    right = np.cross(-camera, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, -camera)

    def project(x, y, z):
        point = np.array([x, y, z])
        return np.array([point @ right, -(point @ up)]) * INK_SCALE * SHRINK

    # the pixel grid's origin, recovered from a landmark whose pixel position the renderer recorded
    mark, seen = scene["landmarks"][0], info["landmarks"][0]
    origin = np.array([seen["px"], seen["py"]]) * SHRINK - project(mark["x"], mark["y"], mark.get("height") or 0)

    def pixel(p, z):
        return tuple(project(p[0], p[1], z) + origin)

    side = Image.new("L", image.size, 0)
    top = Image.new("L", image.size, 0)
    edges = []
    for polygon in scene["boundary"]:
        ring = polygon[0]
        if Polygon(ring).exterior.is_ccw is False:
            ring = ring[::-1]
        ImageDraw.Draw(top).polygon([pixel(p, 0) for p in ring], fill=255)
        for p, q in zip(ring, ring[1:] + ring[:1]):
            normal = np.array([q[1] - p[1], p[0] - q[0], 0.0])
            if normal @ camera <= 0:
                continue
            quad = [pixel(p, 0), pixel(q, 0), pixel(q, -SLAB_DEPTH), pixel(p, -SLAB_DEPTH)]
            ImageDraw.Draw(side).polygon(quad, fill=255)
            edges.append((quad, abs(normal[0]) > abs(normal[1])))
    mask = np.asarray(side.filter(ImageFilter.MaxFilter(9))).astype(bool) & ~np.asarray(top).astype(bool)

    earth = Image.new("RGB", image.size, PAPER)
    pen = ImageDraw.Draw(earth)
    for quad, east in edges:
        pen.polygon(quad, fill=(176, 158, 137) if east else (196, 179, 157))
    for quad, _ in edges:
        pen.line([quad[0], quad[1]], fill=(92, 76, 66), width=3)
        pen.line([quad[3], quad[2]], fill=(92, 76, 66), width=3)
    grain = np.random.default_rng(1).normal(0, 1, (image.height // 24 + 1, image.width // 24 + 1))
    grain = Image.fromarray((128 + grain * 40).clip(0, 255).astype(np.uint8)).resize(image.size, Image.BICUBIC)
    textured = np.asarray(earth, np.float32) * (1 + (np.asarray(grain, np.float32)[..., None] - 128) / 2400)
    # below the base there is only paper
    below = np.asarray(side.filter(ImageFilter.MaxFilter(9))) == 0
    result = np.asarray(image).copy()
    result[mask] = textured.clip(0, 255).astype(np.uint8)[mask]
    lowest = np.asarray(top).astype(bool) | ~below
    paper_under = ~lowest & (np.cumsum(mask, axis=0) > 0)
    result[paper_under] = PAPER
    return Image.fromarray(result)


def assemble(source_image: Image.Image) -> None:
    source = np.asarray(source_image)
    height, width = source.shape[:2]
    pad = WINDOW
    acc = np.zeros((height + 2 * pad, width + 2 * pad, 3), np.float32)
    total = np.zeros(acc.shape[:2], np.float32)
    ramp = np.clip((np.arange(WINDOW) + 0.5) / (WINDOW - STRIDE), 0, 1).astype(np.float32)
    weight = np.minimum(ramp, ramp[::-1])
    weight = np.outer(weight, weight) + 1e-6
    for x, y in windows(source):
        tile = np.asarray(Image.open(WORK / "windows" / f"{x}_{y}.png").convert("RGB"), np.float32)
        ys, xs = slice(y + pad, y + pad + WINDOW), slice(x + pad, x + pad + WINDOW)
        acc[ys, xs] += tile * weight[..., None]
        total[ys, xs] += weight
    acc = acc[pad:pad + height, pad:pad + width]
    total = total[pad:pad + height, pad:pad + width]
    acc /= np.maximum(total, 1e-6)[..., None]
    acc[total == 0] = PAPER

    # flat paper outside the city, so the separate squares leave no boxes in the background
    mask = Image.fromarray((land_mask(source) * 255).astype(np.uint8))
    mask = mask.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(1.2))
    painted = remove_invented_water(Image.fromarray(acc.clip(0, 255).astype(np.uint8)), source)
    painted = clear_invented_things(repair_roofs(painted, source), source)
    painted = keep_bright_colours(painted, source)
    final = Image.composite(painted, Image.new("RGB", painted.size, PAPER), mask)
    info = json.loads((WORK / "ink" / "render.json").read_text())
    final = draw_base_side(final, info)
    final.save(WORK / "paris-watercolour.png")

    tiles = WORK / "tiles"
    tiles.mkdir(exist_ok=True)
    size = 2048
    for row in range((height + size - 1) // size):
        for col in range((width + size - 1) // size):
            tile = Image.new("RGB", (size, size), PAPER)
            tile.paste(final, (-col * size, -row * size))
            tile.save(tiles / f"r{row}_c{col}.png")
    info.update(width=width, height=height, tile=size, scale=INK_SCALE * SHRINK,
                background="#%02X%02X%02X" % PAPER,
                landmarks=[{"name": m["name"], "px": m["px"] * SHRINK, "py": m["py"] * SHRINK}
                           for m in info["landmarks"]])
    (tiles / "render.json").write_text(json.dumps(info))
    build_web(tiles, WEB, clean=True)


def main() -> None:
    if sys.argv[1:] == ["serve"]:
        serve(WEB, port=8001)
        return
    WORK.mkdir(parents=True, exist_ok=True)
    if not SCENE.exists():
        cut_scene()
    source = Image.open(WORK / "ink.png").convert("RGB") if (WORK / "ink.png").exists() else None
    Image.MAX_IMAGE_PIXELS = None
    if source is None:
        source = ink()
    paint(source)
    assemble(source)
    print(f"done: {WORK / 'paris-watercolour.png'} and {WEB}")


if __name__ == "__main__":
    main()
