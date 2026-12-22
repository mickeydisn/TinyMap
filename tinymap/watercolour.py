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
from PIL import Image, ImageFilter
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
                    "--azimuth", "45", "--elevation", "30", "--samples", "1"], check=True,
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

    # The side of the base (large dark brown areas; thin ink lines are opened away) gets a plain earth wash.
    side = Image.fromarray((((sr - sb > 3) & (sr + sg + sb < 375)) * 255).astype(np.uint8))
    side = side.filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MaxFilter(11)).filter(ImageFilter.GaussianBlur(1))
    earth = np.array([186, 168, 146], np.float32) * (0.75 + 0.25 * lum / 215)
    return Image.composite(Image.fromarray(earth.clip(0, 255).astype(np.uint8)), fixed, side)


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
    mask = mask.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(3))
    painted = remove_invented_water(Image.fromarray(acc.clip(0, 255).astype(np.uint8)), source)
    final = Image.composite(painted, Image.new("RGB", painted.size, PAPER), mask)
    final.save(WORK / "paris-watercolour.png")

    tiles = WORK / "tiles"
    tiles.mkdir(exist_ok=True)
    size = 2048
    for row in range((height + size - 1) // size):
        for col in range((width + size - 1) // size):
            tile = Image.new("RGB", (size, size), PAPER)
            tile.paste(final, (-col * size, -row * size))
            tile.save(tiles / f"r{row}_c{col}.png")
    info = json.loads((WORK / "ink" / "render.json").read_text())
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
