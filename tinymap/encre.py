"""The detailed ink drawing of the whole area, without any AI: a PNG and a zoomable website.

    uv run python -m tinymap.encre           # scene -> street life -> ink -> website
    uv run python -m tinymap.encre serve     # http://127.0.0.1:8002
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

from PIL import Image

from . import config, street_life, watercolour
from .web import build_web, serve

WORK = config.OUT_DIR / "encre"
SCENE = config.PROCESSED_DIR / "scene_encre.json"
WEB = config.OUT_DIR / "web-encre"
PAPER = (247, 240, 222)


def main() -> None:
    if sys.argv[1:] == ["serve"]:
        serve(WEB, port=8002)
        return
    start = time.time()
    WORK.mkdir(parents=True, exist_ok=True)
    if not watercolour.SCENE.exists():
        watercolour.cut_scene()
    scene = json.loads(watercolour.SCENE.read_text(encoding="utf-8"))
    street_life.add(scene)
    SCENE.write_text(json.dumps(scene, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"street life: {len(scene['props'])} objects, {time.time() - start:.0f} s", flush=True)

    tiles = WORK / "ink"
    subprocess.run([config.BLENDER, "--background", "--python-exit-code", "1", "--python",
                    str(config.ROOT / "render" / "ink.py"), "--", "--scene", str(SCENE), "--tiles", str(tiles),
                    "--tile", str(watercolour.INK_TILE), "--scale", str(watercolour.INK_SCALE), "--margin", "64",
                    "--colors", "map", "--azimuth", str(watercolour.AZIMUTH), "--elevation",
                    str(watercolour.ELEVATION), "--samples", "1", "--detail", "--light-pen"],
                   check=True, stdout=(WORK / "ink.log").open("w"), stderr=subprocess.STDOUT)
    print(f"ink: done, {time.time() - start:.0f} s", flush=True)

    info = json.loads((tiles / "render.json").read_text())
    info["background"] = "#%02X%02X%02X" % PAPER
    (tiles / "render.json").write_text(json.dumps(info))
    Image.MAX_IMAGE_PIXELS = None
    canvas = Image.new("RGB", (info["width"], info["height"]), PAPER)
    for path in tiles.glob("r*_c*.png"):
        row, col = (int(v[1:]) for v in path.stem.split("_"))
        canvas.paste(Image.open(path).convert("RGB"), (col * info["tile"], row * info["tile"]))
    canvas.save(WORK / "paris-encre.png")
    build_web(tiles, WEB, clean=True)
    print(f"done in {time.time() - start:.0f} s: {WORK / 'paris-encre.png'} and {WEB}")


if __name__ == "__main__":
    main()
