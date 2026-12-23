"""Website: a Deep Zoom (DZI) pyramid built from the render tiles, plus the static viewer.

The full render (about 50k x 30k px) is never held in memory. The base level is cut
tile by tile from the 2048 px render tiles; each lower level is built from four tiles
of the level below, read back from disk one at a time.
"""

from __future__ import annotations

import functools
import http.server
import json
import math
import shutil
from pathlib import Path

from PIL import Image

from . import config

DZI_TILE = 512
JPEG_QUALITY = 86
CREDITS = "© IGN BD TOPO, BD ORTHO & LiDAR HD · Ville de Paris · © OpenStreetMap contributors"

WEB_SRC = config.ROOT / "web"
DEFAULT_TILES = config.OUT_DIR / "tiles"
DEFAULT_WEB = config.OUT_DIR / "web"


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _is_fresh(dst: Path, sources: list[Path]) -> bool:
    """True when dst exists and is not older than any of its sources."""
    if not dst.exists():
        return False
    mtime = dst.stat().st_mtime
    return all(not src.exists() or src.stat().st_mtime <= mtime for src in sources)


class _Pyramid:
    def __init__(self, tiles_dir: Path, map_dir: Path, meta: dict):
        self.tiles_dir = tiles_dir
        self.map_dir = map_dir
        self.width = int(meta["width"])
        self.height = int(meta["height"])
        self.render_tile = int(meta["tile"])
        self.background = meta.get("background", "#F6F1E8")
        self.bg_rgb = _hex_to_rgb(self.background)
        if self.render_tile % DZI_TILE:
            raise SystemExit(f"render tile {self.render_tile} is not a multiple of {DZI_TILE}")
        self.max_level = max(1, math.ceil(math.log2(max(self.width, self.height))))
        self.render_meta = tiles_dir / "render.json"
        self.stats = {"written": 0, "skipped": 0, "missing_render_tiles": 0}

    # Geometry: level l has size ceil(W / 2^(max_level - l)).
    def level_size(self, level: int) -> tuple[int, int]:
        f = 2 ** (self.max_level - level)
        return math.ceil(self.width / f), math.ceil(self.height / f)

    def level_grid(self, level: int) -> tuple[int, int]:
        w, h = self.level_size(level)
        return math.ceil(w / DZI_TILE), math.ceil(h / DZI_TILE)

    def tile_path(self, level: int, col: int, row: int) -> Path:
        return self.map_dir / "map_files" / str(level) / f"{col}_{row}.jpg"

    def tile_extent(self, level: int, col: int, row: int) -> tuple[int, int]:
        w, h = self.level_size(level)
        return min(DZI_TILE, w - col * DZI_TILE), min(DZI_TILE, h - row * DZI_TILE)

    def _save(self, img: Image.Image, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path, "JPEG", quality=JPEG_QUALITY)
        self.stats["written"] += 1

    def _render_tile_path(self, row: int, col: int) -> Path:
        return self.tiles_dir / f"r{row}_c{col}.png"

    def build_base(self) -> None:
        """Cut the base level (full resolution) from the render tiles, one at a time."""
        level = self.max_level
        rt = self.render_tile
        cols_rt = math.ceil(self.width / rt)
        rows_rt = math.ceil(self.height / rt)
        n = rt // DZI_TILE
        canvas_bg = Image.new("RGB", (rt, rt), self.bg_rgb)

        for row in range(rows_rt):
            for col in range(cols_rt):
                src = self._render_tile_path(row, col)
                # Output tiles covered by this render tile.
                outs = []
                for j in range(n):
                    for i in range(n):
                        tx, ty = col * n + i, row * n + j
                        if tx < self.level_grid(level)[0] and ty < self.level_grid(level)[1]:
                            outs.append((tx, ty))
                sources = [src, self.render_meta]
                if all(_is_fresh(self.tile_path(level, tx, ty), sources) for tx, ty in outs):
                    self.stats["skipped"] += len(outs)
                    continue

                if src.exists():
                    with Image.open(src) as im:
                        canvas = canvas_bg.copy()
                        canvas.paste(im.convert("RGB"), (0, 0))
                else:
                    canvas = canvas_bg
                    self.stats["missing_render_tiles"] += 1

                for tx, ty in outs:
                    i, j = tx - col * n, ty - row * n
                    box = (i * DZI_TILE, j * DZI_TILE, (i + 1) * DZI_TILE, (j + 1) * DZI_TILE)
                    tile = canvas.crop(box)
                    w, h = self.tile_extent(level, tx, ty)
                    if (w, h) != tile.size:
                        tile = tile.crop((0, 0, w, h))
                    self._save(tile, self.tile_path(level, tx, ty))

    def build_level(self, level: int) -> None:
        """Build a lower level from the four children of each tile (2x2 box reduce)."""
        child = level + 1
        cols_c, rows_c = self.level_grid(child)
        cols, rows = self.level_grid(level)
        bg = Image.new("RGB", (2 * DZI_TILE, 2 * DZI_TILE), self.bg_rgb)
        for ty in range(rows):
            for tx in range(cols):
                dst = self.tile_path(level, tx, ty)
                children = [
                    (2 * tx + dx, 2 * ty + dy)
                    for dy in (0, 1)
                    for dx in (0, 1)
                    if 2 * tx + dx < cols_c and 2 * ty + dy < rows_c
                ]
                sources = [self.tile_path(child, cx, cy) for cx, cy in children]
                if _is_fresh(dst, sources):
                    self.stats["skipped"] += 1
                    continue
                canvas = bg.copy()
                for cx, cy in children:
                    with Image.open(self.tile_path(child, cx, cy)) as im:
                        dx, dy = cx - 2 * tx, cy - 2 * ty
                        canvas.paste(im.convert("RGB"), (dx * DZI_TILE, dy * DZI_TILE))
                half = canvas.reduce(2)
                w, h = self.tile_extent(level, tx, ty)
                self._save(half.crop((0, 0, w, h)), dst)

    def build(self) -> None:
        self.build_base()
        for level in range(self.max_level - 1, -1, -1):
            self.build_level(level)


def _write_dzi(path: Path, width: int, height: int) -> None:
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Image xmlns="http://schemas.microsoft.com/deepzoom/2008" '
        f'Format="jpg" Overlap="0" TileSize="{DZI_TILE}">\n'
        f'  <Size Width="{width}" Height="{height}"/>\n'
        "</Image>\n",
        encoding="utf-8",
    )


def build_web(tiles_dir: Path = DEFAULT_TILES, web_dir: Path = DEFAULT_WEB, clean: bool = False) -> None:
    """Write out/web: index.html, css/, js/, map.dzi, map_files/, map.json. Incremental by default."""
    render_json = tiles_dir / "render.json"
    if not render_json.exists():
        raise SystemExit(f"missing {render_json}: run `tinymap render --tiles {tiles_dir}` first")
    meta = json.loads(render_json.read_text(encoding="utf-8"))
    web_dir.mkdir(parents=True, exist_ok=True)

    # Geometry changes invalidate every tile: start the pyramid again.
    key = {k: meta.get(k) for k in ("width", "height", "tile", "background")}
    key["dzi_tile"] = DZI_TILE
    key["jpeg_quality"] = JPEG_QUALITY
    key_file = web_dir / "build.json"
    if clean or not key_file.exists() or json.loads(key_file.read_text()) != key:
        shutil.rmtree(web_dir / "map_files", ignore_errors=True)
    key_file.parent.mkdir(parents=True, exist_ok=True)
    key_file.write_text(json.dumps(key), encoding="utf-8")

    pyramid = _Pyramid(tiles_dir, web_dir, meta)
    pyramid.build()
    print(
        f"pyramid: {pyramid.max_level + 1} levels, written {pyramid.stats['written']}, "
        f"skipped {pyramid.stats['skipped']}, missing render tiles {pyramid.stats['missing_render_tiles']}"
    )

    _write_dzi(web_dir / "map.dzi", pyramid.width, pyramid.height)
    viewer_meta = {
        "name": meta.get("name", "TinyMap"),
        "width": pyramid.width,
        "height": pyramid.height,
        "tile": DZI_TILE,
        "background": pyramid.background,
        "landmarks": [
            {"name": str(lm["name"]), "px": float(lm["px"]), "py": float(lm["py"])}
            for lm in meta.get("landmarks", [])
        ],
        "credits": CREDITS,
    }
    (web_dir / "map.json").write_text(json.dumps(viewer_meta, ensure_ascii=False, indent=1), encoding="utf-8")

    for item in WEB_SRC.iterdir():
        dst = web_dir / item.name
        if item.is_dir():
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)
    print(f"web: {web_dir}/index.html")


class _Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".dzi": "application/xml",
        ".json": "application/json",
        ".jpg": "image/jpeg",
    }


def serve(web_dir: Path = DEFAULT_WEB, port: int = 8000) -> None:
    """Serve web_dir on 127.0.0.1 until interrupted."""
    if not (web_dir / "index.html").exists():
        raise SystemExit(f"missing {web_dir}/index.html: run `tinymap web` first")
    handler = functools.partial(_Handler, directory=str(web_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"serving {web_dir} at http://127.0.0.1:{port}/ (Ctrl-C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
