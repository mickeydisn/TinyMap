"""Command line entry point: `uv run tinymap {fetch,prepare,render,web,serve,all}`."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from . import config


TILES_DIR = config.OUT_DIR / "tiles"
WEB_DIR = config.OUT_DIR / "web"
ORTHO_JSON = config.PROCESSED_DIR / "ortho.json"


def cmd_render(extra: list[str], tiles: Path | None = None, ortho: Path | None = None) -> int:
    if not config.RENDER_SCRIPT.exists():
        sys.exit(f"missing {config.RENDER_SCRIPT}")
    if not config.SCENE_PATH.exists():
        sys.exit(f"missing {config.SCENE_PATH}: run `tinymap prepare` first")
    config.OUT_DIR.mkdir(parents=True, exist_ok=True)
    tiled = []
    if tiles is not None:
        tiled += ["--tiles", str(tiles)]
    if ortho is not None:
        tiled += ["--ortho", str(ortho)]
    cmd = [
        config.BLENDER,
        "--background",
        "--python-exit-code",
        "1",
        "--python",
        str(config.RENDER_SCRIPT),
        "--",
        "--scene",
        str(config.SCENE_PATH),
        "--out",
        str(config.OUT_IMAGE),
        *tiled,
        *extra,
    ]
    print(" ".join(cmd))
    return subprocess.call(cmd)


def _strip_separator(extra: list[str]) -> list[str]:
    return extra[1:] if extra[:1] == ["--"] else extra


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tinymap", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch", help="download raw open data into data/raw")
    p_fetch.add_argument("--force", action="store_true", help="re-download everything")

    sub.add_parser("prepare", help="build data/processed/scene.json")

    p_render = sub.add_parser("render", help="render the scene with Blender (extra args go to the Blender script)")
    p_render.add_argument("--tiles", type=Path, metavar="DIR", help="render 2048 px tiles into DIR (for `web`)")
    p_render.add_argument("--ortho", type=Path, metavar="JSON", help="aerial photo tiles for the render")

    p_web = sub.add_parser("web", help="build the DZI website in out/web from the render tiles")
    p_web.add_argument("--tiles", type=Path, default=TILES_DIR, metavar="DIR", help="render tiles (default out/tiles)")
    p_web.add_argument("--clean", action="store_true", help="rebuild the whole pyramid")

    p_serve = sub.add_parser("serve", help="serve out/web on 127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    every = sub.add_parser("all", help="fetch, prepare, render tiles and build the website (extra args go to the Blender script)")
    every.add_argument("--force", action="store_true", help="download again")

    args, extra = parser.parse_known_args(argv)
    extra = _strip_separator(extra)
    if extra and args.cmd not in ("render", "all"):
        parser.error(f"unrecognized arguments: {' '.join(extra)}")

    if args.cmd == "fetch":
        from .fetch import fetch_all

        fetch_all(force=args.force)
    elif args.cmd == "prepare":
        from .prepare import prepare

        prepare()
    elif args.cmd == "render":
        return cmd_render(extra, tiles=args.tiles, ortho=args.ortho)
    elif args.cmd == "web":
        from .web import build_web

        build_web(args.tiles, WEB_DIR, clean=args.clean)
    elif args.cmd == "serve":
        from .web import serve

        serve(WEB_DIR, port=args.port)
    elif args.cmd == "all":
        from .fetch import fetch_all
        from .prepare import prepare
        from .web import build_web

        fetch_all(force=args.force)
        prepare()
        code = cmd_render(["--samples", "32", *extra], tiles=TILES_DIR, ortho=ORTHO_JSON)
        if code != 0:
            return code
        build_web(TILES_DIR, WEB_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
