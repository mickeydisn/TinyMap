# TinyMap

An isometric tiny map of Paris (all 20 arrondissements) that you can zoom into in a browser.
Built from open data, with roof and ground colours from IGN aerial photos, and rendered with Blender.

**[Voir la carte aquarelle en ligne (1er et 2e)](https://mickeydisn.github.io/TinyMap/)**

[![Carte aquarelle de Paris 1er et 2e](docs/preview.jpg)](https://mickeydisn.github.io/TinyMap/)

The page is served by GitHub Pages from `docs/`, a copy of `out/web-watercolour/`.

## See the map

```sh
uv run tinymap serve      # then open http://127.0.0.1:8000
```

## Build it

Needs [uv](https://docs.astral.sh/uv/), Blender 4.3 in `/Applications` (macOS), and about 10 GB of free disk.

```sh
uv run tinymap all        # fetch (cached) + prepare + render tiles + website, several hours from scratch
```

Or step by step:

```sh
uv run tinymap fetch      # IGN, Paris open data, OpenStreetMap extract; --force to download again
uv run tinymap prepare    # -> data/processed/scene.json and ortho.json
uv run tinymap render --tiles out/tiles --ortho data/processed/ortho.json --scale 4 --samples 32
uv run tinymap web        # -> out/web
```

The tile render resumes where it stopped and **skips tiles that already exist**: delete `out/tiles/`
after changing the data or the look.

A close-up without tiles (centre x, y and size in metres):

```sh
uv run tinymap render --ortho data/processed/ortho.json --crop=0,0,450 --out out/detail.png
```

`--colors map` gives the flat painted palette instead of the photo colours.

## Landmarks

- 3D models in `assets/models/` (sources and licences in [SOURCES.md](assets/models/SOURCES.md)).
- Other landmarks come from OpenStreetMap `building:part` volumes.
- Hand fixes (Louvre pyramid, Concorde obelisk, Invalides dome) are in `tinymap/prepare.py`.
- Label names and positions are in `tinymap/config.py`.

## Watercolour map (1er and 2e)

Painted on this Mac by a local image model (FLUX.2 klein 4B, Apache 2.0, through mflux). Needs about 10 GB
of free disk for the model and tools on the first run, then roughly 1.5 to 2 hours on an M4 Pro.

```sh
uv run --with mflux==0.25.0 python -m tinymap.watercolour   # cut scene -> ink -> repaint -> website
uv run python -m tinymap.watercolour serve                  # http://127.0.0.1:8001
```

Results are cached in `out/watercolour/`; delete `windows/` to repaint, `ink/` and `ink.png` to redraw.
Change `ARRONDISSEMENTS` in `tinymap/watercolour.py` (and delete `data/processed/scene_watercolour.json`
and `out/watercolour/`) for another area.

## Credits

© IGN BD TOPO and BD ORTHO · Ville de Paris (opendata.paris.fr) · © OpenStreetMap contributors (ODbL) ·
3D models: see [SOURCES.md](assets/models/SOURCES.md). Check each licence before publishing images.

See [PLAN.md](PLAN.md) for what comes next. 
