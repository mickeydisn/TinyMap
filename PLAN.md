# TinyMap: plan

An isometric "tiny map" of Paris, built from open data. First target: **1er and 2e arrondissements**.

## Approach

`fetch` (open data) → `prepare` (clean geometry in metres) → `render` (Blender, isometric camera).

The render is deterministic: no generative model and no paid API. A generative style pass
(as in [isometric-nyc](https://github.com/cannoneyed/isometric-nyc)) can come later, on top of a clean base.

## Data

| What | Source |
|---|---|
| Buildings, heights, roof altitudes | IGN BD TOPO, WFS `https://data.geopf.fr/wfs/ows`, `BDTOPO_V3:batiment` |
| Streets, water, vegetation | IGN BD TOPO: `troncon_de_route`, `surface_hydrographique`, `zone_de_vegetation` |
| Arrondissement boundaries | opendata.paris.fr, dataset `arrondissements` |
| Trees, gardens | opendata.paris.fr `les-arbres`, `espaces_verts`; OpenStreetMap where those have gaps |

Check the licence and attribution of each source before publishing images.

## Layout

```
tinymap/           Python package: config, fetch, prepare, cli
render/            blender_scene.py
data/raw/          downloaded files (cached, not versioned)
data/processed/    scene.json
out/               rendered images
legacy/            the two earlier attempts, kept for reference
```

## Contract between `prepare` and `render`: `data/processed/scene.json`

Units are metres, x = east, y = north, origin at the centre of the area. A *polygon* is a list of
rings `[exterior, hole1, ...]`; a ring is a list of `[x, y]`, not closed (first point not repeated).

```json
{
  "meta": {"name": "Paris 1er + 2e", "bounds": [minx, miny, maxx, maxy]},
  "boundary": [polygon],
  "ground":   [polygon],
  "water":    [polygon],
  "green":    [polygon],
  "roads":    [polygon],
  "bridges":  [polygon],
  "buildings": [{"polygon": polygon, "height": 17.5, "roof_height": 3.5,
                 "kind": "house|religious|commercial|monument|light", "name": null}],
  "trees":    [[x, y, height]]
}
```

## Milestones

- [x] M0 Clean workspace
- [x] M1 Fetch data with a local cache
- [x] M2 Prepare `scene.json`
- [x] M3 First clean render of 1er + 2e
- [x] M4 Hand-modelled landmarks (Louvre pyramid, Saint-Eustache, Bourse de Commerce dome, Vendôme column)
- [x] M5 Zoomable web viewer (tiles + OpenSeadragon)
- [x] M6 All 20 arrondissements (tiled rendering)
- [x] M7 Local generative style pass: watercolour, 1er + 2e
- [ ] M8 Watercolour for all of Paris

## Phase 2: all of Paris, real colours, landmarks, web viewer

- [x] P1 Data for the 20 arrondissements
- [x] P2 Real colours from IGN aerial photos (roofs and ground)
- [x] P3 Landmarks: OpenStreetMap `building:part` volumes, plus openly licensed 3D models where they exist
- [x] P4 Tiled rendering (bounded memory, resumable)
- [x] P5 Zoomable website (OpenSeadragon)

### Additions to the contract

`scene.json`
- `ground`, `water`, `green`, `roads`, `bridges` are cut on a 250 m grid, so the renderer can cull them.
- `parts`: `[{"polygon", "min_height", "height", "roof_shape", "roof_height", "wall_color", "roof_color", "name"}]`,
  detailed landmark volumes (`height` includes the roof; colours are "#rrggbb" or null). BD TOPO buildings they replace are removed.
- `landmarks`: `[{"name", "x", "y", "height"}]`, labels for the website.
- `models`: `[{"file", "x", "y", "z", "rotation_deg", "scale", "name"}]`, optional 3D model files.

`data/processed/ortho.json`: `{"tiles": [{"file": "data/raw/ortho/....jpg", "bounds": [minx, miny, maxx, maxy]}]}`,
aerial photo tiles, bounds in scene metres.

### Render to website

`render` writes square PNG tiles to `out/tiles/r{row}_c{col}.png` (row 0 = top) and `out/tiles/render.json`:
`{"width", "height", "tile": 2048, "scale": px_per_metre, "background": "#F6F1E8",
"landmarks": [{"name", "px", "py"}]}` (pixels in the full image; a missing tile is plain background).
`web` turns them into `out/web/`: `index.html`, `map.dzi`, `map_files/`, `map.json`.
