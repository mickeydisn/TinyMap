# 3D model sources

All files are downloaded without login or payment. Each file was checked for a valid header and
mesh data (see the notes below). Geometry units are metres.

| File | Landmark | URL | Author | Licence |
|---|---|---|---|---|
| `eiffel_tower.stl` | Eiffel Tower | https://commons.wikimedia.org/wiki/File:Eiffel.stl (BlendSwap 67944: https://www.blendswap.com/blends/view/67944) | ingoenius (uploaded to Commons by NMaia) | CC0 1.0 |
| `arc_de_triomphe.glb` | Arc de Triomphe | https://3dmr.eu/model/80 (API: https://3dmr.eu/api/model/80/5) | 3DMR / OpenStreetMap 3D Model Repository, scripts by Yannick Simon, modelled with Claude and SolidCraft | CC0 1.0 (per https://github.com/ysimonx/3dmr-landmarks, which states the models are CC0) |
| `grand_palais.glb` | Grand Palais | https://3dmr.eu/model/83 (API: https://3dmr.eu/api/model/83/4) | same as above | same as above |
| `notre_dame.glb` | Notre-Dame de Paris | https://3dmr.eu/model/85 (API: https://3dmr.eu/api/model/85/4) | same as above | same as above |
| `sacre_coeur.glb` | Sacre-Coeur | https://3dmr.eu/model/86 (API: https://3dmr.eu/api/model/86/4) | same as above | same as above |
| `pantheon.glb` | Pantheon | https://3dmr.eu/model/97 (API: https://3dmr.eu/api/model/97/4) | same as above | same as above |
| `colonne_de_juillet.glb` | Colonne de Juillet (Bastille column) | https://3dmr.eu/model/88 (API: https://3dmr.eu/api/model/88/2) | same as above | same as above |

Scripts for the 3DMR models: https://github.com/ysimonx/3dmr-landmarks (CC0). OSM way ids: Arc way/226413508,
Grand Palais way/56185523, Notre-Dame way/201611261, Sacre-Coeur way/23762981, Pantheon way/16407465,
Colonne de Juillet way/227757683.

## Notes

- **Eiffel Tower (STL):** binary STL, 87,624 triangles, Y is up. Bounding box 120.6 x 300.0 x 121.2 m, so the
  geometry stops at 300 m. The official height is 330 m with the antenna, which is what `models.json` gives.
  `height_m` is the real height; the geometry is 30 m shorter.
- **3DMR GLBs:** glTF 2.0 binary, a root node scale of 0.001 (mm to m), Y up. Measured extents (m):
  Arc 46 x 57 x 50; Grand Palais 159 x 240 x 71; Notre-Dame 134 x 114 x 97; Sacre-Coeur 54 x 97 x 90;
  Pantheon 118 x 87 x 95; Colonne de Juillet 19 x 19 x 50. `height_m` uses the published heights, so it can differ
  from the model extent (Grand Palais, Pantheon, Sacre-Coeur).
- **rotation_deg:** set to 0 for all. The 3DMR README says the models use a north-up frame (+X east, -Z north), so
  0 is a reasonable default. The Eiffel tower is roughly symmetric, so its heading is not verified.
- **Coordinates:** approximate centres, taken from general knowledge and not checked against OSM geometry.
- Louvre pyramid: 3DMR id 95 is a 1.9 KB GLB with 12 triangles and a 46 m base. It is too crude and was not kept.
- Commons `Arc de Triomphe.stl` (CC BY 4.0, Sketchfab/Microsoft) and `EiffelTower fixed.stl` (CC BY-SA 3.0,
  Thingiverse/Newcandle) were checked but not kept: the arc has an arbitrary scale, and the second Eiffel model is
  redundant with the CC0 one.

## Not found (no free, downloadable mesh)

Opera Garnier, Tour Montparnasse, Centre Pompidou, Saint-Eustache, Bourse de Commerce, Les Invalides dome,
Vendome column, Obelisk (Concorde). Commons, Poly Pizza and GitHub searches turned up only generic shapes
(poly.pizza "Church" and "Pyramid" by Poly by Google, CC BY 3.0). These are not the landmarks, so they were not used.
The Louvre pyramid is not covered except by the crude 3DMR placeholder above.

Source: Wikimedia Commons imageinfo API (metadata). Poly Pizza page metadata. 3dmr.eu pages and downloads.
