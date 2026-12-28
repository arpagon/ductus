# Hand + Forearm Asset Provenance & License (CC0 1.0 Universal)

## Upstream Geometry & Skinning Weights
- **Asset:** Right hand and forearm mesh subset extracted from MakeHuman `hm08` base mesh (`base.obj`),
  skeleton (`default.mhskel`), and default vertex weights (`default_weights.mhw`).
- **Upstream Repository:** `https://github.com/makehumancommunity/makehuman` (`master` branch).
- **License:** **CC0 1.0 Universal** (explicitly released to CC0 in September 2020 by Data Collection AB,
  Joel Palmius, and Jonas Hauquier; see MakeHuman `LICENSE.md` Section C and file headers).
- **Derivative Preprocessing:** Extracted right hand + forearm (`body` group), trimmed cleanly at proximal
  forearm ring, split semantically along wrist crease (`forearm_skin` vs `hand_skin` with shared welded
  boundary vertices/normals), separated sculpted dorsal fingernail plates, calibrated rest pose to the
  canonical ANSUR II 21-landmark skeleton (`L=186 mm, B=83 mm`), subdivided 1× via Catmull-Clark, and
  packed into `mh_hand_v2.bin` via `scripts/prepare_hand_assets.py`.

## Regional Skin & Nail PBR Maps
- `skin_albedo.png`, `skin_rough_sss.png`, `skin_normal.png`, `skin_ao.png`, `nail_albedo.png`:
  Procedurally synthesized in deterministic Python (`scripts/prepare_hand_assets.py`) directly from
  3D anatomical coordinates of the calibrated mesh (original experiment code, zero external photo scans).
