# Architecture and how to change things

```
frontend/  React + Three.js (react-three-fiber) workbench, served on :5173 in development
backend/   FastAPI on :8000
  app/
    anatomy.py            label scheme, colours, oxygenation — change structure colours here
    config.py             every setting, overridable with CARDIOVISION_* environment variables
    main.py               app factory, demo cases, static frontend
    schemas.py            request bodies
    api/                  routes: cases, analysis (hemodynamics/growth/risk/export), conference
    services/
      volume.py           Volume class + the scene coordinate frame
      volume_io.py        NIfTI / DICOM loading, resampling to the working grid
      phantom.py          synthetic CHD hearts (demos, tests, pretraining data)
      defects.py          VSD derived from LV/RV contact
      measurements.py     vessel centrelines, radius profiles, stenosis
      mesh_generator.py   marching cubes -> GLB; virtual patch geometry
      slices.py           scan slices for the overlay
      danger_zones.py     conduction caution zone + patch proximity
      growth.py           pediatric growth model
      segmentation.py     MONAI model, inference, Monte Carlo dropout
      risk_engine.py      educational outcome models (only if trained locally)
      export.py           STL / GLB / OBJ
      case_store.py       on-disk cases and the processing pipeline
      hemodynamics/
        physics.py        lumped-parameter shunt + outflow model
        patches.py        how a patch changes the geometry
        pinn.py           physics-informed network (optional, validated before use)
        service.py        ties it together for the API
  ml/                     training: segmentation, datasets, PINN, risk
  tests/
scripts/                  dataset downloader + registry
docs/
```

## One coordinate frame

Every volume is resampled on ingest to an isotropic grid (0.8 mm by default) in RAS orientation.
All geometry exchanged with the frontend — meshes, slice corners, centrelines, patch points — is in
the **scene frame**: millimetres, x = patient Right, y = Anterior, z = Superior, origin at the volume
centre. The frontend rotates that frame once (`frontend/src/frame.js`) so the default camera gives an
anterior view in radiological convention. Points clicked in the viewer go straight back to the API
without conversion.

## Processing pipeline

`CaseStore.process()` runs after any new labels arrive (phantom, upload with labels, or AI segmentation):

1. derive the VSD from LV/RV contact,
2. place the conduction caution zone on its postero-inferior rim,
3. measure AO and PA centrelines and narrowest points,
4. build one GLB per structure plus overlays (VSD, caution zone, low-confidence regions),
5. save `analysis.json` and `meshes/manifest.json`.

Hemodynamics, growth, patch checks and exports read `analysis.json`, so they are fast (milliseconds)
and need no GPU.

## Common changes

| To… | Edit |
|---|---|
| Change a structure's colour or name | `backend/app/anatomy.py` |
| Change the UI palette or type | `frontend/src/styles.css` (tokens at the top) |
| Use a different working resolution | `CARDIOVISION_WORKING_SPACING_MM` (retrain segmentation to match) |
| Adjust physiology defaults (LV pressure by age, cardiac index, Cd) | `hemodynamics/physics.py` `Physiology` |
| Swap the growth table for official WHO/CDC data | `GROWTH_MEDIANS` in `services/growth.py` |
| Add a dataset with different label numbers | `backend/ml/datasets/label_maps.yaml` |
| Add a new tool panel | a component in `frontend/src/components/panels/` + an entry in `TABS` in `App.jsx` |
| Bigger segmentation network | `backend/ml/segmentation/config.yaml` (`init_filters: 32`) |

## Known limitations (be upfront about these)

- The lumped hemodynamic model is a teaching estimate: steady-state, no pulmonary vascular resistance
  model, no valve dynamics. It reproduces the right *direction* of change (e.g. closing a VSD alone in
  Tetralogy raises RV pressure; relieving the outflow lowers it) but not patient-accurate numbers.
- The PINN is trained on an idealised axisymmetric stenosis. It is a research component until benchmarked
  against CFD on real geometries.
- VSD detection depends on segmentation quality; a segmentation that bridges a thin septum creates a
  false defect.
- Patch hemodynamic effect is classified by location (over the VSD or over the outflow throat). Other
  repairs (baffles, conduits, arch reconstruction) are drawn and exported but not yet simulated.
- Multiplayer rooms live in one server process's memory.
