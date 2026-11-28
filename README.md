# Data-driven fiducial candidates (prototype)

`fiducial_candidates.py` proposes registration-validation fiducials on a
template (ABAv3 25 µm here) and scores how well each can be localised in 3D.
`gallery.py` renders orthogonal 2 mm crops for review.

```bash
D=data/tpl-ABAv3
.venv/bin/python -u fiducial_candidates.py --anat ${D}_anat.nii.gz \
  --mask ${D}_desc-brain_mask.nii.gz --dseg ${D}_seg-all_dseg.nii.gz \
  --dseg-tsv ${D}_seg-all_dseg.tsv --ontology data/allen_structure_graph_1.json --out out
.venv/bin/python gallery.py ${D}_anat.nii.gz out/fiducials.tsv out/gallery_selected --n 200
```

AFIDs-style subset (10 midline + 10 bilateral pairs, seconds, no rerun):

```bash
.venv/bin/python select_afids.py out/candidates.tsv out/mafids --exclude 2417 --anat ${D}_anat.nii.gz
.venv/bin/python gallery.py ${D}_anat.nii.gz out/mafids.tsv out/gal_mafids --n 30 --cols 5
# whole-brain context: overview of all points + per-point full slices with zoom
.venv/bin/python context.py ${D}_anat.nii.gz ${D}_seg-all_dseg.nii.gz out/mafids.tsv out/ctx_mafids
```

Setup: `uv venv .venv && uv pip install -p .venv nibabel scipy scikit-image numpy pandas matplotlib`.
`data/` is not committed: put the ABAv3 files (`tpl-ABAv3_anat`, `_desc-brain_mask`,
`_seg-all_dseg.nii.gz/.tsv`) from Zenodo record 18906782 there, plus
`allen_structure_graph_1.json` from the Allen API (URL below).

## Results in `out/` (ABAv3 25 µm, first pass)
- `candidates.tsv`: all 4072 candidates with features
- `fiducials.tsv`, `gallery_selected.png`: greedy 103-point set (`gal_named.png`, `gal_auto.png` subsets)
- `mafids.{tsv,fcsv}`, `gal_mafids.png`: AFIDs-style 30-point set
- `boundary_visibility.tsv`: per class-pair contrast
- `ctx_mafids_overview.png`, `ctx_mafids_points.png`, `ctx_fiducials103_overview.png`: whole-brain context

Runtime ~15 min on the 25 µm template (12 cores), mostly junction search + ambiguity.

Template files: copies from the SPIMquant snakemake cache (Zenodo record 18906782);
Allen ontology from `api.brain-map.org/api/v2/structure_graph_download/1.json`.

## Sources
- `image`: 3D Rohr/Foerstner point-operator maxima (det C / tr C)
- `blob`: scale-normalised LoG extrema (σ = 37, 62, 100 µm), bright and dark
- `junction`: ≥3 visible tissue classes meet (grey / per-tract / per-ventricle /
  outside; hemispheres merged); needs ≥2 visible class pairs (grad SNR > 2)
- `named`: midline commissure points, small-structure centroids, brain extremes

## Scores (per candidate)
- `r1_um ≥ r2_um ≥ r3_um`: Foerstner 1σ localisation ellipsoid, best of
  integration scales 50/100/200 µm. **Relative units**: the noise level comes
  from the template itself, so calibrate against rater repeat placements.
- `tier`: number of axes with radius ≤ `--constrain-um` (25): point / curve / surface
- `ambiguity`: highest secondary NCC peak (patch 225 µm, search ±300 µm)
- `boundary_visibility.tsv`: contrast for each adjacent pair of visible classes

## Known limitations
- Ranking uses the STPT average template; contrast differs in SPIM
  autofluorescence. Rerun on a SPIMquant cohort template before finalising.
- Cortex and hippocampus yield almost no point-tier fiducials. They need
  curve/surface fiducials (e.g. pial / white-matter normal distance).
- ABAv3 has saturated (>=250) sheets: a 2-voxel midline seam (x=227-228), the
  frontal pole / olfactory bulb junction (one connected ~27k-voxel component), and
  small patches at the back of the cerebellum. Detectors latch onto them;
  `select_afids.py --anat` drops candidates within 150 um (329 candidates).
  This removes the cc genu and all olfactory points from the 30-point set.
- Coverage: after that filter nothing in the 30-point set lies anterior to the ac; cortex
  (except RSP) and hippocampus are empty; hindbrain/cerebellum dominate.
- Brain-extreme points (olfactory bulb tip, dorsal extreme) are poorly localised
  and prone to damage in SPIM.

## Cytoarchitecture feasibility (`cyto_feasibility.py`)
Full-res YoPro crops from a registered SPIMquant subject (test_mind_4x, AS40F2,
1.625x1.625x2.75 um), with the subject-space atlas (level 5) overlaid:
- `out/cyto_AS40F2_coronal.png`: barrel field, MOp/SSp border, dorsal DG (level 0, 16 um slabs)
- `out/cyto_AS40F2_density_bfd_tangential.png`: barrel field tangential to the local
  atlas L4 sheet at several depths (level 1, 40 um slab, 12 um smoothing). Barrels are
  clear 40 um from the atlas L4 centre.
- `out/cyto_AS40F2_bfd_tangential.png`: the same, 16 um slabs with label overlay

The level-5 NIfTI voxel order matches the .ims array order exactly (r = 1.0), and channel 2 is YoPro.

## Placement protocol and scoring (with mind-spim-qc `landmarks.html`)
1. `make_protocol.py`: template-defined landmarks -> one subject's level-0 voxel grid
   (JSON for the landmark page). Groups: `point3d` (AFIDs-style set), `barrel`
   (flat view along the layer 4 normal), `hippo` and `border` (locked coronal planes),
   `probe` (pia / L4 / WM clicks in a plane containing the cortical normal).
   Initial positions use an affine fitted to the warp (median 38 um from the
   deformable mapping on AS40F2), so raters are not shown the registration under test.
   `protocols/sub-AS40F2_acq-4x_protocol.json` is the test protocol (82 landmarks).
2. Raters place landmarks in the browser and save a TSV.
3. `score_placements.py`: maps placements to the template with the deformable warp
   and scores each group (see the docstring); with repeated sessions or raters,
   also reproducibility per landmark.

Warp conventions (checked on AS40F2): `from-subject_to-<tpl>` lives on the template
grid and maps template points to the subject; `from-<tpl>_to-subject` lives on the
subject grid and maps subject points to the template. Both hold ITK (LPS)
displacements. Round trip: 1.4 um median.

`tests/perfect_rater.py` writes synthetic placements (the deformable mapping of each
definition), which should score near zero:
point3d 5 um (session 2 has 10 um noise), hippo 3 um, border 4 um from the atlas
border, probe depths < 1 um.
