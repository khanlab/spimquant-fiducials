# Template-space landmark protocols (ABAv3)

Load any of these on the SPIM QC page ("Load protocol"); the page aligns the template to
the image (step 2) and places the landmarks.

| file | landmarks | what |
|---|---|---|
| `tpl-ABAv3_desc-fTRE_landmarks.json` | 27 | the trainee's manual set (imported from 3D Slicer) |
| `tpl-ABAv3_desc-generated_landmarks.json` | 82 | data-driven set from ABAv3 alone: 30 3D points, 10 hippocampus (locked planes), 6 MOp/SSp border, 16 barrels, 20 layer probes |
| `tpl-ABAv3_desc-jointstrong_landmarks.json` | 34 | shared ABAv3/YoPro99 candidates, localised within 50 um in both |
| `tpl-ABAv3_desc-jointnuclei_landmarks.json` | 17 | shared candidates picked at nucleus scale (100-200 um) |
| `tpl-ABAv3_desc-jointall_landmarks.json` | 171 | all shared ABAv3/YoPro99 candidates |
| `tpl-ABAv3_desc-merged_landmarks.json` | 35 | evenly spaced selection across all sets (below) |

## Merged selection (`build_protocols.py --target 35`)

Pool: fTRE, generated 3D points and hippocampus, all shared candidates (238). Excluded:
points judged unusable earlier (surface points, blobs not visible in SPIM, curves, cut-edge
artefacts), shared candidates whose two template peaks are > 300 um apart, near saturated
ABAv3 voxels, or weakly localised in one template (135). Every remaining candidate is scored
the same way on both templates (worst Foerstner radius, worst ambiguity), plus agreement with
another source within 400 um, a bonus for human-defined or named anatomy, and a penalty for an
observed error > 200 um; candidates scoring below -1 are dropped (82 left). Left/right pairs are
kept together; unpaired lateral points need a score >= 0. Selection by score with a minimum
spacing (877 um for 35 landmarks), so dense clusters thin out.

Result: 35 landmarks (10 midline, 12 pairs, 1 unpaired), nearest-neighbour spacing median
1.27 mm (all 82 usable: 0.36 mm), 51 % of the brain within 1.5 mm of a landmark (all 82: 59 %).
`tpl-ABAv3_desc-merged_selection.tsv` lists every candidate with its scores and the reason it
was excluded or not picked; `tpl-ABAv3_desc-merged_overview.png` shows the selection.

Notes for review: the dorsal cortex has no landmark (none of the sets has a usable point
there). The selection prefers data-driven points where a named one is nearby (e.g. the
dorsal third ventricle candidate S001 over fTRE's, the median preoptic point over the
anterior commissure); swap by hand if a named landmark is easier to define. Definitions of
the shared candidates are placeholders.

## Editing a protocol (new revisions)

Derived protocols are made in the mind-spim-qc page (branch `landmarks`, docs/landmarks.md,
"Making and editing template protocols"): open `tpl-ABAv3_anat.nii.gz` there, take the
alignment from its header, load a protocol here and tick "Edit the protocol". Move, add,
remove and rename landmarks, edit definitions and views, redraw thumbnails, then "Save
revision". The saved file carries `revision`, `derived_from` (parent id, revision, sha256),
a `changes` log, `aliases` for renamed ids, and `template_image` / `template_sha256`. Commit
it here, replacing the file of the same id (git keeps the earlier revisions), or under a new
id for a new protocol.

3D Slicer markups placed on the template (`.mrk.json` / `.fcsv`, one or many files) load in
the same page as a new protocol; draw its thumbnails in the editor and save it.

## `cerebellum-folds`

`tpl-ABAv3_desc-cerebellumfolds_landmarks.json`: 20 points on the white-matter edge of the
cerebellar folds, to correct the warp between a stain template (e.g. vachtchatyopro) and ABAv3.
Made by `make_cerebellum_protocol.py` from the ABAv3 lobule labels; revision 1 is a suggestion,
to be checked by eye with "Edit the protocol" in mind-spim-qc. `use` is `fit` (15 points that
drive the correction) or `check` (5 kept out, to test it).

To place it on a stain template, open `tpl-<name>_stain-YoPro_SPIM.nii.gz`. The SPIMquant cohort
templates share the world frame of ABAv3, so choose "Image is the template" in step 2.
