# Landmarks salient in both ABAv3 and YoPro99 (in ABAv3 space)

`joint_saliency.py` on ABAv3 (STPT autofluorescence average) and the SPIMquant YoPro99
cohort template resampled to ABAv3 (`template_YoPro/.../tpl-ABAv3_stain-YoPro_desc-YoPro99_SPIM.nii.gz`).
Both images log-transformed and histogram-equalised in the brain; detectors at several
scales: corner (structure tensor point operator, sigma 25/50/100/200 um) and blob
(scale-normalised LoG, sigma 50/100/200/300 um). A candidate needs to be in the top 2 %
of BOTH images' responses within max(50 um, sigma); at most 25 per major region and
scale; merged across scales within 150 um. `offset_um` is the distance between the two
images' own peaks (residual misregistration of the templates, or two different features).

Files: `ABAv3_YoPro99.tsv` (171 candidates), `ABAv3_YoPro99_strong.tsv` (34: localised
within 50 um in both, offset <= 200 um, away from template artefacts, ambiguity < 0.9),
`ABAv3_YoPro99_nuclei.tsv` (17 picks at nucleus scale), galleries `strong_*.png` and
`nuclei_*.png` (ABAv3 left, YoPro99 right, per-crop contrast).

## New landmarks, not in fTRE or the generated set (by eye from the galleries)

| candidate | where | type | note |
|---|---|---|---|
| S009 / S012 | frontal pole at the olfactory bulb junction, L/R | pair | fills the anterior gap |
| S043 / S065 | bed nucleus of the anterior commissure, L/R | pair | next to the ac and ventricle |
| S079 / S170 | anterior basolateral amygdala (external capsule corner), L/R | pair | bright cell-dense BLA in YoPro |
| S092 / S102 (S006) | stria medullaris at the habenula, L/R | pair | clear in both at 100 um |
| S141 / S147 | paraventricular hypothalamic nucleus | pair (define L/R) | two bright compact nuclei in YoPro beside V3 |
| S021 | superior colliculi, midline notch | midline | sharp in both |
| S030 | median preoptic / anterior tip of V3 | midline | sharp in both |
| S163 | medial mammillary nucleus, lateral part (L) | pair (R missing) | |
| S041 (+ S095 / S099) | olfactory tubercle | pair | surface-like; check |
| S106, S081 / S097 | nucleus / tract of the lateral lemniscus | pair | moderate |

## Agree with earlier candidates (two independent routes)

Dentate gyrus crest (generated Hcrest; S034 / S038 / S010), dorsal third ventricle
(fTRE 3V_dorsal_center, about 340 um; S001 / S002), aqueduct (S052 / S062), fourth
ventricle (S144), anterodorsal thalamic nucleus (generated P11, 238 um; S007), pontine
grey (generated P18, 100 um; S118), lateral lemniscus (generated P17, 181 um; S160).
AD and PG were dropped from v1 because they were unclear in one brain at level 2; the
YoPro99 average shows them, so they deserve a full-resolution look.

## Not useful

External cuneate (S068 / S071 / S139 / S140): at the cut edge of the YoPro99 template.
Olfactory bulb, flocculus, crus 1, visual cortex at sigma 200-300 um: large structures,
offsets of 400-900 um between the templates, radii above 100 um.

Caveats: YoPro99 is an average over many brains (input level 4, about 26 um), so fine
features are averaged anatomy; single brains are noisier. Check new candidates in single
brains (`spim_visibility.py`) before adopting them.
