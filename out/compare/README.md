# fTRE (manual, 27) vs generated (point3d + hippo, 40) in ABAv3 space

Made with `compare_protocols.py`, `context.py` and `spim_visibility.py` (2026-11-28).

Files
- `fTRE_vs_generated.tsv`: per landmark: template localisation (Foerstner radii, tier),
  ambiguity, distance to saturated template voxels, atlas label / region / structures
  within 200 um, nearest landmark of the other set, and for fTRE the observed error
  (median and 90th percentile over the 6 ki3 brains, through the SPIMquant v0.9.0 warps;
  registration error plus placement error, placed at level 5).
- `fTRE_vs_generated_pairs.tsv`: cross-set pairs within 750 um (only 2).
- `both_overview.png`, `fTRE_*`, `generated_*`: whole-brain context (overview and per-point
  sheets with atlas outlines).
- `visibility_AS135M5_*.png`: template crops (left) next to the same anatomy in a ki3 brain
  (AS135M5, YoPro, level 2, mapped through the deformable warp). Visibility judgements
  below come from these pages: one brain, one rater (me), to be checked.

## Overlap

The sets barely overlap in space: fTRE covers the forebrain (ventricles, striatum,
hippocampus, thalamus, lateral surfaces), generated covers the midline, brainstem and
cerebellum. Neither covers the olfactory bulb or frontal cortex.

Redundant pairs: aqueduct (fTRE CA_lumen_center, generated P06, 843 um apart) and
cerebellar midline (fTRE cerebellum_midline_posterior on lobules IV-V, generated P10 on the
arbor vitae, 490 um apart). Conceptual overlap in the hippocampus: fTRE has the dorsal apex
and rostral tip, generated has dentate crest / tips / CA3 end / CA1-CA2 (about 1 mm apart).

## Proposed v1 (28 landmarks, no barrels, nothing invisible in the template)

| | landmark | from | tier | why |
|---|---|---|---|---|
| midline | anterior commissure crossing | gen P02 | point | classic, visible |
| | posterior commissure | gen P03 | point | visible at the aqueduct opening |
| | corpus callosum genu | fTRE | curve | visible; midline extreme |
| | third ventricle, dorsal centre | fTRE | point | visible, 107 um observed |
| | cerebral aqueduct lumen | fTRE (drop gen P06) | point | visible, 127 um observed |
| | interpeduncular nucleus | gen P04 | point | bright, compact |
| | fourth ventricle apex | gen P09 | point | visible |
| | cerebellar midline (arbor vitae) | gen P10 (drop fTRE F15) | point | less repetitive than the folium (ambiguity 0.3 vs 1.0) |
| pairs | hippocampus rostral tip | fTRE | point | visible, 110-173 um |
| | hippocampus dorsal apex | fTRE | curve | visible; an extreme point, flag |
| | lateral ventricle anteromedial | fTRE | point | visible; ventricle size varies |
| | lateral ventricle dorsomedial arc | fTRE | point | visible |
| | striatum dorsomedial (ventricle corner) | fTRE | curve | visible, best observed (88-107 um) |
| | lateral habenula | gen P13/P14 | point | visible next to the 3rd ventricle |
| | dentate gyrus crest | gen Hcrest | point | bright granule layer; locked plane |
| | end of CA3 in the hilus | gen HCA3-end | point | visible; locked plane |
| | midbrain lateral (brachium of IC) | fTRE | point | faint in SPIM: check |
| | cerebellum lateral (crus 1) | fTRE | point | surface extreme, 181-210 um: check |

Scrap (or later tiers)
- fTRE cortex_L/R_lateral, visualcortex_L/R_lateral: surface points, not localisable along
  the surface (tier surface, 67-88 um radii on the template), worst observed (236-408 um).
- fTRE striatum_L/R_ventrolateral: no visible feature in SPIM.
- fTRE thalamus_L/R_lateral (LGv): weak in SPIM.
- fTRE LV_dorsolateral: curve, and only the left one exists in the set.
- generated blobs without a nameable structure or not visible in SPIM: P01 (striatal
  midline, near the template seam), P05, P07, P08, P15/P16 (RSP), P17-P22 (pons, medulla;
  the ventral brainstem is poorly imaged in this brain), P11/P12 (anterodorsal nucleus:
  bright in the template, unclear in SPIM).
- generated deep cerebellar nuclei and cochlear nuclei (P23-P30): sharp in the template
  (white-matter contrast), not obvious in the nuclear stain at level 2; recheck at full
  resolution before discarding.
- generated hippocampal tips and CA1-CA2 transition: curves along the septotemporal axis.

Gaps for v1: olfactory bulb / frontal pole and cortex. Candidates to define by hand:
olfactory ventricle tip or the junction of the olfactory limb of the anterior commissure,
rostral tip of the corpus callosum (forceps minor), and a few cortical points tied to
structures (e.g. the rhinal fissure at a named level).
