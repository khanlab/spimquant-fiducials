#!/usr/bin/env python
"""Template protocol of cerebellar folds, for correcting a template-to-ABAv3 warp.

The points are on the edge of the white matter (arbor vitae), which is visible both in
ABAv3 (dark in bright cortex) and in a nuclear stain (dark, lined by the bright granular
layer). The fissures themselves are hardly visible in ABAv3. In sagittal planes at the
midline and 2-2.5 mm to each side:
  base  bottom of the cortex under a named fissure, between two white-matter branches
  tip   outer end of the white-matter branch of a lobule (midline only)
They are suggested from the ABAv3 labels. Check and move them in mind-spim-qc
("Edit the protocol") before use.

    make_cerebellum_protocol.py --anat tpl-ABAv3_anat.nii.gz --dseg tpl-ABAv3_seg-all_dseg.nii.gz \
        --tsv tpl-ABAv3_seg-all_dseg.tsv --out protocols/template [--figure check.png]
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

MID = [("precentral", "Lobule II", "Lobule III"),
       ("preculminate", "Lobule III", "Lobules IV-V"),
       ("primary", "Lobules IV-V", "Declive (VI)"),
       ("posterior_superior", "Declive (VI)", "Folium-tuber vermis (VII)"),
       ("prepyramidal", "Folium-tuber vermis (VII)", "Pyramus (VIII)"),
       ("secondary", "Pyramus (VIII)", "Uvula (IX)"),
       ("posterolateral", "Uvula (IX)", "Nodulus (X)")]
LAT = [("primary", "Lobules IV-V", "Simple lobule"),
       ("posterior_superior", "Simple lobule", "Crus 1"),
       ("intercrural", "Crus 1", "Crus 2"),
       ("ansoparamedian", "Crus 2", "Paramedian lobule"),
       ("prepyramidal", "Paramedian lobule", "Copula pyramidis")]
MID_X, LAT_X = 0.075, {"primary": 2.0, "prepyramidal": 2.0}  # mm; other lateral points at 2.5
TIPS = [("III", "Lobule III"), ("IV_V", "Lobules IV-V"), ("VI", "Declive (VI)")]  # VIII and IX end at the edge of ABAv3
# kept out of the correction, to test it
CHECK = {"cb_M_base_preculminate", "cb_M_base_secondary", "cb_M_tip_III", "cb_L_base_intercrural", "cb_R_base_intercrural"}


COUNT = ("Count the lobules from the front before placing it (II lies next to the colliculus and fourth ventricle). "
         "Mark Absent if the lobule cannot be identified.")


def fundus(lab, inv, aff, ids, a, b, x):
    """(mm, gap um) deepest contact of lobules a and b in the sagittal plane x."""
    k = int(round((inv @ [x, 0, 0, 1])[0]))
    s = lab[k]
    side = "right" if x > 0 else "left"
    d = [ndi.distance_transform_edt(s != ids[f"{side} {n}"]) for n in (a, b, "arbor vitae")]
    touch = np.maximum(d[0], d[1])
    ok = touch <= max(2.0, touch.min() + 0.5)
    w = np.where(ok, d[2], np.inf)
    j, l = np.unravel_index(np.argmin(w), w.shape)
    return (aff @ [k, j, l, 1])[:3], touch.min() * 25, d[2][j, l] * 25


def tip(lab, inv, aff, ids, lobule, x):
    """(mm) end of the white-matter branch that reaches furthest into a lobule."""
    k = int(round((inv @ [x, 0, 0, 1])[0]))
    s, side = lab[k], "right" if x > 0 else "left"
    wm = s == ids[f"{side} arbor vitae"]
    parts, n = ndi.label(wm, np.ones((3, 3)))
    sizes = ndi.sum(wm, parts, range(1, n + 1))
    core = ndi.distance_transform_edt(parts == 1 + np.argmax(sizes))
    wm = np.isin(parts, 1 + np.flatnonzero(sizes >= 10))  # thin branches can be broken in the labels
    c = np.array(np.unravel_index(np.argmax(core), wm.shape))
    names = [f"{side} {v}" for v in {a for r in MID for a in r[1:]}]
    near = np.stack([ndi.distance_transform_edt(s != ids[v]) for v in names]).argmin(0)
    q = np.argwhere(wm & (near == names.index(f"{side} {lobule}")))
    j, l = q[np.argmax(np.linalg.norm(q - c, axis=1))]
    return (aff @ [k, j, l, 1])[:3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--anat", "--dseg", "--tsv", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--figure")
    args = ap.parse_args()
    from make_protocol import thumb
    img = nib.load(args.anat)
    an, aff = np.asarray(img.dataobj, np.float32), img.affine
    lab = np.asarray(nib.load(args.dseg).dataobj)
    ids = dict(pd.read_csv(args.tsv, sep="\t")[["name", "index"]].to_numpy())
    todo = [("M", f, a, b, MID_X) for f, a, b in MID]
    todo += [(h, f, a, b, s * LAT_X.get(f, 2.5)) for h, s in (("L", -1), ("R", 1)) for f, a, b in LAT]
    lms = []
    for hemi, f, a, b, x in todo:
        p, gap, wm = fundus(lab, np.linalg.inv(aff), aff, ids, a, b, x)
        i = f"cb_{hemi}_base_{f}"
        where = "in the midline plane" if hemi == "M" else f"in the sagittal plane {abs(x):g} mm to the {'left' if hemi == 'L' else 'right'} of the midline"
        print(f"{i:28s} {np.round(p, 3)}  lobules {gap:.0f} um apart, {wm:.0f} um from white matter")
        lms.append(dict(
            id=i, name=f"Base of the {f.replace('_', ' ')} fissure, {dict(M='midline', L='left', R='right')[hemi]}", group="point3d",
            hemi="" if hemi == "M" else hemi, use="check" if i in CHECK else "fit",
            definition=(f"Bottom of the cortex under the {f.replace('_', ' ')} fissure, between {a} and {b}, {where}: where the granular "
                        "layers of the two lobules join in a U, at the border with the white matter between their two white-matter branches. "
                        "ABAv3: the tip of the bright wedge pointing at the dark white matter. Nuclear stain: the outer (white-matter) side "
                        "of the bright U. " + COUNT),
            template_mm=[round(float(v), 4) for v in p], view=dict(kind="ortho"), clicks=["point"],
            reference_png=thumb(an, aff, p)))
    for t, lobule in TIPS:
        p = tip(lab, np.linalg.inv(aff), aff, ids, lobule, MID_X)
        i = f"cb_M_tip_{t}"
        print(f"{i:28s} {np.round(p, 3)}")
        lms.append(dict(
            id=i, name=f"Tip of the white matter of {lobule}, midline", group="point3d", hemi="", use="check" if i in CHECK else "fit",
            definition=(f"Outer end of the longest white-matter branch of {lobule}, in the midline plane. ABAv3: where the dark line "
                        "in the lobule ends. Nuclear stain: where the thin dark line between the two bright granular bands ends, "
                        "under the crown of the lobule. " + COUNT),
            template_mm=[round(float(v), 4) for v in p], view=dict(kind="ortho"), clicks=["point"], reference_png=thumb(an, aff, p)))
    out = Path(args.out) / "tpl-ABAv3_desc-cerebellumfolds_landmarks.json"
    out.write_text(json.dumps(dict(
        protocol="cerebellum-folds", version=2, revision=1, space="template", template="ABAv3",
        template_image=Path(args.anat).name, source=dict(kind="make_cerebellum_protocol.py", note="Suggested from ABAv3 lobule labels; to be checked by eye"),
        landmarks=lms), indent=1))
    print(out, len(lms))
    if args.figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        planes = sorted({round(l["template_mm"][0], 2) for l in lms})
        fig, ax = plt.subplots(2, len(planes), figsize=(5 * len(planes), 13))
        for c, x in enumerate(planes):
            k = int(round((x - aff[0, 3]) / aff[0, 0]))
            ext = [aff[1, 3], aff[1, 3] + .025 * an.shape[1], aff[2, 3], aff[2, 3] + .025 * an.shape[2]]
            for r in (0, 1):
                q = ax[r, c]
                q.imshow(an[k].T, cmap="gray", origin="lower", extent=ext, vmin=0, vmax=np.percentile(an[k][an[k] > 0], 99))
                if r:
                    u = np.unique(lab[k], return_inverse=True)[1].reshape(lab[k].shape)
                    q.contour(np.linspace(ext[0], ext[1], an.shape[1]), np.linspace(ext[2], ext[3], an.shape[2]), u.T, levels=np.arange(.5, u.max()), colors="orangered", linewidths=.4)
                for l in lms:
                    if abs(l["template_mm"][0] - x) < .02:
                        q.plot(*l["template_mm"][1:], "o", mfc="none", c="cyan" if l["use"] == "fit" else "yellow", ms=9, mew=2)
                        q.annotate(l["id"][5:].replace("base_", ""), l["template_mm"][1:], color="w", fontsize=8, xytext=(6, 6), textcoords="offset points")
                q.set_xlim(-7.8, -3.8); q.set_ylim(-1, 4.4); q.set_title(f"x = {x} mm"); q.axis("off")
        plt.tight_layout(); plt.savefig(args.figure, dpi=75)


if __name__ == "__main__":
    main()
