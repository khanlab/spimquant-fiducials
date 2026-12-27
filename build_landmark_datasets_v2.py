#!/usr/bin/env python
"""Version 2 of the fTRE landmark datasets: derivatives/landmarks_fTRE-v2, made from landmarks_fTRE-v1.

- ki3 lightsheet: z corrected by half a level-5 voxel (35.2 um)
- sub-AS135M7 lightsheet: left/right names swapped
- four landmarks removed in all brains (and from the protocol)
- column placed_by: how each point was placed

v1 is only read. Refuses to write into an existing folder.

    python build_landmark_datasets_v2.py [--out-root DIR]   # DIR: write there instead (a test)
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np

from import_markups import write_fcsv, write_mrk

CURATOR, DATE = "AK", "2026-12-27"
K = Path("/nfs/trident3/lightsheet/prado/mouse_app_lecanemab_ki3_aggregated/derivatives")
M = Path("/nfs/trident3/lightsheet/prado/mouse_app_mapt_apoe/trident_rescans/derivatives")
RATER_FILES = Path("/nfs/khan/trainees/ideol3/fTRE")
DROP = {"cortex_L_lateral", "cortex_R_lateral", "cerebellum_L_lateral", "cerebellum_R_lateral"}
FLAG = "cerebellum_midline_posterior"
Z_SHIFT0 = -16  # level-0 voxels of 2.2 um = -35.2 um, half a level-5 voxel
SWAP = {"LH": "RH", "RH": "LH", "LV": "RV", "RV": "LV", "L": "R", "R": "L"}

FIXES = {
    "z": "ki3 lightsheet: z0 reduced by 16 voxels (35.2 um, half a level-5 voxel). The points were placed on images with "
         "35.2 um slices and converted in v1 as if placed on the 70.4 um level-5 image; the content of the two images is "
         "27-44 um (mean 35) apart in z, and 2-5 um in x and y.",
    "lr": "sub-AS135M7 lightsheet: left and right names swapped. They were placed when the image header said RAI; it is LAI. "
          "CC_genu (off the midline in the template) and LV_dorsolateral have no counterpart on the other side and were removed.",
    "drop": "Removed in all brains: " + ", ".join(sorted(DROP)) + ". The cortex points lie on a smooth surface that does not "
            "determine their height (320-340 um offset shared by all brains); the lateral cerebellum folia differ between brains.",
    "prov": "Column placed_by: 'manual', or 'automatic' for points that the rater's files describe as anatomy-based placement by "
            "Claude (mapt only). 'manual' means that the rater's file has no such note.",
}
KNOWN = [
    f"{FLAG} is kept, but needs review.",
    "The offset shared by all brains that remains is not removed: it was estimated from registrations.",
    "mapt: o25 (about 126 um in z) and o27 (about 74 um in x) are shifted relative to their registrations. The images agree to "
    "within 50 um, so this is not corrected.",
]


def swap(name):
    m = re.match(r"^(LH|RH|LV|RV)_(.*)$", name)
    if m:
        return f"{SWAP[m[1]]}_{m[2]}"
    return re.sub(r"_(L|R)_", lambda x: f"_{SWAP[x[1]]}_", name)


def automatic(sub):
    """Landmarks of a mapt brain that the rater's files say were placed by Claude."""
    out = set()
    for f in (RATER_FILES / f"sub-{sub}/lightsheet_v0.1.1-alpha/lightsheet landmarks").glob("*.mrk.json"):
        points = [p for m in json.loads(f.read_text())["markups"] for p in m["controlPoints"]]
        if any("(Claude)" in p.get("description", "") for p in points):
            out.add(re.sub(r"^SPIM_|\.mrk\.json$", "", f.name))
    return out


def protocol(src):
    raw = src.read_bytes()
    p = json.loads(raw)
    p["landmarks"] = [l for l in p["landmarks"] if l["id"] not in DROP]
    ids = {l["id"] for l in p["landmarks"]}
    for l in p["landmarks"]:
        if l["id"] == FLAG:
            l["definition"] += " Kept in revision 2, but needs review."
    p.update(revision=2, derived_from=dict(protocol=p["protocol"], revision=1, sha256=hashlib.sha256(raw).hexdigest()),
             changes=[dict(revision=2, date=f"{DATE}T00:00:00.000Z", author=CURATOR, note=FIXES["drop"],
                           edits=[f"removed {i}" for i in sorted(DROP)] + [f"definition of {FLAG}"])])
    return p, ids


def convert(tsv, out, ids, ki3):
    sub = re.search(r"sub-([A-Za-z0-9]+)", tsv.name)[1]
    micr = tsv.parent.name == "micr"
    fix_z, fix_lr = ki3 and micr, micr and sub == "AS135M7"
    side = json.loads(tsv.with_suffix(".json").read_text())
    with open(tsv) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    auto = automatic(sub) if micr and not ki3 else set()
    if fix_lr:
        have = {l for l in ids}
        rows = [r for r in rows if swap(r["landmark"]) in have and r["landmark"] != "CC_genu"]
    vox0 = side["VoxelSize0_um_xyz"]
    ref = nib.load(side["PlacedOn"]["reference_path"])
    f = 2 ** side["PlacedOn"]["level"]
    keep = []
    for r in rows:
        old = r["landmark"]
        if fix_lr:
            r["landmark"] = swap(old)
            r["name"] = r["landmark"].replace("_", " ")
            if r["landmark"] != old:
                r["note"] += f"; v1 name {old}"
        if r["landmark"] not in ids:
            continue
        if fix_z and r["z0"]:
            z = float(r["z0"]) + Z_SHIFT0
            r["z0"], r["z_um"] = f"{z:.2f}", f"{z * vox0[2]:.2f}"
        r["placed_by"] = "automatic" if old in auto else "manual"
        keep.append(r)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, list(keep[0]), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(keep)
    side["Description"] = "Anatomical landmarks (fTRE) placed in 3D Slicer, version 2."
    side["ProtocolRevision"] = 2
    side["DerivedFrom"] = f"landmarks_fTRE-v1/{tsv.relative_to(tsv.parents[len(out.relative_to(OUT[ki3]).parts) - 1])}"
    side["Curation"] = dict(By=CURATOR, Date=DATE, Changes=[FIXES[k] for k, on in (("z", fix_z), ("lr", fix_lr), ("drop", True), ("prov", True)) if on])
    side["placed_by"] = dict(Description="How the point was placed", Levels=dict(manual="no note of automatic placement in the rater's file", automatic="anatomy-based placement by Claude, according to the rater's file"))
    if fix_z:
        side["PlacedOn"]["note"] = "placed on an image with 35.2 um slices; the reference_path image has 70.4 um slices, and z was corrected in version 2"
    out.with_suffix(".json").write_text(json.dumps(side, indent=1))
    placed = [r for r in keep if r["status"] == "placed"]
    v = (np.array([[float(r[k]) for k in ("x0", "y0", "z0")] for r in placed]) - (f - 1) / 2) / f
    if (v < -0.5).any() or (v > np.array(ref.shape[:3]) - 0.5).any():
        raise SystemExit(f"{out}: point outside the image")
    ras = list(nib.affines.apply_affine(ref.affine, v))
    write_fcsv(str(out.with_suffix(".fcsv")), [r["landmark"] for r in placed], ras)
    write_mrk(str(out.with_suffix(".mrk.json")), [r["landmark"] for r in placed], ras)
    print(f"{out.name}: {len(placed)} points, {sum(r['placed_by'] == 'automatic' for r in placed)} automatic")


ap = argparse.ArgumentParser()
ap.add_argument("--out-root", type=Path)
a = ap.parse_args()
OUT = {ki3: (a.out_root / ("ki3" if ki3 else "mapt") if a.out_root else D) / "landmarks_fTRE-v2" for ki3, D in ((True, K), (False, M))}
for o in OUT.values():
    if o.exists():
        raise SystemExit(f"{o} exists")
for ki3, D in ((True, K), (False, M)):
    v1, o = D / "landmarks_fTRE-v1", OUT[ki3]
    src = next((v1 / "tpl-ABAv3").glob("*_landmarks.json"))
    proto, ids = protocol(src)
    (o / "tpl-ABAv3").mkdir(parents=True)
    (o / "tpl-ABAv3" / src.name).write_text(json.dumps(proto, indent=1))
    for tsv in sorted(v1.glob("sub-*/**/*_landmarks.tsv")):
        convert(tsv, o / tsv.relative_to(v1), ids, ki3)
    fixes = [FIXES[k] for k in (("z", "lr", "drop") if ki3 else ("drop", "prov"))]
    known = KNOWN[:2] if ki3 else KNOWN
    d = json.loads((v1 / "dataset_description.json").read_text())
    d.update(Name=f"Anatomical landmarks (fTRE, {len(ids)} points), version 2, for SPIMquant --landmarks_dir and mind-spim-qc", DatasetVersion="2",
             GeneratedBy=[dict(Name="spimquant-fiducials build_landmark_datasets_v2.py",
                               Description=f"landmarks_fTRE-v1, corrected and pruned by {CURATOR} on {DATE}. " + " ".join(fixes))] + d["GeneratedBy"],
             SourceDatasets=[{"URL": "../landmarks_fTRE-v1"}] + d["SourceDatasets"])
    (o / "dataset_description.json").write_text(json.dumps(d, indent=1))
    (o / "CHANGES").write_text(f"2 {DATE}\n" + "".join(f"  - {x}\n" for x in fixes) + "1 2026-12-03\n  - Converted from the 3D Slicer markups (manual_landmarks)\n")
    (o / "README.md").write_text(
        f"# fTRE landmarks, version 2\n\n{len(ids)} landmarks on ABAv3 and the scans of this dataset, placed in 3D Slicer (rater ideol3). "
        f"Version 1, corrected and pruned by {CURATOR} on {DATE}.\n\n## Changes from version 1\n\n" + "".join(f"- {x}\n" for x in fixes)
        + "\n## Known limits\n\n" + "".join(f"- {x}\n" for x in known)
        + "\n## Use\n\n- SPIMquant: `--landmarks_dir` with this folder (reads the `.tsv` files).\n"
          "- mind-spim-qc: load `tpl-ABAv3/*_landmarks.json` as the protocol. The `.mrk.json` and `.fcsv` files hold the same placements for "
          "3D Slicer, in RAS mm of the image named under `PlacedOn: reference_path` in the `.json`.\n")
    print(o)
