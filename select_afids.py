#!/usr/bin/env python
"""AFIDs-style selection from candidates.tsv: N midline points + M bilateral pairs.

Midline points and pairs are picked greedily by score, with a minimum
separation and a cap on how many come from one region, so the set covers the
brain like the human AFIDs protocol does (32 points: 10 midline + 11 pairs).

Writes <out>.tsv, <out>.fcsv (Slicer markups, RAS, AFIDs-style) and
<out>_mirror-check.tsv (asymmetry of each pair after mirroring = a rough
sanity check of the template's symmetry and of the pairing).
"""
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("candidates")
ap.add_argument("out")
ap.add_argument("--n-mid", type=int, default=10)
ap.add_argument("--n-pairs", type=int, default=10)
ap.add_argument("--min-sep-um", type=float, default=800)
ap.add_argument("--max-amb", type=float, default=0.7)
ap.add_argument("--max-amb-named", type=float, default=0.9,
                help="named landmarks have an anatomical definition, so allow more")
ap.add_argument("--max-per-region", type=int, default=3,
                help="max picks (midline points or pairs) per region")
ap.add_argument("--named-bonus", type=float, default=1.0)
ap.add_argument("--shape", type=int, nargs=3, default=[456, 528, 320],
                help="template grid shape, for the edge margin")
ap.add_argument("--edge-margin-um", type=float, default=750)
ap.add_argument("--vox-um", type=float, default=25)
ap.add_argument("--exclude", type=int, nargs="*", default=[],
                help="cand_ids rejected on review (artefacts etc.)")
ap.add_argument("--anat", default=None,
                help="template image; enables the saturation-artefact filter")
ap.add_argument("--sat-level", type=float, default=250,
                help="intensity treated as saturated (ABAv3 is uint8-ranged)")
ap.add_argument("--min-sat-dist-um", type=float, default=150,
                help="reject candidates this close to saturated voxels")
a = ap.parse_args()

c = pd.read_csv(a.candidates, sep="\t", index_col="cand_id")
thr = np.where(c.source == "named", a.max_amb_named, a.max_amb)
m = a.edge_margin_um / a.vox_um
ijk = c[["i", "j", "k"]].to_numpy()
edge_ok = ((ijk >= m) & (ijk < np.array(a.shape) - m)).all(1)
sat_ok = np.ones(len(c), bool)
if a.anat:
    # ABAv3 has clipped sheets (midline seam, frontal pole, OB junction,
    # posterior cerebellum) that point detectors latch onto
    import nibabel as nib
    from scipy import ndimage as ndi
    im = nib.load(a.anat)
    sat = np.asarray(im.dataobj) >= a.sat_level
    dist = ndi.distance_transform_edt(~sat) * a.vox_um
    vox = np.round((np.linalg.inv(im.affine) @ np.c_[
        c[["x_mm", "y_mm", "z_mm"]].to_numpy(), np.ones(len(c))].T)[:3]).astype(int)
    vox = np.clip(vox.T, 0, np.array(sat.shape) - 1)
    c["dist_saturated_um"] = dist[tuple(vox.T)]
    sat_ok = (c.dist_saturated_um >= a.min_sat_dist_um).to_numpy()
    print(f"saturation filter: {(~sat_ok).sum()} candidates within "
          f"{a.min_sat_dist_um:.0f} um of saturated voxels")
ok = ((c.tier == "point") & c.interior & (c.ambiguity.fillna(1) < thr)
      & edge_ok & sat_ok & ~c.index.isin(a.exclude))
c["struct"] = [l.rpartition("-")[0] or l for l in c.label]
used_struct = set()
c["sel_score"] = c.score + a.named_bonus * (c.source == "named")
xyz = c[["x_mm", "y_mm", "z_mm"]].to_numpy() * 1000  # um

chosen, per_region = [], {}


def far(ids):
    return all(np.linalg.norm(xyz[c.index.get_loc(i)] - xyz[c.index.get_loc(j)])
               >= a.min_sep_um for i in ids for j in chosen)


def region_ok(reg):
    return per_region.get(reg, 0) < a.max_per_region


# midline
mid = c[ok & (c.hemi == "mid")].sort_values("sel_score", ascending=False)
n = 0
for i, r in mid.iterrows():
    if n >= a.n_mid:
        break
    if region_ok(r.region) and r.struct not in used_struct and far([i]):
        used_struct.add(r.struct)
        chosen.append(i); per_region[r.region] = per_region.get(r.region, 0) + 1; n += 1
n_mid = n

# bilateral pairs (pick from the L side, partner must also be eligible)
left = c[ok & (c.hemi == "L") & (c.mirror_idx >= 0)].copy()
left = left[left.mirror_idx.isin(c.index[ok])]
left["pair_score"] = [min(r.sel_score, c.loc[r.mirror_idx, "sel_score"])
                      for _, r in left.iterrows()]
n = 0
for i, r in left.sort_values("pair_score", ascending=False).iterrows():
    if n >= a.n_pairs:
        break
    j = int(r.mirror_idx)
    if region_ok(r.region) and r.struct not in used_struct and far([i, j]):
        used_struct.add(r.struct)
        chosen += [i, j]; per_region[r.region] = per_region.get(r.region, 0) + 1; n += 1
n_pairs = n

f = c.loc[chosen].copy()


def name(r):
    if r.source == "named":
        return r.desc
    return f"{r.source} {r.region} {r.label.rpartition('-')[0] or r.label}"


f["fid_name"] = [name(r) for _, r in f.iterrows()]
f = f.sort_values(["hemi", "y_mm"], ascending=[True, False])  # L, R, mid; ant->post
# pairs share a number: midline first, then pairs (L before R)
order = list(f[f.hemi == "mid"].index)
for i in f[f.hemi == "L"].index:
    order += [i, int(c.loc[i, "mirror_idx"])]
f = f.loc[order]
f.insert(0, "fid_id", range(1, len(f) + 1))
f.to_csv(f"{a.out}.tsv", sep="\t", float_format="%.4g")

with open(f"{a.out}.fcsv", "w") as fh:
    fh.write("# Markups fiducial file version = 4.10\n# CoordinateSystem = 0\n"
             "# columns = id,x,y,z,ow,ox,oy,oz,vis,sel,lock,label,desc,associatedNodeID\n")
    for _, r in f.iterrows():
        desc = f"{r.fid_name} [{r.hemi}]".replace(",", ";")
        fh.write(f"vtkMRMLMarkupsFiducialNode_{r.fid_id},{r.x_mm:.4f},{r.y_mm:.4f},"
                 f"{r.z_mm:.4f},0,0,0,1,1,1,1,{r.fid_id},{desc},\n")

# mirror check
rows = []
for i in f[f.hemi == "L"].index:
    j = int(c.loc[i, "mirror_idx"])
    rows.append(dict(left=f.loc[i, "fid_id"], right=f.loc[j, "fid_id"],
                     mirror_dist_um=c.loc[i, "mirror_dist_um"]))
pd.DataFrame(rows).to_csv(f"{a.out}_mirror-check.tsv", sep="\t", index=False,
                          float_format="%.1f")

print(f"{n_mid} midline + {n_pairs} pairs = {len(f)} fiducials")
print(f[["fid_id", "hemi", "region", "source", "fid_name", "r1_um", "ambiguity",
         "best_scale_um"]].round(2).to_string(index=False))
