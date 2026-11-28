#!/usr/bin/env python
"""Compare landmark protocols in template space.

For every landmark of each protocol (template RAS mm):
  - localisation on the template: Foerstner 1-sigma radii (best of 50/100/200 um
    integration), tier (axes with radius <= 25 um: point / curve / surface / none)
  - ambiguity: highest secondary NCC peak of the local patch (look-alikes)
  - distance to saturated template voxels (artefact sheets of ABAv3)
  - atlas context: label at the point, major region, structures within 200 um
  - nearest landmark of the other protocol(s) (redundancy)
  - optional observed error per landmark (median over subjects, e.g. the
    imported fTRE placements scored through SPIMquant warps)

Writes <out>.tsv (one row per landmark), <out>_pairs.tsv (cross-protocol pairs
closer than --pair-um) and <out>_table.png (context.py-compatible columns, so
context.py can draw overviews and per-landmark sheets).

usage: compare_protocols.py --protocol NAME=path[:groups] ... --out prefix
"""
import argparse
import glob
import json

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from fiducial_candidates import (MAJOR, ambiguity, ancestors, build_label_maps, load_ontology,
                                 structure_tensor, tensor_at)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", action="append", required=True,
                    help="NAME=path.json[:group,group] (groups to keep; default all)")
    ap.add_argument("--anat", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--dseg", required=True)
    ap.add_argument("--dseg-tsv", required=True)
    ap.add_argument("--ontology", required=True)
    ap.add_argument("--observed", action="append", default=[],
                    help="NAME=glob of *_scores.tsv (score_placements.py) for that protocol")
    ap.add_argument("--pair-um", type=float, default=750)
    ap.add_argument("--context-um", type=float, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    im = nib.load(a.anat)
    aff = im.affine
    vox_um = abs(aff[0, 0]) * 1000
    raw = np.asarray(im.dataobj, np.float32)
    mask = np.asarray(nib.load(a.mask).dataobj) > 0
    lo, hi = np.percentile(raw[mask], [1, 99])
    img = np.clip((raw - lo) / (hi - lo), -0.2, 1.5).astype(np.float32)
    lab = np.asarray(nib.load(a.dseg).dataobj).astype(np.int32)
    parent = load_ontology(a.ontology)
    t, major, vis, hemi = build_label_maps(a.dseg_tsv, parent)
    names = dict(zip(t["index"], t["name"]))
    abbr = dict(zip(t["index"], t["abbreviation"]))
    sat_d = ndi.distance_transform_edt(raw < 250) * vox_um

    rows = []
    for spec in a.protocol:
        name, rest = spec.split("=", 1)
        path, _, groups = rest.partition(":")
        keep = set(groups.split(",")) if groups else None
        P = json.load(open(path))
        for l in P["landmarks"]:
            if keep and l["group"] not in keep:
                continue
            rows.append(dict(protocol=name, id=l["id"], name=l["name"], group=l["group"],
                             x_mm=l["template_mm"][0], y_mm=l["template_mm"][1], z_mm=l["template_mm"][2]))
    df = pd.DataFrame(rows)
    inv = np.linalg.inv(aff)
    vox = np.array([np.round(inv @ [r.x_mm, r.y_mm, r.z_mm, 1])[:3] for r in df.itertuples()]).astype(int)
    print(f"{len(df)} landmarks from {df.protocol.nunique()} protocols")

    # localisation: best of three integration scales
    gmag = None
    best = [None] * len(df)
    for si in [2, 4, 8]:
        C, g = structure_tensor(img, 1.0, si)
        if gmag is None:
            gmag = g
            s_n2 = float(np.percentile(gmag[mask], 20) ** 2) + 1e-12
        for n, p in enumerate(vox):
            w, V = np.linalg.eigh(tensor_at(C, p))
            radii = np.sqrt(s_n2 / np.maximum(w, 1e-12)) * vox_um
            if best[n] is None or radii[0] < best[n][0][0]:
                best[n] = (radii, V, si)
        del C
    rad = np.array([b[0] for b in best])
    df["r1_um"], df["r2_um"], df["r3_um"] = rad[:, 0], rad[:, 1], rad[:, 2]
    df["best_scale_um"] = [b[2] * vox_um for b in best]
    df["weak_axis_x"], df["weak_axis_y"], df["weak_axis_z"] = [np.array([b[1][k, 0] for b in best]) for k in range(3)]
    ncon = (rad <= 25).sum(1)
    df["tier"] = [{3: "point", 2: "curve", 1: "surface", 0: "none"}[k] for k in ncon]
    df["ambiguity"] = [ambiguity(img, p, 4, 12, 2) for p in vox]
    df["dist_saturated_um"] = [sat_d[tuple(p)] for p in vox]

    # atlas context
    rr = int(np.ceil(a.context_um / vox_um))
    zz, yy, xx = np.ogrid[-rr:rr + 1, -rr:rr + 1, -rr:rr + 1]
    ball = (zz ** 2 + yy ** 2 + xx ** 2) <= rr ** 2
    lab_at, region, near = [], [], []
    for p in vox:
        lid = int(lab[tuple(p)])
        lab_at.append(f"{abbr.get(lid, 'outside')} ({names.get(lid, 'outside')})")
        region.append(major.get(lid, "outside"))
        sl = tuple(slice(max(c - rr, 0), c + rr + 1) for c in p)
        sub = lab[sl]
        b = ball[tuple(slice(0, s) for s in sub.shape)]
        u, cnt = np.unique(sub[b], return_counts=True)
        order = np.argsort(-cnt)
        near.append("; ".join(f"{abbr.get(int(u[k]), '?').rsplit('-', 1)[0]} {100 * cnt[k] / b.sum():.0f}%"
                              for k in order[:5] if u[k] != 0))
    df["label"] = lab_at
    df["region"] = region
    df["context_200um"] = near
    df["hemi"] = ["mid" if abs(x) < 0.15 else ("L" if x < 0 else "R") for x in df.x_mm]

    # observed errors
    for spec in a.observed:
        name, g = spec.split("=", 1)
        sc = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(g))])
        med = sc.groupby("landmark").err_um.median()
        q90 = sc.groupby("landmark").err_um.quantile(0.9)
        m = df.protocol == name
        df.loc[m, "observed_median_um"] = df.loc[m, "id"].map(med)
        df.loc[m, "observed_q90_um"] = df.loc[m, "id"].map(q90)

    # nearest landmark in another protocol
    xyz = df[["x_mm", "y_mm", "z_mm"]].to_numpy() * 1000
    pairs = []
    for i, r in df.iterrows():
        other = df.index[df.protocol != r.protocol]
        if not len(other):
            continue
        d = np.linalg.norm(xyz[other] - xyz[i], axis=1)
        j = other[np.argmin(d)]
        df.loc[i, "nearest_other"] = f"{df.loc[j, 'protocol']}:{df.loc[j, 'id']}"
        df.loc[i, "nearest_other_um"] = d.min()
        if d.min() <= a.pair_um and r.protocol < df.loc[j, "protocol"]:
            pairs.append(dict(a=f"{r.protocol}:{r.id}", a_name=r["name"], b=f"{df.loc[j, 'protocol']}:{df.loc[j, 'id']}",
                              b_name=df.loc[j, "name"], dist_um=d.min(), a_label=r.label, b_label=df.loc[j, "label"]))
    df.to_csv(f"{a.out}.tsv", sep="\t", index=False, float_format="%.3g")
    pd.DataFrame(pairs).sort_values("dist_um").to_csv(f"{a.out}_pairs.tsv", sep="\t", index=False, float_format="%.0f")

    # context.py-compatible table
    ctx = df.copy()
    ctx.insert(0, "fid_id", [f"{'F' if p == df.protocol.iloc[0] else 'G'}{k + 1:02d}" for k, p in
                             zip(df.groupby("protocol").cumcount(), df.protocol)])
    ctx["fid_name"] = [f"{r.protocol}:{r.id}" for r in df.itertuples()]
    ctx["source"] = df.protocol
    ctx["desc"] = df["name"]
    ctx["label"] = [s.split(" ")[0] for s in df.label]
    ctx.to_csv(f"{a.out}_context.tsv", sep="\t", index=False, float_format="%.4g")
    print(f"-> {a.out}.tsv, {a.out}_pairs.tsv ({len(pairs)} pairs <= {a.pair_um:.0f} um), {a.out}_context.tsv")


if __name__ == "__main__":
    main()
