#!/usr/bin/env python
"""Landmarks salient in two co-registered templates, over several spatial scales.

Typical pair: ABAv3 (STPT autofluorescence average) and a SPIM cohort template
resampled into ABAv3 space (e.g. YoPro99). A point that stands out in both is
likely to be visible in the SPIM stain and well defined in the reference.

Per image: log intensity, histogram-equalised inside the brain (contrasts and
dynamic ranges differ a lot between the two). Detectors, per scale sigma:
  corner  Foerstner/Rohr point operator det(C)/tr(C) of the structure tensor,
          derivative sigma, integration 2 sigma; sigma = 25, 50, 100, 200 um
  blob    scale-normalised Laplacian of Gaussian extrema, bright and dark;
          sigma = 50, 100, 200, 300 um (blob radius about 1.7 sigma)
Coarse scales run on block-averaged copies (50 / 100 um) for speed.
Peaks (3D maxima, top 3 % inside the brain) found in BOTH images at the same
detector and scale, within max(50 um, sigma) of each other, are shared
candidates; candidates within 150 um across scales are merged (best kept).

Each candidate: scale, detector, sign, offset between the two peaks (local
misregistration of the templates), Foerstner radii in each image at the
candidate's scale (tier), ambiguity in each, distance to saturated ABAv3
voxels, atlas label and context, nearest landmark of a reference set.

usage: joint_saliency.py --a ABAv3.nii.gz --b YoPro99_in_ABAv3.nii.gz --mask ... --dseg ... --dseg-tsv ...
         --ontology ... [--reference compare.tsv] --out prefix
"""
import argparse

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from fiducial_candidates import MAJOR, ambiguity, build_label_maps, load_ontology, tensor_at


def equalise(img, mask):
    v = np.log1p(np.maximum(img, 0) / max(np.percentile(img[mask], 50), 1e-9))
    q = np.sort(v[mask])
    out = np.searchsorted(q, v).astype(np.float32) / len(q)
    out[~mask] = 0
    return out


def block(img, f):
    if f == 1:
        return img
    s = [n // f * f for n in img.shape]
    x = img[:s[0], :s[1], :s[2]]
    return x.reshape(s[0] // f, f, s[1] // f, f, s[2] // f, f).mean((1, 3, 5)).astype(np.float32)


def tensor(img, sd, si):
    g = [ndi.gaussian_filter(img, sd, order=o).astype(np.float32) * sd for o in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]]
    C = {(i, j): ndi.gaussian_filter(g[i] * g[j], si).astype(np.float32) for i in range(3) for j in range(i, 3)}
    return C


def point_op(C):
    a, b, c = C[0, 0], C[1, 1], C[2, 2]
    d, e, f = C[0, 1], C[0, 2], C[1, 2]
    det = a * (b * c - f * f) - d * (d * c - f * e) + e * (d * f - b * e)
    return (det / (a + b + c + 1e-12)).astype(np.float32)


def peaks(resp, mask, radius, pct):
    mx = ndi.maximum_filter(resp, size=2 * radius + 1)
    thr = np.percentile(resp[mask], pct)
    return np.argwhere((resp == mx) & mask & (resp > thr)), resp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--a-name", default="ABAv3")
    ap.add_argument("--b-name", default="YoPro99")
    ap.add_argument("--mask", required=True)
    ap.add_argument("--dseg", required=True)
    ap.add_argument("--dseg-tsv", required=True)
    ap.add_argument("--ontology", required=True)
    ap.add_argument("--reference", help="tsv with protocol,id,x_mm,y_mm,z_mm (e.g. compare_protocols output)")
    ap.add_argument("--pct", type=float, default=98, help="joint rank threshold (percentile in both)")
    ap.add_argument("--max-per-scale", type=int, default=400)
    ap.add_argument("--max-per-region", type=int, default=25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ia = nib.load(a.a)
    aff = ia.affine
    vox = abs(aff[0, 0]) * 1000  # um
    rawA = np.asarray(ia.dataobj, np.float32)
    rawB = np.asarray(nib.load(a.b).dataobj, np.float32)
    mask = np.asarray(nib.load(a.mask).dataobj) > 0
    inner = ndi.binary_erosion(mask, iterations=4)
    A = equalise(rawA, mask)
    B = equalise(rawB, mask)
    sat = ndi.distance_transform_edt(rawA < 250) * vox
    lab = np.asarray(nib.load(a.dseg).dataobj).astype(np.int32)
    parent = load_ontology(a.ontology)
    t, major, vis, hemi = build_label_maps(a.dseg_tsv, parent)
    rnames = MAJOR + ["outside", "other"]
    lut = np.zeros(lab.max() + 1, np.int16)
    for i in t["index"]:
        if i <= lab.max():
            lut[i] = rnames.index(major.get(i, "other"))
    regmap = lut[lab]

    rows = []
    specs = [("corner", s) for s in (25, 50, 100, 200)] + [("blob", s) for s in (50, 100, 200, 300)]
    for det, sig in specs:
        f = 1 if sig <= 50 else (2 if sig <= 100 else 4)
        Af, Bf, mf = block(A, f), block(B, f), block(inner.astype(np.float32), f) > 0.99
        s = sig / (vox * f)  # sigma in (downsampled) voxels
        # responses, rank-transformed inside the brain, then a joint map: high only
        # where BOTH images are salient within the tolerance (local max filter
        # allows for residual misregistration of the templates)
        tol = max(50.0, sig) / (vox * f)
        tr = max(1, int(round(tol)))
        resp = {}
        for nm, X in (("a", Af), ("b", Bf)):
            if det == "corner":
                R = point_op(tensor(X, s, 2 * s))
            else:
                R = np.abs(-s * s * ndi.gaussian_laplace(X, s)).astype(np.float32)
            q = np.sort(R[mf])
            U = np.zeros_like(R)
            U[mf] = np.searchsorted(q, R[mf]) / len(q)
            resp[nm] = (R, U)
        Ja = ndi.maximum_filter(resp["a"][1], size=2 * tr + 1)
        Jb = ndi.maximum_filter(resp["b"][1], size=2 * tr + 1)
        J = np.minimum(Ja, Jb)
        J[~mf] = 0
        nms = max(2, int(round(2 * s)))
        pk = np.argwhere((J == ndi.maximum_filter(J, size=2 * nms + 1)) & (J >= a.pct / 100))
        # strongest joint peaks first (ties broken by the weaker image's raw rank sum)
        jv = J[tuple(pk.T)] + 1e-3 * (resp["a"][1][tuple(pk.T)] + resp["b"][1][tuple(pk.T)])
        pk = pk[np.argsort(-jv)]
        # spread over the brain: at most max_per_region per major region and scale
        reg = regmap[tuple(np.clip(np.round(pk * f + (f - 1) / 2).astype(int), 0, np.array(regmap.shape) - 1).T)]
        cnt = {}
        sel = []
        for q, rg in zip(pk, reg):
            if cnt.get(rg, 0) < a.max_per_region:
                cnt[rg] = cnt.get(rg, 0) + 1
                sel.append(q)
        pk = np.array(sel[: a.max_per_scale]).reshape(-1, 3)
        n = 0
        for p in pk:
            # the peak of each image near the joint peak; offset = local misregistration
            lo = np.maximum(p - tr, 0)
            hi = np.minimum(p + tr + 1, np.array(J.shape))
            loc = []
            for nm in ("a", "b"):
                w = resp[nm][1][lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
                loc.append(lo + np.array(np.unravel_index(np.argmax(w), w.shape)))
            sign = lambda X, q: int(np.sign(-ndi.gaussian_laplace(X, s)[tuple(q)])) if det == "blob" else 0
            c = (loc[0] + loc[1]) / 2
            rows.append(dict(detector=det, sigma_um=sig,
                             sign_a=0, sign_b=0,
                             i=c[0] * f + (f - 1) / 2, j=c[1] * f + (f - 1) / 2, k=c[2] * f + (f - 1) / 2,
                             offset_um=float(np.linalg.norm(loc[0] - loc[1])) * vox * f,
                             score=float(J[tuple(p)]) + 1e-3 * float(resp["a"][1][tuple(p)] + resp["b"][1][tuple(p)])))
            n += 1
        print(f"{det:6s} sigma {sig:3d} um: {n} joint peaks (both in the top {100 - a.pct:.0f} % within {tol * vox * f:.0f} um)", flush=True)
    df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)

    # merge across scales and detectors: keep the best within 150 um
    from scipy.spatial import cKDTree
    P = df[["i", "j", "k"]].to_numpy() * vox
    tree = cKDTree(P)
    taken = np.zeros(len(df), bool)
    keep = []
    for n in range(len(df)):  # best first
        if taken[n]:
            continue
        keep.append(n)
        taken[tree.query_ball_point(P[n], 150)] = True
    df = df.loc[keep].reset_index(drop=True)
    print(f"{len(df)} shared candidates after merging")

    # features at each candidate's scale
    for nm, X in (("a", A), ("b", B)):
        r1 = np.full(len(df), np.nan)
        r3 = np.full(len(df), np.nan)
        amb = np.full(len(df), np.nan)
        for sig in sorted(df.sigma_um.unique()):
            sel = np.where(df.sigma_um == sig)[0]
            f = 1 if sig <= 50 else (2 if sig <= 100 else 4)  # as for detection
            Xf = block(X, f)
            mf = block(mask.astype(np.float32), f) > 0.5
            s = sig / (vox * f)
            C = tensor(Xf, s, 2 * s)
            noise = np.percentile(np.sqrt(C[0, 0] + C[1, 1] + C[2, 2])[mf], 20) ** 2 + 1e-12
            for n in sel:
                p = np.round((df.loc[n, ["i", "j", "k"]].to_numpy(float) - (f - 1) / 2) / f).astype(int)
                p = np.clip(p, 0, np.array(Xf.shape) - 1)
                w = np.linalg.eigvalsh(tensor_at(C, p))
                # radii in um; the tensor uses scale-normalised derivatives, so
                # compare within a scale rather than across scales
                rad = np.sqrt(noise / np.maximum(w, 1e-12)) * vox * f
                r1[n], r3[n] = rad[0], rad[2]
                rp = max(4, int(round(2 * s)))
                amb[n] = ambiguity(Xf, p, rp, 3 * rp, max(2, rp // 2))
            del C
        df[f"r1_{nm}_um"] = r1
        df[f"r3_{nm}_um"] = r3
        df[f"ambiguity_{nm}"] = amb
    df = df.rename(columns=lambda c: c.replace("_a_", f"_{a.a_name}_").replace("_b_", f"_{a.b_name}_")
                   .replace("ambiguity_a", f"ambiguity_{a.a_name}").replace("ambiguity_b", f"ambiguity_{a.b_name}"))

    # atlas context
    names = dict(zip(t["index"], t["name"]))
    abbr = dict(zip(t["index"], t["abbreviation"]))
    ijk = np.round(df[["i", "j", "k"]].to_numpy(float)).astype(int)
    mm = (aff @ np.c_[ijk, np.ones(len(ijk))].T)[:3].T
    df["x_mm"], df["y_mm"], df["z_mm"] = mm[:, 0], mm[:, 1], mm[:, 2]
    df["hemi"] = ["mid" if abs(x) < 0.15 else ("L" if x < 0 else "R") for x in mm[:, 0]]
    lids = [int(lab[tuple(p)]) for p in ijk]
    df["label"] = [abbr.get(l, "outside") for l in lids]
    df["label_name"] = [names.get(l, "outside") for l in lids]
    df["region"] = [major.get(l, "outside") for l in lids]
    rr = 8
    zz, yy, xx = np.ogrid[-rr:rr + 1, -rr:rr + 1, -rr:rr + 1]
    ball = (zz ** 2 + yy ** 2 + xx ** 2) <= rr ** 2
    ctx = []
    for p in ijk:
        sl = tuple(slice(max(c - rr, 0), c + rr + 1) for c in p)
        sub = lab[sl]
        bb = ball[tuple(slice(0, s) for s in sub.shape)]
        u, cnt = np.unique(sub[bb], return_counts=True)
        o = np.argsort(-cnt)
        ctx.append("; ".join(f"{abbr.get(int(u[q]), '?').rsplit('-', 1)[0]} {100 * cnt[q] / bb.sum():.0f}%" for q in o[:4] if u[q]))
    df["context_200um"] = ctx
    df["dist_saturated_um"] = [sat[tuple(p)] for p in ijk]
    if a.reference:
        ref = pd.read_csv(a.reference, sep="\t")
        R = ref[["x_mm", "y_mm", "z_mm"]].to_numpy() * 1000
        d = np.linalg.norm(mm[:, None, :] * 1000 - R[None], axis=2)
        k = d.argmin(1)
        df["nearest_ref"] = [f"{ref.protocol.iloc[q]}:{ref.id.iloc[q]}" for q in k]
        df["nearest_ref_um"] = d.min(1)
    tier = lambda r1: "point" if r1 <= 25 else ("good" if r1 <= 50 else "weak")
    df[f"tier_{a.a_name}"] = [tier(v) for v in df[f"r1_{a.a_name}_um"]]
    df[f"tier_{a.b_name}"] = [tier(v) for v in df[f"r1_{a.b_name}_um"]]
    df.insert(0, "cand", [f"S{n + 1:03d}" for n in range(len(df))])
    df.to_csv(f"{a.out}.tsv", sep="\t", index=False, float_format="%.3g")
    print(f"-> {a.out}.tsv")


if __name__ == "__main__":
    main()
