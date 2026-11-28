#!/usr/bin/env python
"""Score landmark placements (TSV from the mind-spim-qc landmark page).

Placements are in the subject's level-0 voxel grid. They are mapped to the
template with SPIMquant's DEFORMABLE warp (the registration under test) and
compared with the template-side definition of each landmark:

  point3d  3D error: |mapped placement - template point|  (registration error
           plus the rater's localisation error, FLE)
  hippo    in-plane error in the locked coronal plane (the component along the
  border   plane normal is dropped: the plane fixes it, not the anatomy)
           border also: distance to the atlas MOp/SSp layer-4 border in-plane
  barrel   no template reference (the atlas has no individual barrels):
           mapped template position, for dispersion across subjects; plus
           whether it falls in atlas SSp-bfd layer 4 (signed distance)
  probe    pia, layer 4 and white-matter clicks projected on the template
           probe line (template site + cortical normal), against the atlas
           layer depths along that line; relative layer-4 depth (0 = pia, 1 = WM)

With several raters/sessions, also the spread of repeated placements in the
subject (localisation reproducibility), per landmark.

Warp conventions as make_protocol.py; for points subject->template use
from-<tpl>_to-subject (it lives on the subject grid): template_mm =
subject_mm + (-ux, -uy, uz).
"""
import argparse
import json
import re

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

LAYER_RE = re.compile(r"^(?P<area>.+?)(?P<layer>1|2/3|4|5|6a|6b)-(?P<hemi>[LR])$")


def lps(u):
    return u * np.array([-1.0, -1.0, 1.0])


class Warp:
    def __init__(self, path):
        w = nib.load(path)
        self.W = np.asarray(w.dataobj, dtype=np.float32)[:, :, :, 0, :]
        self.A = w.affine

    def __call__(self, mm):
        mm = np.atleast_2d(mm)
        idx = (np.linalg.inv(self.A) @ np.c_[mm, np.ones(len(mm))].T)[:3]
        u = np.stack([ndi.map_coordinates(self.W[..., c], idx, order=1, mode="nearest") for c in range(3)], 1)
        return mm + lps(u)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--placements", nargs="+", required=True, help="TSV(s) from the landmark page")
    ap.add_argument("--warp-sub2tpl", required=True, help="from-<tpl>_to-subject xfm (subject grid)")
    ap.add_argument("--warp-tpl2sub", help="from-subject_to-<tpl> xfm, for the round-trip check")
    ap.add_argument("--sub-ref", required=True, help="subject-space level-L nifti (as for make_protocol)")
    ap.add_argument("--level", type=int, default=5)
    ap.add_argument("--tpl-dseg", required=True)
    ap.add_argument("--tpl-dseg-tsv", required=True)
    ap.add_argument("--out", required=True, help="output prefix")
    a = ap.parse_args()

    P = json.load(open(a.protocol))
    lms = {l["id"]: l for l in P["landmarks"]}
    ref = nib.load(a.sub_ref)
    A = ref.affine
    scale = 2 ** a.level

    def l0_to_mm(p0):
        v = (np.asarray(p0, float) - (scale - 1) / 2) / scale
        return (A @ np.c_[v, np.ones(len(v))].T)[:3].T

    s2t = Warp(a.warp_sub2tpl)
    if a.warp_tpl2sub:
        t2s = Warp(a.warp_tpl2sub)
        tp = np.array([l["template_mm"] for l in P["landmarks"]])
        rt = s2t(t2s(tp))
        err = np.linalg.norm(rt - tp, axis=1) * 1000
        print(f"warp round trip template->subject->template: median {np.median(err):.1f} um, "
              f"max {err.max():.1f} um")

    tl = nib.load(a.tpl_dseg)
    T = np.asarray(tl.dataobj).astype(np.int32)
    taff = tl.affine
    tvox = abs(taff[0, 0]) * 1000
    tsv = pd.read_csv(a.tpl_dseg_tsv, sep="\t")
    ab = dict(zip(tsv["index"], tsv["abbreviation"]))
    LMAX = int(T.max())

    def mask_of(pred):
        lut = np.zeros(LMAX + 1, bool)
        lut[[i for i, s in ab.items() if i <= LMAX and pred(s)]] = True
        return lut[T]

    def to_vox(mm):
        return (np.linalg.inv(taff) @ np.r_[mm, 1])[:3]

    def label_at(mm):
        v = np.round(to_vox(mm)).astype(int)
        if np.any(v < 0) or np.any(v >= T.shape):
            return 0
        return int(T[tuple(v)])

    layer_of = {}
    for i, s in ab.items():
        m = LAYER_RE.match(s)
        if m:
            layer_of[i] = m["layer"]
    cortex = mask_of(lambda s: LAYER_RE.match(s) is not None)

    df = pd.concat([pd.read_csv(f, sep="\t", dtype={"session": str}) for f in a.placements], ignore_index=True)
    df = df[df.status == "placed"].copy()
    pos = df[["x0", "y0", "z0"]].to_numpy(float)
    df[["sx_mm", "sy_mm", "sz_mm"]] = l0_to_mm(pos)
    df[["tx_mm", "ty_mm", "tz_mm"]] = s2t(df[["sx_mm", "sy_mm", "sz_mm"]].to_numpy())

    rows = []
    for (rater, ses, lid), g in df.groupby(["rater", "session", "landmark"]):
        l = lms.get(lid)
        if l is None:
            continue
        grp = l["group"]
        ref_mm = np.array(l["template_mm"])
        r = dict(rater=rater, session=ses, landmark=lid, group=grp, name=l["name"])
        clicks = {c: row for c, row in zip(g["click"], g[["tx_mm", "ty_mm", "tz_mm"]].to_numpy())}
        if grp == "point3d":
            d = (clicks["point"] - ref_mm) * 1000
            r.update(err_um=np.linalg.norm(d), dR_um=d[0], dA_um=d[1], dS_um=d[2])
        elif grp in ("hippo", "border"):
            n = np.array(l.get("plane_normal_tpl", [0, 1, 0]), float)
            d = (clicks["point"] - ref_mm) * 1000
            d_in = d - np.dot(d, n) * n
            r.update(err_um=np.linalg.norm(d_in), off_plane_um=np.dot(d, n),
                     dR_um=d_in[0], dA_um=d_in[1], dS_um=d_in[2])
            if grp == "border":
                hemi = l.get("hemi", "")
                mop = mask_of(lambda s: s.startswith("MOp") and s.endswith("-" + hemi))
                ssp4 = mask_of(lambda s: re.match(r"SSp-(?!bfd)[a-z]+4-" + hemi + "$", s) is not None)
                j = int(round(to_vox(clicks["point"])[1]))
                edge = ssp4[:, j, :] & ndi.binary_dilation(mop[:, j, :], iterations=2)
                pts = np.argwhere(edge)
                if len(pts):
                    v = to_vox(clicks["point"])
                    r["dist_atlas_border_um"] = np.min(np.hypot(pts[:, 0] - v[0], pts[:, 1] - v[2])) * tvox
        elif grp == "barrel":
            q = clicks["point"]
            r.update(tx_mm=q[0], ty_mm=q[1], tz_mm=q[2])
            hemi = l.get("hemi", "")
            bfd4 = mask_of(lambda s: s.startswith("SSp-bfd4") and s.endswith("-" + hemi))
            v = np.round(to_vox(q)).astype(int)
            inside = bool(bfd4[tuple(v)])
            # signed distance (positive inside), in a local window
            w = 40
            lo = np.maximum(v - w, 0)
            hi = np.minimum(v + w + 1, T.shape)
            sub = bfd4[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
            c = v - lo
            if inside:
                dd = ndi.distance_transform_edt(sub)[tuple(c)] * tvox
            else:
                dd = -ndi.distance_transform_edt(~sub)[tuple(c)] * tvox
            r.update(in_atlas_bfd4=inside, signed_dist_bfd4_um=dd)
        elif grp == "probe":
            n = np.array(l["normal_tpl"], float)
            n /= np.linalg.norm(n)
            site = ref_mm
            # atlas layer boundaries along the line (positive = towards pia)
            ts = np.arange(-2500, 2500, tvox / 2) / 1000
            labs = [label_at(site + t * n) for t in ts]
            inctx = np.array([lab in layer_of for lab in labs])
            lay = np.array([layer_of.get(lab, "") for lab in labs])
            # contiguous cortex run containing the site
            k0 = np.argmin(np.abs(ts))
            if inctx[k0]:
                k_hi = k0
                while k_hi + 1 < len(ts) and inctx[k_hi + 1]:
                    k_hi += 1
                k_lo = k0
                while k_lo - 1 >= 0 and inctx[k_lo - 1]:
                    k_lo -= 1
                atlas = dict(pia=ts[k_hi] * 1000, WM=ts[k_lo] * 1000)
                l4 = np.where(lay[k_lo:k_hi + 1] == "4")[0]
                atlas["L4"] = ts[k_lo + int(np.round(l4.mean()))] * 1000 if len(l4) else np.nan
                for c in ["pia", "L4", "WM"]:
                    if c in clicks:
                        t = np.dot(clicks[c] - site, n) * 1000
                        r[f"{c}_depth_um"] = t
                        r[f"{c}_atlas_um"] = atlas[c]
                        r[f"{c}_err_um"] = t - atlas[c]
                if all(c in clicks for c in ["pia", "L4", "WM"]):
                    th = r["pia_depth_um"] - r["WM_depth_um"]
                    r["thickness_um"] = th
                    r["L4_rel_depth"] = (r["pia_depth_um"] - r["L4_depth_um"]) / th
                    ath = atlas["pia"] - atlas["WM"]
                    r["atlas_thickness_um"] = ath
                    r["atlas_L4_rel_depth"] = (atlas["pia"] - atlas["L4"]) / ath if np.isfinite(atlas["L4"]) else np.nan
        rows.append(r)
    res = pd.DataFrame(rows)
    res.to_csv(f"{a.out}_scores.tsv", sep="\t", index=False, float_format="%.2f")

    # reproducibility across raters/sessions (subject space, um)
    rep = []
    for (lid, click), g in df.groupby(["landmark", "click"]):
        if len(g) < 2:
            continue
        p = g[["x_um", "y_um", "z_um"]].to_numpy(float)
        c = p.mean(0)
        rep.append(dict(landmark=lid, click=click, n=len(g),
                        rms_um=np.sqrt(((p - c) ** 2).sum(1).mean()),
                        sd_x_um=p[:, 0].std(ddof=1), sd_y_um=p[:, 1].std(ddof=1), sd_z_um=p[:, 2].std(ddof=1)))
    if rep:
        pd.DataFrame(rep).to_csv(f"{a.out}_reproducibility.tsv", sep="\t", index=False, float_format="%.2f")

    # summary
    print(f"{len(res)} scored placements -> {a.out}_scores.tsv")
    for grp, g in res.groupby("group"):
        cols = [c for c in ["err_um", "dist_atlas_border_um", "signed_dist_bfd4_um", "pia_err_um", "L4_err_um",
                            "WM_err_um", "L4_rel_depth", "atlas_L4_rel_depth"] if c in g and g[c].notna().any()]
        print(f"  {grp:8s} n={len(g):3d} " + "  ".join(f"{c} median {g[c].median():.1f}" for c in cols))
    if rep:
        print(f"reproducibility: {len(rep)} landmark clicks with repeats -> {a.out}_reproducibility.tsv")


if __name__ == "__main__":
    main()
