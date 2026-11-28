#!/usr/bin/env python
"""Data-driven fiducial candidates for mouse-brain registration validation.

Candidate sources (all in template space):
  image     3D Foerstner/Rohr point-operator maxima on the template intensity
  junction  points where >=3 image-visible tissue classes meet (atlas labels
            collapsed to grey / individual fibre tracts / ventricles / outside,
            hemispheres merged), snapped to the nearest operator maximum
  named     geometric definitions on ABA labels (midline commissure extremes,
            small-structure centroids)

Every candidate is scored on the template image:
  - structure tensor -> localisation covariance ellipsoid (Foerstner):
        Sigma ~ s_n^2 * C^-1     (s_n = noise std of the gradient)
    reported as 1-sigma radii (um) along the 3 principal axes; the radii are
    *relative* (the template is a 1675-brain average, so its noise is low) and
    should be calibrated against rater placement variance.
  - tier: point (3 axes constrained) / curve (2) / surface (1)
  - ambiguity: max NCC of the local patch against shifted copies within a
    search radius (excluding the central peak) -- high = look-alike nearby
  - boundary visibility: per label-pair intensity contrast (atlas sources)

Outputs (in --out):
  candidates.tsv          all candidates + features
  fiducials.tsv           greedy-selected, spatially spread, bilateral-paired set
  fiducials.mrk.json      3D Slicer markups of the selected set
  boundary_visibility.tsv contrast for every adjacent pair of visible classes
  montage_*.png           orthogonal crops of the selected set
"""
import argparse
import time
_T0 = time.time()
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import match_template

# ---------------------------------------------------------------- ontology --

MAJOR = ["Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB",
         "P", "MY", "CB", "fiber tracts", "VS"]

# Fibre-tract nodes kept as separate visible classes (collapsed subtree).
TRACT_GROUPS = ["cc", "ac", "aco", "act", "int", "fxs", "fi", "df", "fx",
                "hc", "dhc", "vhc", "mtt", "fr", "sm", "pc", "och", "opt",
                "lot", "cpd", "scp", "mcp", "icp", "py", "ml", "VIIn",
                "gVIIn", "arb", "st", "em", "mfb", "cing", "alv", "ec",
                "fa", "ccb", "ccs", "ccg", "ccr", "fp"]
VENTRICLES = ["VL", "V3", "AQ", "V4", "c", "SEZ", "chpl"]


def load_ontology(path):
    g = json.load(open(path))["msg"][0]
    parent, nodes = {}, {}

    def walk(n, par):
        nodes[n["acronym"]] = n
        parent[n["acronym"]] = par
        for c in n["children"]:
            walk(c, n["acronym"])

    walk(g, None)
    return parent


def ancestors(acr, parent):
    out = []
    while acr is not None:
        out.append(acr)
        acr = parent.get(acr)
    return out


def build_label_maps(tsv, parent):
    """label index -> (major region, visible class name, hemisphere)."""
    t = pd.read_csv(tsv, sep="\t")
    major, vis, hemi = {}, {}, {}
    for idx, abbr in zip(t["index"], t["abbreviation"]):
        a, _, h = abbr.rpartition("-")
        if a == "":
            a, h = abbr, ""
        anc = ancestors(a, parent)
        major[idx] = next((m for m in MAJOR if m in anc), "other")
        hemi[idx] = h
        if "fiber tracts" in anc:
            # deepest listed tract group wins (e.g. ccg over cc)
            g = next((x for x in anc if x in TRACT_GROUPS), "fiber tracts")
            vis[idx] = "ft:" + g
        elif "VS" in anc:
            g = next((x for x in anc if x in VENTRICLES), "VS")
            vis[idx] = "vs:" + g
        elif "grey" in anc:
            vis[idx] = "grey"
        else:  # root, grooves, retina
            vis[idx] = "outside"
    vis[0] = "outside"
    major[0] = "outside"
    hemi[0] = ""
    return t, major, vis, hemi


# --------------------------------------------------------- image features --

def structure_tensor(img, sd, si):
    gs = [ndi.gaussian_filter(img, sd, order=o).astype(np.float32)
          for o in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]]
    C = {}
    for i in range(3):
        for j in range(i, 3):
            C[i, j] = ndi.gaussian_filter(gs[i] * gs[j], si).astype(np.float32)
    gmag = np.sqrt(gs[0] ** 2 + gs[1] ** 2 + gs[2] ** 2)
    return C, gmag


def tensor_at(C, p):
    M = np.empty((3, 3))
    for (i, j), v in C.items():
        M[i, j] = M[j, i] = v[tuple(p)]
    return M


def point_operator(C):
    """Rohr op3 = det(C)/trace(C) (large only if all 3 eigenvalues large)."""
    a, b, c = C[0, 0], C[1, 1], C[2, 2]
    d, e, f = C[0, 1], C[0, 2], C[1, 2]
    det = a * (b * c - f * f) - d * (d * c - f * e) + e * (d * f - b * e)
    tr = a + b + c + 1e-12
    return (det / tr).astype(np.float32)


def nms_peaks(op, mask, radius, thresh):
    mx = ndi.maximum_filter(op, size=2 * radius + 1)
    pk = (op == mx) & mask & (op > thresh)
    return np.argwhere(pk)


def ambiguity(img, p, r, R, excl):
    """Max NCC of the patch at p vs. shifts within R (excluding |shift|<excl)."""
    p = np.asarray(p)
    lo, hi = p - R - r, p + R + r + 1
    if np.any(lo < 0) or np.any(hi > img.shape):
        return np.nan
    region = img[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    patch = img[p[0] - r:p[0] + r + 1, p[1] - r:p[1] + r + 1,
                p[2] - r:p[2] + r + 1]
    if patch.std() < 1e-6:
        return 1.0
    ncc = match_template(region, patch)  # shape (2R+1)^3, centre = (R,R,R)
    # secondary peaks: local maxima of the NCC map away from the centre.  The
    # smooth fall-off of the central peak is not a local max, so this measures
    # genuine look-alikes rather than template smoothness.
    locmax = (ncc == ndi.maximum_filter(ncc, size=3))
    zz, yy, xx = np.ogrid[-R:R + 1, -R:R + 1, -R:R + 1]
    rr = np.sqrt(zz ** 2 + yy ** 2 + xx ** 2)
    sec = locmax & (rr >= excl) & (rr < R - 0.5)  # exclude box faces
    return float(ncc[sec].max()) if sec.any() else 0.0


# ---------------------------------------------------------------- main -----

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anat", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--dseg", required=True, help="seg-all dseg (same grid as anat)")
    ap.add_argument("--dseg-tsv", required=True)
    ap.add_argument("--ontology", required=True, help="Allen structure_graph 1 json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigma-d", type=float, default=1.0, help="derivative scale (vox)")
    ap.add_argument("--sigma-i", type=float, default=2.0, help="integration scale (vox)")
    ap.add_argument("--n-select", type=int, default=80)
    ap.add_argument("--min-sep-um", type=float, default=600)
    ap.add_argument("--max-ambiguity", type=float, default=0.7)
    ap.add_argument("--constrain-um", type=float, default=25.0,
                    help="an axis counts as constrained if its 1-sigma radius <= this")
    ap.add_argument("--scales", type=float, nargs="+", default=[2, 4, 8],
                    help="structure-tensor integration scales (vox); best is kept")
    ap.add_argument("--select-tiers", default="point",
                    help="comma list of tiers eligible for selection")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    im = nib.load(args.anat)
    aff = im.affine
    vox_um = float(np.abs(np.diag(aff)[:3]).mean() * 1000)
    img = np.asarray(im.dataobj, dtype=np.float32)
    mask = np.asarray(nib.load(args.mask).dataobj) > 0
    lab = np.asarray(nib.load(args.dseg).dataobj).astype(np.int32)
    assert lab.shape == img.shape == mask.shape
    LMAX = int(lab.max())
    # crop to brain bounding box (+margin) and shift the affine accordingly
    nz = np.argwhere(mask)
    b0 = np.maximum(nz.min(0) - 20, 0)
    b1 = np.minimum(nz.max(0) + 21, mask.shape)
    crop = tuple(slice(a, b) for a, b in zip(b0, b1))
    img, mask, lab = img[crop], mask[crop], lab[crop]
    aff = aff.copy()
    aff[:3, 3] = (aff @ np.r_[b0, 1])[:3]
    print(f"cropped to {img.shape}")

    # robust normalisation inside the brain
    lo_, hi_ = np.percentile(img[mask], [1, 99])
    img = np.clip((img - lo_) / (hi_ - lo_), -0.2, 1.5).astype(np.float32)

    parent = load_ontology(args.ontology)
    t, major, vis, hemi = build_label_maps(args.dseg_tsv, parent)

    # visible-class map (hemispheres merged)
    vnames = sorted(set(vis.values()))
    vid = {n: i for i, n in enumerate(vnames)}
    lut_vis = np.zeros(LMAX + 1, np.int16)
    lut_major = np.zeros(LMAX + 1, np.int16)
    mnames = MAJOR + ["outside", "other"]
    for idx in t["index"]:
        if idx <= LMAX:
            lut_vis[idx] = vid[vis[idx]]
            lut_major[idx] = mnames.index(major[idx])
    lut_vis[0] = vid["outside"]
    lut_major[0] = mnames.index("outside")
    vmap = lut_vis[lab]
    vmap[~mask & (lab == 0)] = vid["outside"]

    # midsagittal plane: mean x where -L and -R labels touch
    hl = np.zeros(LMAX + 1, np.int8)
    for idx in t["index"]:
        if idx <= LMAX:
            hl[idx] = {"L": 1, "R": 2}.get(hemi[idx], 0)
    hmap = hl[lab]
    touch = (hmap == 1) & (ndi.maximum_filter(hmap == 2, size=3))
    mid_x = float(np.argwhere(touch)[:, 0].mean())
    print(f"midline x = {mid_x:.2f} vox")

    # ---- structure tensor + point operator
    print(f"[{time.time()-_T0:.0f}s] structure tensor ...", flush=True)
    C, gmag = structure_tensor(img, args.sigma_d, args.sigma_i)
    op = point_operator(C)
    # noise std of gradient estimated from the flattest 20% of brain voxels
    s_n2 = float(np.percentile(gmag[mask], 20) ** 2) + 1e-12
    inner = ndi.binary_erosion(mask, iterations=2)
    surf = mask & ~ndi.binary_erosion(mask, iterations=4)

    # ---- source A: image maxima
    thr = np.percentile(op[mask], 95)
    pts_img = nms_peaks(op, mask, radius=4, thresh=thr)
    print(f"image peaks: {len(pts_img)}")

    # ---- source A2: scale-space blobs (scale-normalised LoG extrema)
    print(f"[{time.time()-_T0:.0f}s] blobs ...", flush=True)
    pts_blob, blob_sig = [], []
    inner3 = ndi.binary_erosion(mask, iterations=3)
    for sg in [1.5, 2.5, 4.0]:
        L = (-sg ** 2 * ndi.gaussian_laplace(img, sg)).astype(np.float32)
        for sign in (1, -1):  # bright and dark blobs
            Ls = sign * L
            thr_b = np.percentile(Ls[inner3], 99.5)
            pk = nms_peaks(Ls, inner3, radius=int(np.ceil(2 * sg)), thresh=thr_b)
            pts_blob.extend(pk)
            blob_sig.extend([sg * sign] * len(pk))
        del L
    print(f"blob peaks: {len(pts_blob)}")

    # ---- boundary visibility per visible-class pair
    print(f"[{time.time()-_T0:.0f}s] boundary visibility ...", flush=True)
    nb_max = ndi.maximum_filter(vmap, size=3)
    nb_min = ndi.minimum_filter(vmap, size=3)
    bnd = nb_max != nb_min
    pairs = {}
    smooth = ndi.gaussian_filter(img, 1.0)
    bidx = np.argwhere(bnd & (ndi.binary_dilation(mask, iterations=2)))
    a_, b_ = nb_min[bnd & ndi.binary_dilation(mask, iterations=2)], \
        nb_max[bnd & ndi.binary_dilation(mask, iterations=2)]
    # per-pair: median gradient magnitude on the boundary relative to noise,
    # and class-median intensity difference
    cls_med = ndi.median(smooth, vmap, index=np.arange(len(vnames)))
    cls_mad = ndi.median(np.abs(smooth - np.asarray(cls_med)[vmap]), vmap,
                         index=np.arange(len(vnames)))
    g_on_b = gmag[tuple(bidx.T)]
    df = pd.DataFrame({"a": a_, "b": b_, "g": g_on_b})
    rows = []
    for (a, b), grp in df.groupby(["a", "b"]):
        if len(grp) < 20:
            continue
        dmu = abs(cls_med[a] - cls_med[b])
        noise = np.sqrt(cls_mad[a] ** 2 + cls_mad[b] ** 2) * 1.4826 + 1e-6
        rows.append(dict(a=vnames[a], b=vnames[b], n_vox=len(grp),
                         grad_snr=float(grp.g.median() / np.sqrt(s_n2)),
                         contrast=float(dmu / noise)))
        pairs[(a, b)] = rows[-1]
    bv = pd.DataFrame(rows).sort_values("grad_snr", ascending=False)
    bv.to_csv(out / "boundary_visibility.tsv", sep="\t", index=False,
              float_format="%.3f")
    vis_ok = {k for k, v in pairs.items() if v["grad_snr"] > 2.0}

    # ---- source B: junctions of >=3 visible classes (on visible boundaries)
    print(f"[{time.time()-_T0:.0f}s] junctions ...", flush=True)
    # count distinct classes in 3x3x3 nbhd via one-hot dilation
    count = np.zeros(img.shape, np.int8)
    present = np.unique(vmap[ndi.binary_dilation(mask, iterations=2)])
    for v in present:
        count += ndi.binary_dilation(vmap == v, iterations=1).astype(np.int8)
    junc = (count >= 3) & ndi.binary_dilation(mask, iterations=1)
    # keep junction voxels whose local pairs are mostly visible
    jl, nj = ndi.label(junc, structure=np.ones((3, 3, 3)))
    pts_j = []
    jinfo = []
    for sl, k in zip(ndi.find_objects(jl), range(1, nj + 1)):
        comp = np.argwhere(jl[sl] == k) + np.array([s.start for s in sl])
        if len(comp) < 2:
            continue
        # classes around component
        box = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)
        cls = np.unique(vmap[box][ndi.binary_dilation(jl[box] == k)])
        cl_pairs = [(min(x, y), max(x, y)) for i, x in enumerate(cls)
                    for y in cls[i + 1:]]
        nvis = sum(p in vis_ok for p in cl_pairs)
        if nvis < 2:
            continue
        # candidate = voxel in component with max point operator
        p = comp[np.argmax(op[tuple(comp.T)])]
        pts_j.append(p)
        jinfo.append(dict(n_classes=len(cls),
                          classes="|".join(vnames[c] for c in cls),
                          n_visible_pairs=nvis, junction_len=len(comp)))
    print(f"junction candidates: {len(pts_j)}")

    # ---- source C: named geometric landmarks
    print(f"[{time.time()-_T0:.0f}s] named ...", flush=True)
    abbr2idx = {}
    for idx, ab in zip(t["index"], t["abbreviation"]):
        a = ab.rpartition("-")[0] or ab
        abbr2idx.setdefault(a, []).append(idx)

    anc_of = {i: set(ancestors(ab.rpartition("-")[0] or ab, parent))
              for i, ab in zip(t["index"], t["abbreviation"])}

    def subtree_mask(acr):
        acrs = acr if isinstance(acr, tuple) else (acr,)
        ids = [i for i in t["index"] if i <= LMAX and anc_of[i] & set(acrs)]
        lut = np.zeros(LMAX + 1, bool)
        lut[ids] = True
        return lut[lab]

    named = []
    mx = int(round(mid_x))
    for acr, label in [(("aco", "act"), "anterior commissure"), ("pc", "posterior commissure"),
                       ("cc", "corpus callosum"), ("dhc", "dorsal hippocampal commissure"),
                       ("vhc", "ventral hippocampal commissure"), ("och", "optic chiasm")]:
        m = subtree_mask(acr)
        sl = m[mx - 1:mx + 2].any(0)  # midsagittal slab (y,z)
        if sl.sum() < 3:
            print(f"  {label}: no midline crossing")
            continue
        yz = np.argwhere(sl)
        if acr == "cc":
            # genu = most anterior, splenium = most posterior, plus dorsal top
            for name, pt in [("genu (anterior extreme)", yz[yz[:, 0].argmax()]),
                             ("splenium (posterior extreme)", yz[yz[:, 0].argmin()]),
                             ("body (dorsal extreme)", yz[yz[:, 1].argmax()])]:
                named.append((np.array([mx, *pt]), f"cc midline {name}"))
        elif acr in (("aco", "act"), "pc", "och", "vhc"):
            c = yz.mean(0).round().astype(int)
            named.append((np.array([mx, *c]), f"{label} midline centroid"))
        else:
            for name, pt in [("anterior extreme", yz[yz[:, 0].argmax()]),
                             ("posterior extreme", yz[yz[:, 0].argmin()])]:
                named.append((np.array([mx, *pt]), f"{label} midline {name}"))
    for acr, label, bil in [("MH", "medial habenula", True), ("LH", "lateral habenula", True),
                            ("MM", "medial mammillary nucleus", False),
                            ("IPN", "interpeduncular nucleus", False),
                            ("gVIIn", "genu of facial nerve", True),
                            ("SCH", "suprachiasmatic nucleus", True),
                            ("AOB", "accessory olfactory bulb", True)]:
        m = subtree_mask(acr)
        if m.sum() == 0:
            continue
        if bil:
            for side, sel in [("L", np.arange(m.shape[0]) < mid_x),
                              ("R", np.arange(m.shape[0]) >= mid_x)]:
                mm = m & sel[:, None, None]
                if mm.sum():
                    c = np.array(ndi.center_of_mass(mm)).round().astype(int)
                    named.append((c, f"{label} centroid {side}"))
        else:
            c = np.array(ndi.center_of_mass(m)).round().astype(int)
            named.append((c, f"{label} centroid"))
    # brain-mask extremes (olfactory bulb tips, cerebellum, ventral pons)
    mpts = np.argwhere(mask)
    for name, ax, fn in [("anterior extreme of brain (olfactory bulb)", 1, np.argmax),
                         ("posterior extreme of brain (cerebellum)", 1, np.argmin),
                         ("dorsal extreme of brain", 2, np.argmax)]:
        named.append((mpts[fn(mpts[:, ax])], name))
    print(f"named: {len(named)}")

    # ---- assemble + features
    recs = []
    for p in pts_img:
        recs.append(dict(source="image", p=p, desc=""))
    for p, sg in zip(pts_blob, blob_sig):
        recs.append(dict(source="blob", p=p,
                         desc=f"{'bright' if sg > 0 else 'dark'} blob sigma={abs(sg) * vox_um:.0f}um"))
    for p, info in zip(pts_j, jinfo):
        recs.append(dict(source="junction", p=p, desc=info["classes"], **info))
    for p, d in named:
        recs.append(dict(source="named", p=p, desc=d))
    print(f"total candidates: {len(recs)}; computing features ...")

    # multi-scale localisation: tensor at each integration scale, keep the
    # scale with the smallest worst-axis radius (centroids of compact
    # structures need a window as large as the structure)
    del C
    pts_all = np.array([r["p"] for r in recs])
    best = [None] * len(recs)
    for si in args.scales:
        print(f"[{time.time()-_T0:.0f}s] tensor scale {si} ...", flush=True)
        Cs, _ = structure_tensor(img, args.sigma_d, si)
        for n, p in enumerate(pts_all):
            w, V = np.linalg.eigh(tensor_at(Cs, p))
            w = np.maximum(w, 1e-12)
            radii = np.sqrt(s_n2 / w) * vox_um
            if best[n] is None or radii[0] < best[n][0][0]:
                best[n] = (radii, V, si)
        del Cs

    r_patch, R_search = 4, 12
    rows = []
    for n, r in enumerate(recs):
        p = r.pop("p")
        radii, V, si = best[n]
        aniso = radii[0] / radii[2]
        n_con = int(sum(radii <= args.constrain_um))
        tier = {3: "point", 2: "curve", 1: "surface", 0: "none"}[n_con]
        amb = ambiguity(img, p, r_patch, R_search, excl=2)
        ras = (aff @ np.r_[p, 1])[:3]
        lid = int(lab[tuple(p)])
        rows.append(dict(
            **r, i=int(p[0]), j=int(p[1]), k=int(p[2]),
            x_mm=ras[0], y_mm=ras[1], z_mm=ras[2],
            hemi="mid" if abs(p[0] - mid_x) <= 2 else ("L" if p[0] < mid_x else "R"),
            region=mnames[lut_major[lid]] if lid <= LMAX else "?",
            label=t.set_index("index")["abbreviation"].get(lid, "outside"),
            op=float(op[tuple(p)]),
            r1_um=radii[0], r2_um=radii[1], r3_um=radii[2],
            weak_axis_x=V[0, 0], weak_axis_y=V[1, 0], weak_axis_z=V[2, 0],
            anisotropy=aniso, tier=tier, ambiguity=amb, best_scale_um=si * vox_um,
            on_surface=bool(surf[tuple(p)]), interior=bool(inner[tuple(p)]),
        ))
    cand = pd.DataFrame(rows)

    # bilateral pairing: mirror across mid_x, nearest same-source candidate
    P = cand[["i", "j", "k"]].to_numpy(float)
    Pm = P.copy()
    Pm[:, 0] = 2 * mid_x - Pm[:, 0]
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    d, nn = tree.query(Pm)
    cand["mirror_idx"] = np.where((d <= 3) & (cand.hemi != "mid"), nn, -1)
    cand["mirror_dist_um"] = d * vox_um

    # score: localisability (smaller worst radius better), unambiguous
    worst = cand.r1_um
    cand["score"] = (np.log(np.median(worst)) - np.log(worst)) \
        - 3 * np.clip(cand.ambiguity.fillna(1) - 0.5, 0, None) \
        + 0.5 * (cand.source != "image") - 1.0 * cand.on_surface
    cand.index.name = "cand_id"
    cand.to_csv(out / "candidates.tsv", sep="\t", float_format="%.4g")

    # ---- greedy selection with spatial spread + region balance
    tiers = args.select_tiers.split(",")
    ok = cand[cand.tier.isin(tiers) & (cand.ambiguity < args.max_ambiguity)
              & cand.interior].copy()
    print(f"eligible {tiers}, unambiguous, interior: {len(ok)} / {len(cand)}")
    print(pd.crosstab(cand.source, cand.tier))
    named_ok = cand[cand.source == "named"]
    sel = list(named_ok.index)  # always keep named (scored, flagged)
    minsep = args.min_sep_um / vox_um
    regions = [m for m in MAJOR if m in set(ok.region)]
    quota = {m: 0 for m in regions}
    order = ok.sort_values("score", ascending=False)
    chosen_xyz = [cand.loc[s, ["i", "j", "k"]].to_numpy(float) for s in sel]

    def far_enough(q):
        return all(np.linalg.norm(q - c) >= minsep for c in chosen_xyz)

    target = args.n_select
    per_region = max(2, target // max(len(regions), 1))
    for rnd in range(2):  # round 0 respects quotas, round 1 fills
        for cid, row in order.iterrows():
            if len(sel) >= target + len(named_ok):
                break
            if cid in sel or (rnd == 0 and quota.get(row.region, 99) >= per_region):
                continue
            q = row[["i", "j", "k"]].to_numpy(float)
            if not far_enough(q):
                continue
            mi = row.mirror_idx
            add = [cid]
            if row.hemi != "mid":
                if mi < 0 or mi not in ok.index:
                    continue  # require a usable bilateral partner
                add.append(mi)
            for a in add:
                sel.append(a)
                chosen_xyz.append(cand.loc[a, ["i", "j", "k"]].to_numpy(float))
                quota[cand.loc[a, "region"]] = quota.get(cand.loc[a, "region"], 0) + 1
    fid = cand.loc[sel].copy()
    fid["fid_name"] = [
        (r.desc if r.source == "named" else
         f"{r.source}-{r.region}-{r.label}-{r.hemi}") for _, r in fid.iterrows()]
    fid.insert(0, "fid_id", [f"F{n:03d}" for n in range(len(fid))])
    fid.to_csv(out / "fiducials.tsv", sep="\t", float_format="%.4g")
    print(f"selected {len(fid)} fiducials")
    print(fid.groupby(["source", "tier"]).size())
    print(fid.region.value_counts())

    # slicer markups
    mrk = {"@schema": "https://raw.githubusercontent.com/slicer/slicer/master/"
           "Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json#",
           "markups": [{"type": "Fiducial", "coordinateSystem": "RAS",
                        "coordinateUnits": "mm",
                        "controlPoints": [
                            {"id": r.fid_id, "label": r.fid_id,
                             "description": r.fid_name,
                             "position": [r.x_mm, r.y_mm, r.z_mm]}
                            for _, r in fid.iterrows()]}]}
    json.dump(mrk, open(out / "fiducials.mrk.json", "w"), indent=1)

    # ---- montage
    make_montage(img, fid, vox_um, out)


def make_montage(img, fid, vox_um, out, half=30, per_page=24):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    rows = list(fid.iterrows())
    for page in range(0, len(rows), per_page):
        chunk = rows[page:page + per_page]
        fig, axs = plt.subplots(len(chunk), 3, figsize=(7.5, 2.5 * len(chunk)))
        axs = np.atleast_2d(axs)
        for r_i, (_, r) in enumerate(chunk):
            p = np.array([r.i, r.j, r.k])
            v = np.array([r.weak_axis_x, r.weak_axis_y, r.weak_axis_z])
            for c_i, (ax_drop, nm) in enumerate([(2, "axial"), (0, "sagittal"), (1, "coronal")]):
                sl = [slice(max(q - half, 0), q + half + 1) for q in p]
                sl[ax_drop] = p[ax_drop]
                im2 = img[tuple(sl)]
                keep = [a for a in range(3) if a != ax_drop]
                ctr = [p[a] - sl[a].start for a in keep]
                ax = axs[r_i, c_i]
                ax.imshow(im2.T, origin="lower", cmap="gray", vmin=0, vmax=1.1)
                ax.plot(ctr[0], ctr[1], "+", color="lime", ms=10, mew=1.2)
                # weak-axis direction (2*r1) projected into this plane
                L = 2 * r.r1_um / vox_um
                ax.plot([ctr[0] - L * v[keep[0]], ctr[0] + L * v[keep[0]]],
                        [ctr[1] - L * v[keep[1]], ctr[1] + L * v[keep[1]]],
                        "-", color="orange", lw=1.2)
                ax.set_xticks([]); ax.set_yticks([])
                if c_i == 0:
                    ax.set_ylabel(f"{r.fid_id}\n{r.tier}", fontsize=7)
                if r_i == 0:
                    ax.set_title(nm, fontsize=8)
            axs[r_i, 1].set_xlabel(
                f"{r.fid_name[:60]}\nr=({r.r1_um:.0f},{r.r2_um:.0f},{r.r3_um:.0f})um "
                f"amb={r.ambiguity:.2f}", fontsize=6)
        fig.tight_layout()
        fig.savefig(out / f"montage_{page // per_page:02d}.png", dpi=90)
        plt.close(fig)


if __name__ == "__main__":
    main()
