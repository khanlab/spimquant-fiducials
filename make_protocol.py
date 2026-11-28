#!/usr/bin/env python
"""Build a landmark-placement protocol (JSON) for one SPIMquant subject.

Landmarks are defined in template space (ABAv3) and mapped to the subject's
full-resolution voxel grid, for the placement page of mind-spim-qc.

Groups
  point3d   3D points (e.g. the AFIDs-style set from select_afids.py): free 3D click
  barrel    named barrels: flat view tangential to layer 4, depth slider
  hippo     dorsal hippocampus points in a locked coronal plane (2D)
  border    MOp/SSp border (where layer 4 ends), locked coronal plane (2D)
  probe     layer probes: locked plane containing the cortical normal; three
            clicks (pia, layer 4 centre, white-matter boundary)

Initial positions use an AFFINE fitted to the SPIMquant template->subject
warp, not the deformable warp itself, so raters are not anchored on the
registration under test. The deformable mapping is recomputed at scoring time.

Coordinates in the JSON
  position0   level-0 voxel index (x, y, z), x = fastest array axis; integer
              values are voxel centres
  vectors     unit vectors in the array's physical frame (x, y, z, in um), i.e.
              voxel axes scaled by the voxel size

Conventions checked on test_mind_4x/AS40F2: the from-subject_to-<tpl> warp
lives on the template grid and holds ITK (LPS) displacements: subject_mm =
template_mm + (-ux, -uy, uz). Label agreement 86 % at seg-all.
"""
import argparse
import base64
import io
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

LAYER_RE = re.compile(r"^(?P<area>.+?)(?P<layer>1|2/3|4|5|6a|6b)-(?P<hemi>[LR])$")
LAYER_DEPTH = {"1": 1.0, "2/3": 2.0, "4": 3.0, "5": 4.0, "6a": 5.0, "6b": 6.0}

# Posteromedial barrel subfield: rows A-E run dorsal to ventral, arcs are
# numbered from caudal (1) to rostral; straddlers (alpha-delta) sit caudal to
# arc 1 between rows. Definitions are a starting point for anatomist review.
BARRELS = ["C1", "C2", "C3", "D1", "D2", "E1", "B1", "beta"]
BARREL_DEF = ("Centre of barrel {b} in the posteromedial barrel subfield of layer 4. "
              "Rows A-E run dorsal to ventral and arcs are numbered from caudal (1) to "
              "rostral; the straddlers alpha-delta lie caudal to arc 1, between rows. "
              "Barrels are cell-sparse hollows ringed by dense walls. Use the depth "
              "slider to find the plane where the barrel pattern is sharpest, then "
              "click the centre of the hollow.")


def lps(u):
    return u * np.array([-1.0, -1.0, 1.0])


class Mapping:
    def __init__(self, warp_path, sub_ref_path, level):
        w = nib.load(warp_path)
        self.W = np.asarray(w.dataobj, dtype=np.float32)[:, :, :, 0, :]
        self.Wa = w.affine
        r = nib.load(sub_ref_path)
        self.A = r.affine
        self.scale = 2 ** level
        self.vox0_um = np.abs(np.diag(self.A)[:3]) * 1000 / self.scale  # x, y, z

    def deform(self, mm):
        mm = np.atleast_2d(mm)
        idx = (np.linalg.inv(self.Wa) @ np.c_[mm, np.ones(len(mm))].T)[:3]
        u = np.stack([ndi.map_coordinates(self.W[..., c], idx, order=1, mode="nearest")
                      for c in range(3)], 1)
        return mm + lps(u)

    def fit_affine(self, mask_mm, n=40000, seed=0):
        rng = np.random.default_rng(seed)
        pts = mask_mm[rng.choice(len(mask_mm), min(n, len(mask_mm)), replace=False)]
        dst = self.deform(pts)
        X = np.c_[pts, np.ones(len(pts))]
        M, *_ = np.linalg.lstsq(X, dst, rcond=None)
        self.M = np.eye(4)
        self.M[:3, :] = M.T
        res = np.linalg.norm(X @ M - dst, axis=1) * 1000
        return res

    def affine(self, mm):
        mm = np.atleast_2d(mm)
        return (self.M @ np.c_[mm, np.ones(len(mm))].T)[:3].T

    def mm_to_l0(self, mm):
        v = (np.linalg.inv(self.A) @ np.c_[np.atleast_2d(mm), np.ones(len(np.atleast_2d(mm)))].T)[:3].T
        return v * self.scale + (self.scale - 1) / 2

    def vec_tpl_to_phys(self, vec):
        """template direction -> unit vector in the subject array's physical frame."""
        w = self.M[:3, :3] @ np.asarray(vec, float)  # subject world mm
        v = np.linalg.inv(self.A[:3, :3]) @ w  # level-L voxel units
        phys = v * np.abs(np.diag(self.A)[:3]) * 1000
        return phys / np.linalg.norm(phys)


def thumb(img, aff, mm, half_mm=1.0, px=110):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    p = np.round((np.linalg.inv(aff) @ np.r_[mm, 1])[:3]).astype(int)
    vox = abs(aff[0, 0])
    h = int(round(half_mm / vox))
    pad = np.pad(img, h)
    q = p + h
    fig, axs = plt.subplots(1, 3, figsize=(3 * px / 100, px / 100), dpi=100)
    # same order and convention as the landmark page: coronal (L-R, I-S),
    # sagittal (P-A, I-S), axial (L-R, P-A)
    for ax, (drop, nm, edges) in zip(axs, [(1, "cor", "LRSI"), (0, "sag", "PASI"), (2, "ax", "LRAP")]):
        sl = [slice(c - h, c + h + 1) for c in q]
        sl[drop] = q[drop]
        ax.imshow(pad[tuple(sl)].T, origin="lower", cmap="gray", vmin=0, vmax=1)
        ax.plot(h, h, "+", color="lime", ms=8, mew=1.2)
        ax.text(2, 2 * h - 4, nm, color="yellow", fontsize=6, va="top")
        kw = dict(color="#5aa0ff", fontsize=6, fontweight="bold", ha="center", va="center")
        ax.text(3, h, edges[0], **kw)
        ax.text(2 * h - 3, h, edges[1], **kw)
        ax.text(h, 2 * h - 3, edges[2], **kw)
        ax.text(h, 3, edges[3], **kw)
        ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1, 0.02, 0)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tpl-anat", required=True)
    ap.add_argument("--tpl-mask", required=True)
    ap.add_argument("--tpl-dseg", required=True, help="seg-all dseg (template grid)")
    ap.add_argument("--tpl-dseg-tsv", required=True)
    ap.add_argument("--warp", required=False, help="from-subject_to-<tpl> xfm.nii.gz")
    ap.add_argument("--sub-ref", required=False,
                    help="any subject-space level-L nifti from SPIMquant (defines the grid)")
    ap.add_argument("--level", type=int, default=5, help="pyramid level of --sub-ref")
    ap.add_argument("--image-name", required=False, help="file name raters will open")
    ap.add_argument("--orientation", required=False, help="OrientationStringXYZ")
    ap.add_argument("--channel", type=int)
    ap.add_argument("--channel-name", default="")
    ap.add_argument("--points3d", help="tsv with x_mm,y_mm,z_mm,fid_id,fid_name (template RAS)")
    ap.add_argument("--groups", default="point3d,barrel,hippo,border,probe")
    ap.add_argument("--n-probes", type=int, default=20)
    ap.add_argument("--hippo-y-mm", type=float, nargs="+", default=[-2.2])
    ap.add_argument("--jitter-um", type=float, default=0,
                    help="random offset added to initial positions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--template-only", action="store_true",
                    help="write a template-space protocol: positions and view vectors in template "
                         "RAS; no subject needed (the landmark page aligns the template itself)")
    ap.add_argument("--id", default="spimquant-fiducials", help="protocol id")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.template_only and not (a.warp and a.sub_ref and a.image_name and a.orientation and a.channel is not None):
        ap.error("--warp, --sub-ref, --image-name, --orientation and --channel are needed unless --template-only")
    groups = a.groups.split(",")
    rng = np.random.default_rng(a.seed)

    ti = nib.load(a.tpl_anat)
    taff = ti.affine
    timg = np.asarray(ti.dataobj, np.float32)
    lo, hi = np.percentile(timg[timg > 0], [1, 99.5])
    timg = np.clip((timg - lo) / (hi - lo), 0, 1)
    tmask = np.asarray(nib.load(a.tpl_mask).dataobj) > 0
    tlab = np.asarray(nib.load(a.tpl_dseg).dataobj).astype(np.int32)
    t = pd.read_csv(a.tpl_dseg_tsv, sep="\t")
    ab = dict(zip(t["index"], t["abbreviation"]))
    LMAX = int(tlab.max())

    def v2mm(v):
        v = np.atleast_2d(v)
        return (taff @ np.c_[v, np.ones(len(v))].T)[:3].T

    def mm2v(mm):
        return (np.linalg.inv(taff) @ np.r_[mm, 1])[:3]

    def mask_of(pred):
        lut = np.zeros(LMAX + 1, bool)
        lut[[i for i, s in ab.items() if i <= LMAX and pred(s)]] = True
        return lut[tlab]

    if a.template_only:
        mp, res = None, np.array([0.0])
    else:
        mp = Mapping(a.warp, a.sub_ref, a.level)
        res = mp.fit_affine(v2mm(np.argwhere(tmask)))
        print(f"affine fit to warp: residual median {np.median(res):.0f} um, "
              f"95% {np.percentile(res, 95):.0f} um (initial positions are this far off "
              f"the deformable mapping)")

    lms = []

    def add(lid, name, group, mm, definition, view, clicks, extra=None):
        if a.template_only:
            lm = dict(id=lid, name=name, group=group, definition=definition,
                      template_mm=[round(float(x), 4) for x in mm], view=view, clicks=clicks,
                      reference_png=thumb(timg, taff, mm))
            if extra:
                lm.update(extra)
            lms.append(lm)
            return
        p_aff = mp.affine(mm)[0]
        pos0 = mp.mm_to_l0(p_aff)[0]
        if a.jitter_um > 0:
            d = rng.normal(size=3)
            pos0 = pos0 + d / np.linalg.norm(d) * a.jitter_um / mp.vox0_um
        lm = dict(id=lid, name=name, group=group, definition=definition,
                  position0=[round(float(x), 2) for x in pos0],
                  template_mm=[round(float(x), 4) for x in mm],
                  view=view, clicks=clicks,
                  reference_png=thumb(timg, taff, mm))
        if extra:
            lm.update(extra)
        lms.append(lm)

    def plane_view(kind, u_tpl, v_tpl, n_tpl=None, **kw):
        """screen right u, screen up v in template RAS (right-handed); n = u x v
        points towards the viewer unless given (then it must agree in sign).
        Each vector is mapped separately: cross products in the image's own
        frame would flip with left-handed orientations such as RAI."""
        u_t = np.asarray(u_tpl, float)
        u_t /= np.linalg.norm(u_t)
        v_t = np.asarray(v_tpl, float)
        v_t = v_t - np.dot(v_t, u_t) * u_t
        v_t /= np.linalg.norm(v_t)
        n_t = np.cross(u_t, v_t) if n_tpl is None else np.asarray(n_tpl, float)
        r = lambda a: [round(float(x), 5) for x in a]
        if a.template_only:
            n_t = n_t - np.dot(n_t, u_t) * u_t - np.dot(n_t, v_t) * v_t
            n_t /= np.linalg.norm(n_t)
            return dict(kind=kind, normal=r(n_t), u=r(u_t), v=r(v_t), **kw)
        u = mp.vec_tpl_to_phys(u_t)
        v = mp.vec_tpl_to_phys(v_t)
        v = v - np.dot(v, u) * u
        v /= np.linalg.norm(v)
        n = mp.vec_tpl_to_phys(n_t)
        n = n - np.dot(n, u) * u - np.dot(n, v) * v
        n /= np.linalg.norm(n)
        r = lambda a: [round(float(x), 5) for x in a]
        return dict(kind=kind, normal=r(n), u=r(u), v=r(v), **kw)

    # ---- layer depth field (template), for normals
    depth_lut = np.zeros(LMAX + 1, np.float32)
    area_of = {}
    for i, s in ab.items():
        m = LAYER_RE.match(s)
        if i <= LMAX and m:
            depth_lut[i] = LAYER_DEPTH[m["layer"]]
            area_of[i] = (m["area"], m["hemi"])
    dfield = depth_lut[tlab]
    ctx = dfield > 0
    # smooth inside cortex only (normalised convolution), 75 um
    w = ndi.gaussian_filter(ctx.astype(np.float32), 3)
    dsm = ndi.gaussian_filter(dfield, 3) / np.maximum(w, 1e-6)
    gz, gy, gx = None, None, None
    grads = np.gradient(dsm)  # along template voxel axes (RAS here)

    def cortical_normal(v):
        """unit template direction pointing to the pia (decreasing depth)."""
        g = np.array([ndi.map_coordinates(gr, v[:, None], order=1)[0] for gr in grads])
        g = -g / (np.linalg.norm(g) + 1e-9)
        return taff[:3, :3] @ g / np.linalg.norm(taff[:3, :3] @ g)

    sat = np.asarray(nib.load(a.tpl_anat).dataobj) >= 250
    sat_d = ndi.distance_transform_edt(~sat) * abs(taff[0, 0]) * 1000
    E = np.eye(3)

    # ---- point3d
    if "point3d" in groups and a.points3d:
        f = pd.read_csv(a.points3d, sep="\t")
        for _, r in f.iterrows():
            nm = str(r.get("fid_name", ""))
            hemi = r.get("hemi", "")
            definition = (f"{nm} ({hemi}). Data-driven fiducial: match the template "
                          f"thumbnail; click the same anatomical point in 3D.")
            add(f"P{int(r.fid_id):02d}", nm, "point3d", [r.x_mm, r.y_mm, r.z_mm],
                definition, dict(kind="ortho"), ["point"],
                extra=dict(hemi=str(hemi)))

    # ---- barrels
    if "barrel" in groups:
        for hemi in ["L", "R"]:
            m = mask_of(lambda s: s.startswith("SSp-bfd4") and s.endswith("-" + hemi))
            pv = np.argwhere(m)
            c = pv[np.argmin(((pv - pv.mean(0)) ** 2).sum(1))]
            mm = v2mm(c)[0]
            n = cortical_normal(c.astype(float))
            v_t = E[2] - np.dot(E[2], n) * n
            v_t /= np.linalg.norm(v_t)
            u_t = np.cross(v_t, n)
            view = plane_view("oblique", u_t, v_t, n_tpl=n, slab_um=40, smooth_um=12,
                              depth_range_um=[-300, 300], depth_um=0, locked=False)
            for b in BARRELS:
                add(f"B{b}-{hemi}", f"barrel {b} {hemi}", "barrel", mm,
                    BARREL_DEF.format(b=b), view, ["point"], extra=dict(hemi=hemi))

    # ---- hippocampus, locked coronal planes
    if "hippo" in groups:
        dg = mask_of(lambda s: s.startswith("DG-sg"))
        ca3 = mask_of(lambda s: s.startswith("CA3"))
        ca1 = mask_of(lambda s: s.startswith("CA1"))
        ca2 = mask_of(lambda s: s.startswith("CA2"))
        mid_x = mm2v([0, 0, 0])[0]
        for ymm in a.hippo_y_mm:
            j = int(round(mm2v([0, ymm, 0])[1]))
            for hemi, side in [("L", -1), ("R", 1)]:
                xs = np.arange(tlab.shape[0])
                hsel = (xs - mid_x) * side > 0
                d2 = dg[:, j, :] & hsel[:, None]
                if d2.sum() < 10:
                    continue
                pts = np.argwhere(d2)  # (i, k)
                lat = np.abs(pts[:, 0] - mid_x)
                crest = pts[np.argmin(lat)]
                kmid = np.median(pts[:, 1])
                up = pts[pts[:, 1] >= kmid]
                dn = pts[pts[:, 1] < kmid]
                tip_up = up[np.argmax(np.abs(up[:, 0] - mid_x))]
                tip_dn = dn[np.argmax(np.abs(dn[:, 0] - mid_x))]
                c3 = np.argwhere(ca3[:, j, :] & hsel[:, None])
                c3end = c3[np.argmin(((c3 - crest) ** 2).sum(1))] if len(c3) else crest
                c1 = np.argwhere(ca1[:, j, :] & hsel[:, None])
                c2 = np.argwhere(ca2[:, j, :] & hsel[:, None])
                if len(c1) and len(c2):
                    dd = ((c1[:, None, :] - c2[None, :, :]) ** 2).sum(-1)
                    a1, a2 = np.unravel_index(np.argmin(dd), dd.shape)
                    c12 = (c1[a1] + c2[a2]) / 2
                else:
                    c12 = None
                view = plane_view("plane", E[0], E[2], locked=True)
                defs = [
                    ("crest", crest, "Dentate gyrus crest: the apex where the upper "
                     "(suprapyramidal) and lower (infrapyramidal) blades of the granule "
                     "cell layer meet, on its medial side."),
                    ("tip-upper", tip_up, "Lateral tip of the upper (suprapyramidal) blade "
                     "of the dentate granule cell layer."),
                    ("tip-lower", tip_dn, "Lateral tip of the lower (infrapyramidal) blade "
                     "of the dentate granule cell layer."),
                    ("CA3-end", c3end, "End of the CA3 pyramidal cell layer inside the "
                     "hilus, between the two dentate blades."),
                ]
                if c12 is not None:
                    defs.append(("CA1-CA2", c12, "Transition from CA1 (thin, densely "
                                 "packed pyramidal layer) to CA2/CA3 (wider, looser layer) "
                                 "along the pyramidal cell layer."))
                for key, ik, text in defs:
                    v = np.array([ik[0], j, ik[1]], float)
                    add(f"H{key}-{hemi}{'' if len(a.hippo_y_mm) == 1 else f'@{ymm:g}'}",
                        f"hippocampus {key} {hemi}", "hippo", v2mm(v)[0],
                        text + f" Locked coronal plane (template y = {ymm:g} mm): click "
                        "in this plane only.", view, ["point"],
                        extra=dict(hemi=hemi, plane_normal_tpl=[0, 1, 0]))

    # ---- MOp / SSp border at three coronal levels
    if "border" in groups:
        for hemi, side in [("L", -1), ("R", 1)]:
            mop = mask_of(lambda s: s.startswith("MOp") and s.endswith("-" + hemi))
            ssp4 = mask_of(lambda s: re.match(r"SSp-(?!bfd)[a-z]+4-" + hemi + "$", s) is not None)
            touch = ssp4 & ndi.binary_dilation(mop, iterations=2)
            pts = np.argwhere(touch)
            if len(pts) < 10:
                continue
            js = np.quantile(pts[:, 1], [0.2, 0.5, 0.8]).round().astype(int)
            for n_, j in enumerate(js):
                sl = pts[np.abs(pts[:, 1] - j) <= 1]
                if not len(sl):
                    continue
                c = sl[np.argmin(((sl - sl.mean(0)) ** 2).sum(1))]
                ymm = v2mm(c)[0][1]
                view = plane_view("plane", E[0], E[2], locked=True)
                add(f"Bd{n_ + 1}-{hemi}", f"MOp/SSp border {n_ + 1} {hemi}", "border",
                    v2mm(c)[0],
                    "Medial end of layer 4 at the MOp/SSp border: follow the dense "
                    "granular layer 4 of somatosensory cortex medially and click where it "
                    "ends (MOp has no layer 4). Locked coronal plane "
                    f"(template y = {ymm:.2f} mm).", view, ["point"],
                    extra=dict(hemi=hemi, plane_normal_tpl=[0, 1, 0]))

    # ---- layer probes
    if "probe" in groups:
        cand = np.argwhere(ctx & (np.abs(dsm - 3.5) < 0.25) & (sat_d > 200))
        # spread: farthest-point sampling, alternate hemispheres
        mid_x = mm2v([0, 0, 0])[0]
        chosen = []
        for hemi, side in [("L", -1), ("R", 1)]:
            cc = cand[(cand[:, 0] - mid_x) * side > 3]
            sel = [cc[rng.integers(len(cc))]]
            dmin = np.linalg.norm(cc - sel[0], axis=1)
            for _ in range(a.n_probes // 2 - 1):
                k = int(np.argmax(dmin))
                sel.append(cc[k])
                dmin = np.minimum(dmin, np.linalg.norm(cc - cc[k], axis=1))
            chosen += [(hemi, s) for s in sel]
        for n_, (hemi, v) in enumerate(chosen):
            nrm = cortical_normal(v.astype(float))
            # screen up = towards the pia; screen right = the tangent closest to a
            # coronal plane, pointing right (or anterior if the normal is lateral)
            tang = np.cross(E[1], nrm)
            ref = E[0]
            if np.linalg.norm(tang) < 0.3:
                tang = np.cross(E[2], nrm)
                ref = E[1]
            tang /= np.linalg.norm(tang)
            if np.dot(tang, ref) < 0:
                tang = -tang
            lid = int(tlab[tuple(v)])
            area = area_of.get(lid, ("?", hemi))[0]
            view = plane_view("plane", tang, nrm, locked=True)
            add(f"Q{n_ + 1:02d}-{hemi}", f"layer probe {n_ + 1} ({area}, {hemi})", "probe",
                v2mm(v)[0],
                f"Layer probe in {area}. The view is a locked plane with the pia towards "
                "the top. Click, in order: (1) the pial surface, (2) the centre of the "
                "dense layer 4 band (mark absent if the cortex is agranular here), "
                "(3) the white-matter boundary below layer 6b. Stay close to the "
                "vertical line through the centre.", view, ["pia", "L4", "WM"],
                extra=dict(hemi=hemi, area=area,
                           normal_tpl=[round(float(x), 5) for x in nrm]))

    if a.template_only:
        proto = dict(protocol=a.id, version=2, space="template", template="ABAv3",
                     template_image=Path(a.tpl_anat).name, landmarks=lms)
        Path(a.out).write_text(json.dumps(proto))
        print(f"{len(lms)} landmarks -> {a.out} (template space)")
        print(pd.Series([l["group"] for l in lms]).value_counts().to_string())
        return
    proto = dict(
        protocol="spimquant-fiducials", version=1,
        image=dict(name=a.image_name, orientation=a.orientation, channel=a.channel,
                   channel_name=a.channel_name,
                   voxel_size0_um_xyz=[round(float(x), 4) for x in mp.vox0_um]),
        init=dict(method="affine fit of template->subject warp", jitter_um=a.jitter_um,
                  affine_residual_um_median=round(float(np.median(res)), 1),
                  warp=Path(a.warp).name, sub_ref=Path(a.sub_ref).name, level=a.level),
        landmarks=lms,
    )
    Path(a.out).write_text(json.dumps(proto))
    summ = pd.DataFrame([{k: l[k] for k in ["id", "group", "name"]} |
                         {"x0": l["position0"][0], "y0": l["position0"][1],
                          "z0": l["position0"][2]} for l in lms])
    summ.to_csv(Path(a.out).with_suffix(".tsv"), sep="\t", index=False)
    print(f"{len(lms)} landmarks -> {a.out} ({Path(a.out).stat().st_size / 1e6:.1f} MB)")
    print(summ.group.value_counts().to_string())


if __name__ == "__main__":
    main()
