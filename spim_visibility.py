#!/usr/bin/env python
"""Template vs subject at corresponding positions, for each landmark.

For a landmark at template point p, samples a 2 mm coronal / sagittal / axial
plane of the template around p, maps every pixel through SPIMquant's
DEFORMABLE warp (template -> subject) and samples the subject's full-resolution
image (pyramid level --level) at the mapped points. The two rows show the same
anatomy, so one can judge whether a landmark chosen on the template is visible
in the SPIM channel.

usage: spim_visibility.py table.tsv (x_mm,y_mm,z_mm,fid_id,fid_name) image.ims channel
         warp_from-subject_to-tpl.nii.gz subject_level-L.nii.gz L template.nii.gz out_prefix
"""
import argparse

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from make_protocol import Mapping

ap = argparse.ArgumentParser()
ap.add_argument("table")
ap.add_argument("ims")
ap.add_argument("channel", type=int)
ap.add_argument("warp")
ap.add_argument("sub_ref")
ap.add_argument("ref_level", type=int)
ap.add_argument("template")
ap.add_argument("out")
ap.add_argument("--level", type=int, default=2, help="subject pyramid level to sample")
ap.add_argument("--half-mm", type=float, default=1.0)
ap.add_argument("--px", type=int, default=160)
ap.add_argument("--per-page", type=int, default=14)
a = ap.parse_args()

df = pd.read_csv(a.table, sep="\t")
mp = Mapping(a.warp, a.sub_ref, a.ref_level)
ti = nib.load(a.template)
T = np.asarray(ti.dataobj, np.float32)
tlo, thi = np.percentile(T[T > 0], [1, 99.5])
Tinv = np.linalg.inv(ti.affine)
f = h5py.File(a.ims, "r")
ds = f["DataSet"][f"ResolutionLevel {a.level}"]["TimePoint 0"][f"Channel {a.channel}"]["Data"]
shape = np.array(ds.shape[::-1])  # x, y, z (padded storage)
fac = 2 ** a.level

g = np.linspace(-a.half_mm, a.half_mm, a.px)
U, V = np.meshgrid(g, g[::-1])  # rows top -> bottom = +v -> -v
# (right, up) per view in template RAS, as the landmark page: coronal L-R / I-S,
# sagittal P-A / I-S, axial L-R / P-A
VIEWS = [("cor", [1, 0, 0], [0, 0, 1]), ("sag", [0, 1, 0], [0, 0, 1]), ("ax", [1, 0, 0], [0, 1, 0])]


def planes(p):
    out = []
    for nm, u, v in VIEWS:
        pts = p + U[..., None] * np.array(u) + V[..., None] * np.array(v)
        out.append((nm, pts.reshape(-1, 3)))
    return out


rows = list(df.itertuples())
for page in range(0, len(rows), a.per_page):
    chunk = rows[page:page + a.per_page]
    fig, axs = plt.subplots(len(chunk), 6, figsize=(6 * 1.55, len(chunk) * 1.75), facecolor="black",
                            gridspec_kw=dict(wspace=0.03, hspace=0.3))
    axs = np.atleast_2d(axs)
    for r, row in enumerate(chunk):
        p = np.array([row.x_mm, row.y_mm, row.z_mm])
        pl = planes(p)
        # subject positions (level-L index) of all plane pixels, one block read
        allpts = np.concatenate([q for _, q in pl])
        sub_mm = mp.deform(allpts)
        idx0 = mp.mm_to_l0(sub_mm)  # level-0 index x, y, z
        idxL = (idx0 + 0.5) / fac - 0.5
        lo = np.maximum(np.floor(idxL.min(0)).astype(int) - 1, 0)
        hi = np.minimum(np.ceil(idxL.max(0)).astype(int) + 2, shape)
        if np.any(hi <= lo):
            continue
        blk = ds[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]].astype(np.float32)
        n = a.px * a.px
        for k, (nm, q) in enumerate(pl):
            tv = (Tinv @ np.c_[q, np.ones(len(q))].T)[:3]
            timg = ndi.map_coordinates(T, tv, order=1, cval=0).reshape(a.px, a.px)
            il = idxL[k * n:(k + 1) * n] - lo
            simg = ndi.map_coordinates(blk, [il[:, 2], il[:, 1], il[:, 0]], order=1, cval=np.nan).reshape(a.px, a.px)
            ax_t, ax_s = axs[r, k], axs[r, 3 + k]
            ax_t.imshow(timg, cmap="gray", vmin=tlo, vmax=thi)
            ok = np.isfinite(simg)
            slo, shi = np.percentile(simg[ok], [1, 99.5]) if ok.any() else (0, 1)
            ax_s.imshow(np.nan_to_num(simg, nan=slo), cmap="gray", vmin=slo, vmax=shi)
            for ax in (ax_t, ax_s):
                ax.plot(a.px / 2, a.px / 2, "+", color="lime", ms=8, mew=1.2)
                ax.axis("off")
            if r == 0:
                ax_t.set_title(f"template {nm}", color="w", fontsize=7)
                ax_s.set_title(f"subject {nm}", color="w", fontsize=7)
        axs[r, 0].text(-0.05, 0.5, f"{row.fid_id}\n{str(row.fid_name)[:26]}", color="#ff9f0a" if "fTRE" in str(row.fid_name) else "#34c759",
                       fontsize=6.5, ha="right", va="center", transform=axs[r, 0].transAxes)
    fig.savefig(f"{a.out}_{page // a.per_page:02d}.png", dpi=95, facecolor="black", bbox_inches="tight")
    plt.close(fig)
    print(f"{a.out}_{page // a.per_page:02d}.png")
