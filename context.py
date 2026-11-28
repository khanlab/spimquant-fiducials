#!/usr/bin/env python
"""Whole-brain context figures for a fiducial table.

  <out>_overview.png  all points on whole-brain views (glass-brain style:
                      slices at the midline / mid-depth, points projected),
                      numbered, coloured by source, L/R marked
  <out>_points.png    per point: whole-brain axial / sagittal / coronal slices
                      through the point + a 2 mm zoom, with the label region
                      outlined

usage: context.py anat.nii.gz dseg.nii.gz table.tsv out_prefix [--n 30]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ap = argparse.ArgumentParser()
ap.add_argument("anat")
ap.add_argument("dseg")
ap.add_argument("table")
ap.add_argument("out")
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--overview-only", action="store_true")
ap.add_argument("--zoom-mm", type=float, default=1.0)
ap.add_argument("--mid-x", type=int, default=226,
                help="label midline (vox); ABAv3 has a saturated seam at x=227-228")
ap.add_argument("--sag-offset-mm", type=float, default=0.15,
                help="overview sagittal slice offset from the midline (avoids the seam)")
a = ap.parse_args()

im = nib.load(a.anat)
img = np.asarray(im.dataobj, dtype=np.float32)
lab = np.asarray(nib.load(a.dseg).dataobj)
vox = float(abs(im.affine[0, 0]))
lo, hi = np.percentile(img[img > 0], [1, 99.5])
img = np.clip((img - lo) / (hi - lo), 0, 1)
inv = np.linalg.inv(im.affine)
nx, ny, nz = img.shape

df = pd.read_csv(a.table, sep="\t").head(a.n)
ijk = np.array([np.round(inv @ [r.x_mm, r.y_mm, r.z_mm, 1])[:3].astype(int)
                for _, r in df.iterrows()])
ids = df["fid_id"].astype(str).tolist() if "fid_id" in df else [str(i) for i in df.index]
COL = {"named": "#ff3b30", "blob": "#34c759", "image": "#0a84ff", "junction": "#ffcc00",
       "fTRE": "#ff9f0a", "generated": "#34c759",
       "strong": "#ff2d55", "joint": "#ff2d55", "nucleus-scale": "#00c7ff", "other": "#8e8e93"}
cols = [COL.get(s, "white") for s in df.source]
ext = dict(origin="lower", cmap="gray", vmin=0, vmax=1, interpolation="bilinear")

# RAS grid: i=x (L->R), j=y (P->A), k=z (I->S)
VIEWS = {  # name: (dropped axis, (h axis, v axis))
    "axial": (2, (0, 1)),
    "sagittal": (0, (1, 2)),
    "coronal": (1, (0, 2)),
}


def slab(drop, idx):
    sl = [slice(None)] * 3
    sl[drop] = idx
    return img[tuple(sl)].T


# ------------------------------------------------------------- overview ----
mid = a.mid_x - int(round(a.sag_offset_mm / vox))
fig = plt.figure(figsize=(17, 12.5), facecolor="black")
gs = fig.add_gridspec(2, 2, width_ratios=[ny, nx], height_ratios=[nz, ny],
                      wspace=0.02, hspace=0.04)
panels = [("sagittal", gs[0, 0], mid), ("coronal", gs[0, 1], None),
          ("axial", gs[1, 1], None)]
for name, g, idx in panels:
    drop, (h, v) = VIEWS[name]
    if idx is None:  # pick the slice holding most points
        idx = int(np.median(ijk[:, drop]))
    ax = fig.add_subplot(g)
    ax.imshow(slab(drop, idx), **ext)
    for n, p in enumerate(ijk):
        on = abs(p[drop] - idx) * vox <= 0.25
        minor = df.source.iloc[n] == "other"
        ax.scatter(p[h], p[v], s=6 if minor else (28 if on else 16), c=cols[n], edgecolors="none" if minor else "k",
                   linewidths=0.5, alpha=0.6 if minor else (1 if on else 0.8), zorder=2 if minor else 3)
        if not minor:
            ax.text(p[h] + 3, p[v] + 3, ids[n], color=cols[n], fontsize=6.5,
                    zorder=4, fontweight="bold")
    ax.set_title(f"{name} (slice {idx * vox:.1f} mm; all points projected)",
                 color="w", fontsize=9)
    ax.axis("off")
ax = fig.add_subplot(gs[1, 0])
ax.axis("off")
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=s)
                   for s, c in COL.items() if s in set(df.source)],
          loc="lower right", fontsize=11, facecolor="black", labelcolor="w",
          title="source", title_fontproperties={"size": 11})
ax.get_legend().get_title().set_color("w")
keep_tbl = (df.source != "other").to_numpy()
tbl = "\n".join(f"{i:>4} {h:<3} {str(nm)[:40]}" for i, h, nm, k in
                zip(ids, df.hemi, df.get("fid_name", df.get("desc", "")), keep_tbl) if k)
ax.text(0.02, 0.98, tbl, color="w", family="monospace", fontsize=6.2,
        va="top", transform=ax.transAxes)
fig.savefig(f"{a.out}_overview.png", dpi=130, facecolor="black", bbox_inches="tight")
plt.close(fig)

# ------------------------------------------------------------ per point ----
if a.overview_only:
    print(f"{a.out}_overview.png ({len(df)} points)")
    raise SystemExit
half = int(round(a.zoom_mm / vox))
pad = np.pad(img, half)
labpad = np.pad(lab, half)
W = [ny, nx, nx, 2 * half]
fig, axs = plt.subplots(len(df), 4, figsize=(15, 2.6 * len(df)),
                        gridspec_kw=dict(width_ratios=[ny / nz, nx / ny, nx / nz, 1],
                                         wspace=0.03, hspace=0.25),
                        facecolor="black")
axs = np.atleast_2d(axs)
for n, (p, (_, r)) in enumerate(zip(ijk, df.iterrows())):
    for c, name in enumerate(["sagittal", "axial", "coronal"]):
        drop, (h, v) = VIEWS[name]
        ax = axs[n, c]
        ax.imshow(slab(drop, p[drop]), **ext)
        lsl = [slice(None)] * 3
        lsl[drop] = p[drop]
        L = lab[tuple(lsl)].T
        ax.contour(L == lab[tuple(p)], levels=[0.5], colors=["#ff9f0a"],
                   linewidths=0.6)
        ax.add_patch(Rectangle((p[h] - half, p[v] - half), 2 * half, 2 * half,
                               fill=False, ec="cyan", lw=0.7))
        ax.plot(p[h], p[v], "o", ms=5, mfc="none", mec=cols[n], mew=1.5)
        ax.axis("off")
        if n == 0:
            ax.set_title(name, color="w", fontsize=9)
    # zoom: the view where the point is least constrained in-plane is the most
    # informative for raters -> show the plane containing the weak axis
    v_ = np.abs([r.weak_axis_x, r.weak_axis_y, r.weak_axis_z])
    drop = int(np.argmin(v_))  # plane that contains the weak axis most
    name = [k for k, (d, _) in VIEWS.items() if d == drop][0]
    _, (h, vv) = VIEWS[name]
    q = p + half
    sl = [slice(x - half, x + half + 1) for x in q]
    sl[drop] = q[drop]
    ax = axs[n, 3]
    ax.imshow(pad[tuple(sl)].T, **ext)
    ax.contour(labpad[tuple(sl)].T == lab[tuple(p)], levels=[0.5],
               colors=["#ff9f0a"], linewidths=0.6)
    ax.plot(half, half, "+", ms=10, mew=1.3, color=cols[n])
    ax.text(1, 2 * half - 2, f"{name} zoom 2mm", color="cyan", fontsize=6, va="top")
    ax.axis("off")
    nm = r.get("fid_name", r.desc)
    axs[n, 0].text(-0.02, 0.5, f"{ids[n]}  [{r.hemi}]\n{str(nm)[:30]}\n"
                   f"{r.label}\n{r.tier} r1={r.r1_um:.0f}µm",
                   color=cols[n], fontsize=7, ha="right", va="center",
                   transform=axs[n, 0].transAxes)
fig.savefig(f"{a.out}_points.png", dpi=100, facecolor="black", bbox_inches="tight")
print(f"{a.out}_overview.png  {a.out}_points.png  ({len(df)} points)")
