#!/usr/bin/env python
"""Gallery of fiducial candidates: axial / sagittal / coronal 2 mm crops.

usage: gallery.py anat.nii.gz table.tsv out_prefix [--query "pandas query"] [--n 24]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("anat")
ap.add_argument("table")
ap.add_argument("out")
ap.add_argument("--query", default=None)
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--half-mm", type=float, default=1.0)
ap.add_argument("--cols", type=int, default=4)
a = ap.parse_args()

im = nib.load(a.anat)
img = np.asarray(im.dataobj, dtype=np.float32)
vox = float(abs(im.affine[0, 0]))
lo, hi = np.percentile(img[img > 0], [1, 99.5])
img = np.clip((img - lo) / (hi - lo), 0, 1)
inv = np.linalg.inv(im.affine)

df = pd.read_csv(a.table, sep="\t")
if a.query:
    df = df.query(a.query)
df = df.head(a.n)
half = int(round(a.half_mm / vox))
pad = np.pad(img, half)

ncol = a.cols
nrow = int(np.ceil(len(df) / ncol))
fig, axs = plt.subplots(nrow, 3 * ncol, figsize=(3 * ncol * 1.6, nrow * 1.95),
                        gridspec_kw=dict(wspace=0.03, hspace=0.32))
axs = np.atleast_2d(axs)
for ax in axs.flat:
    ax.axis("off")
for n, (_, r) in enumerate(df.iterrows()):
    p = np.round(inv @ [r.x_mm, r.y_mm, r.z_mm, 1])[:3].astype(int) + half
    v = np.array([r.weak_axis_x, r.weak_axis_y, r.weak_axis_z])
    rr, cc = divmod(n, ncol)
    for k, (drop, nm) in enumerate([(2, "ax"), (0, "sag"), (1, "cor")]):
        sl = [slice(q - half, q + half + 1) for q in p]
        sl[drop] = p[drop]
        keep = [d for d in range(3) if d != drop]
        ax = axs[rr, 3 * cc + k]
        ax.imshow(pad[tuple(sl)].T, origin="lower", cmap="gray", vmin=0, vmax=1)
        ax.plot(half, half, "+", color="lime", ms=7, mew=1)
        L = max(2 * r.r1_um / 1000 / vox, 1.5)
        ax.plot([half - L * v[keep[0]], half + L * v[keep[0]]],
                [half - L * v[keep[1]], half + L * v[keep[1]]], color="orange", lw=1)
        ax.text(1, 2 * half - 2, nm, color="yellow", fontsize=5, va="top")
    name = r.get("fid_name", r.get("desc", "")) or f"{r.source}-{r.label}"
    fid = r.get("fid_id", r.name)
    axs[rr, 3 * cc + 1].set_title(
        f"{fid} {str(name)[:42]}\n{r.tier} r=({r.r1_um:.0f},{r.r2_um:.0f},{r.r3_um:.0f})µm "
        f"amb={r.ambiguity:.2f}", fontsize=5.5)
fig.savefig(f"{a.out}.png", dpi=110, bbox_inches="tight")
print(f"{a.out}.png", len(df))
