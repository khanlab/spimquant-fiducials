#!/usr/bin/env python
"""Side-by-side crops of two co-registered templates at landmark candidates.

Rows: candidates; columns: image A coronal / sagittal / axial, then image B.
Field of view per candidate: half-width max(0.6 mm, 5 sigma) (sigma_um column),
so nuclei found at coarse scales are shown with their surroundings.

usage: joint_gallery.py table.tsv A.nii.gz B.nii.gz out_prefix [--query ...] [--per-page 16]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ap = argparse.ArgumentParser()
ap.add_argument("table")
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("out")
ap.add_argument("--query")
ap.add_argument("--per-page", type=int, default=16)
ap.add_argument("--names", default="ABAv3,YoPro99")
ap.add_argument("--px", type=int, default=150)
a = ap.parse_args()
na, nb = a.names.split(",")

df = pd.read_csv(a.table, sep="\t")
if a.query:
    df = df.query(a.query)
ia = nib.load(a.a)
A = np.asarray(ia.dataobj, np.float32)
B = np.asarray(nib.load(a.b).dataobj, np.float32)
inv = np.linalg.inv(ia.affine)
m = A > np.percentile(A, 30)
# log display for both (YoPro has a huge dynamic range)
def disp(X):
    v = np.log1p(np.maximum(X, 0) / np.percentile(X[m], 50))
    lo, hi = np.percentile(v[m], [1, 99.7])
    return np.clip((v - lo) / (hi - lo), 0, 1)
A, B = disp(A), disp(B)
VIEWS = [("cor", [1, 0, 0], [0, 0, 1]), ("sag", [0, 1, 0], [0, 0, 1]), ("ax", [1, 0, 0], [0, 1, 0])]

rows = list(df.itertuples())
for page in range(0, len(rows), a.per_page):
    chunk = rows[page:page + a.per_page]
    fig, axs = plt.subplots(len(chunk), 6, figsize=(6 * 1.5, len(chunk) * 1.68), facecolor="black",
                            gridspec_kw=dict(wspace=0.03, hspace=0.32))
    axs = np.atleast_2d(axs)
    for r, row in enumerate(chunk):
        half = max(0.6, 5 * row.sigma_um / 1000)
        g = np.linspace(-half, half, a.px)
        U, V = np.meshgrid(g, g[::-1])
        p = np.array([row.x_mm, row.y_mm, row.z_mm])
        for k, (nm, u, v) in enumerate(VIEWS):
            pts = p + U[..., None] * np.array(u) + V[..., None] * np.array(v)
            vx = (inv @ np.c_[pts.reshape(-1, 3), np.ones(a.px * a.px)].T)[:3]
            for c, X in ((k, A), (3 + k, B)):
                im = ndi.map_coordinates(X, vx, order=1, cval=0).reshape(a.px, a.px)
                ax = axs[r, c]
                # window per crop: the templates' dynamic ranges differ a lot by region
                lo, hi = np.percentile(im, [1, 99.5])
                ax.imshow(im, cmap="gray", vmin=lo, vmax=max(hi, lo + 1e-6))
                ax.plot(a.px / 2, a.px / 2, "+", color="lime", ms=8, mew=1.1)
                ax.axis("off")
                if r == 0:
                    ax.set_title(f"{na if c < 3 else nb} {nm}", color="w", fontsize=7)
        axs[r, 0].text(-0.05, 0.5, f"{row.cand} {row.hemi}\n{str(row.label)[:14]}\n{row.detector} {row.sigma_um:.0f}µm\n±{half:.1f} mm",
                       color="#ffcc00", fontsize=6, ha="right", va="center", transform=axs[r, 0].transAxes)
    fig.savefig(f"{a.out}_{page // a.per_page:02d}.png", dpi=95, facecolor="black", bbox_inches="tight")
    plt.close(fig)
    print(f"{a.out}_{page // a.per_page:02d}.png")
