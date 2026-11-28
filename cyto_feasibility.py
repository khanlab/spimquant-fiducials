#!/usr/bin/env python
"""Full-resolution nuclear-stain crops at cytoarchitectonic targets, with the
registered atlas boundaries overlaid.

Targets come from the subject-space dseg (atlas warped to subject by SPIMquant):
  bfd    SSp barrel field, layer 4: coronal slab + tangential reslice (level 1)
  mop    MOp / SSp border: coronal slab (L4 appears in SSp, absent in MOp)
  dg     dorsal dentate gyrus: coronal slab (DG, CA fields)

usage: cyto_feasibility.py ims dseg_level5 dseg_tsv out_prefix [--hemi L] [--channel 2]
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

ap = argparse.ArgumentParser()
ap.add_argument("ims")
ap.add_argument("dseg")
ap.add_argument("tsv")
ap.add_argument("out")
ap.add_argument("--hemi", default="L")
ap.add_argument("--channel", type=int, default=2)
ap.add_argument("--dseg-level", type=int, default=5)
ap.add_argument("--width-mm", type=float, default=2.0)
ap.add_argument("--slab-um", type=float, default=16)
ap.add_argument("--tan-offsets", type=float, nargs="+", default=[-60, 0, 60],
                help="tangential plane offsets along the L4 normal (um)")
ap.add_argument("--tan-slab-um", type=float, default=16)
ap.add_argument("--tan-smooth-um", type=float, default=0,
                help="Gaussian smoothing of the tangential image (cell-density view)")
ap.add_argument("--tan-overlay", action=argparse.BooleanOptionalAction, default=True)
ap.add_argument("--only-tangential", action="store_true")
a = ap.parse_args()

lab_im = nib.load(a.dseg)
lab = np.asarray(lab_im.dataobj).astype(np.int32)  # (x, y, z) RAI
t = pd.read_csv(a.tsv, sep="\t")
ab = dict(zip(t["index"], t["abbreviation"]))
f = h5py.File(a.ims, "r")


def ds(level):
    return f["DataSet"][f"ResolutionLevel {level}"]["TimePoint 0"][f"Channel {a.channel}"]["Data"]


px0 = np.array([1.625, 1.625, 2.75])  # um, (x, y, z)
scale = 2 ** a.dseg_level


def ids(pred):
    return [i for i, s in ab.items() if pred(s)]


def in_hemi(s):
    return s.endswith("-" + a.hemi)


def mask_of(pred):
    lut = np.zeros(lab.max() + 1, bool)
    sel = [i for i in ids(pred) if i <= lab.max()]
    lut[sel] = True
    return lut[lab]


def pick(m):
    """voxel of mask m nearest its centroid."""
    p = np.argwhere(m)
    c = p.mean(0)
    return p[np.argmin(((p - c) ** 2).sum(1))]


def to_l0(p):  # dseg voxel (x,y,z) -> level-0 voxel (x,y,z), voxel centres
    return ((np.asarray(p) + 0.5) * scale).astype(int)


def read_box(level, c0, half_um):
    """box (z,y,x) around level-0 centre c0=(x,y,z) at `level`; half_um per (x,y,z)."""
    d = ds(level)
    s = 2 ** level
    px = px0 * np.array([s, s, s])  # imaris downsamples z too (checked: 1952->992)
    c = np.asarray(c0) / s
    half = np.round(np.asarray(half_um) / px).astype(int)
    lo = np.maximum(np.round(c - half).astype(int), 0)
    hi = np.minimum(np.round(c + half).astype(int) + 1, np.array(d.shape[::-1]))
    arr = d[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]].astype(np.float32)
    return arr, lo, px  # arr (z,y,x); lo (x,y,z) at this level


def lab_slice_on_grid(lo, shape_zyx, px, level_px_um, plane_axis, plane_idx):
    """nearest-neighbour atlas labels sampled on a 2D grid of the crop."""
    lab_px = px0 * scale
    zz, yy, xx = [np.arange(n) for n in shape_zyx]
    if plane_axis == "y":  # coronal: (z, x)
        Z, X = np.meshgrid(zz, xx, indexing="ij")
        Y = np.full_like(Z, plane_idx)
    else:
        raise NotImplementedError
    phys = np.stack([(lo[0] + X) * px[0], (lo[1] + Y) * px[1], (lo[2] + Z) * px[2]], -1)
    v = np.floor(phys / lab_px).astype(int)
    v = np.clip(v, 0, np.array(lab.shape) - 1)
    return lab[v[..., 0], v[..., 1], v[..., 2]]


def norm(img):
    lo_, hi_ = np.percentile(img, [1, 99.7])
    return np.clip((img - lo_) / (hi_ - lo_ + 1e-6), 0, 1)


def coronal_panel(ax, name, c_l0, level=0, layer_ids=None):
    half = [a.width_mm * 500, a.slab_um / 2, a.width_mm * 500]
    arr, lo, px = read_box(level, c_l0, half)  # (z, y, x)
    img = arr.mean(1)  # mean over the thin y slab -> (z, x)
    labs = lab_slice_on_grid(lo, (arr.shape[0], 1, arr.shape[2]), px, None, "y",
                             arr.shape[1] // 2)
    ax.imshow(norm(img), cmap="gray", aspect=px[2] / px[0], interpolation="none")
    # atlas boundaries: all label edges (thin, cyan) + area edges (orange)
    edge = ndi.maximum_filter(labs, 3) != ndi.minimum_filter(labs, 3)
    area = np.vectorize(lambda i: area_key(ab.get(int(i), "")))(labs)
    _, area_codes = np.unique(area, return_inverse=True)
    area_codes = area_codes.reshape(area.shape)
    aedge = ndi.maximum_filter(area_codes, 3) != ndi.minimum_filter(area_codes, 3)
    ov = np.zeros(img.shape + (4,))
    ov[edge] = (0, 1, 1, 0.55)
    ov[aedge] = (1, 0.6, 0, 0.9)
    ax.imshow(ov, aspect=px[2] / px[0], interpolation="none")
    # label names at component centroids
    for i in np.unique(labs):
        if i == 0:
            continue
        m = labs == i
        if m.sum() < 400:
            continue
        cz, cx = np.argwhere(m).mean(0)
        ax.text(cx, cz, ab.get(int(i), "?").rsplit("-", 1)[0], color="yellow",
                fontsize=5, ha="center", va="center", alpha=0.85)
    ax.set_title(f"{name}  (coronal, level {level}: {px[0]:.2f}x{px[2]:.2f} um, "
                 f"{a.slab_um:.0f} um slab)", fontsize=8)
    ax.axis("off")
    # scale bar 200 um
    sb = 200 / px[0]
    ax.plot([10, 10 + sb], [img.shape[0] - 15] * 2, color="w", lw=2)
    ax.text(10, img.shape[0] - 25, "200 µm", color="w", fontsize=6)
    return img, labs


def area_key(s):
    """strip layer suffix: SSp-bfd4-L -> SSp-bfd ; DG-sg-L -> DG."""
    b = s.rsplit("-", 1)[0] if s.endswith(("-L", "-R")) else s
    import re
    b = re.sub(r"(1|2/3|4|5|6a|6b)$", "", b)
    if b.startswith("DG"):
        return "DG"
    return b


# ---------------- targets
m_bfd4 = mask_of(lambda s: s.startswith("SSp-bfd4") and in_hemi(s))
p_bfd = pick(m_bfd4)
m_mop = mask_of(lambda s: s.startswith("MOp") and in_hemi(s))
m_ssp = mask_of(lambda s: s.startswith("SSp-") and not s.startswith("SSp-bfd")
                and in_hemi(s))
border = m_mop & ndi.binary_dilation(m_ssp, iterations=1)
p_mop = pick(border)
m_dg = mask_of(lambda s: s.startswith("DG-sg") and in_hemi(s))
# dorsal DG: superior half (z axis is I in RAI -> smaller z = superior)
zc = np.argwhere(m_dg)[:, 2]
m_dgd = m_dg.copy()
m_dgd[:, :, int(np.median(zc)):] = False
p_dg = pick(m_dgd)
targets = [("SSp barrel field L4", p_bfd), ("MOp / SSp border", p_mop),
           ("dorsal dentate gyrus", p_dg)]
for n, p in targets:
    print(n, "dseg vox", p, "label", ab.get(int(lab[tuple(p)])), "level0", to_l0(p))

if not a.only_tangential:
    fig, axs = plt.subplots(1, 3, figsize=(21, 7.5))
    for ax, (n, p) in zip(axs, targets):
        coronal_panel(ax, n, to_l0(p), level=0)
    fig.tight_layout()
    fig.savefig(f"{a.out}_coronal.png", dpi=150)
    print(f"{a.out}_coronal.png")

# ---------------- barrel field tangential reslice (level 1)
# local cortical normal from PCA of nearby L4 voxels
near = np.argwhere(m_bfd4)
near = near[np.linalg.norm((near - p_bfd) * px0 * scale, axis=1) < 700]
phys = near * px0 * scale
w, V = np.linalg.eigh(np.cov((phys - phys.mean(0)).T))
nrm = V[:, 0]  # smallest variance = normal of the L4 sheet
u, v = V[:, 2], V[:, 1]
c_um = (p_bfd + 0.5) * px0 * scale
R = 900  # um half-extent of the box needed
arr, lo, px = read_box(1, to_l0(p_bfd), [R, R, R])  # (z,y,x) at level 1
step = 3.25
g = np.arange(-800, 800 + 1e-6, step)
U, Vv = np.meshgrid(g, g, indexing="ij")
nt = len(a.tan_offsets)
fig, axs = plt.subplots(1, nt, figsize=(6 * nt, 6.4))
axs = np.atleast_1d(axs)
hs = a.tan_slab_um / 2
for ax, off in zip(axs, a.tan_offsets):
    off = float(off)
    stack = []
    for dn in np.arange(-hs, hs + 0.1, step):
        P = c_um + U[..., None] * u + Vv[..., None] * v + (off + dn) * nrm
        idx = P / px - lo  # (x,y,z) in crop voxels
        stack.append(ndi.map_coordinates(arr, [idx[..., 2], idx[..., 1], idx[..., 0]],
                                         order=1, cval=np.nan))
    img = np.nanmean(stack, 0)
    if a.tan_smooth_um > 0:
        valid = np.isfinite(img)
        sm = ndi.gaussian_filter(np.nan_to_num(img), a.tan_smooth_um / step)
        wt = ndi.gaussian_filter(valid.astype(float), a.tan_smooth_um / step)
        img = np.where(valid, sm / np.maximum(wt, 1e-6), np.nan)
    ax.imshow(norm(np.nan_to_num(img, nan=np.nanmin(img))), cmap="gray",
              interpolation="none")
    # atlas labels on the plane
    Pc = c_um + U[..., None] * u + Vv[..., None] * v + off * nrm
    lv = np.clip(np.floor(Pc / (px0 * scale)).astype(int), 0, np.array(lab.shape) - 1)
    L = lab[lv[..., 0], lv[..., 1], lv[..., 2]]
    edge = ndi.maximum_filter(L, 3) != ndi.minimum_filter(L, 3)
    ov = np.zeros(L.shape + (4,))
    ov[edge] = (1, 0.6, 0, 0.8)
    if a.tan_overlay:
        ax.imshow(ov, interpolation="none")
    for i in (np.unique(L) if a.tan_overlay else []):
        mm = L == i
        if i and mm.sum() > 2000:
            cy, cx = np.argwhere(mm).mean(0)
            ax.text(cx, cy, ab.get(int(i), "?").rsplit("-", 1)[0], color="yellow",
                    fontsize=6, ha="center")
    ax.set_title(f"barrel field tangential, {off:+.0f} µm from atlas L4 centre "
                 f"(level 1, {a.tan_slab_um:.0f} µm slab"
                 f"{f', smooth {a.tan_smooth_um:.0f} µm' if a.tan_smooth_um else ''})",
                 fontsize=8)
    ax.axis("off")
    sb = 200 / step
    ax.plot([10, 10 + sb], [img.shape[0] - 15] * 2, color="w", lw=2)
fig.tight_layout()
fig.savefig(f"{a.out}_bfd_tangential.png", dpi=130)
print(f"{a.out}_bfd_tangential.png")
