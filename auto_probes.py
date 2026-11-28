#!/usr/bin/env python
"""Automatic layer probes: pia and layer 4 from the nuclear stain, no rater.

For each `probe` landmark of a protocol, samples the full-resolution image
along the probe line (the plane's screen-up vector = towards the pia), in a
strip 40 um wide and a slab 16 um thick, and finds
  pia  the tissue edge: first crossing of half the cortical intensity, coming
       from outside the brain
  L4   the densest band of nuclei: peak of the smoothed profile 150-650 um
       below the pia, kept only if it stands out (agranular cortex has none)
  WM   not detected (no reliable nuclear-density edge); left to raters

Writes placements in the landmark page's TSV format (rater "auto"), so
score_placements.py scores them like a rater's, and a figure per probe:
the plane around the line, the profile, and the detections.

usage: auto_probes.py protocol.json image.ims out_prefix [--level 1]
"""
import argparse
import json

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("protocol")
    ap.add_argument("ims")
    ap.add_argument("out")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--above-um", type=float, default=600, help="line start above the probe site")
    ap.add_argument("--below-um", type=float, default=1400)
    ap.add_argument("--min-prominence", type=float, default=0.3,
                    help="L4 peak height above the window ends, as a fraction of the cortical level")
    a = ap.parse_args()
    global args_min_prom
    args_min_prom = a.min_prominence

    P = json.load(open(a.protocol))
    ch = P["image"]["channel"]
    v0 = np.array(P["image"]["voxel_size0_um_xyz"], float)  # x, y, z
    f = h5py.File(a.ims, "r")
    lv = a.level
    d = f["DataSet"][f"ResolutionLevel {lv}"]["TimePoint 0"][f"Channel {ch}"]["Data"]
    d0 = f["DataSet"]["ResolutionLevel 0"]["TimePoint 0"][f"Channel {ch}"]["Data"]
    n0 = np.array(d0.shape[::-1], float)  # x, y, z
    nl = np.array(d.shape[::-1], float)
    vl = v0 * n0 / nl  # level voxel (um), x, y, z

    def phys_to_level(p):  # p (..., 3) physical um (x, y, z) -> level index (x, y, z)
        return (p / v0 + 0.5) * nl / n0 - 0.5

    probes = [l for l in P["landmarks"] if l["group"] == "probe"]
    rows = []
    figs = []
    step = float(min(vl))
    ts = np.arange(a.above_um, -a.below_um, -step)  # along v (towards pia = +)
    ks = np.arange(-40, 40.1, step)  # across, along u
    ds = np.arange(-8, 8.1, step)  # slab, along n
    for l in probes:
        c = np.array(l["position0"], float) * v0
        u = np.array(l["view"]["u"], float)
        v = np.array(l["view"]["v"], float)
        n = np.array(l["view"]["normal"], float)
        # plane image for the figure: 1.6 mm wide around the line
        W = np.arange(-800, 800.1, step)
        pts_line = (c + ts[:, None, None, None] * v + ks[None, :, None, None] * u
                    + ds[None, None, :, None] * n)
        pts_img = c + ts[:, None, None] * v + W[None, :, None] * u
        allp = np.concatenate([pts_line.reshape(-1, 3), pts_img.reshape(-1, 3)])
        idx = phys_to_level(allp)
        lo = np.maximum(np.floor(idx.min(0)).astype(int) - 1, 0)
        hi = np.minimum(np.ceil(idx.max(0)).astype(int) + 2, nl.astype(int))
        blk = d[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]].astype(np.float32)  # z, y, x

        def sample(p):
            q = phys_to_level(p) - lo
            return ndi.map_coordinates(blk, [q[..., 2], q[..., 1], q[..., 0]], order=1, cval=np.nan)

        # median across the strip: robust to vessels and single bright nuclei
        with np.errstate(all="ignore"):
            prof = np.nanmedian(sample(pts_line).reshape(len(ts), -1), axis=1)
        img = sample(pts_img)
        sm10 = ndi.gaussian_filter1d(np.nan_to_num(prof), 10 / step)
        tissue = np.nanmedian(sm10[(ts < -100) & (ts > -900)])
        # pia: from the top, first sustained crossing of half the tissue level
        above = sm10 > 0.5 * tissue
        k_pia = None
        for k in range(len(ts) - 5):
            if above[k:k + 5].all():
                k_pia = k
                break
        r = dict(probe=l["id"], name=l["name"], area=l.get("area", ""))
        clicks = {}
        if k_pia is not None and k_pia > 0:
            t_pia = ts[k_pia]
            clicks["pia"] = t_pia
            sm20 = ndi.gaussian_filter1d(np.nan_to_num(prof), 20 / step)
            depth = t_pia - ts
            win = (depth >= 150) & (depth <= 650)
            if win.any():
                kk = np.where(win)[0]
                kb = kk[np.argmax(sm20[kk])]
                edge = max(sm20[kk[0]], sm20[kk[-1]])
                rng = np.nanmax(sm20[kk]) - np.nanmin(sm20[kk])
                # a band, not a spike: width at half prominence >= 50 um
                half = edge + 0.5 * (sm20[kb] - edge)
                k1 = kb
                while k1 > 0 and sm20[k1 - 1] > half:
                    k1 -= 1
                k2 = kb
                while k2 + 1 < len(sm20) and sm20[k2 + 1] > half:
                    k2 += 1
                width = (k2 - k1 + 1) * step
                prom = (sm20[kb] - edge) / tissue
                prominent = kb not in (kk[0], kk[-1]) and prom > args_min_prom and width >= 50
                r.update(L4_peak_depth_um=depth[kb], L4_prominence=prom, L4_width_um=width)
                if prominent:
                    clicks["L4"] = ts[kb]
        r.update(pia_t_um=clicks.get("pia", np.nan), L4_t_um=clicks.get("L4", np.nan))
        figs.append((l, ts, prof, img, W, clicks, r))
        for cl, t in clicks.items():
            p0 = (c + t * v) / v0
            rows.append(dict(rater="auto", session="1", image=P["image"]["name"], landmark=l["id"],
                             group="probe", name=l["name"], click=cl, status="placed",
                             x0=p0[0], y0=p0[1], z0=p0[2], x_um=p0[0] * v0[0], y_um=p0[1] * v0[1],
                             z_um=p0[2] * v0[2], seconds=0, fov_um="", depth_um="", tilt_deg="",
                             updated="", note="auto_probes.py"))
        print(f"{l['id']:7s} {r['area']:8s} pia {r['pia_t_um']:7.0f}  L4 depth "
              f"{r.get('L4_peak_depth_um', np.nan):5.0f} um  prominence {r.get('L4_prominence', np.nan):5.2f}"
              f" width {r.get('L4_width_um', np.nan):4.0f}  {'L4' if 'L4' in clicks else 'no L4'}")
    pd.DataFrame(rows).to_csv(f"{a.out}_placements.tsv", sep="\t", index=False, float_format="%.2f")

    # figure
    nf = len(figs)
    fig, axs = plt.subplots(nf, 2, figsize=(9, 2.6 * nf), gridspec_kw=dict(width_ratios=[1.3, 1]))
    for i, (l, ts_, prof, img, W, clicks, r) in enumerate(figs):
        ax = axs[i, 0]
        ok = np.isfinite(img)
        vlo, vhi = np.percentile(img[ok], [1, 99.5]) if ok.any() else (0, 1)
        ax.imshow(img, cmap="gray", vmin=vlo, vmax=vhi, extent=[W[0], W[-1], ts_[-1], ts_[0]], aspect="equal")
        ax.axvline(0, color="w", lw=0.5, ls=":")
        for cl, col in [("pia", "c"), ("L4", "m")]:
            if cl in clicks:
                ax.plot(0, clicks[cl], "o", mfc="none", mec=col, ms=8)
        ax.set_title(f"{l['id']} {l.get('area', '')}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
        ax2 = axs[i, 1]
        ax2.plot(prof, ts_, color="0.7", lw=0.6)
        ax2.plot(ndi.gaussian_filter1d(np.nan_to_num(prof), 20 / (ts_[0] - ts_[1])), ts_, color="k", lw=1)
        for cl, col in [("pia", "c"), ("L4", "m")]:
            if cl in clicks:
                ax2.axhline(clicks[cl], color=col, lw=1)
        ax2.set_ylim(ts_[-1], ts_[0])
        ax2.tick_params(labelsize=6)
        ax2.set_title(f"L4 prominence {r.get('L4_prominence', np.nan):.2f}", fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{a.out}_probes.png", dpi=80)
    print(f"{a.out}_placements.tsv, {a.out}_probes.png")


if __name__ == "__main__":
    main()
